"""NumPy replay, plus optional CPU inference from one simplified QuickDraw drawing."""
import argparse,hashlib,io,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"/"top1_qd46"
BUNDLE=OUT.parent/"qd46.zip"
def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def check_files(z):
    cfg=json.loads(z.read("lock.json"))
    single=json.loads(z.read("single/lock.json"))
    for k,h in cfg["sources"].items():
        assert sha(z.read(k+"/model.pt"))==h
    for k,h in cfg["weights"].items():
        assert sha(z.read(k))==h
    for k,h in single["weights"].items():
        assert sha(z.read("single/"+k+".pt"))==h
    for k,h in {**cfg["scripts"],"qd46_stroke.py":single["script"]}.items():
        assert sha(z.read(k))==h
        assert sha((ROOT/"study"/k).read_bytes().replace(b"\r\n",b"\n"))==h
    assert single["orders"]["continue"]==single["orders"]["stroke"]
    assert cfg["sources"]["transformer"]==single["source"]
    return cfg,single

def verify(z,cfg,single):
    index=json.loads((ROOT/"data"/"processed"/"split_ids.json").read_text())
    for split in ("val","test"):
        arrays=[]
        for folder,file,report in (("",f"replay_{split}.npz",f"{split}_report.json"),
                                   ("single/",split+".npz",split+".json")):
            res=json.loads(z.read(folder+report))
            assert res==json.loads((OUT/folder/report).read_text())
            rows=dict(np.load(io.BytesIO(z.read(folder+file)),allow_pickle=False))
            arrays.append(rows)
            ids,y,n=(rows[k] for k in ("ids","y","n"))
            assert set(map(int,ids))==set(map(int,index[split])) and len(np.unique(ids))==len(ids)==103500
            assert np.array_equal(y,np.repeat(np.arange(345),300)) and n.min()>0
            for name,scores in res["models"].items():
                top=rows[name]
                assert top.shape==(207000,5) and top.min()>=0 and top.max()<345
                assert np.all(np.diff(np.sort(top,axis=1),axis=1)>0)
                for task,selected in zip(("full","k3"),np.split(top,2)):
                    hit=selected==y[:,None]
                    assert scores[task]==dict(top1=int(hit[:,0].sum()),top5=int(hit.any(1).sum()))
                if split=="test":
                    print(f"{name:22} {scores['full']['top1']/len(y):.4%}   {scores['k3']['top1']/len(y):.4%}")
            for name,result in res["pairs"].items():
                if name.endswith("_reproduction"):
                    b=name.removesuffix("_reproduction")
                    a=b+"_recomputed"
                else:
                    a,b=name.split("_vs_")
                    if b=="recomputed":
                        b="coord_recomputed" if a.startswith("coord_") else "trv_recomputed"
                for task,pa,pb in zip(("full","k3"),np.split(rows[a],2),np.split(rows[b],2)):
                    delta=(pa[:,0]==y).astype(int)-(pb[:,0]==y)
                    pair=result[task]
                    assert pair["gained"]==(delta>0).sum() and pair["lost"]==(delta<0).sum()
                    assert np.allclose(pair["ci95_pp"],100*(delta.mean()+np.array([-1,1])*1.96*delta.std(ddof=1)/len(y)**.5))
            if split=="val":
                def score(k):
                    return tuple(res["models"][k][task]["top1"] for task in ("full","k3"))
                if folder:
                    assert single["choice"]==max(("original","continue","stroke"),key=score)
                else:
                    for key,names in (("trv",("trv","now","history","count","both")),
                                      ("coord",("coord","coord_now","coord_both"))):
                        assert cfg["choice"][key]==max(names,key=score)
        assert all(np.array_equal(arrays[0][k],arrays[1][k]) for k in ("ids","n","y"))
        assert np.array_equal(arrays[0]["coord"],arrays[1]["original"])
    print("Validation selections",cfg["choice"],single["choice"])

class Predictor:
    def __init__(self,z,cfg,single):
        import torch
        from study.vision_fast import build_image
        from study.seq_fast import PointClassifier
        from study.qd46_head import Head
        from study.qd46_stroke import StrokeReadout
        self.torch=torch
        torch.set_num_threads(2)
        def load(net,path):
            net.load_state_dict(torch.load(io.BytesIO(z.read(path)),map_location="cpu",weights_only=True))
            return net.eval()
        self.models=[load(PointClassifier("transformer"),"transformer/model.pt")]
        self.models.extend(load(build_image(k,128),k+"/model.pt") for k in ("resnet18","vit"))
        which=single["choice"]
        self.single=self.models[0] if which=="original" else load(StrokeReadout(which=="stroke"),"single/"+which+".pt")
        self.heads={}
        for key,name in cfg["choice"].items():
            self.heads[key]=[] if key==name else [load(Head(name),f"{name}_{seed}.pt") for seed in cfg["seeds"]]
    def input(self,strokes):
        import cv2
        torch=self.torch
        x=np.concatenate(strokes)
        xy=x[:,:2]
        lo,hi=xy.min(0),xy.max(0)
        pts=np.rint(((xy-(lo+hi)*.5)*(112/max(1.,float(max(hi-lo))))+63.5)*16).astype("int32")
        parts=np.split(pts,np.cumsum([len(s) for s in strokes])[:-1])
        canvas=np.zeros((128,128),dtype=np.uint8)
        cv2.polylines(canvas,[p if len(p)>1 else p.repeat(2,0) for p in parts],False,255,4,cv2.LINE_AA,4)
        return (torch.from_numpy(x)[None],torch.tensor([len(x)])),torch.from_numpy(canvas).float()[None,None].expand(1,2,-1,-1)/255

    def predict(self,drawing,k3=False):
        from study.qd46_head import encode,K
        torch=self.torch
        if isinstance(drawing,dict):
            drawing=drawing["drawing"]
        strokes=[]
        for stroke in (drawing[:3] if k3 else drawing):
            xy=np.asarray(stroke[:2],dtype=np.float32).T
            if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all():
                raise ValueError("Expected [x_list,y_list] for each stroke")
            x=np.zeros((len(xy),3),"f")
            x[:,:2]=xy
            x[-1,2]=1
            strokes.append(x)
        if not strokes:
            raise ValueError("Empty drawing")
        with torch.inference_mode():
            current,frame=self.input(strokes)
            out={"single":self.single(*current)[0].topk(5).indices.tolist()}
            def evaluate(point,image):
                return torch.stack([self.models[0](*point),self.models[1](image),self.models[2](image)],1)
            now=evaluate(current,frame)
            prev=evaluate(*self.input(strokes[:-1])) if len(strokes)>1 else now
            for key,heads in self.heads.items():
                z=torch.stack([now,prev],1)
                if key=="coord":
                    z=z[:,:,:1].expand(-1,-1,3,-1)
                args=encode(z,torch.tensor([len(strokes)]),k3)
                ids=args[3]
                if heads:
                    scores=torch.stack([h(*args)[:,:K].softmax(1) for h in heads]).mean(0)
                    ids=ids.gather(1,scores.topk(5).indices)
                out[key]=ids[0,:5].tolist()
            return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path)
    parser.add_argument("--k3",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    assert sha(BUNDLE.read_bytes())==(OUT/"sha256.txt").read_text().split()[0]
    with ZipFile(BUNDLE) as z:
        cfg,single=check_files(z)
        if not args.input:
            verify(z,cfg,single)
        if args.input or args.smoke:
            model=Predictor(z,cfg,single)
        if args.input:
            labels=json.loads((ROOT/"outputs/names.json").read_text())
            drawing=json.loads(args.input.read_text(encoding="utf-8-sig"))
            for k,pred in model.predict(drawing,args.k3).items():
                print(k,[labels[i] for i in pred])
        if args.smoke:
            rows=dict(np.load(io.BytesIO(z.read("replay_test.npz"))))
            solo=dict(np.load(io.BytesIO(z.read("single/test.npz"))))
            hits={k:0 for k in ("trv","coord","single")}
            samples=json.loads(z.read("samples.json"))
            for s in samples:
                assert int(rows["ids"][s["row"]])==s["id"]
                for early in (False,True):
                    pred=model.predict(s,early)
                    row=s["row"]+int(early)*len(rows["ids"])
                    for k in hits:
                        ref=solo[single["choice"]] if k=="single" else rows[cfg["choice"][k]]
                        hits[k]+=int(pred[k][0]==ref[row,0])
                    if early:
                        assert pred==model.predict(s["drawing"][:3],True)
            print("CPU/GPU Top-1 agreement",hits,"out of",len(samples)*2)
if __name__=="__main__":
    main()
