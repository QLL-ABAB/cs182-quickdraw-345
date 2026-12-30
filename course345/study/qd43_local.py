"""Offline evidence check and CPU inference for a single simplified QuickDraw input."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs" / "qd43.zip"
REPORT = ROOT / "outputs" / "top1_qd43"


def load_bundle():
    assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == (REPORT/"sha256.txt").read_text().strip()
    return ZipFile(BUNDLE)


def verify():
    with load_bundle() as z:
        cfg = json.loads(z.read("lock.json"))
        report = json.loads(z.read("test_report.json"))
        for name in ("lock.json","val_report.json","test_report.json"):
            assert json.loads(z.read(name)) == json.loads((REPORT/name).read_text(encoding="utf8"))
        for name,digest in cfg["weights"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
        for name,digest in cfg["scripts"].items():
            source=(ROOT/"study"/(name+".py")).read_bytes().replace(b"\r\n",b"\n")
            assert hashlib.sha256(source).hexdigest()==digest
        a=dict(np.load(io.BytesIO(z.read("replay.npz")),allow_pickle=False))
    split=json.loads((ROOT/"data"/"processed"/"split_ids.json").read_text(encoding="utf8"))
    assert set(map(int,split["test"]))==set(map(int,a["ids"]))
    y=a["y"]
    assert len(y)==103500 and len(np.unique(a["ids"]))==len(y)
    assert np.array_equal(np.bincount(y),np.full(345,300)) and a["n"].sum()==511602
    for key in ("start","control","rotation","field","soup","course_transition","transfer_transition",
                "course_without_single","transfer_without_single","course","transfer"):
        top=a[key]
        assert top.shape==(len(y),5) and top.min()>=0 and top.max()<345
        assert (np.diff(np.sort(top,axis=1))>0).all()
        counts=dict(top1=int((top[:,0]==y).sum()),top5=int((top==y[:,None]).any(1).sum()))
        assert counts==report["single" if key in report["single"] else "systems"][key]
        print(f"{key:26} {counts['top1']:5d} / {len(y)}   Top-1 {counts['top1']/len(y):.4%}   Top-5 {counts['top5']/len(y):.4%}")
    for key,rec in report["paired"].items():
        if "_vs_" in key:
            new,old=key.split("_vs_")
            ref=a[old][:,0]
        else:
            new=key
            ref=a[new+"_ref"]
        delta=(a[new][:,0]==y).astype(int)-(ref==y)
        assert (ref==y).sum()==rec["old"] and (delta>0).sum()==rec["gain"] and (delta<0).sum()==rec["lost"]
        ci=100*(delta.mean()+np.array([-1,1])*1.96*delta.std(ddof=1)/np.sqrt(len(y)))
        assert np.allclose(ci,rec["ci95_pp"])
        print(f"{key:26} {delta.mean()*100:+.4f} pp   95% [{ci[0]:.4f}, {ci[1]:.4f}]")
    print("Validation choice:",cfg["single"],cfg["course"],cfg["transfer"])


def load_model():
    import torch
    from study.qd43_warp import Ending,PointClassifier
    with load_bundle() as z:
        config=json.loads(z.read("lock.json"))
        name=config["single"]
        buf=z.read(name+".pt")
        assert hashlib.sha256(buf).hexdigest()==config["weights"][name+".pt"]
    net=PointClassifier("transformer") if name=="control" else Ending()
    net.load_state_dict(torch.load(io.BytesIO(buf),map_location="cpu",weights_only=True))
    return net.eval()


def verify_dual():
    file=ROOT/"outputs"/"qd43_dual.zip"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==(REPORT/"dual_sha256.txt").read_text().strip()
    with ZipFile(file) as z:
        frozen=json.loads(z.read("frozen.json"))
        results=json.loads(z.read("results.json"))
        assert frozen==json.loads((REPORT/"dual_frozen.json").read_text())
        assert results==json.loads((REPORT/"dual_results.json").read_text())
        assert hashlib.sha256(z.read("resnet18.pt")).hexdigest()==frozen["image"]
        assert hashlib.sha256(z.read("qd43_dual.py")).hexdigest()==frozen["source"]
        with load_bundle() as original:
            assert hashlib.sha256(original.read("rotation.pt")).hexdigest()==frozen["point"]
            prev=dict(np.load(io.BytesIO(original.read("replay.npz"))))
        for k,v in frozen["weights"].items():
            assert hashlib.sha256(z.read(k+".pt")).hexdigest()==v
        a=dict(np.load(io.BytesIO(z.read("paired.npz"))))
        for key in ("ids","y"):
            assert np.array_equal(prev[key],a[key])
        for k in ("mean","current","temporal"):
            correct=a[k]==a["y"][:,None]
            assert results[k]==dict(top1=correct[:,0].sum(),top5=correct.any(1).sum())
            print(k,correct[:,0].mean(),correct.any(1).mean())
        print("Selected dual head",frozen["selected"])


def dual_predict(strokes,point):
    import torch
    import cv2
    from study.qd43_dual import Head
    from study.vision_fast import build_image
    image=build_image("resnet18",128).eval()
    head=Head().eval()
    file=ROOT/"outputs"/"qd43_dual.zip"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==(REPORT/"dual_sha256.txt").read_text().strip()
    with ZipFile(file) as z:
        choice=json.loads(z.read("frozen.json"))["selected"]
        image.load_state_dict(torch.load(io.BytesIO(z.read("resnet18.pt")),map_location="cpu",weights_only=True))
        if choice!="mean":
            head.load_state_dict(torch.load(io.BytesIO(z.read(choice+".pt")),map_location="cpu",weights_only=True))
    pairs=[]
    for view in (strokes,strokes[:-1] or strokes):
        x=np.concatenate(view)
        xy=x[:,:2]
        lo,hi=xy.min(0),xy.max(0)
        pts=np.rint(((xy-(lo+hi)*.5)*(112/max(1.,float(max(hi-lo))))+63.5)*16).astype("int32")
        parts=np.split(pts,np.cumsum([len(s) for s in view])[:-1])
        canvas=np.zeros((128,128),dtype=np.uint8)
        cv2.polylines(canvas,[p if len(p)>1 else p.repeat(2,0) for p in parts],False,255,4,cv2.LINE_AA,4)
        frame=torch.from_numpy(canvas).float()[None,None].expand(1,2,-1,-1)/255
        pairs.extend([point(torch.from_numpy(x)[None],torch.tensor([len(x)])),image(frame)])
    z=torch.stack(pairs,1)
    if choice=="mean":
        return z[:,:2].mean(1)
    return head(z,torch.tensor([len(strokes)]),choice=="temporal")


def predict(drawing,dual=False):
    import torch
    if isinstance(drawing,dict):
        drawing=drawing["drawing"]
    strokes=[]
    for stroke in drawing:
        xy=np.asarray(stroke[:2],dtype=np.float32).T
        if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Expected [x_list, y_list] for each stroke.")
        pts=np.zeros((len(xy),3),dtype=np.float32)
        pts[:,:2]=xy
        pts[-1,2]=1
        strokes.append(pts)
    if not strokes:
        raise ValueError("The drawing is empty.")
    x=torch.from_numpy(np.concatenate(strokes))
    net=load_model()
    names=json.loads((ROOT/"outputs"/"names.json").read_text(encoding="utf8"))
    with torch.inference_mode():
        logits=dual_predict(strokes,net) if dual else net(x[None],torch.tensor([len(x)]))
        scores,idx=logits.softmax(1)[0].topk(5)
    return [(names[i],round(float(s),6)) for i,s in zip(idx,scores)]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dual",action="store_true",help="Use the two-encoder classifier.")
    parser.add_argument("--input",type=Path,help="Single simplified QuickDraw JSON. Omit to verify replay.")
    args=parser.parse_args()
    if args.input:
        print(predict(json.loads(args.input.read_text(encoding="utf-8-sig")),args.dual))
    else:
        verify()
        if args.dual:
            verify_dual()
