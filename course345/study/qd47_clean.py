"""Remove all hand-tremor, local-slip and fixed-drift ancestry from QD43's two dense channels."""
from pathlib import Path
import sys,os,time,json
import torch
import numpy as np
W=Path(os.getenv("QD47_OUT","runs/top1_qd47"))
R=Path("runs/top1_qd43")
sys.path.insert(0,str(R.resolve()))
import qd43_warp as w
from long50.study.fast_train import Data,model

TR=Path("runs/drift32/tr50_scratch/tr_base")
IM=Path("runs/drift32/vision/r18_base")
def read(path):
    return json.loads(path.read_text())

def pause(i,delay=.045):
    torch.cuda.synchronize()
    if i%60==0:
        while torch.cuda.mem_get_info()[0]<10*1024**3:
            time.sleep(15)
    time.sleep(.008 if delay==.045 else .006)

def setup():
    W.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.055)
    if torch.cuda.mem_get_info()[0]<12*1024**3:
        raise RuntimeError("Insufficient GPU headroom")
    assert read(TR/"config.json")["kind"]=="tr_base" and read(IM/"config.json")["kind"]=="r18_base"
    for p in (TR,IM):
        assert w.sha(p/"model.pt")==read(p/"frozen.json")["sha256"]
    w.D,w.SRC,w.pause=W,TR,pause

@torch.inference_mode()
def encode(split):
    a,b=Data(split,True),Data(split,False,128)
    assert all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ("n","ids","y"))
    assert set(map(int,a.ids))==set(map(int,read(Path("data/processed/split_ids.json"))[split]))
    assert w.sha(W/"rotation.pt")==read(W/"rotation.json")["weights"]
    nets=w.Ending().cuda(),model("resnet18",128)
    for m,p in zip(nets,(W/"rotation.pt",IM/"model.pt")):
        m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
        m.eval()
    z=np.empty((len(a.ids),4,345),"f2")
    for off in (0,1):
        rows=np.flatnonzero(a.n>off)
        t=a.n[rows]-off
        for i,j in enumerate(a.batches(rows,t,384)):
            ix=rows[j]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                u=nets[0](*a.make(ix,t[j]))
                v=nets[1](*b.make(ix,t[j]))
            z[ix,off*2:off*2+2]=torch.stack([u,v],1).half().cpu().numpy()
            pause(i,.006)
        print(split,off,"peak MiB",torch.cuda.max_memory_reserved()//2**20,flush=True)
    z[a.n==1,2:]=z[a.n==1,:2]
    assert np.isfinite(z).all()
    np.savez(W/f"dense_{split}.npz",ids=a.ids,n=a.n,y=a.y,logits=z)
    print("cached",split,flush=True)

if __name__=="__main__":
    setup()
    split=sys.argv[1]
    if split=="val":
        assert not (W/"lock.json").exists()
        if not (W/"rotation.json").exists():
            tr,va=Data("train",True),Data("val",True)
            assert len(tr.ids)==483000 and not np.intersect1d(tr.ids,va.ids).size
            assert set(map(int,tr.ids))==set(map(int,read(Path("data/processed/split_ids.json"))["train"]))
            w.train("rotation",tr,va)
            del tr,va
        assert read(W/"rotation.json")["records"]==read(R/"rotation.json")["records"]
    else:
        assert split=="test" and (W/"lock.json").exists()
        lock=read(W/"lock.json")
        assert w.sha(W/"rotation.pt")==lock["weights"]["rotation.pt"]
        net=w.model()
        net.load_state_dict(torch.load(W/"rotation.pt",map_location="cpu",weights_only=True))
        w.predict(net,Data("test",True),W/"rotation_test.npz")
        del net
    encode(split)
