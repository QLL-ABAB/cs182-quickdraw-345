"""Frozen expert outputs from project checkpoints. No downloads and no other model roots."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from qd45_train import W, R, read, setup, throttle, w, ctl, ARMS, ORIG, change

def checkpoint(mode):
    return (R if mode in ORIG else W)/(mode+".pt")

def coord(mode):
    net=ctl.control() if mode in ("control","combo_base") else ctl.original()
    path=checkpoint(mode)
    assert w.sha(path)==read(path.with_suffix(".json"))["weights"]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()

@torch.inference_mode()
def extract(split):
    from study.sx30 import model, Drawings
    from long50.study.fast_train import Data
    from torchvision.models import resnet50
    ids=None
    for kind in ("r50","stroke"):
        path=W/f"{kind}_{split}.npz"
        if path.exists():
            continue
        root=Path("runs/transfer30" if kind=="r50" else "runs/sx30/base")
        weight=root/"model.pt"
        assert w.sha(weight)==read(root/"frozen.json")["sha256"]
        state=torch.load(weight,weights_only=True,map_location="cpu")
        if kind=="r50":
            net=resnet50(weights=None,num_classes=345)
            net.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("net.")})
            mean,sd=state["mean"].cuda(),state["sd"].cuda()
            net=net.cuda().to(memory_format=torch.channels_last).eval()
            d=Data(split,False,128)
        else:
            net=model("base")
            net.load_state_dict(state)
            net=net.cuda().eval()
            d=Drawings(split)
        del state
        if ids is None:
            ids=d.ids
        assert np.array_equal(ids,d.ids)
        assert set(map(int,ids))==set(map(int,read(Path("data/processed/split_ids.json"))[split]))
        n=len(ids)
        out=np.empty((n,4 if kind=="r50" else 2,345),dtype="f2")
        for offset in (0,1):
            rows=np.flatnonzero(d.n>offset)
            steps=d.n[rows]-offset
            for i,j in enumerate(d.batches(rows,steps,192)):
                ix=rows[j]
                x=d.make(ix,steps[j])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    if kind=="r50":
                        image=((1-x[0][:,:1]-mean)/sd).contiguous(memory_format=torch.channels_last)
                        logits=net(image)
                        out[ix,offset+2]=net(image.flip(3)).half().cpu().numpy()
                    else:
                        logits=net(*x)
                    out[ix,offset]=logits.half().cpu().numpy()
                throttle(i,.009)
            print(kind,split,offset,torch.cuda.max_memory_reserved()//2**20,flush=True)
        out[d.n==1,1::2]=out[d.n==1,::2]
        assert np.isfinite(out).all()
        with np.load(root/f"{split}.npz") as f:
            assert np.array_equal(f["ids"],ids)
            match=(out[:,0].argmax(1)==f["top"][d.n.cumsum()-1,0]).mean()
            print("match",kind,match,flush=True)
            assert match>.98
        np.savez(path,ids=ids,n=d.n,y=d.y,logits=out)
        del d,net,out
        torch.cuda.empty_cache()

@torch.inference_mode()
def stress():
    # Identical held-out validation perturbations, unmodified labels.
    data=w.Data("val",True)
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    rows=order[:,200:].ravel()
    pack=dict(ids=data.ids[rows],y=data.y[rows])
    for mode in (*ORIG,*ARMS):
        net=coord(mode)
        s=torch.Generator(device="cuda").manual_seed(45091)
        jg=torch.Generator(device="cuda").manual_seed(45092)
        out=np.empty((len(rows),3),dtype="i2")
        for i,j in enumerate(data.batches(rows,data.n[rows],384)):
            x,length=data.make(rows[j],data.n[rows[j]])
            a=change(x,length,"smooth",s,jg,1.)
            b=change(x,length,"slip",s,jg,1.)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for k,xx in enumerate((a,b,a+(b-x))):
                    out[j,k]=net(xx,length).argmax(1).cpu().numpy()
            throttle(i,.009)
        print("stress",mode,(out==pack["y"][:,None]).sum(0).tolist(),flush=True)
        pack[mode]=out
        del net
    np.savez_compressed(W/"stress.npz",**pack)

if __name__=="__main__":
    split=sys.argv[1]
    setup()
    if split=="stress":
        stress()
    elif split=="val":
        extract(split)
    elif split=="test":
        cfg=read(W/"lock.json")
        assert all(w.sha(W/k)==h for k,h in cfg["sha"].items())
        data=w.Data(split,True)
        for mode in ARMS:
            path=W/f"{mode}_test.npz"
            if not path.exists():
                print("clean test",mode,w.predict(coord(mode),data,path),flush=True)
        del data
        torch.cuda.empty_cache()
        extract(split)
    else:
        raise ValueError(split)
