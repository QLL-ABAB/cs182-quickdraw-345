"""Freeze exactly the three original HTML backbones. No data augmentation."""
import json,hashlib,time,os,sys,shutil
from pathlib import Path
import numpy as np
import torch
from long50.study.fast_train import Data,model

D=Path(os.getenv("QD46_OUT","runs/top1_qd46"))
SRC=Path("long50/runs")
REF=SRC/"fuse29_full"/"trv"
NAMES=("transformer","resnet18","vit")
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check():
    ref=read(REF/"frozen.json")
    assert ref["models"]==list(NAMES) and ref["weights"]==[.4,.4,.2]
    src={}
    for name in NAMES:
        conf=read(SRC/name/"frozen.json")
        args=conf["args"]
        assert args["epochs"]==50 and not args["order"] and args["name"]==name
        assert sha(SRC/name/"model.pt")==conf["sha256"]
        src[name]=conf["sha256"]
    return src

def device():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.065)
    if torch.cuda.mem_get_info()[0]<12*1024**3:
        raise RuntimeError("Waiting for 12 GiB headroom required")
def pause(i,delay=.006):
    torch.cuda.synchronize()
    if i%60==0:
        while torch.cuda.mem_get_info()[0]<10*1024**3:
            time.sleep(15)
    time.sleep(delay)

@torch.inference_mode()
def encode(split):
    sources=check()
    if split=="test":
        cfg=read(D/"lock.json")
        assert sources==cfg["sources"] and sha(Path(__file__))==cfg["scripts"]["qd46_cache.py"]
    a,b=Data(split,True),Data(split,False,128)
    ids,y,n=a.ids,a.y,a.n
    assert all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ("ids","y","n"))
    expect=read(Path("data/processed/split_ids.json"))
    assert len(ids)==len(np.unique(ids))==(483000 if split=="train" else 103500)
    assert set(map(int,ids))==set(map(int,expect[split]))
    assert np.all(n>=1)
    last=n.cumsum()-1
    third=last-n+np.minimum(3,n)
    # Reuse duplicate visible prefixes. A short drawing contributes to each matched task.
    pick=np.stack([last,last-(n>1),third,third-(n>1)],1)
    ix,inverse=np.unique(pick.ravel(),return_inverse=True)
    rows=np.searchsorted(last,ix)
    steps=ix-last[rows]+n[rows]
    loc=inverse.reshape(len(n),4)
    assert np.array_equal(steps[loc[:,2]],np.minimum(n,3))
    assert np.array_equal(steps[loc[:,3]],np.maximum(np.minimum(n,3)-1,1))
    assert (rows[loc]==np.arange(len(n))[:,None]).all()
    np.savez(D/f"{split}_index.npz",ids=ids,y=y,n=n,loc=loc,steps=steps,ix=ix)
    for name in NAMES:
        path=D/f"{split}_{name}.npy"
        if path.exists() and path.with_suffix(".json").exists():
            assert read(path.with_suffix(".json"))["hash"]==sha(path)
            continue
        assert shutil.disk_usage(D).free>len(ix)*690+7*1024**3
        d=a if name=="transformer" else b
        net=model(name,64 if d is a else 128)
        net.load_state_dict(torch.load(SRC/name/"model.pt",weights_only=True,map_location="cpu"))
        net.eval()
        buf=np.lib.format.open_memmap(path,mode="w+",dtype=np.float16,shape=(len(ix),345))
        seen=np.zeros(len(ix),bool)
        start=time.monotonic()
        for i,j in enumerate(d.batches(rows,steps,384)):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=net(*d.make(rows[j],steps[j],False,False))
            buf[j]=z.half().cpu().numpy()
            assert not seen[j].any()
            seen[j]=True
            pause(i)
            if i%900==0:
                print(split,name,i,len(ix),round(time.monotonic()-start,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
        assert seen.all()
        buf.flush()
        for i in range(0,len(ix),8192):
            assert np.isfinite(buf[i:i+8192]).all()
        meta=dict(source=sources[name],prefixes=len(ix),hash=sha(path),drawings=len(ids),
                  seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if split!="train":
            with np.load(SRC/name/f"{split}.npz") as f:
                assert np.array_equal(ids,f["ids"])
                top=f["top"][ix,0]
                meta["agreement"]=float((buf.argmax(1)==top).mean())
                assert meta["agreement"]>.98
        path.with_suffix(".json").write_text(json.dumps(meta,indent=2))
        print(split,name,meta,flush=True)
        del buf,net
        torch.cuda.empty_cache()

if __name__=="__main__":
    D.mkdir(exist_ok=True,parents=True)
    device()
    for split in sys.argv[1:]:
        assert split in ("train","val","test")
        encode(split)
