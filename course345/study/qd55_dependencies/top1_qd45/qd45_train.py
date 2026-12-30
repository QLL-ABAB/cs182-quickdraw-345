"""Matched continuation from the same checkpoint as QD43. Run from project root."""
import sys, os, time, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from study.drift32 import smooth_whole_sketch_torch, local_slip_spike_torch
R=Path("runs/top1_qd43")
W=Path(os.environ.get("QD45_OUT","runs/top1_qd45"))
sys.path.insert(0,str(R.resolve()))
import qd43_warp as w
import qd43_control as ctl

ARMS=("smooth","slip","combo","combo_base","style")
ORIG=("rotation","control")
def read(p):
    return json.loads(p.read_text())

def throttle(i,delay=.045):
    torch.cuda.synchronize()
    if i%50==0:
        while torch.cuda.mem_get_info()[0]<10*1024**3:
            time.sleep(15)
    time.sleep(.012 if delay==.045 else .009)

def change(x,length,mode,sgen,jgen,prob=None):
    mask=torch.arange(x.size(1),device=x.device)<length[:,None]
    end=x[...,2].bool() & mask
    start=F.pad(end[:,:-1],(1,0),value=True) & mask
    xy=x[:,:,:2]
    if mode in ("smooth","combo","combo_base"):
        xy=smooth_whole_sketch_torch(xy,mask,start,end,sgen,prob=.65 if prob is None else prob,
                                      wave_amp=4.5,stroke_shift=2.,max_clip=6.,passes=3)
    if mode in ("slip","combo","combo_base"):
        xy=local_slip_spike_torch(xy,mask,start,end,jgen,prob=.35 if prob is None else prob,
                                   max_len=8,amps=(4.,8.))
    if mode=="style":
        # One aspect ratio and slant per sketch, preserving connectivity.
        r=torch.rand((len(x),3,1),device=x.device,generator=sgen)*2-1
        use=(r[:,0]<.5).float()
        stretch=(.13*use*r[:,1]).exp()
        a,b=(xy-128).unbind(-1)
        alt=torch.stack([a*stretch+.13*use*r[:,2]*b,b/stretch],-1)+128
        xy=torch.where(mask[:,:,None],alt,xy)
    return torch.cat([xy,x[:,:,2:]],2)

class Adapt:
    def __init__(self,data,mode):
        self.n,self.y,self.data,self.mode=data.n,data.y,data,mode
        self.records=[]
    def batches(self,rows,t,batch,rng):
        ep=len(self.records)
        self.sg=torch.Generator(device="cuda").manual_seed(45010+ep)
        self.jg=torch.Generator(device="cuda").manual_seed(45020+ep)
        steps=list(self.data.batches(rows,t,batch,rng))
        self.records.append(dict(steps=len(steps),batch_order=w.hashlib.sha256(
            np.concatenate([rows[j] for j in steps]).tobytes()).hexdigest()))
        return steps
    def make(self,ids,n,aug):
        assert aug and np.array_equal(n,self.n[ids])
        x,length=self.data.make(ids,n,True)
        return change(x,length,self.mode,self.sg,self.jg),length

def setup():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.05)
    if torch.cuda.mem_get_info()[0]<12*1024**3:
        raise RuntimeError("Insufficient free GPU memory")
    W.mkdir(exist_ok=True,parents=True)
    w.pause=throttle
    w.D=W

def train():
    setup()
    assert not (W/"lock.json").exists()
    tr,va=w.Data("train",True),w.Data("val",True)
    expected=read(Path("data/processed/split_ids.json"))
    for split,d in (("train",tr),("val",va)):
        assert set(map(int,d.ids))==set(map(int,expected[split]))
    assert len(tr.n)==483000 and len(va.n)==103500 and not np.intersect1d(tr.ids,va.ids).size
    ref=read(R/"rotation.json")
    assert all(read(R/(k+".json"))["records"]==ref["records"] for k in ORIG)
    for mode in ARMS:
        if (W/(mode+"_batch.json")).exists():
            continue
        w.model=ctl.control if mode=="combo_base" else ctl.original
        data=Adapt(tr,mode)
        w.train(mode,data,va)
        cfg=read(W/(mode+".json"))
        assert cfg["source"]==ref["source"] and cfg["records"]==ref["records"]
        assert mode=="smooth" or data.records==read(W/"smooth_batch.json")
        (W/(mode+"_batch.json")).write_text(json.dumps(data.records,indent=2))
    print("training finished",flush=True)

if __name__=="__main__":
    train()
