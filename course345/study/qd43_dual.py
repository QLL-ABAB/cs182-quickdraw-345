"""Two frozen encoders, one full 345-way shared decision head trained on train only."""
import sys, time, json, os, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
if __package__:
    from .fast_train import Data, model
    from .qd43_warp import Ending, sha, pause
else:
    from long50.study.fast_train import Data,model
    from qd43_warp import Ending,sha,pause

BASE=Path(os.getenv("QD43_OUT","runs/top1_qd43"))
D=BASE/"dual"
IMG=Path("runs/drift32/vision/r18_combo")
ARMS=("current","temporal")


@torch.inference_mode()
def encode(split):
    raw=json.loads((BASE/"lock.json").read_text())
    assert raw["single"]=="rotation" and sha(BASE/"rotation.pt")==raw["weights"]["rotation.pt"]
    assert sha(IMG/"model.pt")==json.loads((IMG/"frozen.json").read_text())["sha256"]
    if split=="test":
        assert (D/"frozen.json").exists()
    a,b=Data(split,True,64),Data(split,False,128)
    for key in ("n","y","ids"):
        assert np.array_equal(getattr(a,key),getattr(b,key))
    assert set(map(int,a.ids))==set(map(int,json.loads(Path("data/processed/split_ids.json").read_text())[split]))
    t=Ending().cuda()
    r=model("resnet18",128)
    for net,p in ((t,BASE/"rotation.pt"),(r,IMG/"model.pt")):
        net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
        net.eval()
    rows=np.arange(len(a.n))
    logits=np.empty((len(rows),4,345),dtype=np.float16)
    tick=time.monotonic()
    for off in (0,1):
        use=rows if off==0 else rows[a.n>1]
        steps=a.n[use]-off
        for i,j in enumerate(a.batches(use,steps,384)):
            ids=use[j]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p=t(*a.make(ids,steps[j]))
                q=r(*b.make(ids,steps[j]))
            logits[ids,2*off:2*off+2]=torch.stack((p,q),1).half().cpu().numpy()
            pause(i,.019)
            if i%400==0:
                print(split,off,i,round(time.monotonic()-tick,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
    logits[a.n==1,2:]=logits[a.n==1,:2]
    assert np.isfinite(logits).all()
    np.savez(D/f"{split}.npz",ids=a.ids,n=a.n,y=a.y,logits=logits)
    print("cached",split,round(time.monotonic()-tick,1),flush=True)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,2))
        self.update=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self,z,n,history):
        if not history:
            z=z[:,:2].repeat(1,2,1)
        gap=z-z.amax(2,keepdim=True)
        p=z.softmax(2)
        top=p.topk(2,2).values
        context=torch.cat([top.flatten(1),n[:,None].float().log1p()],1)
        gates=self.gate(context).softmax(1)
        base=(gates[:,:,None]*z[:,:2]).sum(1)
        features=torch.cat([gap/5,p,(gap[:,:2]-gap[:,2:])/5,
                         p[:,:2]-p[:,2:],top[:,:,:1].expand_as(z)],1)
        return base+self.update(features.transpose(1,2)).squeeze(-1)


def load(split):
    with np.load(D/f"{split}.npz") as a:
        # Keep predictions on the CPU. Move only the active batch to the card.
        return a["ids"],torch.from_numpy(a["logits"]),torch.from_numpy(a["n"].astype("int64")),torch.from_numpy(a["y"].astype("int64"))


@torch.no_grad()
def predict(data,net,arm):
    ids,z,n,y=data
    net.eval()
    out=[]
    for j in torch.arange(len(y)).split(1536):
        x=z[j].cuda().float()
        if arm=="mean":
            score=x[:,:2].mean(1)
        else:
            score=net(x,n[j].cuda(),arm=="temporal")
        out.append(score.topk(5,1).indices.cpu().short())
    return torch.cat(out).numpy()


def train():
    tr=load("train")
    val=load("val")
    assert not np.intersect1d(tr[0],val[0]).size
    _,z,n,y=tr
    results={}
    for arm in ("mean",*ARMS):
        torch.manual_seed(443)
        net=Head().cuda()
        if arm!="mean":
            opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
            net.train()
            for epoch in range(6):
                if epoch==4:
                    opt.param_groups[0]["lr"]=.0012
                for i,j in enumerate(torch.randperm(len(y)).split(1536)):
                    loss=F.cross_entropy(net(z[j].cuda().float(),n[j].cuda(),arm=="temporal"),y[j].cuda())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    pause(i,.005)
                print(arm,epoch,float(loss),flush=True)
            torch.save(net.state_dict(),D/f"{arm}.pt")
        results[arm]=int((predict(val,net,arm)[:,0]==val[3].numpy()).sum())
        print("val",arm,results[arm],flush=True)
    cfg=dict(val=results,selected=max(results,key=results.get),source=sha(Path(__file__)),
             image=sha(IMG/"model.pt"),point=sha(BASE/"rotation.pt"),
             weights={k:sha(D/f"{k}.pt") for k in ARMS})
    (D/"frozen.json").write_text(json.dumps(cfg,indent=2))


def test():
    cfg=json.loads((D/"frozen.json").read_text())
    assert sha(Path(__file__))==cfg["source"] and cfg["image"]==sha(IMG/"model.pt") and cfg["point"]==sha(BASE/"rotation.pt")
    te=load("test")
    ids,_,n,labels=te
    y=labels.numpy()
    ref=np.load(BASE/"replay.npz")
    assert np.array_equal(ref["ids"],ids) and np.array_equal(y,ref["y"])
    results={}
    pred={}
    for arm in ("mean",*ARMS):
        net=Head().cuda()
        if arm!="mean":
            assert cfg["weights"][arm]==sha(D/f"{arm}.pt")
            net.load_state_dict(torch.load(D/f"{arm}.pt",weights_only=True))
        top=predict(te,net,arm)
        pred[arm]=top
        results[arm]=dict(top1=int((top[:,0]==y).sum()),top5=int((top==y[:,None]).any(1).sum()))
    diff=(pred["temporal"][:,0]==y).astype(int)-(pred["current"][:,0]==y)
    results["paired"]=dict(delta_pp=100*diff.mean(),half95_pp=196*diff.std(ddof=1)/math.sqrt(len(y)),
                           gained=int((diff>0).sum()),lost=int((diff<0).sum()))
    np.savez_compressed(D/"paired.npz",ids=ids,y=y.astype("i2"),**pred)
    (D/"results.json").write_text(json.dumps(results,indent=2))
    print(results,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.06)
    if torch.cuda.mem_get_info()[0] < 12*1024**3:
        raise RuntimeError("Reserve 12 GiB before starting")
    D.mkdir(exist_ok=True)
    if sys.argv[1]=="fit":
        for split in ("train","val"):
            if not (D/f"{split}.npz").exists():
                encode(split)
        train()
    elif sys.argv[1]=="test":
        encode("test")
        test()
