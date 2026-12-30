"""Ablate per-drawing routing and the two encoders' untruncated class scores."""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qd44_audit import W,Q,R,read,sha,paths,split_rows,load,baseline

ARMS=("static","router","dense","both")
SEEDS=(4401,4402,4403)
REGIMES=("course","transfer")
BLENDS=(0.,.25,.5,.75,1.)
MIN_GAIN=20

def data(split):
    ids,y,n,cats,valid=load(split)
    fit,rows=split_rows()
    if split=="test":
        rows=np.arange(len(ids))
    parent=np.zeros((len(rows),345),"f")
    with np.load(Path(paths()[19])/f"{split}.npz") as d:
        assert np.array_equal(d["ids"],ids)
        end=(n.cumsum()-1)[rows]
        parent[np.arange(len(rows))[:,None],d["top"][end]]=d["prob"][end]
    refs={k:baseline(split,ids,cats,rows,k,parent) for k in REGIMES}
    with np.load(Q/f"{split}.npz") as d:
        e=torch.tensor(d["evidence"][:,:,:2],dtype=torch.float32)
        ctx=torch.tensor(np.stack([d["conf"][:,:2],d["margin"][:,:2]],2),dtype=torch.float32)
        past=torch.tensor(d["history"],dtype=torch.float32).sqrt()
    with np.load(R/"dual"/f"{split}.npz") as d:
        assert all(np.array_equal(d[k],v) for k,v in zip(("ids","y","n"),(ids,y,n)))
        logits=torch.tensor(d["logits"],dtype=torch.float32)
    c=torch.from_numpy(cats).long()
    gaps=logits-logits.amax(2,keepdim=True)
    ix=c[:,None].expand(-1,4,-1)
    g=gaps.gather(2,ix).transpose(1,2)/6
    p=logits.softmax(2).gather(2,ix).transpose(1,2)
    dense=torch.cat([g,p,g[:,:,:2]-g[:,:,2:],p[:,:,:2]-p[:,:,2:]],2)
    end=n.cumsum()-1
    steps=np.stack((end,end-(n>1)),1)
    extras,conf=[],[]
    for path in paths()[35:]:
        with np.load(Path(path)/f"{split}.npz") as d:
            assert all(np.array_equal(d[k],v) for k,v in zip(("ids","y","n"),(ids,y,n)))
            top,prob=d["top"][steps],d["prob"][steps].astype("f")
            conf.append(np.stack([prob[:,:,0],prob[:,:,0]-prob[:,:,1]],2))
            extras.append(((cats[:,:,None,None]==top[:,None])*prob[:,None]).sum(3))
    ev=torch.cat([e,torch.from_numpy(np.stack(extras,-1))],3)
    ctx=torch.cat([ctx,torch.from_numpy(np.stack(conf,-1))],3)
    labels=(cats==y[:,None])&valid
    fit=fit[labels[fit].any(1)]
    return ids,y,n,c,torch.from_numpy(valid),torch.from_numpy(labels.argmax(1)),fit,rows,refs,ev,ctx,past,dense

class Route(nn.Module):
    def __init__(self,m,ctx_dim):
        super().__init__()
        self.ctx=nn.Sequential(nn.Linear(ctx_dim,48),nn.SiLU(),nn.Linear(48,m+32))
        self.base=nn.Parameter(torch.zeros(m))
        self.enc=nn.Linear(5*m+17,32)
        self.output=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Dropout(.12),nn.Linear(32,1))
        self.bias=nn.Embedding(345,1)
        nn.init.zeros_(self.bias.weight)

    def forward(self,views,aux,ctx,cats,valid,dynamic):
        m=self.base.numel()
        gates,shift=self.ctx(ctx).split([m,32],1)
        # Equal weights at zero. The ablation has static per-view coefficients.
        w=2*torch.sigmoid(self.base[None,:] + (gates if dynamic else 0.))
        h=self.enc(torch.cat([(views*w[:,None,None,:]).flatten(2),aux],2))
        h=F.silu(h+shift[:,None])
        best=h.masked_fill(~valid[:,:,None],-1000).amax(1,keepdim=True)
        out=self.output(torch.cat([h,h-best],2))+.35*self.bias(cats)
        return out.squeeze(2).masked_fill(~valid,-1000.)

def metrics(score,y):
    t=np.argsort(-score,axis=1,kind="stable")[:,:5]
    hit=(t==y[:,None])
    return dict(top1=int(hit[:,0].sum()),top5=int(hit.sum()),
                map3=float(hit[:,:3].mean(0)@np.array([1.,.5,1/3]))),t.astype("i2")

def compare(a,b,y):
    d=(a==y).astype(float)-(b==y)
    radius=1.96*d.std(ddof=1)/np.sqrt(len(y))
    return dict(gained=int((d>0).sum()),lost=int((d<0).sum()),delta_pp=100*d.mean(),
                ci95_pp=[100*(d.mean()-radius),100*(d.mean()+radius)])

def main(split):
    torch.set_num_threads(4)
    training=split=="val"
    lock=W/"lock.json"
    scripts={k:sha(Path(__file__).with_name(k)) for k in ("qd44_route.py","qd44_audit.py")}
    if training:
        assert not lock.exists()
        cfg=dict(scripts=scripts,paths=paths(),min_gain=MIN_GAIN,seeds=SEEDS)
    else:
        cfg=read(lock)
        assert scripts==cfg["scripts"] and paths()==cfg["paths"]
        assert all(sha(W/k)==v for k,v in cfg["weights"].items())
    ids,y,n,c,valid,target,fit,rows,refs,ev,ctx,past,dense=data(split)
    truth=y[rows]
    report=dict(n=len(rows))
    replay=dict(ids=ids[rows],y=truth,n=n[rows])
    for regime,m in zip(REGIMES,(35,49)):
        ref=refs[regime]
        base,old=metrics(ref,truth)
        replay[regime+"_ref"]=old
        a,b=ev[:,:,:,:m].unbind(2)
        loga,logb=torch.log1p(a*120)/4.8,torch.log1p(b*120)/4.8
        views=torch.stack([a,loga,b,logb,loga-logb],2)
        context=torch.cat([ctx[:,:,:,:m].flatten(1),torch.from_numpy(np.log1p(n).astype("f"))[:,None]],1)
        result=dict(reference=base,arms={})
        for arm in ARMS:
            tick=time.monotonic()
            aux=torch.cat([past,dense if arm in ("dense","both") else torch.zeros_like(dense)],2)
            preds=[]
            for seed in SEEDS:
                torch.manual_seed(seed)
                model=Route(m,context.size(1))
                file=W/f"{regime}_{arm}_{seed}.pt"
                def forward(j):
                    return model(views[j],aux[j],context[j],c[j],valid[j],arm in ("router","both"))
                if training:
                    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.025)
                    for epoch in range(13):
                        if epoch in (8,11):
                            opt.param_groups[0]["lr"]*=.3
                        for j in torch.from_numpy(fit)[torch.randperm(len(fit))].split(768):
                            loss=F.cross_entropy(forward(j),target[j])
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                    torch.save(model.state_dict(),file)
                else:
                    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
                model.eval()
                with torch.no_grad():
                    preds.append(torch.cat([forward(j).softmax(1) for j in torch.from_numpy(rows).split(1024)]))
            prob=torch.stack(preds).mean(0).numpy()
            out=np.zeros_like(ref)
            out[np.arange(len(rows))[:,None],c[rows].numpy()]=prob
            stats,t=metrics(out,truth)
            result["arms"][arm]=stats
            replay[regime+"_"+arm]=t
            print(split,regime,arm,stats,round(time.monotonic()-tick,1),flush=True)
            if arm=="both":
                candidate=out
        if training:
            grid=[]
            for alpha in BLENDS:
                mix=(1-alpha)*ref+alpha*candidate
                grid.append(dict(alpha=alpha,correct=int((mix.argmax(1)==truth).sum())))
            best=max(grid,key=lambda g:g["correct"])
            cfg[regime]=best if best["correct"]>=base["top1"]+MIN_GAIN else grid[0]
            result["grid"]=grid
        alpha=cfg[regime]["alpha"]
        result["selected"],t=metrics((1-alpha)*ref+alpha*candidate,truth)
        result["paired"]=compare(t[:,0],old[:,0],truth)
        result["both_vs_static"]=compare(replay[regime+"_both"][:,0],replay[regime+"_static"][:,0],truth)
        replay[regime]=t
        report[regime]=result
        print(regime,result,flush=True)
    if training:
        cfg["weights"]={p.name:sha(p) for p in W.glob("*.pt")}
        cfg["fit_covered"]=len(fit)
        lock.write_text(json.dumps(cfg,indent=2))
    (W/f"{split}_report.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(W/f"replay_{split}.npz",**replay)

if __name__=="__main__":
    assert sys.argv[1] in ("val","test")
    main(sys.argv[1])
