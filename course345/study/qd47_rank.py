"""Matched full-sketch fusion and paired ablations. Run from the project root."""
from qd47_pool import A,DROP,GEOM,ARMS,OLD,W,w,read
from pathlib import Path
import numpy as np,torch,json,sys,time
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(OLD.resolve()))
from qd44_route import Route,metrics,compare,split_rows
import qd43_transition as tr
from study import expert31 as ex
R=Path("runs/top1_qd43")
E=Path("runs/expert31/mprior32")
def init(split):
    assert split in ("val","test")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.095)
    assert torch.cuda.mem_get_info()[0]>12*1024**3
    if split=="test":
        lock=read(W/"lock.json")
        assert all(w.sha(W/k)==v for k,v in lock["weights"].items())
    else: assert not (W/"lock.json").exists()
def pause(i):
    if i%12==0:
        torch.cuda.synchronize()
        while torch.cuda.mem_get_info()[0]<10*1024**3:time.sleep(12)
        time.sleep(.005)

def specialist(key,split,d,rows):
    cfg=read(E/"frozen.json")
    assert set(cfg["paths"]).issubset(set(A)-{A[i] for i in DROP}) and len(cfg["paths"])==23
    if key=="clean":
        assert w.sha(E/"model.pt")==cfg["sha256"] and cfg["selected"]=="blend_specialist"
        with np.load(R/f"reference_{split}.npz") as z:
            assert np.array_equal(d["ids"][rows],z["ids"])
            return z["transfer"]
    paths=[Path(p) for p in cfg["paths"] if A.index(p) not in ARMS[key]]
    assert len(paths)==16
    a=ex.lasttwo(paths,split)
    assert all(np.array_equal(d[k],v) for k,v in zip(("ids","y","n"),a))
    pack=ex.data(a)
    j=torch.as_tensor(rows,device="cuda")
    pred=0
    for seed in (0,42,73,91):
        path=W/f"spec_{seed}.pt"
        if split=="val":
            fit,hold=split_rows()
            if seed:
                net,stat=ex.fit(pack,torch.as_tensor(fit,device="cuda"),j,seed,True)
            else:
                ids,y,n,c,p=a
                inp=(ids,np.ones_like(n),y,c,p,n)
                net,stat=ex.d.train(ex.d.cut(inp,fit),ex.d.cut(inp,hold))
            torch.save(net.state_dict(),path)
            print("specialist",seed,stat["epoch"],flush=True)
        else:
            net=ex.Specialist(32,True) if seed else ex.s.Rank(32)
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            net.cuda().eval()
        pred=pred+ex.scores(net,pack,j)*(.5 if not seed else 1/6)
    return pred

def dense(logits,c):
    logits=torch.as_tensor(logits,dtype=torch.float32)
    ix=c[:,None].expand(-1,logits.size(1),-1)
    gap=(logits-logits.amax(2,keepdim=True)).gather(2,ix).transpose(1,2)/6
    p=logits.softmax(2).gather(2,ix).transpose(1,2)
    a,b=gap.chunk(2,2)
    u,v=p.chunk(2,2)
    return torch.cat([gap,p,a-b,u-v],2)
def router(d,split):
    a,b=d["evidence"][:,:,:2].float().unbind(2)
    u,v=torch.log1p(a*120)/4.8,torch.log1p(b*120)/4.8
    views=torch.stack([a,u,b,v,u-v],2)
    context=torch.stack([d["conf"][:,:2],d["margin"][:,:2]],2).flatten(1)
    context=torch.cat([context,d["n"].float().log1p()[:,None]],1)
    with np.load(W/f"dense_{split}.npz") as z:
        assert np.array_equal(z["ids"],d["ids"])
        aux=torch.cat([d["history"].sqrt(),dense(z["logits"],d["cats"])],2)
    return views,aux,context

def run(name,d,features,split,rows,transition=False):
    c,valid=d["cats"],d["valid"]
    target=((c==d["y"][:,None])&valid)
    fit=torch.from_numpy(split_rows()[0])
    if split=="val": fit=fit[target[fit].any(1)]
    target=target.long().argmax(1).cuda()
    args=[a.contiguous().cuda() for a in (*features,c,valid)]
    votes=[]
    for seed in (tr.SEEDS if transition else (4401,4402,4403)):
        torch.manual_seed(seed)
        path=W/f"{name}_{seed}.pt"
        if transition:
            model=tr.Transition(features[0].size(-1),features[1].size(-1))
        else:
            model=Route(49,197)
            if features[1].size(-1)>17:
                model.enc=nn.Linear(245+features[1].size(-1),32)
        model.cuda()
        def forward(j):
            x=[a[j] for a in args]
            return model(*x) if transition else model(*x,True)
        if split=="val":
            opt=torch.optim.AdamW(model.parameters(),lr=.0025 if transition else .003,
                                  weight_decay=.035 if transition else .025,fused=True)
            for ep in range(15 if transition else 13):
                if ep in ((9,12) if transition else (8,11)):opt.param_groups[0]["lr"]*=.3
                for i,j in enumerate(fit[torch.randperm(len(fit))].cuda().split(768)):
                    loss=F.cross_entropy(forward(j),target[j])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    pause(i)
            torch.save(model.state_dict(),path)
        else:model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        model.eval()
        with torch.no_grad():
            votes.append(torch.cat([forward(j).softmax(1) for j in torch.as_tensor(rows,device="cuda").split(1024)]).cpu())
        print(name,seed,torch.cuda.max_memory_reserved()//2**20,flush=True)
    prob=torch.stack(votes).mean(0).numpy()
    out=np.zeros((len(rows),345),"f")
    out[np.arange(len(rows))[:,None],c[rows].numpy()]=prob
    return out
def data(key,split):
    with np.load(W/f"{key}_{split}.npz") as z:d={k:torch.from_numpy(z[k]) for k in z.files}
    rows=split_rows()[1] if split=="val" else np.arange(len(d["ids"]))
    return d,rows
def save(name,score,d,rows,split):
    assert np.isfinite(score).all()
    if split=="val":print(name,int((score.argmax(1)==d["y"][rows].numpy()).sum()),flush=True)
    np.save(W/f"score_{split}_{name}.npy",score)
def main(split):
    init(split)
    for key in ARMS:
        d,rows=data(key,split)
        print(key,"loaded",flush=True)
        spec=specialist(key,split,d,rows)
        torch.cuda.empty_cache()
        transition=run(key+"_transition",d,tr.inputs(d),split,rows,True)
        torch.cuda.empty_cache()
        route=run(key+"_route",d,router(d,split),split,rows)
        torch.cuda.empty_cache()
        with np.load(W/f"rotation_{split}.npz") as z,np.load(Path(A[18])/f"{split}.npz") as b:
            assert np.array_equal(z["ids"],d["ids"]) and np.array_equal(b["ids"],d["ids"])
            i=(d["n"].numpy().cumsum()-1)[rows]
            diff=z["prob"][rows].astype("f")
            diff[np.arange(len(i))[:,None],b["top"][i]]-=b["prob"][i].astype("f")
        ref=.75*spec+.25*transition+.5*diff
        for tag,val in zip(("spec","transition","route","ref","base"),(spec,transition,route,ref,.5*(ref+route))):
            save(key+"_"+tag,val,d,rows,split)
        del d
if __name__=="__main__":main(sys.argv[1])
