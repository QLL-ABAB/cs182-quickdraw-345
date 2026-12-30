"""Train on train only, lock by validation, then evaluate complete and capped tasks."""
import time,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from qd46_cache import D,REF,SRC,NAMES,sha,read,check,device,pause
from qd46_head import K,ARMS,SINGLE,Head,encode

TASKS=("full","k3")
SEEDS=(4601,4602,4603)
EPOCHS=5
BATCH=4096
SCRIPTS=("qd46_cache.py","qd46_head.py","qd46_fit.py")
def metadata(split):
    with np.load(D/f"{split}_index.npz") as data:
        return {k:data[k] for k in data.files}

def arrays(split):
    out=[]
    for name in NAMES:
        path=D/f"{split}_{name}.npy"
        h=read(path.with_suffix(".json"))
        assert h["source"]==read(SRC/name/"frozen.json")["sha256"] and h["hash"]==sha(path)
        out.append(np.load(path,mmap_mode="r"))
    return out

def official(d,split,solo):
    root=SRC/"transformer" if solo else REF
    with np.load(root/f"{split}.npz") as z:
        assert all(np.array_equal(d[k],z[k]) for k in ("ids","y","n"))
        last=d["n"].cumsum()-1
        return z["top"][np.r_[last,last-d["n"]+np.minimum(d["n"],3)]].astype("i2")

@torch.no_grad()
def pack(d,raw,solo):
    size=len(d["ids"])
    # CPU storage prevents an entire second training set from occupying the GPU.
    fields=[torch.empty((size*2,*shape),dtype=dt) for shape,dt in [
        ((K,24),torch.float16),((15,),torch.float32),((),torch.int64),((K,),torch.int16),
        ((K+1,),torch.float32),((),torch.int64)]]
    means=np.empty((size*2,5),dtype="i2")
    for u,task in enumerate(TASKS):
        for i in range(0,size,BATCH):
            sl=slice(i,min(i+BATCH,size))
            dst=slice(u*size+i,u*size+sl.stop)
            loc=d["loc"][sl,2*u:2*u+2]
            step=d["steps"][loc[:,0]]
            if u:
                assert (step<=3).all()
            z=torch.from_numpy(np.stack([a[loc] for a in raw[:1 if solo else 3]],2)).to("cuda",dtype=torch.float32)
            if solo:
                z=z.expand(-1,-1,3,-1)
            ret=encode(z,torch.as_tensor(step,device="cuda"),u)
            ids=ret[3]
            y=torch.as_tensor(d["y"][sl],device="cuda")
            hits=ids==y[:,None]
            target=torch.where(hits.any(1),hits.long().argmax(1),K)
            for to,src in zip(fields,(*ret,target)):
                to[dst].copy_(src.cpu())
            means[dst]=ids[:,:5].cpu().numpy()
            pause(i//BATCH,.002)
    return [a.cuda() for a in fields],means

def stats(t,y):
    return {k:dict(top1=int((a[:,0]==y).sum()),top5=int((a==y[:,None]).any(1).sum()))
            for k,a in zip(TASKS,np.split(t,2))}

def diff(a,b,y):
    out={}
    for k,p,q in zip(TASKS,np.split(a,2),np.split(b,2)):
        d=(p[:,0]==y).astype(float)-(q[:,0]==y)
        e=1.96*d.std(ddof=1)/len(y)**.5
        out[k]=dict(gained=int((d>0).sum()),lost=int((d<0).sum()),delta_pp=d.mean()*100,
                    ci95_pp=[(d.mean()-e)*100,(d.mean()+e)*100])
    return out

def forward(net,fields,j):
    x,ctx,bucket,ids,base,_=fields
    return net(x[j].float(),ctx[j],bucket[j],ids[j].long(),base[j])

@torch.no_grad()
def predict(net,fields):
    net.eval()
    out=[]
    for i in range(0,len(fields[0]),BATCH):
        out.append(forward(net,fields,slice(i,i+BATCH))[:,:K].softmax(1).cpu())
        pause(i//BATCH,.001)
    return torch.cat(out)

def top(scores,fields):
    return fields[3].cpu().gather(1,scores.topk(5,dim=1).indices).numpy()

def estimate(arm,train,ev,y,fit):
    preds=[]
    metrics=[]
    start=time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Head(arm).cuda()
        file=D/f"{arm}_{seed}.pt"
        if fit:
            opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.015,fused=True)
            for ep in range(EPOCHS):
                if ep in (3,4):
                    opt.param_groups[0]["lr"]*=.35
                order=torch.randperm(len(train[0]),device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed*10+ep))
                net.train()
                for i,j in enumerate(order.split(BATCH)):
                    loss=F.cross_entropy(forward(net,train,j),train[-1][j])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    pause(i,.002)
            torch.save(net.state_dict(),file)
        else:
            net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        scores=predict(net,ev)
        preds.append(scores)
        metrics.append(stats(top(scores,ev),y))
    t=top(torch.stack(preds).mean(0),ev)
    result=dict(scores=stats(t,y),seeds=metrics,params=sum(p.numel() for p in net.parameters()))
    print(arm,result["scores"],round(time.monotonic()-start,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
    return result,t

def main(split):
    device()
    fit=split=="val"
    lock=D/"lock.json"
    cfg=dict(sources=check(),scripts={k:sha(D/k) for k in SCRIPTS},seeds=list(SEEDS),
        batch=BATCH,epochs=EPOCHS,candidates=K,primary="full_top1",secondary="k3_top1",choice={})
    if fit:
        assert not lock.exists()
    else:
        saved=read(lock)
        assert all(cfg[k]==saved[k] for k in cfg if k!="choice")
        assert all(sha(D/k)==v for k,v in saved["weights"].items())
        cfg=saved
    d=metadata(split)
    ids,y,n=[d[k] for k in ("ids","y","n")]
    tr=metadata("train") if fit else None
    if fit:
        assert not np.intersect1d(ids,tr["ids"]).size
    raw=arrays(split)
    trraw=arrays("train") if fit else None
    report=dict(n=len(y),models={},pairs={},average_strokes=[float(n.mean()),float(np.minimum(n,3).mean())])
    savedpred=dict(ids=ids,y=y,n=n)
    for solo,arms,key in ((False,ARMS,"trv"),(True,SINGLE,"coord")):
        ref=official(d,split,solo)
        savedpred[key]=ref
        ev,mean=pack(d,raw,solo)
        savedpred[key+"_recomputed"]=mean
        report["models"][key]=stats(ref,y)
        report["models"][key+"_recomputed"]=stats(mean,y)
        report["pairs"][key+"_reproduction"]=diff(mean,ref,y)
        print(key,report["models"][key],report["models"][key+"_recomputed"],flush=True)
        if not fit and not solo:
            assert [report["models"][key][k]["top1"] for k in TASKS]==[85019,67375]
        if fit:
            train,_=pack(tr,trraw,solo)
            report[key+"_train_outside"]=[int((v==K).sum()) for v in train[-1].chunk(2)]
        else:
            train=None
        for arm in arms:
            res,t=estimate(arm,train,ev,y,fit)
            savedpred[arm]=t
            report["models"][arm]=res["scores"]
            report[arm+"_runs"]=res
            report["pairs"][arm+"_vs_"+key]=diff(t,ref,y)
            report["pairs"][arm+"_vs_recomputed"]=diff(t,mean,y)
        del train,ev
        torch.cuda.empty_cache()
        if fit:
            def objective(k):
                return tuple(report["models"][k][task]["top1"] for task in TASKS)
            cfg["choice"][key]=max((key,*arms),key=objective)
        report[key+"_selected"]=cfg["choice"][key]
    for a,b in (("history","now"),("count","now"),("both","history"),("both","count"),("coord_both","coord_now")):
        report["pairs"][a+"_vs_"+b]=diff(savedpred[a],savedpred[b],y)
    if fit:
        cfg["weights"]={p.name:sha(p) for p in D.glob("*.pt")}
        cfg["train_n"]=len(tr["ids"])
        lock.write_text(json.dumps(cfg,indent=2))
    (D/f"{split}_report.json").write_text(json.dumps(report,indent=2))
    np.savez_compressed(D/f"replay_{split}.npz",**savedpred)
    print("selected",cfg["choice"],flush=True)

if __name__=="__main__":
    assert sys.argv[1] in ("val","test")
    main(sys.argv[1])
