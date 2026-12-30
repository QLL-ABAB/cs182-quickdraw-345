"""Controlled late-fusion experiments on the same QD44 split. All heads have equal size."""
import sys,json,time,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qd45_train import W,R,w,read,ARMS,ORIG
PRE=Path("runs/top1_qd44")
sys.path.insert(0,str(PRE.resolve()))
import qd44_route as old

VARIANTS=("base","full","flip","combo","both")
SEEDS=(4501,4502,4503)
def clean(split,ids,y,n,c):
    report={}
    replay={}
    for name in (*ORIG,*ARMS):
        root=R if name in ORIG else W
        with np.load(root/f"{name}_{split}.npz") as f:
            assert all(np.array_equal(f[k],v) for k,v in zip(("ids","n","y"),(ids,n,y)))
            p=f["prob"].astype("f")
        assert np.isfinite(p).all() and np.abs(p.sum(1)-1).max()<.002
        report[name],replay[name]=old.metrics(p,y)
        if name=="combo":
            v=torch.from_numpy(p).gather(1,c)
            gap=(v.clamp_min(1e-7).log()-torch.from_numpy(p.max(1)).log()[:,None])/6
            feat=torch.stack([v,gap],2)
    return report,replay,feat

def pair(a,b,y):
    return old.compare(a[:,0],b[:,0],y)

def ablations(pred,y):
    ans={}
    for a,b in (("smooth","rotation"),("slip","rotation"),("combo","rotation"),("combo","smooth"),
                ("combo","slip"),("style","rotation"),("combo_base","control"),("combo","combo_base"),
                ("rotation","control")):
        ans[a+"_vs_"+b]=pair(pred[a],pred[b],y)
    def interaction(names):
        v=[(pred[k][:,0]==y).astype(float) for k in names]
        diff=v[0]-v[1]-v[2]+v[3]
        radius=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
        return dict(delta_pp=diff.mean()*100,ci95_pp=[(diff.mean()-radius)*100,(diff.mean()+radius)*100])
    ans["smooth_x_slip"]=interaction(("combo","smooth","slip","rotation"))
    ans["head_x_combo"]=interaction(("combo","combo_base","rotation","control"))
    return ans

def more(split,ids,n,y,c):
    z=[]
    for k in ("stroke","r50"):
        with np.load(W/f"{k}_{split}.npz") as f:
            assert all(np.array_equal(f[a],b) for a,b in zip(("ids","n","y"),(ids,n,y)))
            z.append(torch.tensor(f["logits"],dtype=torch.float32))
    def feats(t):
        index=c[:,None].expand(-1,2,-1)
        gap=(t-t.amax(2,keepdim=True)).gather(2,index).transpose(1,2)/6
        p=t.softmax(2).gather(2,index).transpose(1,2)
        return torch.cat([gap,p,gap[:,:,:1]-gap[:,:,1:],p[:,:,:1]-p[:,:,1:]],2)
    return torch.cat([feats(z[0]),feats(z[1][:,:2])],2),feats(z[1][:,2:])

def run(split):
    torch.set_num_threads(4)
    isval=split=="val"
    lock=W/"lock.json"
    if isval:
        assert not lock.exists()
    else:
        cfg=read(lock)
        assert all(w.sha(W/k)==h for k,h in cfg["sha"].items())
    prev=read(PRE/"lock.json")
    assert all(w.sha(PRE/k)==v for k,v in prev["scripts"].items())
    ids,y,n,c,valid,target,fit,rows,refs,ev,ctx,past,dense=old.data(split)
    yy=y[rows]
    assert len(rows)==(34500 if isval else 103500)
    a,b=ev[:,:,:,:49].unbind(2)
    la,lb=torch.log1p(a*120)/4.8,torch.log1p(b*120)/4.8
    views=torch.stack([a,la,b,lb,la-lb],2)
    context=torch.cat([ctx.flatten(1),torch.from_numpy(np.log1p(n).astype("f"))[:,None]],1)
    del ev,ctx
    def predict(net,aux):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(views[j],aux[j],context[j],c[j],valid[j],True).softmax(1)
                              for j in torch.from_numpy(rows).split(1024)])
    def expand(preds):
        result=np.zeros_like(refs["transfer"])
        result[np.arange(len(rows))[:,None],c[rows].numpy()]=torch.stack(preds).mean(0).numpy()
        return result
    aux=torch.cat([past,dense],2)
    preds=[]
    for seed in old.SEEDS:
        model=old.Route(49,context.size(1))
        file=PRE/f"transfer_both_{seed}.pt"
        assert w.sha(file)==prev["weights"][file.name]
        model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        preds.append(predict(model,aux))
    ref=.5*refs["transfer"]+.5*expand(preds)
    refstats,refpred=old.metrics(ref,yy)
    with np.load(PRE/f"replay_{split}.npz") as f:
        assert np.array_equal(ids[rows],f["ids"]) and np.array_equal(refpred,f["transfer"])
    print("verified baseline",refstats,flush=True)
    results=dict(n=len(y),evaluation_n=len(rows),reference=refstats,arms={},pair={})
    save=dict(ids=ids,y=y,n=n,rows=rows,reference=refpred)
    zero=torch.zeros((len(y),10,20))
    scores={}
    for arm in VARIANTS:
        if arm=="full":
            while isval and not (W/"views.done").exists():
                if (W/"views.failed").exists():
                    raise RuntimeError("Check views.log")
                time.sleep(3)
            single,pred,combo=clean(split,ids,y,n,c)
            save.update({"coord_"+k:v for k,v in pred.items()})
            results["single"]=single
            results["single_pairs"]=ablations(pred,y)
            full,flip=more(split,ids,n,y,c)
        extra=zero.clone()
        if arm!="base":
            extra[:,:,:12]=full
        if arm in ("flip","both"):
            extra[:,:,12:18]=flip
        if arm in ("combo","both"):
            extra[:,:,18:]=combo
        feat=torch.cat([aux,extra],2)
        start=time.monotonic()
        preds=[]
        counts=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            net=old.Route(49,context.size(1))
            net.enc=nn.Linear(5*49+17+20,32)
            file=W/f"rank_{arm}_{seed}.pt"
            if isval:
                opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
                for ep in range(13):
                    if ep in (8,11):
                        opt.param_groups[0]["lr"]*=.3
                    for j in torch.from_numpy(fit)[torch.randperm(len(fit))].split(768):
                        s=net(views[j],feat[j],context[j],c[j],valid[j],True)
                        loss=F.cross_entropy(s,target[j])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                torch.save(net.state_dict(),file)
            else:
                net.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
            preds.append(predict(net,feat))
            counts.append(int((c[rows,preds[-1].argmax(1)].numpy()==yy).sum()))
        scores[arm]=expand(preds)
        stats,t=old.metrics(scores[arm],yy)
        results["arms"][arm]={**stats,"seeds":counts}
        save["rank_"+arm]=t
        print(split,arm,stats,counts,round(time.monotonic()-start,1),flush=True)
    for ka,kb in (("full","base"),("flip","full"),("combo","full"),("both","flip"),("both","combo")):
        results["pair"][ka+"_vs_"+kb]=pair(save["rank_"+ka],save["rank_"+kb],yy)
    if isval:
        # Prespecified promotion rule. Do not tune on the original test set.
        cfg=dict(variants=VARIANTS,seeds=SEEDS,fit=len(fit),selector_n=len(rows),
                 single=max(("rotation","smooth","slip","combo","style"),key=lambda k:single[k]["top1"]))
        grid=[dict(arm="base",alpha=0.,correct=refstats["top1"])]
        for arm in VARIANTS:
            for a in (.25,.5,.75,1.):
                score=(1-a)*ref+a*scores[arm]
                grid.append(dict(arm=arm,alpha=a,correct=int((score.argmax(1)==yy).sum())))
        results["grid"]=grid
        best=max(grid,key=lambda g:g["correct"])
        cfg["selected"]=best if best["correct"]>=refstats["top1"]+20 else grid[0]
        cfg["sha"]={p.name:w.sha(p) for p in [*W.glob("*.py"),*W.glob("*.pt")]}
        cfg["previous"]=w.sha(PRE/"lock.json")
        cfg["sources"]={str(p):w.sha(p) for p in [R/"qd43_warp.py",R/"qd43_control.py",Path("study/drift32.py"),
                          Path("study/fast_train.py"),Path("study/seq_fast.py"),Path("study/sx30.py"),Path("study/stroke29.py")]}
        lock.write_text(json.dumps(cfg,indent=2))
    spec=cfg["selected"]
    a=spec["alpha"]
    results["selected"],save["selected"]=old.metrics((1-a)*ref+a*scores[spec["arm"]],yy)
    results["paired"]=pair(save["selected"],refpred,yy)
    results["chosen_single"]=cfg["single"]
    print(spec,results["selected"],results["paired"],flush=True)
    (W/f"{split}_report.json").write_text(json.dumps(results,indent=2))
    np.savez_compressed(W/f"replay_{split}.npz",**save)

if __name__=="__main__":
    assert sys.argv[1] in ("val","test")
    run(sys.argv[1])
