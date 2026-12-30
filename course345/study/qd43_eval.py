"""Validation locks the standalone network and both mixtures before any new test inference."""
import sys, json
from pathlib import Path
import numpy as np
from qd43_transition import D, Q, sha, parts, REGIMES
from qd43_warp import SRC

ARMS = ("control","rotation","field","soup")
SCRIPTS = ("qd43_warp","qd43_control","qd43_soup","qd43_transition","qd43_reference","qd43_eval")


def compare(pred, ref, y):
    diff=(pred==y).astype(int)-(ref==y)
    half=diff.std(ddof=1)*1.96/np.sqrt(len(diff))
    return dict(old=int((ref==y).sum()),new=int((pred==y).sum()),gain=int((diff>0).sum()),
        lost=int((diff<0).sum()),delta_pp=100*diff.mean(),
        ci95_pp=[100*(diff.mean()-half),100*(diff.mean()+half)])


def top(s):
    return np.argsort(-s,axis=1,kind="stable")[:,:5].astype("i2")


def stats(t,y):
    return dict(top1=int((t[:,0]==y).sum()),top5=int((t==y[:,None]).any(1).sum()))


def make(split):
    val=split=="val"
    hashes={p.name:sha(p) for p in D.glob("*.pt")}
    scripts={k:sha(D/(k+".py")) for k in SCRIPTS}
    if val:
        cfg=dict(weights=hashes,scripts=scripts,transition_sha=scripts["qd43_transition"],
                 split_seed=3042,hold_per_class=100,model_paths=json.loads((Q/"frozen.json").read_text())["models"])
        runs=[json.loads((D/(k+".json")).read_text()) for k in ARMS[:3]]
        assert all(r["records"]==runs[0]["records"] and r["source"]==sha(SRC/"model.pt") for r in runs)
    else:
        cfg=json.loads((D/"lock.json").read_text())
        assert hashes==cfg["weights"] and scripts==cfg["scripts"]
    z=np.load(Q/(split+".npz"))
    ids,y,n=z["ids"],z["y"],z["n"]
    assert len(np.unique(ids))==103500 and n.min()>0
    assert set(map(int,ids))==set(map(int,json.loads(Path("data/processed/split_ids.json").read_text())[split]))
    r=parts()[1].numpy() if val else np.arange(len(ids))
    parent=np.load(SRC/(split+".npz"))
    assert all(np.array_equal(parent[k],z[k]) for k in ("ids","y","n"))
    end=n.cumsum()-1
    p0=parent["top"][end]
    p0val=parent["prob"][end]
    output=dict(n=len(y),eval_n=len(r),single={"start":stats(p0,y)},systems={},paired={})
    replay=dict(ids=ids,y=y.astype("i2"),n=n.astype("i2"),start=p0.astype("i2"))
    base=np.zeros((len(r),345),"f")
    base[np.arange(len(r))[:,None],p0[r]]=p0val[r]
    models={}
    for k in ARMS:
        with np.load(D/f"{k}_{split}.npz") as f:
            assert all(np.array_equal(f[b],z[b]) for b in ("ids","n","y"))
            prob=f["prob"].astype("f")
            assert np.isfinite(prob).all() and np.abs(prob.sum(1)-1).max()<.002
            replay[k]=top(prob)
            output["single"][k]=stats(replay[k],y)
            models[k]=prob[r]
    if val:
        cfg["single"]=max(ARMS,key=lambda k:output["single"][k]["top1"])
    output["chosen_single"]=cfg["single"]
    for k,j in [("control","start"),("rotation","control"),("field","rotation"),
                ("soup","rotation"),(cfg["single"],"start")]:
        output["paired"][k+"_vs_"+j]=compare(replay[k][:,0],replay[j][:,0],y)
    pred=models[cfg["single"]]
    old=np.load(D/f"reference_{split}.npz")
    new=np.load(D/f"transition_{split}.npz")
    assert np.array_equal(old["ids"],ids[r]) and np.array_equal(new["ids"],ids[r])
    assert np.array_equal(new["cats"],z["cats"][r])
    def expand(v):
        out=np.zeros_like(base)
        out[np.arange(len(r))[:,None],new["cats"]]=v
        return out
    for regime in REGIMES:
        current=expand(new[regime])
        prev=expand(old[regime]) if regime=="course" else old[regime]
        output["systems"][regime+"_transition"]=stats(top(current),y[r])
        output["systems"][regime+"_ref"]=stats(top(prev),y[r])
        if val:
            grid=[]
            for t in (0.,.25,.5,.75,1.):
                mix=(1-t)*prev+t*current
                for method,weights in [("add",(0.,.05,.10,.2)),("replace",(.05,.1,.2,.35,.5))]:
                    effect=pred if method=="add" else pred-base
                    for a in weights:
                        cand=(mix+a*effect).argmax(1)
                        grid.append(dict(t=t,method=method,alpha=a,correct=int((cand==y[r]).sum())))
            cfg[regime]=max(grid,key=lambda g:g["correct"])
            output[regime+"_grid"]=grid
        spec=cfg[regime]
        t=spec["t"]
        mix=(1-t)*prev+t*current
        effect=pred if spec["method"]=="add" else pred-base
        ranked=top(mix+spec["alpha"]*effect)
        output["systems"][regime]=stats(ranked,y[r])
        output["systems"][regime+"_without_single"]=stats(top(mix),y[r])
        if val:
            assert output["systems"][regime]["top1"]==spec["correct"]
        else:
            if regime=="transfer":
                ref=np.load("runs/expert31/mprior32/decisions.npz")
                assert np.array_equal(ref["ids"],ids)
                original=ref["blend_specialist"]
            else:
                ref=np.load(Q/"set_predictions.npz")
                assert np.array_equal(ref["ids"],ids)
                original=ref["top"][:,0]
            replay[regime+"_ref"]=original.astype("i2")
            replay[regime]=ranked
            replay[regime+"_transition"]=top(current)
            replay[regime+"_without_single"]=top(mix)
            output["paired"][regime]=compare(ranked[:,0],original,y)
    if val:
        assert not (D/"lock.json").exists()
        (D/"lock.json").write_text(json.dumps(cfg,indent=2))
    else:
        np.savez_compressed(D/"replay.npz",**replay)
    (D/f"{split}_report.json").write_text(json.dumps(output,indent=2))
    print(split,cfg["single"],cfg["course"],cfg["transfer"],output["single"],output["systems"],flush=True)


if __name__=="__main__":
    assert sys.argv[1] in ("val","test")
    make(sys.argv[1])
