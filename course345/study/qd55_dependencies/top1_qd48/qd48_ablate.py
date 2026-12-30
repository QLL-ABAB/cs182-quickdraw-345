"""Family ablation of the QD47 validation-selected classifier. Run at project root."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

BASE = Path("runs/top1_qd47")
OUT = Path("runs/top1_qd48")
for dep in (BASE, Path("runs/top1_qd43"), Path("runs/top1_qd44")):
    sys.path.insert(0, str(dep.resolve()))
from qd44_route import compare, metrics, split_rows

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def plan(all_paths, clean, experts):
    """Use position IDs only after checking their path names against QD47."""
    assert len(all_paths) == len(set(all_paths)) == 49
    keep = {all_paths.index(x) for x in clean}
    assert [all_paths[i] for i in sorted(keep)] == clean
    course = {i for i in keep if i < 35}
    pretrained = keep - course
    assert len(course) == 25 and pretrained == set(range(35, 49))
    sx = {i for i in keep if all_paths[i].startswith(("runs/sx30/", "runs/stroke29/"))}
    hybrid = {all_paths.index("runs/hybrid29")}
    assert sx == {6, 34, 35, 36, 37} and hybrid == {33}
    assert set(experts) <= set(clean) and len(experts) == 23
    arms = dict(course=course, transfer=pretrained, neither=keep-sx-hybrid,
                no_sx=keep-sx, no_hybrid=keep-hybrid)
    cfg = {}
    for key, allowed in arms.items():
        candidate = sorted(allowed & course or allowed)
        spec = [p for p in experts if all_paths.index(p) in allowed]
        assert len(spec) >= 5
        cfg[key] = dict(keep=sorted(allowed), candidates=candidate, experts=spec,
                        dense_course=18 in allowed, dense_r50=39 in allowed,
                        dense_sx=35 in allowed, delta=18 in allowed)
    return cfg

def collect(n, sources, cfg):
    """Top-5 probabilities per prefix, 49 aligned slots, no QD47 candidates reused."""
    end = n.cumsum()-1
    rows = np.stack([end-np.minimum(k, n-1) for k in range(3)], 1)
    c = np.zeros((len(n), 3, 49, 5), "i2")
    p = np.zeros_like(c, dtype="f")
    pooled = np.zeros((n.sum(), 345), "f")
    votes = np.zeros((len(n), 345), "f8")
    index = np.arange(len(pooled))[:, None]
    seen = set()
    for m, a, b in sources:
        if m not in cfg["keep"]:
            continue
        assert m not in seen and a.shape == b.shape == (len(pooled), 5)
        assert 0 <= a.min() and a.max() < 345 and 0 <= b.min() and b.max() <= 1.001
        seen.add(m)
        c[:, :, m], p[:, :, m] = a[rows], b[rows]
        votes[np.arange(len(n))[:, None], a[end]] += b[end]
        if m in cfg["candidates"]:
            pooled[index, a] += b / len(cfg["candidates"])
    assert seen == set(cfg["keep"])
    final = pooled[end]
    cats = np.argsort(-final, kind="stable")[:, :10].copy()
    valid = np.take_along_axis(final, cats, 1) > 0
    values = pooled[index, np.repeat(cats, n, axis=0)]
    first = end-n+1
    earlier = values*((np.repeat(end,n)-index[:,0]>=2)[:,None])
    history = np.stack([np.maximum.reduceat(earlier,first),
                        np.add.reduceat(earlier,first)/np.maximum(n[:,None]-2,1),
                        values[first],values[rows[:,2]],values[rows[:,1]]],2).astype("f")
    evidence = np.zeros((len(n),10,3,49),"f2")
    for j in range(0,len(n),1024):
        i=slice(j,j+1024)
        evidence[i]=((cats[i,:,None,None,None]==c[i,None])*p[i,None]).sum(-1)
    conf = p[:,:,:,0].copy()
    return dict(n=n,cats=cats,valid=valid,history=history,evidence=evidence,
                conf=conf,margin=conf-p[:,:,:,1]), votes/len(seen)

def inputs(split, paths):
    with np.load(BASE/f"replay_{split}.npz") as z:
        replay = {k:z[k] for k in ("ids","y","n","plus","clean_base","all")}
    with np.load(Path(paths[1])/f"{split}.npz") as z:
        ids,n,y = z["ids"],z["n"].astype("i8"),z["y"].astype("i8")
    index = read(Path("data/processed/split_ids.json"))
    assert len(ids)==len(set(ids.tolist()))==103500 and set(ids.tolist())==set(map(int,index[split]))
    assert np.array_equal(y,np.repeat(np.arange(345),300)) and n.min()>0
    rows = split_rows()[1] if split=="val" else np.arange(len(n))
    assert all(np.array_equal(replay[k],v[rows]) for k,v in zip(("ids","y","n"),(ids,y,n)))
    hashes=read(BASE/f"input_{split}.json")
    def stream(indices):
        for m in indices:
            path=Path(paths[m])/f"{split}.npz"
            assert sha(path)==hashes[paths[m]]
            with np.load(path) as f:
                assert all(np.array_equal(f[k],v) for k,v in zip(("ids","n","y"),(ids,n,y)))
                yield m,f["top"],f["prob"].astype("f")
    return replay,ids,n,y,rows,stream

def expert(key,cfg,split,d,rows,ex):
    paths=list(map(Path,cfg["experts"]))
    a=ex.lasttwo(paths,split)
    assert all(np.array_equal(d[k],v) for k,v in zip(("ids","y","n"),a))
    pack=ex.data(a)
    j=torch.as_tensor(rows,device="cuda")
    pred=0
    for seed in (0,42,73,91):
        path=OUT/f"{key}_spec_{seed}.pt"
        if split=="val":
            fit,hold=split_rows()
            if seed:
                net,stat=ex.fit(pack,torch.as_tensor(fit,device="cuda"),j,seed,True)
            else:
                ids,y,n,c,p=a
                inp=(ids,np.ones_like(n),y,c,p,n)
                net,stat=ex.d.train(ex.d.cut(inp,fit),ex.d.cut(inp,hold))
            torch.save(net.state_dict(),path)
            write(path.with_suffix(".json"),stat)
        else:
            net=ex.Specialist(len(paths)*2,True) if seed else ex.s.Rank(len(paths)*2)
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            net.cuda().eval()
        pred=pred+ex.scores(net,pack,j)*(.5 if not seed else 1/6)
        torch.cuda.synchronize()
        time.sleep(.15)
    return pred

def mask_dense(cfg,aux,extra):
    """Order in qd47_more.detail: R50, stroke Base, coordinate, R18, ViT."""
    if not cfg["dense_course"]:
        aux[:,:,5:]=0
        extra[:,:,12:]=0
    if not cfg["dense_r50"]:
        extra[:,:,:6]=0
    if not cfg["dense_sx"]:
        extra[:,:,6:12]=0
    return aux,extra

def main(split):
    import qd47_rank as q
    import qd47_more as more
    assert q.W.resolve()==BASE.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.095)
    assert torch.cuda.mem_get_info()[0]>12*1024**3
    base=read(BASE/"lock.json")
    assert base["selected"]=="plus"
    paths=q.A
    clean=base["paths"]["clean"]
    arms=plan(paths,clean,read(q.E/"frozen.json")["paths"])
    scripts={p:sha(BASE/p) for p in base["weights"] if p.endswith(".py")}
    assert all(v==base["weights"][k] for k,v in scripts.items())
    cfg=dict(arms=arms,paths=paths,script=sha(Path(__file__)),source=sha(BASE/"lock.json"),
             fit=69000,hold=34500,epochs=dict(route=13,transition=15,specialist=22),
             seeds=dict(route=[4401,4402,4403],transition=[431,432,433],expert=[0,42,73,91]),
             protocol="QD47 plus. Equal mean over stored top-5, absent labels zero. No test selection.")
    lock=OUT/"lock.json"
    if split=="val":
        assert not lock.exists()
        write(OUT/"plan.json",cfg)
    else:
        frozen=read(lock)
        assert frozen["config"]==cfg
        assert all(sha(OUT/k)==v for k,v in frozen["weights"].items())
    replay,ids,n,y,rows,stream=inputs(split,paths)
    result=dict(n=len(rows),metrics={},coverage={},paired={})
    def record(label,z):
        assert np.isfinite(z).all()
        stats,pred=metrics(z,y[rows])
        result["metrics"][label]=stats
        replay[label]=pred
        print(split,label,stats["top1"],flush=True)
    avg=np.zeros((len(n),345),"f8")
    end=n.cumsum()-1
    for _,a,b in stream([paths.index(p) for p in clean]):
        avg[np.arange(len(n))[:,None],a[end]]+=b[end]
    record("mean39",avg[rows]/39)
    del avg
    for key,arm in arms.items():
        print("start",key,time.ctime(),flush=True)
        raw,votes=collect(n,stream(arm["keep"]),arm)
        record(key+"_mean",votes[rows])
        del votes
        d={k:torch.from_numpy(v) for k,v in dict(raw,ids=ids,y=y).items()}
        del raw
        hit=((d["cats"]==d["y"][:,None])&d["valid"]).any(1)
        result["coverage"][key]=int(hit[rows].sum())
        if split=="val":result["coverage"][key+"_fit"]=int(hit[split_rows()[0]].sum())
        spec=expert(key,arm,split,d,rows,q.ex)
        torch.cuda.empty_cache()
        # q.run only uses W for new head weights. All feature readers use the immutable QD47 directory.
        def run(name,features,transition=False):
            try:
                q.W=OUT
                return q.run(key+"_"+name,d,features,split,rows,transition)
            finally:q.W=BASE
        trans=run("transition",q.tr.inputs(d),True)
        torch.cuda.empty_cache()
        v,aux,ctx=q.router(d,split)
        extra=more.detail(split,d)
        aux,extra=mask_dense(arm,aux,extra)
        route=run("route",(v,aux,ctx))
        rich=torch.cat([aux,*more.prior(split,d),extra],2)
        plus=run("rich",(v,rich,ctx))
        ref=.75*spec+.25*trans
        if arm["delta"]:
            with np.load(BASE/f"rotation_{split}.npz") as z,np.load(Path(paths[18])/f"{split}.npz") as b:
                assert np.array_equal(z["ids"],ids) and np.array_equal(b["ids"],ids)
                diff=z["prob"][rows].astype("f")
                diff[np.arange(len(rows))[:,None],b["top"][end[rows]]]-=b["prob"][end[rows]].astype("f")
            ref+=.5*diff
        record(key+"_route",route)
        record(key+"_rich",plus)
        record(key,.25*(ref+route)+.5*plus)
        del d,aux,v,ctx,extra,rich,route,trans,plus,spec,ref
        torch.cuda.empty_cache()
    for k in ("plus","clean_base","all"):
        assert int((replay[k][:,0]==y[rows]).sum())==read(BASE/f"{split}_report.json")["metrics"][k]["top1"]
        result["metrics"][k]=read(BASE/f"{split}_report.json")["metrics"][k]
    for k in ("mean39",*arms):
        result["paired"]["plus_vs_"+k]=compare(replay["plus"][:,0],replay[k][:,0],y[rows])
    for k in arms:
        result["paired"][k+"_vs_mean"]=compare(replay[k][:,0],replay[k+"_mean"][:,0],y[rows])
    if split=="val":
        weights={p.name:sha(p) for p in OUT.glob("*.pt")}
        assert len(weights)==13*len(arms)
        write(lock,dict(config=cfg,weights=weights))
    result["lock_sha"]=sha(lock)
    np.savez_compressed(OUT/f"replay_{split}.npz",**replay)
    write(OUT/f"{split}_report.json",result)
    print("DONE",split,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["val","test"])
    main(parser.parse_args().split)
