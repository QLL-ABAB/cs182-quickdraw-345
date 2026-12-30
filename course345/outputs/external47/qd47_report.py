"""Freeze one primary system on the 34,500 validation drawings. Recheck the provenance and replay."""
from qd47_rank import *
from qd47_more import TRIALS
KEYS=[k+"_"+s for k in ARMS for s in ("spec","route","transition","ref","base")]+list(TRIALS)+["union","peer_control","peer"]
OPTIONS=("clean_base","plus","diverse","expanded")
def report(split):
    assert split in ("val","test")
    config=dict(weights={p.name:w.sha(p) for p in sorted(W.iterdir()) if p.suffix in (".pt",".py")},
                paths={k:[v for i,v in enumerate(A) if i not in omit] for k,omit in ARMS.items()},
                excluded=[A[i] for i in sorted(DROP)],options=list(OPTIONS),fit=69000,hold=34500,
                val_input=w.sha(W/"input_val.json"),expert=w.sha(E/"model.pt"),geom=w.sha(Path("runs/top1_qd42/geometry.npz")))
    assert len([k for k in config["weights"] if k.endswith(".pt")])==41
    lock=W/"lock.json"
    if split=="val":assert not lock.exists()
    else:
        frozen=read(lock)
        assert all(frozen[k]==v for k,v in config.items())
    rows=split_rows()[1] if split=="val" else np.arange(103500)
    with np.load(W/f"clean_{split}.npz") as z:
        replay={k:z[k][rows] for k in ("ids","y","n")}
    y=replay["y"]
    def get(key):return np.load(W/f"score_{split}_{key}.npy",mmap_mode="r")
    def score(key):
        if key=="plus":return .5*get("clean_base")+.5*get("all")
        if key=="diverse":return .25*get("clean_ref")+.15*sum(get(k) for k in ("clean_route","count","shape","logits","all"))
        if key=="expanded":return .25*sum(get(k) for k in ("clean_base","all","union","peer"))
        return get(key)
    stats={}
    for k in [*KEYS,*OPTIONS[1:]]:
        stats[k],replay[k]=metrics(score(k),y)
    if split=="val":
        config["selected"]=max(OPTIONS,key=lambda k:stats[k]["top1"])
        config["formula"]={"clean_base":"(clean_route + clean_ref)/2","plus":"(clean_base + all)/2",
            "diverse":"0.25 clean_ref + 0.15 each of clean_route, count, shape, logits, all",
            "expanded":"(clean_base + all + union + peer)/4"}
        lock.write_text(json.dumps(config,indent=2))
    key=read(lock)["selected"]
    with np.load(OLD/f"replay_{split}.npz") as z:
        assert all(np.array_equal(z[k],replay[k]) for k in ("ids","y","n"))
        replay["old"]=z["transfer"]
    hit=replay["old"]==y[:,None]
    stats["old"]=dict(top1=int(hit[:,0].sum()),top5=int(hit.sum()),map3=float(hit[:,:3].mean(0)@np.array([1.,.5,1/3])))
    assert stats["old"]["top1"]==(29504 if split=="val" else 88277)
    paired={}
    for a,b in [("clean_base","old"),("reduced_base","clean_base"),(key,"old"),(key,"clean_base"),
                ("count","control"),("shape","control"),("logits","control"),("all","control"),("union","all"),("peer","peer_control")]:
        paired[a+"_vs_"+b]=compare(replay[a][:,0],replay[b][:,0],y)
    coverage={}
    for tag in ("clean","reduced","union"):
        with np.load(W/f"{tag}_{split}.npz") as z:
            coverage[tag]=int(((z["cats"][rows]==y[:,None])&z["valid"][rows]).any(1).sum())
    out=dict(n=len(rows),primary=key,metrics=stats,paired=paired,coverage=coverage,lock_sha=w.sha(lock))
    (W/f"{split}_report.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(W/f"replay_{split}.npz",**replay)
    print(split,key,{k:v["top1"] for k,v in stats.items()},flush=True)
if __name__=="__main__":report(sys.argv[1])
