"""Measure complementary errors on the existing holdout. CPU only, no test selection."""
import json, hashlib, os
from pathlib import Path
import numpy as np

W = Path(os.getenv("QD44_OUT", "runs/top1_qd44"))
Q, R = Path("runs/top1_qd42"), Path("runs/top1_qd43")
def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def split_rows():
    order = np.random.default_rng(3042).random((345,300)).argsort(1)
    order += 300*np.arange(345)[:,None]
    return order[:,:200].ravel(), order[:,200:].ravel()

def load(split):
    with np.load(Q/f"{split}.npz") as d:
        ids, y, n, cats, valid = [d[k] for k in ("ids","y","n","cats","valid")]
    assert set(map(int,ids)) == set(map(int,read(Path("data/processed/split_ids.json"))[split]))
    assert len(ids)==len(np.unique(ids))==103500 and np.all(n>0)
    assert np.array_equal(y,np.repeat(np.arange(345),300))
    return ids,y,n,cats,valid

def paths():
    return read(Q/"frozen.json")["models"]+["runs/"+k for k in read(R/"extra_val.json")]

def views(split, ids, y, n):
    end = n.cumsum()-1
    ix = np.stack([end, end-(n>1)],1)
    for name in paths():
        with np.load(Path(name)/f"{split}.npz") as d:
            assert all(np.array_equal(d[k],v) for k,v in zip(("ids","y","n"),(ids,y,n)))
            t, p = d["top"][ix],d["prob"][ix].astype("f")
            assert t.min()>=0 and t.max()<345 and np.isfinite(p).all()
            yield t,p

def baseline(split, ids, cats, rows, regime, parent):
    with np.load(R/f"reference_{split}.npz") as old, np.load(R/f"transition_{split}.npz") as new:
        sel = np.arange(len(rows))[:,None]
        assert np.array_equal(old["ids"],ids[rows]) and np.array_equal(new["ids"],ids[rows])
        assert np.array_equal(new["cats"],cats[rows])
        def expand(v):
            a = np.zeros((len(rows),345),"f")
            a[sel,cats[rows]]=v
            return a
        spec = read(R/"lock.json")[regime]
        assert spec["method"]=="replace"
        s = expand(old[regime]) if regime=="course" else old[regime]
        s = (1-spec["t"])*s + spec["t"]*expand(new[regime])
    with np.load(R/f"rotation_{split}.npz") as m:
        assert np.array_equal(m["ids"],ids)
        s += spec["alpha"]*(m["prob"][rows].astype("f")-parent)
    if split=="val":
        assert (s.argmax(1)==np.repeat(np.arange(345),100)).sum()==spec["correct"]
    else:
        with np.load(R/"replay.npz") as z:
            assert np.array_equal(s.argmax(1),z[regime][:,0])
    return s

def audit():
    W.mkdir(exist_ok=True,parents=True)
    ids,y,n,cats,valid = load("val")
    fit,h = split_rows()
    truth = y[h]
    rr = np.arange(len(h))[:,None]
    total = np.zeros((len(h),345),np.float64)
    names = paths()
    assert len(names)==49
    out = {}
    preds,probs = [],[]
    for m,(t,p) in enumerate(views("val",ids,y,n)):
        t,p = t[h,0],p[h,0]
        preds.append(t)
        probs.append(p)
        total[rr,t] += p
        if m==19:
            parent = np.zeros_like(total,dtype="f")
            parent[rr,t]=p
        if m not in (34,48):
            continue
        regime = "course" if m==34 else "transfer"
        ref = baseline("val",ids,cats,h,regime,parent)
        rank = np.argsort(-ref,axis=1,kind="stable")[:,:5]
        ref_ok = rank[:,0]==truth
        all_top = np.stack(preds,1)
        ok = all_top[:,:,0]==truth[:,None]
        hits = ok.sum(1)
        mean_ok = total.argmax(1)==truth
        corr = np.corrcoef(ok.T)
        np.fill_diagonal(corr,-1.)
        records = []
        for j,tj in enumerate(preds):
            total[rr,tj] -= probs[j]
            loo_ok = total.argmax(1)==truth
            total[rr,tj] += probs[j]
            near = corr[j].argmax()
            records.append(dict(name=names[j],correct=int(ok[:,j].sum()),
                only_correct=int((ok[:,j] & (hits==1)).sum()),
                rescues=int((ok[:,j] & ~ref_ok).sum()),
                mean_marginal=int(mean_ok.sum()-loo_ok.sum()),nearest=names[near],corr=float(corr[j,near])))
        metrics = dict(n=len(h),views=m+1,mean=int(mean_ok.sum()),reference=int(ref_ok.sum()),
            any_top1=int((hits>0).sum()),any_top5=int((all_top==truth[:,None,None]).any((1,2)).sum()),
            valid_candidates=int(((cats[h]==truth[:,None])&valid[h]).any(1).sum()),
            missed_but_some_view_right=int((~ref_ok & (hits>0)).sum()),
            recovered_without_any_top1=int((ref_ok & (hits==0)).sum()),
            true_at_rank=[int(v) for v in (rank==truth[:,None]).sum(0)],
            median_corr=float(np.median(corr[np.triu_indices(m+1,1)])))
        print(regime,metrics,flush=True)
        out[regime]=dict(metrics=metrics,views=records)
    (W/"audit.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    audit()
