"""Hard cap check. Both rules tuned on validation to the original capped confidence cost."""
import csv,json,joblib
import numpy as np
from study.prepare import root
from study.policy import Stream
from study.results import interval
from study.freeze import sha
from study.bonus_a import out

def stop(s,m,q):
    return np.minimum(s.stop(m,3,q),s.fixed(3))

def main():
    f=json.loads((root/'frozen.json').read_text())
    assert sha(root/'value.joblib')==f['weights']['value.joblib']
    reg=joblib.load(root/'value.joblib')
    v=Stream('val','gray',reg)
    q=f['thresholds']['gray']['3']['confidence']
    target=v.t[stop(v,'confidence',q)].mean()
    lo,hi=-1.,1.
    best=(np.inf,0)
    for _ in range(25):
        mid=(lo+hi)/2
        cost=v.t[stop(v,'value',mid)].mean()
        best=min(best,(abs(cost-target),mid))
        if cost>target:lo=mid
        else:hi=mid
    qs={'confidence':q,'value':best[1]}
    rows=[];effects=[]
    for seed,tag in [(42,'gray'),(73,'repeat'),(91,'gray91')]:
        t=Stream('test',tag,reg);pairs=[]
        for m,a in qs.items():
            at=stop(t,m,a);z=t.t[at]
            assert np.all((z<=3)&(z<=t.n))
            if seed==42 and m=='confidence':
                assert np.array_equal(z,np.load(root/'decisions_gray.npz')['hard3'][0])
            hit=(t.pred[at]==t.y).astype(float)
            rows.append(dict(seed=seed,policy=m,threshold=a,val_mean=v.t[stop(v,m,a)].mean(),accuracy=hit.mean(),mean=z.mean(),max=z.max()))
            pairs.append(np.stack([hit,z]))
        effects.append(pairs[1]-pairs[0])
    with (out/'cap3.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    res={k:interval(x) for k,x in zip(['accuracy','cost'],np.mean(effects,axis=0))}
    (out/'cap3_effect.json').write_text(json.dumps(res,indent=2))
    print(res)
if __name__=='__main__':main()
