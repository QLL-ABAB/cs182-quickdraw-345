"""Secondary seed check. Transfer the original gray thresholds unchanged."""
import json,sys,joblib
import numpy as np
from study.freeze import verify
from study.policy import Stream,BUDGETS
from study.prepare import root
from study.results import interval,write

def run():
    frozen=verify()
    reg=joblib.load(root/'value.joblib')
    rows=[]
    paired=[]
    for k in BUDGETS:
        effects=[]
        cost=[]
        for seed,tag in [(42,'gray'),(73,'repeat'),(91,'gray91')]:
            s=Stream('test',tag,reg)
            ix={}
            for m in ('value','confidence','fixed'):
                q=frozen['thresholds']['gray'][str(k)][m]
                i=ix[m]=s.stop(m,k,q)
                rows.append(dict(k=k,seed=seed,method=m,threshold=q,**s.measure(i)))
            effects.append((s.pred[ix['value']]==s.y).astype(int)-(s.pred[ix['confidence']]==s.y))
            cost.append(ix['value']-ix['confidence'])
        paired.append(dict(k=k,**interval(np.mean(effects,0)),mean_cost=float(np.mean(cost)),bySeed=np.mean(effects,1).tolist()))
    write('transfer',rows)
    (root/'transfer.json').write_text(json.dumps(paired,indent=1))
    print(paired)

if __name__=='__main__':
    if '--frozen' not in sys.argv:raise RuntimeError('Require --frozen')
    run()

