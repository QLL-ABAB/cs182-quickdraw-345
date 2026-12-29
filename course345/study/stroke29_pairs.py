"""Verify final reports from per-drawing predictions before writing differences."""
import time
import json
import numpy as np
from pathlib import Path
from study.fast_eval import Replay,write
from study.long_compare import paired
ROOT=Path('runs/stroke29')
NAMES=('tiny','no_location','no_order','no_shape','mixed')
def check(paths):
    hits={}
    for name,work in paths.items():
        with np.load(work/'test.npz') as z:
            if not hits:ids,n,y=z['ids'],z['n'],z['y']
            assert len(np.unique(ids))==len(ids)==103500
            assert all(np.array_equal(z[k],a) for k,a in zip(('ids','n','y'),(ids,n,y)))
            r=Replay(n,y,z['top'],z['prob'])
        with np.load(work/'val.npz') as z:
            assert not np.intersect1d(ids,z['ids']).size and len(np.unique(z['ids']))==103500
        report=json.loads((work/'results.json').read_text())
        for v in report['curves']+report['policies']:
            j=r.fixed(v['k']) if 'rule' not in v else r.stop(v['rule'],v['q'])
            result=r.measure(j)
            assert result['correct']==v['correct'] and abs(result['mean']-v['mean'])<1e-9
        hits[name]={key:r.top[r.fixed(k),0]==y for key,k in [('full','full'),('k3',3),('k1',1)]}
    out={name:{k:paired(hits['tiny'][k],h) for k,h in results.items()} for name,results in hits.items() if name!='tiny'}
    write(out,ROOT/'comparisons.json')
    print('verified',len(hits),'models',len(y),'test drawings; all fixed and dynamic policies',flush=True)
if __name__=='__main__':
    paths={key:ROOT/key for key in NAMES}
    paths.update({key:Path('long50/runs')/key for key in ('transformer','resnet18')})
    for _ in range(720):
        if all((work/'results.json').exists() for work in paths.values()):break
        time.sleep(15)
    check(paths)
