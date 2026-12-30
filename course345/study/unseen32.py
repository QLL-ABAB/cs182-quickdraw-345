"""Third disjoint draw, immutable candidate generator for testing stopping policies."""
from study import stress29 as stress, risk31 as policy
from study.wait29 import subset,write
from study.matched29 import read_models
import numpy as np,torch,json,hashlib,time
from torch import nn
from pathlib import Path
R=Path('runs/recover32')
def samples(split,amplitude):
    assert split=='test'
    with np.load(policy.D/'decisions.npz') as z:used=z['ids']
    with np.load('runs/check31/8/decisions.npz') as z:used=np.r_[used,z['ids']]
    for y in range(345):
        with np.load(f'fastdata/test/{y:03}.npz') as z:
            n,s,xy,ids=z['n'],z['sizes'],z['xy'].astype('f'),z['ids']
        group=np.flatnonzero(~np.isin(ids,used))
        assert len(group)==240
        choice=np.random.default_rng([3202,y]).choice(group,30,replace=False)
        a=np.r_[0,n.cumsum()];b=np.r_[0,s.cumsum()]
        for i in choice:
            j=a[i];size=s[j:a[i+1]];orig=xy[b[j]:b[a[i+1]]]
            m=min(int(size[0]),8)
            for v in range(9):
                x=orig.copy()
                if v:
                    g=np.random.default_rng([3202,int(ids[i]),v])
                    start=int(g.integers(0,size[0]-m+1))
                    x[start:start+m]+=amplitude*(2*g.integers(0,2,(m,2))-1)
                    assert (np.abs(x-orig).max(1)==amplitude).sum()==m
                yield ids[i],y,x,size,m

if __name__=='__main__':
    stress.ROOT=R/'new'
    stress.samples=lambda split:samples(split,8)
    if not (stress.ROOT/'replay.json').exists():stress.replay()
    print('done',flush=True)