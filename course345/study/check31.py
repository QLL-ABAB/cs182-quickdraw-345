"""Locked evaluation on disjoint original drawings at two unseen amplitudes plus matched amplitude."""
from study import stress29 as stress, risk31 as policy
from study.wait29 import subset,write
from study.matched29 import read_models
import numpy as np,torch,json,hashlib,time
from torch import nn
from pathlib import Path
R=Path('runs/check31')
def samples(split,amplitude):
    assert split=='test'
    with np.load(policy.D/'decisions.npz') as z:used=z['ids']
    for y in range(345):
        with np.load(f'fastdata/test/{y:03}.npz') as z:
            n,s,xy,ids=z['n'],z['sizes'],z['xy'].astype('f'),z['ids']
        group=np.flatnonzero(~np.isin(ids,used))
        assert len(group)==270
        choice=np.random.default_rng([3101,y]).choice(group,30,replace=False)
        a=np.r_[0,n.cumsum()];b=np.r_[0,s.cumsum()]
        for i in choice:
            j=a[i];size=s[j:a[i+1]];orig=xy[b[j]:b[a[i+1]]]
            m=min(int(size[0]),8)
            for v in range(9):
                x=orig.copy()
                if v:
                    g=np.random.default_rng([31,int(ids[i]),v])
                    start=int(g.integers(0,size[0]-m+1))
                    x[start:start+m]+=amplitude*(2*g.integers(0,2,(m,2))-1)
                    assert (np.abs(x-orig).max(1)==amplitude).sum()==m
                yield ids[i],y,x,size,m
def evaluate(amp,config,states):
    root=R/str(amp);stress.ROOT=root
    stress.samples=lambda split:samples(split,amp)
    if not (root/'replay.json').exists():stress.replay()
    with np.load(root/'replay.npz') as z:
        ids,n,y,c,p=d=tuple(z[k] for k in ('ids','n','y','top','prob'))
    with np.load(policy.D/'decisions.npz') as z:assert not np.intersect1d(z['ids'],ids).size
    assert (ids.reshape(-1,9)==ids[::9,None]).all()
    row=np.arange(10350)*9
    j=n.cumsum()-n+np.minimum(n,3)-1
    v=np.where(c[j,0,0]!=y,p[j,0,0],-p[j,0,0]).reshape(-1,9)
    hard=1+v[:,1:].argmax(1)
    if amp!=8:
        with np.load(R/'8/decisions.npz') as z:
            assert np.array_equal(ids[row],z['ids'])
            common=z['hard']
    else:common=hard
    models=read_models()
    cases={'clean':0,'random':1,'targeted':hard,'common8':common}
    test={name:policy.prepare(subset(d,row+index),models) for name,index in cases.items()}
    out={'ids':ids[row],'y':y[row],'n':n[row],'hard':hard,'common8':common}
    report={}
    for k,cfg in config['runs'].items():
        nets=[]
        for state in states[k]:
            m=nn.Sequential(nn.Linear(state['0.weight'].shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
            m.load_state_dict(state)
            nets.append(m.eval())
        blocks={z:policy.estimate(a,nets) for z,a in test.items()}
        report[k]={}
        for rule,spec in cfg['settings'].items():
            par=spec['best']
            group={z:policy.outcomes(r,s,rule,par['w'],par['clean_q']) for z,(r,s) in blocks.items()}
            report[k][rule]={z:policy.record(pair,group['clean']) for z,pair in group.items()}
            for z,(h,t) in group.items():
                out[f'{k}_fixed_{rule}_{z}_hit']=h
                out[f'{k}_fixed_{rule}_{z}_t']=t.astype('int32')
    np.savez_compressed(root/'decisions.npz',**out)
    write(report,root/'results.json')
    print(time.ctime(),amp,report['3']['risk']['targeted'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    cfg=json.loads((policy.D/'frozen.json').read_text())
    model=policy.D/'model.pt'
    assert cfg['sha256']==hashlib.sha256(model.read_bytes()).hexdigest()
    states=torch.load(model,map_location='cpu',weights_only=True)
    R.mkdir(exist_ok=True,parents=True)
    write(dict(seed=3101,amplitudes=[8,4,12],drawings_per_class=30,sha256=cfg['sha256'],criterion='fixed original clean population and stop, no refit, secondary same edit as amplitude 8'),R/'plan.json')
    for amp in (8,4,12):
        if not (R/str(amp)/'results.json').exists():evaluate(amp,cfg,states)