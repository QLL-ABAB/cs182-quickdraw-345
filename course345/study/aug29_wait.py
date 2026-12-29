"""Do augmented point classifiers still work with the same two-view waiting rule?
Only re-fit a scalar budget threshold, never the frozen weight matrices.
"""
from study.aug29 import ARMS,ROOT,BASE,write,paired
from study.matched29 import read_models
from study.wait29 import scores,calibrate,subset,stop
from pathlib import Path
import numpy as np
import torch,time,json

def combined(path,split):
    with np.load(path/f'{split}.npz') as z,np.load(BASE.parent/'resnet18'/f'{split}.npz') as b:
        assert all(np.array_equal(z[key],b[key]) for key in ('ids','n','y'))
        return z['ids'],z['n'],z['y'],np.stack((z['top'],b['top']),1),np.stack((z['prob'],b['prob']),1)

def main():
    torch.set_num_threads(2)
    models=read_models()
    models.pop('one')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    rows=order[:,200:].ravel()
    refs={'original':BASE,**{a:ROOT/a for a in ARMS}}
    thresholds={}
    for key,p in refs.items():
        v=subset(combined(p,'val'),rows)
        r,out=scores(v,models)
        thresholds[key]={k:calibrate(r,out['two'],k) for k in [2,3,4,5,7]}
    write(thresholds,ROOT/'wait_thresholds.json')
    stats={};hits={}
    for key,p in refs.items():
        d=combined(p,'test')
        if key=='original':ids=d[0]
        assert np.array_equal(ids,d[0]) and not np.intersect1d(ids,v[0]).size
        r,out=scores(d,models)
        hits[key]={};stats[key]={}
        for k,q in thresholds[key].items():
            j=stop(r,out['two'],q)
            hits[key][k]=r.top[j,0]==r.y
            stats[key][k]=r.measure(j)
            if key=='original':
                old=json.loads(Path('runs/stroke29/wait/clean.json').read_text())[str(k)]['two']
                assert old['correct']==stats[key][k]['correct'] and old['mean']==stats[key][k]['mean']
            if key not in ('base','original'):
                stats[key][k]['vs_base']=paired(hits['base'][k],hits[key][k])
        print(key,stats[key][3],flush=True)
    write(stats,ROOT/'wait.json')
if __name__=='__main__':
    for _ in range(1080):
        if all((ROOT/a/'results.json').exists() for a in ARMS):break
        time.sleep(10)
    main()
