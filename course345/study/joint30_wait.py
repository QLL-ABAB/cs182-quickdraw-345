"""Self-only waiting controller for each joint arm. CPU, no external inputs."""
import hashlib,json,time,sys
import numpy as np
import torch
from study.joint30_cache import OUT,write,log,sha
from study.wait29_controls import Replay,cut,fit,score,calibrate,stop,SEEDS

def load(path,split):
    with np.load(path/(split+'.npz')) as data:
        ids,n,y,top,p=[data[k] for k in ['ids','n','y','top','prob']]
    assert len(np.unique(ids))==103500 and (y==np.repeat(np.arange(345),300)).all()
    r=Replay(n,y,top,p)
    r.prob=p
    t=np.arange(len(top))-np.repeat(r.start,n)+1
    prev=np.arange(len(t))-(t>1)
    x=np.column_stack((np.log1p(t),p,p.sum(1),p[:,0]-p[:,1],p[:,0]-p[prev,0],top[:,0]==top[prev,0])).astype('f')
    assert x.shape==(n.sum(),10)
    # Masked 34-wide control as in wait29_controls.py.
    return ids,r,torch.from_numpy(np.pad(x,((0,0),(0,24)))),10

def wait_for(path):
    for _ in range(3600):
        if path.exists():return
        time.sleep(5)
    raise TimeoutError(path)

def run(arm):
    path=OUT/arm
    wait_for(path/'validation.json')
    val=load(path,'val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    tr=cut(val,order[:,:200].ravel());cal=cut(val,order[:,200:].ravel())
    assert not np.intersect1d(tr[0],cal[0]).size
    budgets=[2,3,5,7]
    nets={};q={};hashes={}
    q['confidence']={k:calibrate(cal[1],cal[1].confidence,k) for k in budgets}
    for seed in SEEDS:
        net=fit(tr,seed,10)
        v=score(cal,net,10)
        name='wait'+str(seed)
        nets[name]=net
        ck=path/(name+'.pt')
        torch.save(net.state_dict(),ck)
        hashes[name]=sha(ck)
        q[name]={k:calibrate(cal[1],v,k) for k in budgets}
    write(dict(sha256=hashes,q=q,fit=len(tr[0]),cal=len(cal[0]),inputs=10),path/'wait_frozen.json')
    log(arm=arm,waiting='frozen')
    wait_for(path/'results.json')
    test=load(path,'test')
    assert not np.intersect1d(val[0],test[0]).size
    r=test[1]
    vals={'confidence':r.confidence,**{k:score(test,m,10) for k,m in nets.items()}}
    stats={};decisions={}
    for k in budgets:
        row={'fixed':r.measure(r.fixed(k))}
        for name,v in vals.items():
            ix=stop(r,v,q[name][k])
            row[name]=r.measure(ix)
            decisions[f'{name}_{k}']=(ix-r.start+1).astype('int32')
        row['wait_mean']={key:float(np.mean([row[s][key] for s in nets])) for key in ('acc','mean','top5')}
        stats[k]=row
    np.savez_compressed(path/'wait_decisions.npz',ids=test[0],**decisions)
    write(stats,path/'wait.json')
    log(arm=arm,wait3=stats[3]['wait_mean'],conf3=stats[3]['confidence'])

if __name__=='__main__':
    torch.set_num_threads(2)
    for arm in sys.argv[1:] or ['late','logits','learned','route','e2e']:
        if not (OUT/arm/'wait.json').exists():run(arm)
    print('done',flush=True)
