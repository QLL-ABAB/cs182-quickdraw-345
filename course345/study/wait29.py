"""Cross-view evidence for deciding WHEN, holding WHAT fixed (point Transformer).
Validation drawings split 2:1 by class for fitting and calibration, no test fitting.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from study.fast_eval import Replay, write
from study.long_compare import paired

DIR=Path('runs/stroke29/wait')
STRESS=Path('runs/stroke29/stress/replay.npz')
K=(2,3,4,5,7)

def views(split):
    cache=[]
    for name in ('transformer','resnet18'):
        with np.load(Path('long50/runs')/name/(split+'.npz')) as z:
            if not cache: ids,n,y=z['ids'],z['n'],z['y']
            else: assert all(np.array_equal(z[k],a) for k,a in zip(('ids','n','y'),(ids,n,y)))
            cache.append((z['top'],z['prob']))
    return ids,n,y,np.stack([x[0] for x in cache],1),np.stack([x[1] for x in cache],1)

def subset(data,index):
    ids,n,y,c,p=data
    start=n.cumsum()-n
    cnt=n[index]
    loc=np.arange(cnt.sum())+np.repeat(start[index]-(cnt.cumsum()-cnt),cnt)
    return ids[index],cnt,y[index],c[loc],p[loc]

def features(n,c,p):
    # All features are prefix-local, including the one-step histories.
    t=np.arange(len(c))-np.repeat(n.cumsum()-n,n)+1
    prev=np.arange(len(c))-(t>1)
    a,b=c[:,0,0],c[:,1,0]
    same=(a==b).astype(np.float32)
    def history(v):
        z=p[:,v];h=c[:,v,0]
        return [*z.T,z.sum(1),z[:,0]-z[:,1],z[:,0]-z[prev,0],(h==h[prev]).astype(float)]
    first=[np.log1p(t),*history(0)]
    rest=[*history(1),same,same[prev],(a==b[prev]),(b==a[prev]),
          ((c[:,1]==a[:,None])*p[:,1]).sum(1),((c[:,0]==b[:,None])*p[:,0]).sum(1)]
    return np.column_stack(first+rest).astype('f'),len(first)

def policy(d):
    _,n,y,c,p=d
    r=Replay(n,y,c[:,0],p[:,0])
    return r,features(n,c,p)

def fit(d,kind):
    r,(x,k)=policy(d)
    # No next stroke for completed drawings: forced answer, no training target.
    if kind=='one':x=x[:,:k]
    hit=(r.top[:,0]==np.repeat(r.y,r.n)).astype(np.int32)
    skip=np.ones(len(x),bool);skip[r.end]=False
    ix=np.flatnonzero(skip)
    target=hit[ix+1]-hit[ix]+1
    data=torch.from_numpy(x[ix]);y=torch.from_numpy(target).long()
    torch.manual_seed(42)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for e in range(12):
        for idx in torch.randperm(len(data)).split(2048):
            loss=nn.functional.cross_entropy(model(data[idx]),y[idx])
            opt.zero_grad();loss.backward();opt.step()
    print(kind,len(y),np.bincount(target),float(loss.detach()),flush=True)
    torch.save(model.state_dict(),DIR/(kind+'.pt'))
    return model.eval()

@torch.inference_mode()
def scores(d,models):
    r,(x,k)=policy(d)
    out={'confidence':r.confidence}
    for key,m in models.items():
        z=m(torch.from_numpy(x[:,:k] if key=='one' else x)).softmax(1).numpy()
        # Higher risk-adjusted cost of waiting means stop sooner.
        out[key]=z[:,0]-z[:,2]
    return r,out

def stop(r,v,q):
    hit=v>=q;hit[r.end]=True
    return np.minimum.reduceat(np.where(hit,r.idx,len(v)),r.start)

def calibrate(r,v,k):
    target=r.fixed(k).sum()
    lo,hi=-1.01,1.01
    best=(float('inf'),None)
    for _ in range(27):
        q=(lo+hi)/2
        value=stop(r,v,q).sum()
        best=min(best,(abs(int(target-value)),q))
        if value<target:lo=q
        else:hi=q
    return best[1]

def decide(d,models,thresholds,k):
    r,s=scores(d,models)
    ix={'fixed':r.fixed(k)}
    for key,v in s.items():ix[key]=stop(r,v,thresholds[key][k])
    return {key:(r.top[j,0]==r.y,j-r.start+1) for key,j in ix.items()}

def clean_fit():
    v=views('val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    a=subset(v,order[:,:200].ravel());b=subset(v,order[:,200:].ravel())
    assert not np.intersect1d(a[0],b[0]).size
    models={key:fit(a,key) for key in ('one','two')}
    r,s=scores(b,models)
    qs={key:{k:calibrate(r,vv,k) for k in K} for key,vv in s.items()}
    write(dict(seed=42,n_fit=len(a[0]),n_cal=len(b[0]),q=qs,sha256={
        key:hashlib.sha256((DIR/(key+'.pt')).read_bytes()).hexdigest() for key in models}),DIR/'frozen.json')
    test=views('test')
    assert not np.intersect1d(v[0],test[0]).size
    report={}
    for k in K:
        decision=decide(test,models,qs,k)
        report[k]={}
        for rule,(hit,t) in decision.items():
            report[k][rule]=dict(n=len(hit),acc=float(hit.mean()),mean=float(t.mean()),correct=int(hit.sum()),
              vs_fixed=paired(decision['fixed'][0],hit),vs_one=paired(decision['one'][0],hit),
              vs_confidence=paired(decision['confidence'][0],hit))
        print(k,[(key,round(v['acc'],5),round(v['mean'],4)) for key,v in report[k].items()],flush=True)
    write(report,DIR/'clean.json')
    return models,qs

def stress(models,qs):
    with np.load(STRESS) as z:
        data=tuple(z[k] for k in ('ids','n','y','top','prob'))
    ids,n,y,c,p=data
    assert len(ids)==9*10350 and np.all(ids.reshape(-1,9)==ids[::9,None])
    # Select once against T at k=3, not against any stopping policy.
    idx=n.cumsum()-n+np.minimum(n,3)-1
    s=np.where(c[idx,0,0]!=y,p[idx,0,0],-p[idx,0,0]).reshape(-1,9)
    hardest=1+s[:,1:].argmax(1)
    assert np.all(s[np.arange(len(s)),hardest]>=s[:,1])
    choices={'clean':0,'random':1,'targeted':hardest}
    choices={key:np.arange(len(s))*9+off for key,off in choices.items()}
    result={}
    for k in (3,5):
        decisions=decide(data,models,qs,k)
        result[k]={}
        for key,j in choices.items():
            result[k][key]={}
            for rule,(hit,t) in decisions.items():
                h0,t0=hit[::9],t[::9]
                wrong=h0&~hit[j]&(t[j]<t0)
                result[k][key][rule]=dict(n=len(j),acc=float(hit[j].mean()),mean=float(t[j].mean()),
                    clean_correct=int(h0.sum()),wrong_earlier=int(wrong.sum()),
                    wrong_earlier_rate=float(wrong.sum()/h0.sum()),shift=float((t[j]-t0).mean()),
                    vs_clean=paired(h0,hit[j]),vs_one=paired(decisions['one'][0][j],hit[j]))
    write(result,DIR/'stress.json')
    print('stress finished',flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    DIR.mkdir(exist_ok=True,parents=True)
    models,qs=clean_fit()
    for _ in range(720):
        if STRESS.with_suffix('.json').exists():break
        time.sleep(5)
    stress(models,qs)
