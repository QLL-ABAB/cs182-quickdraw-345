"""Prefix-conditional geometric evidence with a strict no-look-ahead check."""
from pathlib import Path
import torch,json,sys,time,hashlib
from torch import nn
import numpy as np
from study import stack30 as s
from study.trail30 import mirrors,extra
from study.fast_eval import write
R=Path('runs')
def stats(xy,size,n):
    xy=xy.astype('f')
    ends=size.cumsum()-1;starts=ends-size+1
    first=n.cumsum()-n
    st=np.repeat(first,n)
    t=np.arange(len(st))-st+1
    lo=np.minimum.reduceat(xy,starts);hi=np.maximum.reduceat(xy,starts)
    for j in range(2,int(t.max())+1):
        idx=np.flatnonzero(t==j)
        lo[idx]=np.minimum(lo[idx],lo[idx-1]);hi[idx]=np.maximum(hi[idx],hi[idx-1])
    scale=(hi-lo).max(1).clip(1)
    wh=(hi-lo)/scale[:,None]
    delta=xy-np.roll(xy,1,axis=0)
    delta[starts]=0
    ls=np.add.reduceat(np.linalg.norm(delta,axis=1),starts)
    dr=xy[ends]-xy[starts]
    direct=np.linalg.norm(dr,axis=1)
    def acc(v):
        cum=np.cumsum(v,dtype=np.float64)
        return cum-np.r_[0,cum][st]
    length=acc(ls)
    a=(xy[starts[st]]-lo)/scale[:,None]
    b=(xy[ends]-lo)/scale[:,None]
    parts=np.column_stack([acc(size),size,size[st],wh[:,0]-wh[:,1],length/scale,ls/scale,ls[st]/scale,
        acc(size<=2),acc((size>=4)&(direct<.2*ls)),a,b,
        ls/length.clip(1),direct/ls.clip(1),direct[st]/ls[st].clip(1),
        acc(np.add.reduceat(np.abs(delta[:,0]),starts))/length.clip(1),
        acc(direct)/length.clip(1),acc(size)/t,dr/scale[:,None]])
    return t,parts.astype('f')
def cache(split):
    out=R/'geo30'/(split+'.features.npz')
    if not out.exists():
        ids=[];x=[];steps=[];y=[]
        for i in range(345):
            with np.load(Path('fastdata')/split/f'{i:03}.npz') as z:
                n=z['n'];xy=z['xy'];size=z['sizes']
                t,v=stats(xy,size,n)
                # Recompute a held prefix per class without the future points or the true stroke count.
                a=n.argmax();start=n[:a].sum();b=max(1,n[a]//2)
                ss=size[start:start+b]
                offset=size[:start].sum()
                t0,v0=stats(xy[offset:offset+ss.sum()],ss,np.array([b]))
                assert np.allclose(v0,v[start:start+b],atol=1e-5) and np.array_equal(t0,t[start:start+b])
                x.append(v);steps.append(t);ids.append(z['ids']);y.append(np.full(len(t),i,np.int16))
        np.savez(out,x=np.vstack(x),t=np.concatenate(steps),ids=np.concatenate(ids),y=np.concatenate(y))
    with np.load(out) as z:return z['ids'],z['t'],z['x'],z['y']

def buckets(t):return np.searchsorted([1,2,3,4,5,6,9,14],t)
def fit_stats():
    ids,t,x,y=cache('train')
    g=buckets(t)
    edges=np.quantile(x[::4],np.arange(1,12)/12,axis=0).astype('f')
    arr=[];z=g*345+y
    for j in range(x.shape[1]):
        b=np.searchsorted(edges[:,j],x[:,j])
        counts=np.bincount(z*12+b,minlength=9*345*12).reshape(9,345,12)
        ref=(counts.sum(1,keepdims=True)+50)/(counts.sum((1,2),keepdims=True)+600)
        adj=(counts+ref*35)/(counts.sum(2,keepdims=True)+35)
        arr.append(np.log(adj/ref))
    # Probability of reaching this count: estimated from training examples only.
    hist=np.bincount((t.clip(max=24)-1)*345+y,minlength=24*345).reshape(24,345)
    hist[-1]=np.bincount(y[t==24],minlength=345)
    survival=np.log((hist+10)/(hist.mean(1,keepdims=True)+10))
    return ids,edges,np.stack(arr,1).astype('f'),survival.astype('f')
class Geometry(s.Rank):
    def __init__(self,m,hist,survival,include):
        super().__init__(m)
        self.local[0]=nn.Linear(8*m+1+hist.shape[1]+1,64)
        self.register_buffer('hist',torch.from_numpy(hist))
        self.register_buffer('survival',torch.from_numpy(survival))
        self.include=include
    def forward(self,c,p,aux):
        t,b,idx=aux[:,0],aux[:,1],aux[:,2:]
        k,x,ctx,tot=s.feats(c,p,t)
        a=torch.arange(idx.shape[1],device=t.device)
        info=self.hist[b[:,None,None],a[None,None,:],k[:,:,None],idx[:,None,:]]
        prior=self.survival[(t.clamp(max=24)-1)[:,None],k]
        z=torch.cat((prior[:,:,None],info),2)
        if not self.include:z=torch.zeros_like(z)
        x=torch.cat((x,z),2)
        y=self.local(x).squeeze(-1).masked_fill(tot<=0,-100.)
        return k,torch.cat((y,self.misc(ctx)),1),tot

def data(split,models,edges):
    ids,t,x,_=cache(split)
    v=s.load(split,models)
    assert np.array_equal(ids,v[0])
    assert np.array_equal(t,np.arange(len(t))-np.repeat(v[1].cumsum()-v[1],v[1])+1)
    js=np.column_stack([buckets(t)]+[np.searchsorted(edges[:,j],x[:,j]) for j in range(x.shape[1])])
    return (*v,js)
def cut(v,rows):
    n=v[1];sel=n[rows];j=np.arange(sel.sum())+np.repeat((n.cumsum()-n)[rows]-(sel.cumsum()-sel),sel)
    return (*s.subset(v[:5],rows),v[-1][j])
def main(key,plus,st):
    torch.manual_seed(42)
    out=R/key;out.mkdir(exist_ok=True)
    trainids,edges,hist,survival=st
    models=s.src+[R/q for q in plus]
    val=data('val',models,edges)
    idx=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    net=s.train(cut(val,idx[:,:150].ravel()),Geometry(len(models),hist,survival,key!='geoctrl30'))
    wait=s.trainwait(cut(val,idx[:,150:230].ravel()),net)
    a,qs,*_=s.evalsplit(cut(val,idx[:,230:].ravel()),net,wait)
    s.save(dict(net=net.state_dict(),wait=wait.state_dict(),edges=torch.from_numpy(edges)),out/'model.pt')
    write(dict(training_n=len(trainids),models=list(map(str,models)),calibration=a,thresholds=qs,sha256=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()),out/'frozen.json')
    test=data('test',models,edges)
    assert len(np.unique(np.concatenate((trainids,val[0],test[0]))))==690000
    metrics,_,r,p,acts=s.evalsplit(test,net,wait,qs)
    np.savez(out/'test.npz',ids=test[0],n=r.n,y=r.y,top=r.top,prob=p,stops=np.stack(acts))
    write(metrics,out/'results.json')
    print(key,metrics['curves'][-1],metrics['curves'][2],metrics['policies'][5],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.075)
    st=fit_stats()
    for key,plus in [('geoctrl30',[]),('geo30',[]),('geoflip30',mirrors),('geox30',extra)]:
        if (R/key/'results.json').exists():continue
        for _ in range(1000):
            if all((R/a/'test.npz').exists() and ('mirror' in a or (R/a/'results.json').exists()) for a in plus):break
            time.sleep(25)
        else:raise TimeoutError(key)
        main(key,plus,st)
