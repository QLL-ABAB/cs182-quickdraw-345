"""Retrieval pilot: can 483k complete training embeddings complement the frozen seven models?"""
from pathlib import Path
import numpy as np,json,time,torch
from torch.nn import functional as F
from study.fast_eval import write
R=Path('runs');D=R/'neighbors30';J=R/'joint30'
def table(split):
    d=dict(np.load(J/(split+'.meta.npz')))
    return d,np.load(J/(split+'.npy'),mmap_mode='c')
def embedding(x,mean):
    x=x.float()-mean
    a,b=x.split([384,512],1)
    return torch.cat([F.normalize(a),F.normalize(b)],1).half()*.70710678

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10)
    tr,x=table('train')
    N=len(tr['ids'])
    assert np.array_equal(tr['rows'][:N],np.arange(N)) and np.array_equal(tr['n'],tr['t'][:N])
    y=torch.as_tensor(tr['y'],device='cuda')
    mean=torch.as_tensor(x[:N:10],device='cuda').float().mean(0)
    pool=torch.empty((N,896),device='cuda',dtype=torch.half)
    for i in range(0,N,4096):
        sl=slice(i,min(i+4096,N))
        pool[sl]=embedding(torch.as_tensor(x[sl],device='cuda'),mean)
    val,z=table('val')
    assert not np.intersect1d(val['ids'],tr['ids']).size
    a=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    rows=a[:,230:260].ravel()
    # Fixed comparison: average of cached top-5 probabilities from the seven original members.
    from study.stack30 import load,src
    ids,n,labels,c,p=load('val',src)
    assert np.array_equal(ids,val['ids'])
    pilot={}
    for k in ('full',3):
        j=(n.cumsum()-1 if k=='full' else n.cumsum()-n+np.minimum(n,k)-1)[rows]
        votes=np.zeros((len(j),345),np.float32)
        np.add.at(votes,(np.arange(len(j))[:,None],c[j].reshape(len(j),-1)),p[j].reshape(len(j),-1)/c.shape[1])
        orig=float((votes.argmax(1)==labels[rows]).mean())
        start=time.time();ls=[];vs=[]
        for i in range(0,len(j),512):
            q=embedding(torch.as_tensor(z[j[i:i+512]],device='cuda'),mean)
            sim,ix=(q@pool.T).topk(128)
            ls.append(y[ix]);vs.append(sim.float())
        times=time.time()-start
        labs=torch.cat(ls);similarity=torch.cat(vs)
        scores=[]
        for count in (16,128):
            for tau in (.02,.05,.10):
                v=(similarity[:,:count]/tau).softmax(1)
                r=torch.zeros((len(v),345),device='cuda').scatter_add_(1,labs[:,:count],v).cpu().numpy()
                for w in (0.05,.15,.3,1.):
                    acc=float((((1-w)*votes+w*r).argmax(1)==labels[rows]).mean())
                    scores.append(dict(n=count,tau=tau,weight=w,acc=acc))
        pilot[k]=dict(reference=orig,best=max(scores,key=lambda x:x['acc']),seconds=times,settings=scores)
        print(k,orig,pilot[k]['best'],times,flush=True)
    write(pilot,D/'pilot.json')
if __name__=='__main__':main()