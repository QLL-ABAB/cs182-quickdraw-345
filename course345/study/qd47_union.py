"""Rebuild candidates, vote history and margins without consulting old ranking caches."""
from qd47_clean import W,read,w
from pathlib import Path
import sys,numpy as np,json
OLD=Path("runs/top1_qd44")
A=read(OLD/"lock.json")["paths"]
DROP={19,20,22,23,25,27,28,29,30,32}
GEOM={0,7,8,9,10,12,13}
ARMS={"union":DROP}
def build(split):
    assert split in ("val","test") and (split=="val")== (not (W/"lock.json").exists())
    index=read(Path("data/processed/split_ids.json"))
    assert len(set(sum([index[k] for k in ("train","val","test")],[])))==690000
    with np.load(W/f"dense_{split}.npz") as z:
        ids,n,y=z["ids"],z["n"].astype("i8"),z["y"].astype("i8")
    assert len(ids)==len(set(ids.tolist()))==103500 and set(ids.tolist())==set(map(int,index[split]))
    assert np.array_equal(y,np.repeat(np.arange(345),300)) and n.min()>0
    end=n.cumsum()-1
    ix=np.stack([end-np.minimum(n-1,i) for i in range(3)],1)
    shape=(len(ids),3,len(A),5)
    c,p=np.zeros(shape,"i2"),np.zeros(shape,"f")
    pool={k:np.zeros((n.sum(),345),"f") for k in ARMS}
    r=np.arange(n.sum())[:,None]
    added=np.zeros((len(n),345),"f")
    hashes={}
    for m,name in enumerate(A):
        if m in DROP: continue
        path=Path(name)/f"{split}.npz"
        with np.load(path) as z:
            assert all(np.array_equal(z[k],v) for k,v in zip(("ids","n","y"),(ids,n,y))),name
            a,b=z["top"],z["prob"].astype("f")
            assert a.shape==b.shape==(n.sum(),5) and a.min()>=0 and a.max()<345
            assert b.min()>=0 and b.max()<=1.001
            c[:,:,m],p[:,:,m]=a[ix],b[ix]
            for key,skip in ARMS.items():
                if m<35 and m not in skip:
                    pool[key][r,a]+=b/(35-len(skip))
            if m>=35: added[np.arange(len(n))[:,None],a[end]]+=b[end]/14
        hashes[name]=w.sha(path)
    assert read(W/f"input_{split}.json")==hashes
    print("read",len(hashes),flush=True)
    for key,skip in ARMS.items():
        u=pool.pop(key)
        final=(25*u[end]+14*added)/39
        cats=np.argsort(-final,axis=1,kind="stable")[:,:10].copy()
        valid=final[np.arange(len(n))[:,None],cats]>0
        assert valid[:,0].all()
        values=u[r,np.repeat(cats,n,axis=0)]
        first=end-n+1
        past=values*((np.repeat(end,n)-r[:,0]>=2)[:,None])
        history=np.stack([np.maximum.reduceat(past,first),np.add.reduceat(past,first)/np.maximum(n[:,None]-2,1),
                          values[first],values[ix[:,2]],values[ix[:,1]]],2).astype("f")
        del u,final,values,past
        evidence=np.zeros((len(ids),10,3,len(A)),"f2")
        for j in range(0,len(ids),1024):
            i=slice(j,j+1024)
            evidence[i]=((cats[i,:,None,None,None]==c[i,None])*p[i,None]).sum(-1)
        evidence[:,:,:,list(skip)]=0
        conf=p[:,:,:,0].copy()
        margin=conf-p[:,:,:,1]
        conf[:,:,list(skip)]=0
        margin[:,:,list(skip)]=0
        np.savez(W/f"{key}_{split}.npz",ids=ids,y=y,n=n,cats=cats,valid=valid,history=history,
                 evidence=evidence,conf=conf,margin=margin)
        print("written",key,flush=True)
if __name__=="__main__":build(sys.argv[1])
