"""Build original 32x32 inputs and extra 128px order / jitter channels."""
import multiprocessing as mp
import time
import cv2
import numpy as np
from pathlib import Path

D=Path('fastdata')
C=Path('small_cache')

def canvas(out,d,side,order):
    a=np.concatenate(d)
    lo,hi=a.min(0),a.max(0)
    a=np.rint(((a-(lo+hi)*.5)*((side*.875)/max(float((hi-lo).max()),1))+(side-1)*.5)*16).astype(np.int32)
    out.fill(0)
    pos=0
    for j,s in enumerate(d):
        p=a[pos:pos+len(s)];pos+=len(s)
        if len(p)==1:p=np.repeat(p,2,axis=0)
        intensity=round(255*(j+1)/len(d)) if order else 255
        cv2.polylines(out,[p],False,intensity,side//32,cv2.LINE_AA,4)

def render(job):
    split,i,start,stop,side=job
    with np.load(D/split/f'{i:03}.npz') as z:
        xy=z['xy'].astype(np.float32); n=z['n']; b=np.r_[0,z['sizes'].cumsum()]
    out={}
    for tag in tags(split,side):
        out[tag]=np.memmap(C/f'{split}.{tag}{side}.part',mode='r+',dtype='uint8',
                            offset=int(start)*side*side,shape=(stop-start,side,side))
    rng=np.random.default_rng(993+i)
    k=0
    for count in n:
        d=[]
        for _ in range(count):
            d.append(xy[b[k]:b[k+1]])
            if side==32:canvas(out['gray'][k],d,side,False)
            canvas(out['order'][k],d,side,True)
            if split=='train':
                q=list(d)
                j=rng.integers(len(q))
                stroke=q[j].copy()
                size=min(len(stroke),8)
                ix=rng.integers(len(stroke)-size+1)
                stroke[ix:ix+size]+=rng.choice([-4,4],(size,2))
                q[j]=stroke
                canvas(out['aug'][k],q,side,False)
            k+=1
    assert k==stop-start
    return k

def tags(split,side):
    return (['gray'] if side==32 else [])+['order']+(['aug'] if split=='train' else [])

if __name__=='__main__':
    C.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    start=time.time()
    for side in (32,128):
        for split in ('val','train','test'):
            filenames=[C/f'{split}.{t}{side}' for t in tags(split,side)]
            counts=[]
            for i in range(345):
                with np.load(D/split/f'{i:03}.npz') as z:counts.append(z['n'].sum())
            p=np.r_[0,np.cumsum(counts)]
            size=int(p[-1])*side*side
            if all(f.exists() and f.stat().st_size==size for f in filenames):continue
            for f in filenames:
                with Path(str(f)+'.part').open('wb') as dst:dst.truncate(size)
            with mp.get_context('fork').Pool(9) as pool:
                total=sum(pool.imap_unordered(render,[(split,i,p[i],p[i+1],side) for i in range(345)]))
            assert total==p[-1]
            for f in filenames:Path(str(f)+'.part').replace(f)
            print(side,split,total,round(time.time()-start,2),flush=True)
        (C/f'{side}.ready').write_text('345')

