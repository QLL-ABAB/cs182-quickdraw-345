"""Rebuild the 128px grayscale input cache from visible points only."""
import os,time
import multiprocessing as mp
from pathlib import Path
import cv2
import numpy as np
from study.fast_data import ROOT, SPLITS, verify

def draw(task):
    split,i,start,stop=task
    with np.load(ROOT/split/f'{i:03}.npz') as z:
        xy=z['xy'].astype(np.float32)
        n=z['n']
        b=np.r_[0,z['sizes'].cumsum()]
    out=np.memmap(ROOT/f'{split}.gray128.part',mode='r+',dtype=np.uint8,
                  offset=int(start)*16384,shape=(int(stop-start),128,128))
    k=0
    for count in n:
        base=k
        for j in range(count):
            a=xy[b[base]:b[k+1]]
            low=a.min(axis=0);high=a.max(axis=0)
            pts=np.rint(((a-(low+high)*.5)*(112/max(1.,float(max(high-low))))+63.5)*16).astype('int32')
            canvas=out[k]
            canvas.fill(0)
            paths=[]
            for u in range(base,k+1):
                part=pts[b[u]-b[base]:b[u+1]-b[base]]
                if len(part)==1:part=np.repeat(part,2,axis=0)
                paths.append(part)
            cv2.polylines(canvas,paths,False,255,4,cv2.LINE_AA,4)
            k+=1
    assert k==stop-start
    del out
    return k

if __name__=='__main__':
    verify()
    cv2.setNumThreads(1)
    start=time.time()
    for split in SPLITS:
        counts=[]
        for i in range(345):
            with np.load(ROOT/split/f'{i:03}.npz') as z:
                counts.append(z['n'].sum())
        ptr=np.r_[0,np.cumsum(counts)]
        target=ROOT/f'{split}.gray128'
        size=int(ptr[-1])*16384
        if target.exists():
            assert target.stat().st_size==size
            continue
        temp=ROOT/f'{split}.gray128.part'
        with temp.open('wb') as f:f.truncate(size)
        with mp.get_context('fork').Pool(10) as pool:
            total=sum(pool.imap_unordered(draw,[(split,i,ptr[i],ptr[i+1]) for i in range(345)]))
        assert total==ptr[-1]
        temp.replace(target)
        print(split,total,size,round(time.time()-start,1),flush=True)
    (ROOT/'gray128.done').write_text('345')

