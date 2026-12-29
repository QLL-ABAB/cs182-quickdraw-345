"""Prepare compact lists of original points, then rasterize only visible strokes."""
import argparse, gzip, hashlib, json, os, time, zipfile
from pathlib import Path
import multiprocessing as mp
import numpy as np

ARCHIVE=Path('data/raw/01-quickdraw-345.zip')
INDEX=Path('data/processed/split_ids.json')
ROOT=Path('fastdata')
SPLITS=('train','val','test')
def verify():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()=='8a4292644355b8b925274c5bba2486d9f808d30af3dfd635ce0786fd7f5d1f5d'
    assert hashlib.sha256(INDEX.read_bytes()).hexdigest()=='83a427df719da19293d8aecc36e5098ac53e8bc44d6fee2e3996670dfb992b41'

def points(job):
    i,name=job
    with zipfile.ZipFile(ARCHIVE) as z:
        raw=gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()
    records=[json.loads(line) for line in raw]
    assert len(records)==2000 and all(r['word']==name and r['recognized'] for r in records)
    for s in SPLITS:
        subset=sorted((r for r in records if group[str(r['key_id'])]==s),key=lambda r:str(r['key_id']))
        ids=[int(r['key_id']) for r in subset]
        assert len(set(ids))==(1400 if s=='train' else 300)
        n=[]; xy=[]; sizes=[]
        for r in subset:
            n.append(len(r['drawing']))
            for x,y in r['drawing']:
                assert len(x)==len(y)>0
                xy.extend(zip(x,y))
                sizes.append(len(x))
        a=np.asarray(xy,dtype=np.int32)
        assert a.min()>=0 and a.max()<=255 and min(n)>0
        np.savez(ROOT/s/f'{i:03}.npz',ids=np.int64(ids),xy=a.astype('uint8'),n=np.int32(n),sizes=np.int32(sizes))
    return i

def images(job):
    import cv2
    cv2.setNumThreads(1)
    i,side=job
    for s in SPLITS:
        f=ROOT/s/f'{i:03}.npz'
        target=f.with_suffix(f'.{side}.npy')
        if target.exists():continue
        with np.load(f) as z:
            xy=z['xy'].astype(np.float32); n=z['n']; b=np.r_[0,z['sizes'].cumsum()]
        images=np.empty((n.sum(),side,side,2),np.uint8)
        k=0
        for count in n:
            base=k
            for t in range(1,count+1):
                a=xy[b[base]:b[k+1]]
                low=a.min(0); high=a.max(0)
                pts=np.rint(((a-(low+high)*.5)*((side-8)/max(1.,float(max(high-low))))+(side-1)*.5)*16).astype('int32')
                canvas=images[k]; canvas.fill(0)
                for j in range(base,k+1):
                    part=pts[b[j]-b[base]:b[j+1]-b[base]]
                    if len(part)==1: part=np.repeat(part,2,0)
                    cv2.polylines(canvas,[part],False,(255,round(255*(j-base+1)/t)),2,cv2.LINE_AA,4)
                k+=1
        tmp=target.with_suffix('.partial.npy')
        np.save(tmp,images)
        tmp.replace(target)
    return i

def run():
    global group
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--side',type=int,default=64)
    args=parser.parse_args()
    verify()
    for s in SPLITS:(ROOT/s).mkdir(parents=True,exist_ok=True)
    names=zipfile.ZipFile(ARCHIVE).read('categories.txt').decode('utf-8-sig').splitlines()
    assert len(names)==len(set(names))==345
    group={i:s for s,ids in json.loads(INDEX.read_bytes()).items() for i in ids}
    assert len(group)==690000
    (ROOT/'labels.json').write_text(json.dumps(names))
    for tag,fn,jobs in [('points',points,list(enumerate(names))),('image'+str(args.side),images,[(i,args.side) for i in range(345)])]:
        done=ROOT/(tag+'.done')
        if done.exists():continue
        start=time.time()
        with mp.get_context('fork').Pool(args.workers) as pool:
            for count,_ in enumerate(pool.imap_unordered(fn,jobs),1):
                if count%25==0 or count in (1,345):print(tag,count,round(time.time()-start,2),flush=True)
        done.write_text('345')
if __name__=='__main__':run()

