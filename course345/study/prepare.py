"""Build per-class caches. Keep the test split sealed until freeze."""
import gzip, json, sys, time
from pathlib import Path
from multiprocessing import Pool
from zipfile import ZipFile
import numpy as np
from src.data.dataset import read_categories
from src.data.split import verify_archive, read_split_ids
from study.render import raster, jitter, SIDE

root = Path('outputs')
archive = Path('data/raw/01-quickdraw-345.zip')

def init():
    global lookup
    lookup = {k:s for s,ids in read_split_ids().items() for k in ids}

def prepare(args):
    i, name, mode = args
    rng = np.random.default_rng(993+i)
    with ZipFile(archive) as z:
        rows = [json.loads(line) for line in gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()]
    assert len(rows)==2000 and all(r['recognized'] and r['word']==name for r in rows)
    for s in (['train','val'] if mode=='fit' else ['train'] if mode=='aug' else ['test']):
        tag = 'aug' if mode=='aug' else s
        out = root/tag/f'{i:03}'
        if out.with_suffix('.npz').exists() and out.with_suffix('.npy').exists(): continue
        part = sorted((r for r in rows if lookup[str(r['key_id'])]==s), key=lambda r:str(r['key_id']))
        assert len(part)==(1400 if s=='train' else 300)
        ids = np.array([r['key_id'] for r in part],np.int64)
        n = np.array([len(r['drawing']) for r in part],np.int32)
        x = np.empty((n.sum(),1 if mode=='aug' else 2,SIDE,SIDE),np.uint8)
        j=0
        for r in part:
            d=[]
            for stroke in r['drawing']:
                d.append(np.array(stroke,np.float32).T)
                if mode=='aug':
                    x[j]=raster(jitter(d,rng,4))[:1]
                else:
                    x[j]=raster(d)
                j+=1
        tmp=out.with_suffix('.tmp.npy')
        np.save(tmp,x)
        tmp.replace(out.with_suffix('.npy'))
        np.savez(out,ids=ids,n=n)
    return i

def meta(s):
    ids, counts = [], []
    for i in range(345):
        with np.load(root/s/f'{i:03}.npz') as z:
            ids.append(z['ids'])
            counts.append(z['n'])
    n=np.concatenate(counts)
    return np.concatenate(ids),n,np.repeat(np.arange(345),len(n)//345),np.r_[0,n.cumsum()]

def images(s):
    return np.concatenate([np.load(root/s/f'{i:03}.npy',mmap_mode='r') for i in range(345)])

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','aug','test')
    if mode=='test':
        if '--frozen' not in sys.argv: raise RuntimeError('Test requires --frozen')
        from study.freeze import verify
        verify()
    verify_archive(archive)
    names=read_categories(archive)
    assert len(names)==345
    for s in ['train','val','aug','test']: (root/s).mkdir(exist_ok=True,parents=True)
    (root/'names.json').write_text(json.dumps(names))
    start=time.time()
    with Pool(7,initializer=init) as pool:
        for j,_ in enumerate(pool.imap_unordered(prepare,[(i,name,mode) for i,name in enumerate(names)])):
            if j%40==0: print(j+1, round(time.time()-start,2),flush=True)
    for s in (['train','val'] if mode=='fit' else [mode]):
        ids,n,y,b=meta(s)
        print(s,len(ids),n.sum(),n.mean(),n.max(),len(np.unique(ids)))
    print('DONE', mode)

