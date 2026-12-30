"""Extract count-only per-class statistics. Only for use on completed drawings."""
from pathlib import Path
import numpy as np,hashlib,sys,time,json
D=Path('runs/finish46');D.mkdir(parents=True,exist_ok=True)
def extract(split):
    start=time.time();rows=[];ids=[];ys=[]
    for c in range(345):
        with np.load(f'fastdata/{split}/{c:03}.npz') as z:
            n=z['n'].astype(int);size=z['sizes'].astype(int)
            assert (n>0).all() and (size>0).all() and n.sum()==len(size)
            s=n.cumsum()-n;e=s+n-1
            pts=np.add.reduceat(size,s)
            rows.append(np.column_stack([n,pts,size[s],size[e],np.maximum.reduceat(size,s),np.add.reduceat((size<=2).astype(int),s)]))
            ids.append(z['ids']);ys.append(np.full(len(n),c,'int16'))
    a=np.vstack(rows)
    assert a.max()<=65535
    p=D/(split+'.npz')
    np.savez_compressed(p,ids=np.concatenate(ids),y=np.concatenate(ys),x=a.astype('uint16'))
    info=dict(seconds=time.time()-start,sha=hashlib.sha256(p.read_bytes()).hexdigest(),script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),p=p.name,rows=len(a))
    (D/(split+'.json')).write_text(json.dumps(info))
    print(split,info)
for key in sys.argv[1:]:extract(key)
