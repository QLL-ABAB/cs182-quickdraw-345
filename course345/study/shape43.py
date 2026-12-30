"""Geometry and stroke grouping statistics. No class metadata for feature extraction."""
from pathlib import Path
import sys,time,json,numpy as np,hashlib
D=Path('runs/shape43');D.mkdir(exist_ok=True,parents=True)
def features(x,size,n):
    assert len(x)==size.sum() and len(size)==n.sum() and (size>=1).all()
    se=size.cumsum();ss=se-size;last=n.cumsum()-1;first=last-n+1
    b=ss[first];e=se[last];u=x.astype('f')
    lo=np.minimum.reduceat(u,b,axis=0);hi=np.maximum.reduceat(u,b,axis=0)
    span=hi-lo
    scale=np.maximum(1,span.max(1))
    # Ignore pen-up transitions when measuring total ink.
    diff=np.diff(u,axis=0,prepend=u[:1]);diff[ss]=0
    lengths=np.linalg.norm(diff,axis=1)
    ink=np.add.reduceat(lengths,b)/scale
    per_stroke=np.add.reduceat(lengths,ss)
    dot=np.add.reduceat((per_stroke<=.03*np.repeat(scale,n)).astype(int),first)
    chord=np.linalg.norm(u[se-1]-u[ss],axis=1)
    closed=np.add.reduceat(((chord<=.17*per_stroke)&(per_stroke>.08*np.repeat(scale,n))).astype(int),first)
    ratio=np.log((span[:,0]+1)/(span[:,1]+1))
    longshare=np.maximum.reduceat(per_stroke,first)/np.maximum(1,scale*ink)
    pen=(u[ss]-np.repeat(lo,n,axis=0))/np.maximum(1,np.repeat(span,n,axis=0))
    tail=(u[se-1]-np.repeat(lo,n,axis=0))/np.maximum(1,np.repeat(span,n,axis=0))
    def grid(a):return np.minimum(3,(a*4).astype(int))@np.array([1,4])
    # Reverse stroke order only. The direction of drawing within a stroke is unchanged.
    out=np.column_stack([n,e-b,ink,dot,closed,ratio,longshare,grid(pen[first]),grid(tail[last]),grid(pen[last]),grid(tail[first])])
    assert np.isfinite(out).all()
    return out.astype('f')
def main():
    start=time.time();split=sys.argv[1]
    assert split in ('train','val','test')
    if split=='test':assert (D/'locked.json').exists()
    ids=[];x=[];y=[]
    for c in range(345):
        with np.load(f'fastdata/{split}/{c:03}.npz') as z:
            row=features(z['xy'],z['sizes'].astype(int),z['n'].astype(int))
            ids.append(z['ids']);x.append(row);y.extend([c]*len(row))
    dst=D/(split+'.npz')
    np.savez_compressed(dst,ids=np.concatenate(ids),x=np.concatenate(x),y=np.array(y,'int16'))
    info=dict(sha=hashlib.sha256(dst.read_bytes()).hexdigest(),n=len(y),seconds=time.time()-start)
    dst.with_suffix('.json').write_text(json.dumps(info))
    print(split,info,flush=True)
if __name__=='__main__':main()
