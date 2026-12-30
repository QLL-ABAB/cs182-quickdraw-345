"""Prepare enhanced-coordinate evidence on CPU. Held-out amplitudes are 4 and 12.
The pending GPU queue uses 8. Use its BF16 cache for a separate matched-amplitude study."""
from pathlib import Path
import torch,numpy as np,time,json,hashlib,sys
from study import stress29,check31
from study.seq_fast import build_seq
from study.fast_eval import write
D=Path('runs/amp35');D.mkdir(exist_ok=True,parents=True)
MODEL=Path('runs/cons32/focus')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def points(stream):
    ids=[];n=[];y=[];points=[];sizes=[]
    for id_,label,x,s,m in stream:
        ids.append(id_);n.append(len(s));y.append(label);points.append(x);sizes.extend(s)
    xy=np.concatenate(points)
    e=np.cumsum(sizes)
    a=np.zeros((len(xy)+1,3),np.float32);a[:-1,:2]=xy;a[e-1,2]=1
    start=np.repeat(np.r_[0,e[:-1]][np.cumsum(n)-n],n)
    return np.asarray(ids),np.asarray(n),np.asarray(y),torch.from_numpy(a),start,e-start
@torch.inference_mode()
def predict(name):
    start=time.time()
    src=Path('runs/stroke29/stress_val') if name=='val' else Path('runs/check31')/name
    s=stress29.samples('val') if name=='val' else check31.samples('test',int(name))
    ids,n,y,pts,off,length=points(s)
    with np.load(src/'replay.npz') as z:
        for k,v in [('ids',ids),('n',n),('y',y)]:assert np.array_equal(v,z[k])
        c,p=z['top'],z['prob']
    assert sha(MODEL/'model.pt')==json.loads((MODEL/'frozen.json').read_text())['sha256']
    net=build_seq('transformer')
    net.load_state_dict(torch.load(MODEL/'model.pt',map_location='cpu',weights_only=True));net.eval()
    groups=np.searchsorted([8,16,24,32,40,48,56,64,80,96,128,160,192,256,384,512],length)
    count=0
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for g in np.unique(groups):
            pool=np.flatnonzero(groups==g)
            bs=min(384,max(1,12288//int(length[pool].max())))
            for i in range(0,len(pool),bs):
                idx=pool[i:i+bs]
                t=torch.from_numpy(length[idx]);j=torch.arange(int(t.max()))[None,:]
                data=pts[torch.where(j<t[:,None],torch.from_numpy(off[idx])[:,None]+j,len(pts)-1)]
                out=net(data,t).float()
                assert torch.isfinite(out).all()
                v,a=out.softmax(1).topk(5)
                c[idx,0]=a.numpy();p[idx,0]=v.numpy()
                count+=len(idx)
            print(time.ctime(),name,count,len(length),round(time.time()-start,1),flush=True)
    assert count==len(c)
    ix=np.arange(0,len(ids),9);row=(n.cumsum()-1)[ix]
    # Matched unedited prefixes compared against the GPU-produced clean cache.
    with np.load(MODEL/('val.npz' if name=='val' else 'test.npz')) as z:
        order=z['ids'].argsort()
        lookup=order[np.searchsorted(z['ids'][order],ids[ix])]
        assert np.array_equal(z['ids'][lookup],ids[ix])
        clean=np.repeat(row-n[ix]+1,n[ix])+np.arange(n[ix].sum())-np.repeat(n[ix].cumsum()-n[ix],n[ix])
        j=np.repeat((z['n'].cumsum()-z['n'])[lookup],n[ix])+np.arange(n[ix].sum())-np.repeat(n[ix].cumsum()-n[ix],n[ix])
        top=z['top'][j,0]
        agreement=(c[clean,0,0]==top).mean()
        print('CPU vs clean GPU',name,len(j),float(agreement),flush=True)
        assert agreement>.96
    tmp=D/(name+'.part.npz')
    np.savez(tmp,ids=ids,n=n,y=y,top=c,prob=p);tmp.replace(D/(name+'.npz'))
    write(dict(agreement=float(agreement),n=len(j),seconds=time.time()-start,sha256=sha(D/(name+'.npz')),model=sha(MODEL/'model.pt')),D/(name+'.json'))
if __name__=='__main__':
    torch.set_num_threads(3)
    for a in sys.argv[1:]:
        assert a in ('val','4','12')
        if a!='val':assert (D/'frozen.json').is_file()
        if not (D/(a+'.json')).exists():predict(a)
