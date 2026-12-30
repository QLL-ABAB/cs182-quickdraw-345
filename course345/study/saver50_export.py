"""Cache the last two visible readouts for calibration and the fixed policy arms."""
from study.pair48 import b,m,np,Path,read,sha,write,subset,stress,time,order44,D,torch
R=Path('runs/saver50');R.mkdir(exist_ok=True)
def cache(tag,raw):
    ids,n,y,c,p=raw
    ref=D/(tag+'.npz')
    assert sha(ref)==read(D/'results.json')['files'][ref.name]
    with np.load(ref) as d:
        assert all(np.array_equal(d[k],v) for k,v in zip(['ids','n','y'],[ids,n,y]))
        t=d['3_plain_t'].astype(int)
        i=n.cumsum()-n+t-1
        valid=(t<d['3_paired_t'])
        for key in ['current','same','prior']:valid&=d['old'][i]==d[key][i]
        j=np.flatnonzero(valid)
        q=np.stack([i[j],i[j]-(t[j]>1)],1)
        assert c.shape[1:]==(2,5)
        np.savez_compressed(R/(tag+'.npz'),j=j,c=c[q],p=p[q],sha=sha(ref))
        print(tag,len(j),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    start=time.time()
    tr,ed,cal,va=b.parts()
    cache('calibration',cal);cache('validation',va)
    del tr,ed,cal,va
    cache('clean',m.clean('test'))
    for tag in ['second','third']:cache(tag,stress(tag))
    path=order44.D/'both.npz';assert sha(path)==read(order44.D/'ready.json')['sha']
    with np.load(path) as z:full=tuple(z[k] for k in ('ids','n','y','top','prob'))
    for tag,startpos in [('iid',1),('cluster',9)]:
        raw=subset(full,(17*np.arange(10350)[:,None]+np.r_[0,np.arange(startpos,startpos+8)]).ravel())
        cache(tag,raw)
    write(dict(code=sha(Path(__file__)),seconds=time.time()-start),R/'export.json')
