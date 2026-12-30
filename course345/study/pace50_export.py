"""Recompute the frozen risk-aware stop score, checking every old decision."""
from study.pair48 import b,m,np,Path,read,sha,write,subset,stress,time,order44,D,torch,prior,origin,score,h,stop,calibrate
R=Path('runs/pace50');R.mkdir(exist_ok=True)
@torch.no_grad()
def cache(tag,raw):
    global q
    ids,n,y,c,p=raw
    ref=D/(tag+'.npz')
    assert sha(ref)==read(D/'results.json')['files'][ref.name]
    r,x,l,owner=h.build(raw)
    base=score(nets[origin.CORE[3]],x)
    risk=np.mean([torch.cat([v(c).sigmoid() for c in x.split(8192)]).numpy() for v in nets['risk3']],0)[:,1]
    z=(base-risk)/2
    if tag=='calibration':q=float(calibrate(r,z,3))
    with np.load(ref) as d:
        assert all(np.array_equal(d[k],v) for k,v in zip(['ids','n','y','old'],[ids,n,y,l]))
        assert np.array_equal(d['3_paired_t'],stop(r,z,q)-r.start+1)
    np.savez_compressed(R/(tag+'.npz'),score=z,q=q,sha=sha(ref))
    print(tag,len(z),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    start=time.time();nets=prior()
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
