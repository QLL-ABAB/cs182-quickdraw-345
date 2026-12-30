"""Repeat the exact two-by-two design with two independent training seed sets.
Anchor all replicas on the same original point_wait predictions from align34."""
from study import align34 as a
from study.align34 import np,torch,sha,Path,read,write,views,unpack,subset,build,load,inputs,score,stop,time
D=Path('runs/stability34')
def run():
    torch.set_num_threads(2)
    start=time.time()
    val=views('val');ed=unpack('stress_val')
    q=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    i=q[:,:200].ravel();h=np.flatnonzero(~np.isin(val[0],np.r_[val[0][i],ed[0]]))
    assert len(h)==24150 and not np.intersect1d(val[0][i],ed[0]).size
    loc=np.arange(10350).reshape(345,30)[:,:20].ravel()
    stress=build(subset(ed,(loc[:,None]*9+np.arange(9)).ravel()))
    tr=build(subset(val,i));cal=build(subset(val,h))
    original=a.train
    if not (D/'plan.json').exists():
        write(dict(seed_offsets=[0,1000,2000],arms=list(a.ARMS),primary='pool_s_risk minus point_risk. Repeat without reselection. Same fixed clean anchor across every seed. Evaluate equal-weight paired differences averaged by original. Exploratory repeated test data.',parent=sha(a.D/'frozen.json')),D/'plan.json')
    for offset in (1000,2000):
        def seeded(x,y,m,seed):
            return original(x,y,m,seed+offset)
        a.train=seeded
        for arm in a.ARMS:
            f=D/(arm+str(offset)+'.pt')
            if f.exists():continue
            model,nets,qs=a.fit(arm,tr,stress,cal)
            tmp=f.with_suffix('.part');torch.save((model.state_dict(),[m.state_dict() for m in nets],qs),tmp);tmp.replace(f)
    a.train=original
    del tr,cal,stress
    ck={f.name:sha(f) for f in D.glob('*.pt')}
    assert len(ck)==8
    if not (D/'frozen.json').exists():write(dict(models=ck,seconds=time.time()-start),D/'frozen.json')
    assert read(D/'frozen.json')['models']==ck
    for name,path in [('clean',None),('third','recover32/new'),('second','check31/8')]:
        if path:
            with np.load('runs/'+path+'/replay.npz') as z:d=tuple(z[k] for k in ('ids','n','y','top','prob'))
        else:d=views('test')
        assert not np.intersect1d(d[0],val[0]).size
        r,x,l,ids=build(d)
        cache=dict(ids=ids,n=r.n,y=r.y)
        with np.load(a.D/(name+'.npz')) as z:
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['full_p'],l[r.end])
        for offset in (1000,2000):
            for arm in a.ARMS:
                model,nets,qs=load(D/(arm+str(offset)+'.pt'))
                _,s=score(inputs(x,arm),model,nets)
                idx=stop(r,s,qs[1])
                cache[arm+str(offset)+'_p']=l[idx].astype('int16')
                cache[arm+str(offset)+'_t']=(idx-r.start+1).astype('int16')
        tmp=D/(name+'.tmp.npz')
        np.savez_compressed(tmp,**cache);tmp.replace(D/(name+'.npz'))
        print(time.ctime(),name,'complete',flush=True)
    write(dict(seconds=time.time()-start,hashes={f.name:sha(f) for f in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    if not (D/'results.json').exists():run()
