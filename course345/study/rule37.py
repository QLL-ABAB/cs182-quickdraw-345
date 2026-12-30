"""Confidence and top-two margin baselines for fixed classifier, same budget as priority37."""
from study import horizon37 as h
from study.horizon37 import a,m,torch,np,Path,read,sha,write,subset,stop,stress,time
D=Path('runs/rule37');D.mkdir(exist_ok=True,parents=True)
def rules(raw,d):
    c,p=raw[3:];conf=[];gap=[]
    for i in range(0,len(c),4096):
        cats=c[i:i+4096];pr=p[i:i+4096].astype('f');row=np.arange(len(cats))[:,None]
        z=np.zeros((len(row),345),'f')
        z[row,cats[:,0]]=pr[:,0]*75
        z[row,cats[:,1]]+=pr[:,1]*25
        assert np.array_equal(z.argmax(1),d[2][i:i+len(cats)])
        best=np.partition(z,-2,axis=1)[:,-2:]/100
        conf.append(best[:,1]);gap.append(best[:,1]-best[:,0])
    return dict(conf=np.concatenate(conf),gap=np.concatenate(gap))
def evaluate(data,k,tag,heads,thresholds):
    r,x,l,ids=data;ss=heads
    n=r.n[::k]
    assert (r.n.reshape(-1,k)==n[:,None]).all() and (ids.reshape(-1,k)==ids[::k,None]).all()
    out=dict(y=r.y[::k],ids=ids[::k],n=n)
    for key,z in ss.items():
        j=stop(r,z,thresholds[key])
        out[key+'_t']=(j-r.start+1).reshape(-1,k).astype('int16')
        out[key+'_h']=(l[j]==r.y).reshape(-1,k)
    for t in (1,2,3,4):
        # First reveal at most t for each drawing. Ended drawings are excluded from the extra round.
        alive=np.flatnonzero(n>t)
        order=np.random.default_rng(3737+t).permutation(alive)
        row=r.fixed(t);after=r.fixed(t+1)
        out[f'h{t}']=(l[row]==r.y).reshape(-1,k)
        out[f'h{t+1}']=(l[after]==r.y).reshape(-1,k)
        for key,z in ss.items():
            cost=np.zeros((len(n),k),bool)
            sc=z[row].reshape(-1,k)
            for left in range(0,len(order),64):
                block=order[left:left+64];take=len(block)//2
                # One version per original in each replay. Same original permutation across versions.
                loc=np.argsort(sc[block],axis=0,kind='stable')[:take]
                cost[block[loc],np.arange(k)[None,:]]=True
            assert (cost.sum(0)==len(alive)//2).all()
            out[f'{key}_{t}']=cost
    np.savez_compressed(D/(tag+'.npz'),**out)
    return {key:float(np.where(out[key+'_2'],out['h3'],out['h2'])[:,1 if k>1 else 0:].mean()) for key in ss}

def run():
    start=time.time()
    v=m.clean('val');ed=stress('val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    cal=np.flatnonzero(~np.isin(v[0],np.r_[v[0][order.ravel()],ed[0]]))
    assert len(cal)==24150
    raw=subset(v,cal);d=h.build(raw)
    thresholds={k:a.calibrate(d[0],score,3) for k,score in rules(raw,d).items()}
    assert all(0<q<1 for q in thresholds.values())
    j=np.arange(10350).reshape(345,30)[:,20:].ravel()
    raw=subset(ed,(j[:,None]*9+np.arange(9)).ravel());d=h.build(raw)
    val=evaluate(d,9,'validation',rules(raw,d),thresholds)
    write(dict(primary='t=2, half remaining, wait minus confidence and margin',thresholds=thresholds,validation=val),D/'frozen.json')
    print('locked',thresholds,val,flush=True)
    out={}
    for name in ('clean','third','second'):
        raw=m.clean('test') if name=='clean' else stress(name)
        assert not np.intersect1d(raw[0],v[0]).size
        d=h.build(raw)
        out[name]=evaluate(d,1 if name=='clean' else 9,name,rules(raw,d),read(D/'frozen.json')['thresholds'])
        print(name,out[name],flush=True)
    write(dict(stats=out,files={p.name:sha(p) for p in D.glob('*.npz')},seconds=time.time()-start),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'results.json').exists():run()
