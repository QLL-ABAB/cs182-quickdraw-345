"""Stress-test a focal-augmented coordinate classifier with guarded use of image votes.
Validation edits use 8. Locked evaluation amplitudes use 4 and 12 on the same originals."""
from study import align34 as a
from study.amp35_cache import D,MODEL,sha,write,time,torch,np,Path,json,sys
from study.wait29 import views,subset,policy
from study.align34 import inputs,score,stop,read
ARMS=('point','quarter','half','persist','reverse')
def clean(split):
    v=list(views(split))
    with np.load(MODEL/(split+'.npz')) as z:
        for key,item in zip(('ids','n','y'),v[:3]):assert np.array_equal(z[key],item)
        v[3][:,0],v[4][:,0]=z['top'],z['prob']
    return tuple(v)
def cache(tag):
    assert sha(D/(tag+'.npz'))==read(D/(tag+'.json'))['sha256']
    with np.load(D/(tag+'.npz')) as z:return tuple(z[k] for k in ('ids','n','y','top','prob'))
def make(d):
    ids,n,y,c,p=d
    r,x,half,_=a.build(d)
    prev=np.maximum(r.idx-1,np.repeat(r.start,r.n))
    image=c[:,1,0]
    # First lift has no previous evidence and falls back to quarter for both gates.
    seen=r.idx!=prev;steady=seen&(image==image[prev])
    quarter=[]
    for i in range(0,len(c),4096):
        cats=c[i:i+4096];pr=p[i:i+4096].astype('f');row=np.arange(len(cats))[:,None]
        z=np.zeros((len(row),345),'f')
        z[row,cats[:,0]]=pr[:,0]*75
        z[row,cats[:,1]]+=pr[:,1]*25
        quarter.append(z.argmax(1))
    quarter=np.concatenate(quarter)
    return r,x,dict(point=c[:,0,0],half=half,quarter=quarter,persist=np.where(steady,half,quarter),reverse=np.where(seen&~steady,half,quarter)),ids
def get(data,tag):return data[0],data[1],data[2][tag],data[3]
def infer(d,models):
    r,x,labels,ids=d
    out=dict(ids=ids,n=r.n,y=r.y)
    for tag,(m,nets,qs) in models.items():
        l=labels[tag]
        for v,w,q in zip(('wait','risk'),score(x,m,nets),qs):
            j=stop(r,w,q)
            out[tag+'_'+v+'_p']=l[j].astype('int16')
            out[tag+'_'+v+'_t']=(j-r.start+1).astype('int16')
        out[tag+'_full']=l[r.end].astype('int16')
        out[tag+'_fixed']=l[r.fixed(3)].astype('int16')
    return out
def assess(d,k):
    h0=(d['point_wait_p']==d['y'])[::k]
    t0=d['point_wait_t'][::k]
    metrics={}
    for key in ARMS:
        for pol in ('wait','risk'):
            tag=key+'_'+pol;h=(d[tag+'_p']==d['y']).reshape(-1,k);t=d[tag+'_t'].reshape(-1,k)
            rec=dict(clean=h[:,0].mean(),clean_t=t[:,0].mean())
            if k==9:
                early=(~h[:,1:]&(t[:,1:]<t0[:,None])).any(1)[h0]
                rec.update(robust=h.all(1).mean(),edit=h[:,1:].mean(),edit_t=t[:,1:].mean(),early=early.mean())
                rec['utility']=rec['clean']+rec['edit']+rec['robust']-rec['early']-.15*max(0.,rec['edit_t']-2.7)
            metrics[tag]={k:float(v) for k,v in rec.items()}
    return metrics
def train():
    start=time.time();v=clean('val');stress=cache('val')
    ix=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    ix=ix.ravel();h=np.flatnonzero(~np.isin(v[0],np.r_[v[0][ix],stress[0]]))
    assert len(h)==24150 and not np.intersect1d(stress[0],v[0][ix]).size
    def part(lo,hi):
        j=np.arange(10350).reshape(345,30)[:,lo:hi].ravel()
        return subset(stress,(9*j[:,None]+np.arange(9)).ravel())
    tr,cal,ed,sel=map(make,(subset(v,ix),subset(v,h),part(0,20),part(20,30)))
    assert not np.intersect1d(ed[3],sel[3]).size
    nets={}
    for arm in ARMS:
        f=D/(arm+'.pt')
        if not f.exists():
            m,group,qs=a.fit('pool_s',get(tr,arm),get(ed,arm),get(cal,arm))
            tmp=f.with_suffix('.part')
            torch.save((m.state_dict(),[n.state_dict() for n in group],qs),tmp);tmp.replace(f)
        nets[arm]=a.load(f)
    out=infer(sel,nets);val=assess(out,9)
    np.savez_compressed(D/'validation.npz',**out)
    selected=max([x+'_risk' for x in ARMS],key=lambda x:val[x]['utility'])
    write(dict(validation=val,selected=selected,sha256={k:sha(D/(k+'.pt')) for k in ARMS},seconds=time.time()-start,
        primary='At 12, persistence gate vs constant quarter, risk policy, fraction correct on all nine. Compare with 4 on identical originals. Reverse gate only a diagnostic. Same x, thresholds recalibrated per model.',seed=42),D/'frozen.json')
    print('locked',selected,val[selected],flush=True)
def test():
    f=read(D/'frozen.json');start=time.time()
    for key,h in f['sha256'].items():assert h==sha(D/(key+'.pt'))
    models={k:a.load(D/(k+'.pt')) for k in ARMS}
    val=views('val')[0];stats={}
    for key in ('clean','4','12'):
        d=clean('test') if key=='clean' else cache(key)
        assert not np.intersect1d(d[0],val).size
        if key=='4':ids=d[0]
        if key=='12':assert np.array_equal(d[0],ids)
        out=infer(make(d),models)
        stats[key]=assess(out,1 if key=='clean' else 9)
        np.savez_compressed(D/(key+'_decisions.npz'),**out)
        print(key,stats[key][f['selected']],flush=True)
    write(dict(metrics=stats,seconds=time.time()-start),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
