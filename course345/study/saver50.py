"""Hold extra strokes fixed, learn where to save. Targets below use the
counterfactual continuation ONLY in fitting. Runtime score has no access to the
other version, total strokes, ground truth, pending cost or later probabilities."""
from spend49 import O,np,Path,read,put,digest,load,rules,B,stats
from benefit49 import split
import time,sys,json
D=O/'saver50'
ARMS=('paired','extra','uniform','stable','confidence','now','net','risk','shuffled')
def inputs(tag):
    d=load(tag);s,n,a,b,e,r=rules(d,3)
    j=np.flatnonzero(e)
    with np.load(D/(tag+'.npz')) as z:
        assert str(z['sha'])==digest(O/'pair48'/(tag+'.npz')) and np.array_equal(j,z['j'])
        p=z['p'].astype('d');c=z['c']
    idx=s[j]+b[j]-1;guess=d['old'][idx]
    prev=np.maximum(s[j],idx-1)
    keep=(b[j]>1)&(d['old'][prev]==guess)
    # Probability mass supporting the current answer, per view and per expert.
    v=(p*(c==guess[:,None,None,None])).sum(3)
    conf=v[:,0]@np.array([.75,.25])
    x=np.column_stack([b[j],b[j]==1,b[j]==2,keep,conf,conf*conf,v.reshape(len(j),4),
        p[:,:,:,:2].reshape(len(j),8),p.sum(3).reshape(len(j),4),
        (c[:,:,0,0]==c[:,:,1,0]),(c[:,:,:,0]==guess[:,None,None]).reshape(len(j),4),
        np.abs(v[:,0,0]-v[:,0,1]),(b[j]>1)&(d['current'][prev]==guess)])
    u=np.minimum(n,a+r['disagree'])
    d.update(x=x,conf=conf,keep=keep,s=s,a=a,b=b,j=j,u2=u)
    return d
def fit(x,y):
    mu=x.mean(0);sd=x.std(0).clip(.03);xx=(x-mu)/sd
    w=np.linalg.solve(xx.T@xx+80*np.eye(x.shape[1]),xx.T@(y-y.mean(0)))/sd[:,None]
    return np.vstack([y.mean(0)-mu@w,w]).tolist()
def train(o,z):
    # 35 examples per class for clean training, 5 edited families per class.
    tr=split(o['y']);rng=np.random.default_rng(50011)
    idx=np.stack([rng.permutation(10) for k in range(345)])<5
    valtr=np.repeat(idx.ravel(),9)
    assert (z['y'].reshape(345,-1)==np.arange(345)[:,None]).all()
    assert not np.intersect1d(o['ids'],z['ids']).size
    def outcomes(d):
        s,b,u=d['s'],d['b'],d['u2']
        return d['old'][s+b-1]==d['y'],d['old'][s+u-1]==d['y']
    now,later=outcomes(o);j=o['j'];m=tr[j]
    y=np.column_stack([1.-now,later*1.-now,o['u2']-o['b']])
    clean=fit(o['x'][m],y[j[m]])
    now,later=outcomes(z);j=z['j'];m=valtr[j]&(j%9!=0)
    ref=np.arange(len(now))//9*9
    t=z['u2'][ref];ok=later[ref]
    bad0=ok&(~now)&(z['b']<t);bad1=ok&(~later)&(z['u2']<t)
    y=(bad0*1.-bad1)[j[m]]
    p=z['b'][j[m]];shuffle=y.copy()
    for step in np.unique(p):
        slots=p==step;shuffle[slots]=rng.permutation(y[slots])
    risk=fit(z['x'][m],np.column_stack([y,shuffle]))
    return dict(clean=clean,risk=risk,n_clean=int(tr[o['j']].sum()),n_edit=int(m.sum()),risk_hist=np.bincount(y.astype(int)+1,minlength=3).tolist()),~tr,~valtr
def ranking(d,models):
    z=np.column_stack([np.ones(len(d['x'])),d['x']])
    wrong,loss,spend=(z@models['clean']).T
    risk,fake=(z@models['risk']).T
    cost=spend.clip(1,4)
    return dict(uniform=np.zeros(len(wrong)),stable=1.-d['keep'],confidence=-d['conf'],
        now=wrong,net=loss/cost,risk=(loss+.5*risk)/cost,shuffled=(loss+.5*fake)/cost)
def scores(d,models):
    j=d['j'];coin=d['u'][j,0].astype('d')
    return {key:value[:,None]+coin*(.999 if key in ('uniform','stable') else 1.e-8) for key,value in ranking(d,models).items()}
def calibrate(d,m,models):
    # On the held clean split only, match mean strokes, including random repeats.
    j=d['j'];use=m[j];u=d['u2'];goal=int((u-d['a'])[m].sum())*B;params={}
    changes=np.repeat((u-d['b'])[j[use]],B)
    assert 0<goal<changes.sum()
    for name,s in scores(d,models).items():
        val=s[use].ravel();o=val.argsort()
        threshold=val[o[np.searchsorted(changes[o].cumsum(),goal)]]
        params[name]=float(threshold)
    return params
def replay(d,models,params):
    t={key:np.repeat(d[k][:,None],B,axis=1) for key,k in [('paired','a'),('extra','u2')]}
    j=d['j']
    for key,x in scores(d,models).items():
        z=t['extra'].copy()
        z[j]=np.where(x<=params[key],d['b'][j,None],z[j])
        t[key]=z
    return t
def verify(d,t,models,params):
    # Streaming decision check on every eligible row plus non-eligible controls.
    ids=np.unique(np.r_[d['j'],np.arange(0,len(d['n']),31)])
    for key,x in scores(d,models).items():
        save=np.zeros_like(t[key],bool);save[d['j']]=x<=params[key]
        assert np.all((t[key]>=1)&(t[key]<=d['n'][:,None]))
        ready=np.zeros((len(ids),B),int);ask=np.zeros_like(ready,bool)
        for step in range(1,int(d['n'][ids].max())+1):
            live=(ready==0)&(step<=d['n'][ids,None])
            if not live.any():break
            at=d['s'][ids]+np.minimum(step,d['n'][ids])-1
            want=d['old'][at]!=d['current'][at]
            paired=(d['a'][ids]==step)[:,None]
            ordinary=(d['b'][ids]==step)[:,None]
            submit=ask|(paired&~want[:,None])|(~paired&ordinary&save[ids])
            ready[live&submit]=step
            ask=live&paired&want[:,None]
        assert np.array_equal(np.where(ready,ready,d['n'][ids,None]),t[key][ids])
def evaluate(tag,d,m,models,params):
    assert np.all(m.reshape(-1,d['g'])==m[::d['g'],None])
    t=replay(d,models,params);verify(d,t,models,params)
    j=np.repeat(m,d['n'])
    sub=dict(y=d['y'][m],n=d['n'][m],old=d['old'][j],g=d['g'])
    result={key:stats(sub,u[m]) for key,u in t.items()}
    file=D/(tag+'_decisions.npz')
    np.savez_compressed(file,ids=d['ids'],hold=m,**{key:v.astype('int16') for key,v in t.items()})
    return dict(sha=digest(file),source=digest(D/(tag+'.npz')),stats=result)
def main():
    start=time.time()
    code={p:digest(Path(__file__).with_name(p+'.py')) for p in ['saver50','saver50_export','spend49','benefit49']}
    assert read(D/'export.json')['code']==code['saver50_export']
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        o=inputs('calibration');z=inputs('validation')
        models,m,h=train(o,z)
        params=calibrate(o,m,models)
        cal=evaluate('calibration',o,m,models,params);val=evaluate('validation',z,h,models,params)
        c=cal['stats'];v=val['stats']
        allowed=[k for k in ARMS if k not in ('extra','shuffled') and abs(c[k]['cost']-c['paired']['cost'])<.001 and c[k]['acc']>=c['paired']['acc']-.001 and v[k]['spent']<=v['paired']['spent']+.02 and v[k]['early']<=v['paired']['early']+.001]
        winner=max(allowed,key=lambda k:(v[k]['robust'],v[k]['edit']))
        put(D/'frozen.json',json.dumps(dict(models=models,params=params,calibration=cal,validation=val,code=code,winner=winner,allowed=allowed,seconds=time.time()-start,
         primary='3 stroke matched pace. Risk minus net, shuffled and uniform. Same continuation in all. Fourth panel diagnostic only.'),indent=2))
        print(winner,allowed,models['n_clean'],models['n_edit'],models['risk_hist'])
        for k in c:print(k,*[round(x,5) for x in (c[k]['acc'],c[k]['cost'],v[k]['robust'],v[k]['early'])])
    else:
        f=read(D/'frozen.json')
        assert f['code']==code and not (D/'results.json').exists()
        records={}
        for tag in ['clean','iid','cluster','second','third']:
            d=inputs(tag);h=np.ones(len(d['ids']),bool)
            records[tag]=evaluate(tag,d,h,f['models'],f['params'])
            print(tag,records[tag]['stats']['risk'],flush=True)
        put(D/'results.json',json.dumps(dict(code=code,frozen=digest(D/'frozen.json'),records=records,seconds=time.time()-start),indent=2))
if __name__=='__main__':main()
