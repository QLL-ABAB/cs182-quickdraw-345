"""Course-only, per-sketch stopping. Linear rule inspired by Mori et al. Uses elapsed strokes, never t/n.
Fit only on the separate 24,150 clean calibration drawings. Read test files only after lock.
"""
from sync39 import *
import time
D=O/'elapsed40';D.mkdir(exist_ok=True,parents=True)
LAMBDA=[0,.005,.01,.02,.04,.06,.08,.10,.125,.15,.2,.25,.3,.4,.5]
ALPHA=[0,.25,.5,.75,1]
NAMES={'gap':'前两名差','conf':'置信度','decay':'分差加笔数','linear':'三项线性','log':'三项对数','wait':'普通等待','risk':'风险等待','mix':'等待加线性','auto':'验证择优'}
def inputs(tag):
    with np.load(O/'budget39'/(tag+'.npz')) as q, np.load(O/'retain38'/(tag+'.npz')) as z:
        assert np.array_equal(q['ids'],z['ids'])
        d=dict(z);d.update(dict(q))
    n=d['n'];start=n.cumsum()-n;end=start+n-1
    d.update(start=start,end=end,idx=np.arange(n.sum()),step=np.arange(n.sum())-np.repeat(start,n))
    assert (n>=1).all() and np.isfinite(d['gap']).all()
    return d
def score(d,p):
    if p['family'] in ('wait','risk','gap','conf'):return d[p['family']]
    timepart=d['step'] if p['family']!='log' else np.log1p(d['step'])
    s=p['alpha']*d['conf']+(1-p['alpha'])*d['gap']+p['lam']*timepart
    if p['family']=='mix':s=(1-p['w'])*d['wait']+p['w']*s
    return s
def stop(d,v,q):
    hit=v>=q;hit[d['end']]=True
    return np.minimum.reduceat(np.where(hit,d['idx'],len(v)),d['start'])
def fit(d,p,k):
    v=score(d,p)
    # Matching expected cost is equivalent to matching the count of nonfinal rows
    # on which all scores through that row remain strictly below threshold.
    prefix=v.copy();nonfinal=np.ones(len(v),bool);nonfinal[d['end']]=False
    for dist in (1,2,4,8,16,32,64,128,256,512,1024):
        if dist>=d['n'].max():break
        ii=np.flatnonzero(d['step']>=dist)
        prefix[ii]=np.maximum(prefix[ii],prefix[ii-dist])
    assert d['n'].max()<=2048
    target=int(np.minimum(d['n'],k).sum()-len(d['n']))
    x=np.partition(prefix[nonfinal],(target-1,target))
    q=x[target];trial=[q]
    if q==x[target-1]:trial.append(np.nextafter(q,np.array(np.inf,dtype=x.dtype)))
    offers=[]
    for t in trial:
        i=stop(d,v,t)
        cost=int((i-d['start']).sum())
        assert cost==int((prefix[nonfinal]<t).sum())
        offers.append((abs(cost-target),dict(p,q=float(t),count=int((d['cross'][i]==d['y']).sum()),cost=cost+len(i))))
    return min(offers,key=lambda z:z[0])[1]
def calibrate():
    begin=time.time();d=inputs('calibration');assert len(d['n'])==24150
    plans={};grid={}
    for k in [2,3,5]:
        target=np.minimum(d['n'],k).sum()
        def best(items):
            eligible=[p for p in items if abs(p['cost']-target)<len(d['n'])*.005]
            return max(eligible,key=lambda p:(p['count'],-abs(p['cost']-target)))
        plain={key:fit(d,dict(family=key),k) for key in ('wait','risk','gap','conf')}
        runs=[fit(d,dict(family=fam,alpha=a,lam=l),k) for fam in ('linear','log') for a in ALPHA for l in LAMBDA]
        plain['decay']=best([x for x in runs if x['family']=='linear' and x['alpha']==0])
        for fam in ['linear','log']:plain[fam]=best([x for x in runs if x['family']==fam])
        top=plain['linear'];mixed=[fit(d,dict(family='mix',alpha=top['alpha'],lam=top['lam'],w=w),k) for w in (.025,.05,.1,.2,.35,.5,.75)]
        plain['mix']=best(mixed)
        choice=best(list(plain.values()))
        plans[str(k)]=dict(policies=plain,choice=next(key for key in plain if plain[key]==choice))
        grid[str(k)]=runs+mixed
        print(k,plans[str(k)]['choice'],top,plain['wait']['count'],flush=True)
    record=dict(plans=plans,grid=grid,seconds=time.time()-begin,
        main='k3 wait vs validation-fit linear; held-out 345-class originals, compare risk vs wait on self and swap clocks, third then second. No ratio t/n.',
        files={f:digest(O/f/'calibration.npz') for f in ('budget39','retain38')})
    put(D/'frozen.json',json.dumps(record,ensure_ascii=False,indent=2))
def test():
    f=read(D/'frozen.json');begin=time.time()
    V=inputs('calibration')['ids'];tested=set()
    for tag in ('calibration','validation','clean','third','second'):
        d=inputs(tag)
        if tag!='calibration':assert not np.intersect1d(V,d['ids']).size
        if tag in ('third','second'):
            assert tested.isdisjoint(d['ids']);tested.update(d['ids'])
        out=dict(ids=d['ids'])
        for k,plan in f['plans'].items():
            for name,p in plan['policies'].items():
                ix=stop(d,score(d,p),p['q'])
                if tag=='calibration':
                    assert p['cost']==int((ix-d['start']+1).sum()) and p['count']==int((d['cross'][ix]==d['y']).sum())
                out[k+'_'+name]=(ix-d['start']+1).astype('int16')
        np.savez_compressed(D/(tag+'.npz'),**out)
    put(D/'tested.json',json.dumps(dict(lock=digest(D/'frozen.json'),files={p.name:digest(p) for p in D.glob('*.npz')},seconds=time.time()-begin)))
if __name__=='__main__':
    if not (D/'frozen.json').exists():calibrate()
    if '--val' not in sys.argv:test()
