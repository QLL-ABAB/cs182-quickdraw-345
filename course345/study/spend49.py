"""Allocate one more stroke using visible disagreements. A standard waiting rule
can pay for it by submitting early when the ordinary wait and all readouts agree.
A terminal request simply returns the current answer, no full-only expert."""
from audit32 import O,np,Path,read,digest,put
import time,json,sys
P=O/'pair48';D=O/'spend49';D.mkdir(exist_ok=True,parents=True)
K=(2,3,5);M=('disagree','opposition','history','flip');B=16
def load(tag):
    path=P/(tag+'.npz')
    assert digest(path)==read(P/'results.json')['files'][path.name]
    d=dict(np.load(path))
    d['g']=1 if tag in ('calibration','clean') else 9
    assert np.all(d['ids'].reshape(-1,d['g'])==d['ids'][::d['g'],None])
    # A shared random draw across paired versions, unrelated to labels or stroke count.
    u=np.random.default_rng(490700+(tag in ('calibration','validation'))).random((len(d['ids'])//d['g'],2,B),dtype='f')
    d['u']=np.repeat(u,d['g'],axis=0)
    return d
def rules(d,k):
    n=d['n'].astype('i');a=d[f'{k}_paired_t'].astype('i');b=d[f'{k}_plain_t'].astype('i')
    s=n.cumsum()-n;i=s+a-1;j=s+b-1
    c=d['old'];x=d['current'];v=d['same'];w=d['prior']
    early=(b<a)&(c[j]==x[j])&(c[j]==v[j])&(c[j]==w[j])
    prev=np.maximum(s,i-1)
    opp=(x[i]!=c[i])&(x[i]==v[i])&(x[i]==w[i])
    triggers=dict(disagree=c[i]!=x[i],opposition=opp,history=c[i]!=v[i],flip=(c[i]!=c[prev])&(x[i]==c[prev]))
    return s,n,a,b,early,triggers
def freeze(d,k):
    s,n,a,b,early,r=rules(d,k);extra=(n>a)
    u=d['u'][:,0]
    params={}
    for tag,flag in r.items():
        delay=extra&flag
        # Before any saving, estimate per-stroke delay probabilities for the random comparator.
        group=a.clip(max=10)
        num=np.bincount(group,weights=delay,minlength=11);den=np.bincount(group,weights=extra,minlength=11)
        probs=num/np.maximum(den,1)
        # Calibrate a single funding probability jointly over seeds on original drawings.
        balance=a-b+delay.astype('i')
        changes=np.broadcast_to(balance[early,None],u[early].shape)
        v=u[early].ravel();order=v.argsort()
        target=int(delay.sum())*B
        assert changes.sum()>=target
        if target==0:q=0.
        else:q=float(np.nextafter(v[order[np.searchsorted(changes.ravel()[order].cumsum(),target)]],np.float32(np.inf)))
        params[tag]=dict(q=q,probs=probs.tolist(),delay=int(delay.sum()),early=int(early.sum()))
    return params
def replay(d,k,params):
    s,n,a,b,early,masks=rules(d,k)
    out={'paired':np.repeat(a[:,None],B,axis=1)}
    for tag,flag in masks.items():
        cfg=params[tag]
        use=early[:,None]&(d['u'][:,0]<cfg['q'])
        alternative=np.asarray(cfg['probs'])[a.clip(max=10)]
        for suffix,ask in [('',flag[:,None]),('_random',d['u'][:,1]<alternative[:,None]),('_unfunded',flag[:,None])]:
            later=np.minimum(n[:,None],a[:,None]+ask)
            t=np.where(use&(suffix!='_unfunded'),b[:,None],later)
            assert ((t>=1)&(t<=n[:,None])).all()
            out[tag+suffix]=t
    return out
def stream_check(d,k,cfg,out):
    # Only readiness at this lift and currently observed labels are exposed to the rule.
    # The for-else is exhaustion after the reader tried to keep going.
    s=d['n'].cumsum()-d['n']
    for i in range(0,len(s),89):
        for tag in M:
            for rep in range(2):
                prev=None;pending=False
                for t,idx in enumerate(range(s[i],s[i]+d['n'][i]),1):
                    c,x,v,w=[d[key][idx] for key in ('old','current','same','prior')]
                    if pending:break
                    if t==d[f'{k}_paired_t'][i]:
                        ask={'disagree':c!=x,'opposition':x!=c and x==v==w,'history':c!=v,
                             'flip':prev is not None and c!=prev and x==prev}[tag]
                        if not ask:break
                        pending=True
                    elif t==d[f'{k}_plain_t'][i] and c==x==v==w and d['u'][i,0,rep]<cfg[tag]['q']:break
                    prev=c
                assert t==out[tag][i,rep]
def stats(d,t):
    n=d['n'];s=n.cumsum()-n
    hit=d['old'][s[:,None]+t-1]==d['y'][:,None]
    a=dict(acc=float(hit.mean()),cost=float(t.mean()))
    if d['g']==9:
        y=hit.reshape(-1,9,B);v=t.reshape(-1,9,B)
        bad=(~y[:,1:]&(v[:,1:]<v[:,:1])).any(1)
        a.update(robust=float(y.all(1).mean()),early=float(bad[y[:,0]].mean()),edit=float(y[:,1:].mean()),spent=float(v[:,1:].mean()))
    return a
def evaluate(tag,params=None):
    d=load(tag);summary={};outputs={}
    if params is None:params={str(k):freeze(d,k) for k in K}
    for k in K:
        cfg=params[str(k)]
        t=replay(d,k,cfg)
        stream_check(d,k,cfg,t)
        summary[str(k)]={key:stats(d,u) for key,u in t.items()}
        for key,u in t.items():outputs[str(k)+'_'+key]=u.astype('int16')
    path=D/(tag+'.npz')
    np.savez_compressed(path,ids=d['ids'],**outputs)
    return dict(stats=summary,sha=digest(path)),params
def main():
    start=time.time();code=digest(Path(__file__))
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        cal,params=evaluate('calibration');val,_=evaluate('validation',params)
        winners={}
        for k in map(str,K):
            cs=cal['stats'][k];vs=val['stats'][k];baseline='paired'
            allowed=[v for v in (baseline,)+M if abs(cs[v]['cost']-cs[baseline]['cost'])<.001 and cs[v]['acc']>=cs[baseline]['acc']-.0025 and vs[v]['edit']>=vs[baseline]['edit']-.0025 and vs[v]['spent']<=vs[baseline]['spent']+.02]
            winners[k]=max(allowed,key=lambda a:(vs[a]['robust'],vs[a]['edit']))
        write=dict(code=code,params=params,winners=winners,calibration=cal,validation=val,seconds=time.time()-start,
          primary='3_disagree versus 3_disagree_random with identical funding and matched conditional delay frequency in calibration. Original causal answer only. Fourth block reused as exploratory.')
        put(D/'frozen.json',json.dumps(write,indent=2))
        print('frozen',winners,params['3']['disagree']['q'],vs[winners['5']])
    else:
        f=read(D/'frozen.json')
        assert f['code']==code and not (D/'results.json').exists()
        records={}
        for tag in ('clean','iid','cluster','second','third'):
            records[tag]=evaluate(tag,f['params'])[0]
            print('done',tag,records[tag]['stats']['3']['disagree'],flush=True)
        put(D/'results.json',json.dumps(dict(code=code,results=records,seconds=time.time()-start),indent=2))
if __name__=='__main__':main()