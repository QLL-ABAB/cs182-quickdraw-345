"""Adjust one causal threshold instead of a separate early-spending rule.
Compare at both the original and the extended calibration cost."""
from spend49 import O,np,Path,read,put,digest,load,time,json,sys
D=O/'pace50'
DELTAS={'paired':0.,'reverse':-.02,'light':.005,'mid':.02,'high':.08,'once':0.}
def get(tag):
    d=load(tag);d['s']=d['n'].cumsum()-d['n']
    with np.load(D/(tag+'.npz')) as z:
        assert str(z['sha'])==digest(O/'pair48'/(tag+'.npz'))
        d['z']=z['score'].astype('d');d['q']=float(z['q'])
    d['diff']=d['old']!=d['current']
    assert np.array_equal(run(d,'paired',d['q']),d['3_paired_t'])
    return d
def run(d,key,q):
    v=d['z']-DELTAS[key]*d['diff'];s=d['s']
    mask=v>=q;mask[s+d['n']-1]=True
    index=np.minimum.reduceat(np.where(mask,np.arange(len(v)),len(v)),s)
    t=index-s+1
    if key=='once':t=np.minimum(t+d['diff'][index],d['n'])
    return t
def fit(d):
    params={}
    for level,ref in [('same','paired'),('more','once')]:
        target=run(d,ref,d['q']).sum()
        for key in DELTAS:
            if key==ref:q=d['q']
            else:
                lo=-1.;hi=1.;best=(float('inf'),0)
                for _ in range(31):
                    q=(lo+hi)/2;got=run(d,key,q).sum()
                    best=min(best,(int(abs(target-got)),q))
                    if got<target:lo=q
                    else:hi=q
                q=best[1]
            params[level+'_'+key]=float(q)
            assert abs(run(d,key,q).sum()-target)<=4
    return params
def summarize(d,t):
    ok=d['old'][d['s']+t-1]==d['y']
    info=dict(acc=float(ok.mean()),cost=float(t.mean()))
    if d['g']==9:
        h=ok.reshape(-1,9);u=t.reshape(-1,9)
        info.update(robust=float(h.all(1).mean()),spent=float(u[:,1:].mean()),edit=float(h[:,1:].mean()),early=float((~h[:,1:]&(u[:,1:]<u[:,:1])).any(1)[h[:,0]].mean()))
    return info
def evaluate(tag,d,params):
    out={};stats={}
    for key,q in params.items():
        arm=key.split('_')[1]
        t=run(d,arm,q);out[key]=t.astype('int16');stats[key]=summarize(d,t)
        # Verify first crossing by scalar stream on a fixed subsample.
        for i in range(0,len(t),113):
            follow=False
            for step,j in enumerate(range(d['s'][i],d['s'][i]+d['n'][i]),1):
                if follow:break
                diff=d['old'][j]!=d['current'][j]
                if d['z'][j]-DELTAS[arm]*diff>=q:
                    if arm!='once' or not diff:break
                    follow=True
            assert step==t[i]
    path=D/(tag+'_t.npz')
    np.savez_compressed(path,ids=d['ids'],**out)
    return dict(sha=digest(path),source=digest(D/(tag+'.npz')),stats=stats)
def main():
    code={k:digest(Path(__file__).with_name(k+'.py')) for k in ['pace50','spend49','pace50_export']}
    assert code['pace50_export']==read(D/'export.json')['code']
    start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        d=get('calibration');params=fit(d)
        cal=evaluate('calibration',d,params);val=evaluate('validation',get('validation'),params)
        c=cal['stats'];v=val['stats'];choices={}
        for level in ['same','more']:
            ref=level+'_paired'
            eligible=[k for k in c if k.startswith(level+'_') and c[k]['acc']>=c[ref]['acc']-.001 and v[k]['spent']<=v[ref]['spent']+.02 and v[k]['early']<=v[ref]['early']+.001]
            choices[level]=max(eligible,key=lambda k:(v[k]['robust'],v[k]['edit'],c[k]['acc']))
        put(D/'frozen.json',json.dumps(dict(code=code,params=params,calibration=cal,validation=val,choices=choices,seconds=time.time()-start,
            primary='Same_once vs same_paired. More_once vs more_paired. Changes conditioned on competing current readout. Prior validation panels reused.'),indent=2))
        print(choices)
        for k in c:print(k,*[round(x,5) for x in [c[k]['acc'],c[k]['cost'],v[k]['robust'],v[k]['early']]])
    else:
        f=read(D/'frozen.json')
        assert f['code']==code and not (D/'results.json').exists()
        records={}
        for tag in ['clean','iid','cluster','second','third']:
            records[tag]=evaluate(tag,get(tag),f['params'])
            print(tag,records[tag]['stats'][f['choices']['same']],flush=True)
        put(D/'results.json',json.dumps(dict(code=code,frozen=digest(D/'frozen.json'),records=records,seconds=time.time()-start),indent=2))
if __name__=='__main__':main()
