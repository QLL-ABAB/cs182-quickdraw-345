"""Is the picture-specific harm signal necessary? Conditional expectation controls.
Same features/optimizer/initialization, no cross-example information at inference."""
from study.joint42 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,network,score,calibrate
D=Path('runs/prior42');D.mkdir(exist_ok=True,parents=True)
P=Path('runs/joint42')
def load():
    f=read(P/'frozen.json')
    assert sha(P/'model.pt')==f['sha']
    state=torch.load(P/'model.pt',map_location='cpu',weights_only=True)
    return f,{k:state[k] for k in ('one','harm','shuffle')}
def decode(states,w):
    models={}
    for k,group in states.items():
        models[k]=[]
        for sd in group:
            v=network(w) if k=='one' else a.net(w,2)
            v.load_state_dict(sd);models[k].append(v.eval())
    return models
def train():
    f,states=load()
    j=np.arange(10350).reshape(345,30)[:,:20].ravel()
    r,x,l,ids=h.build(subset(stress('val'),(j[:,None]*9+np.arange(9)).ravel()))
    ref=decode(states,x.size(1))['one']
    old=stop(r,score(ref,x),f['meta']['reference'])[::9]
    good=l[old]==r.y[::9];limit=old-r.start[::9]+1
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];s=i-r.start[draw]+1
    wrong=l[i]!=r.y[draw]
    harm=wrong & good[draw//9] & (s<limit[draw//9])
    assert harm.sum()==f['meta']['harm'] and wrong.sum()==f['meta']['wrong']
    rates={}
    for key,g in [('constant',s*0),('time',s),('class',r.y[draw].astype(int)),('classTime',345*s+r.y[draw])]:
        count=np.bincount(g,weights=wrong)
        p=np.bincount(g,weights=harm)/np.maximum(1,count)
        target=wrong*p[g]
        assert abs(target.sum()-harm.sum())<1e-5
        if key in ('constant','time'):rates[key]=p[:10].tolist()
        labels=torch.tensor(np.column_stack((wrong,target)),dtype=torch.float32)
        states[key]=[a.train(x[i],labels,2,seed).state_dict() for seed in SEEDS]
        print('fit',key,flush=True)
    torch.save(states,D/'model.pt')
    return decode(states,x.size(1)),rates
@torch.inference_mode()
def scores(d,models,rates):
    r,x,l,ids=d
    z={'one':score(models['one'],x)}
    for name,group in models.items():
        if name=='one':continue
        pred=np.mean([torch.cat([v(chunk).sigmoid() for chunk in x.split(8192)]).numpy() for v in group],0)
        z[name]=(z['one']-pred[:,1])/2
        if name=='time':
            # Postmultiply the same generic error probability by a fixed time table.
            t=r.idx-np.repeat(r.start,r.n)+1
            table=np.asarray(rates['time']+[0.],dtype='f')
            z['lookup']=(z['one']-pred[:,0]*table[np.minimum(t,len(table)-1)])/2
    return z
def run(d,tag,z,params):
    r,x,l,ids=d
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'))
    stats={}
    for name,v in z.items():
        for variant,rule in params[name].items():
            key=variant+'_'+name
            j=h.replay(r,v,rule);t=j-r.start+1;ok=l[j]==r.y
            out[key+'_t']=t.astype('int16')
            stats[key]=dict(acc=float(ok.mean()),steps=float(t.mean()))
            if tag not in ('clean','calibration'):
                ok=ok.reshape(-1,9);t=t.reshape(-1,9)
                stats[key].update(plain=float(ok[:,0].mean()),edited=float(ok[:,1:].mean()),robust=int(ok.all(1).sum()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
            if variant=='global' and name in ('one','shuffle','harm'):
                with np.load(P/(tag+'.npz')) as old:
                    assert np.array_equal(t.ravel(),old[('one' if name=='one' else 'one_'+name)+'_t'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['global_time'],flush=True)
    return stats
def validate():
    start=time.time()
    assert not (D/'frozen.json').exists()
    models,rates=train()
    _,_,cal,va=b.parts()
    c,v=h.build(cal),h.build(va)
    sc,sv=scores(c,models,rates),scores(v,models,rates)
    rc,rv=c[0],v[0]
    tau=calibrate(rc,sc['one'],3)
    params={}
    for key in sc:
        q=calibrate(rc,sc[key],3)
        params[key]={'global':dict(time=[],default=float(q))}
        for mode,r,z,j in [('cost',rc,sc,np.arange(len(rc.n))),('shift',rv,sv,np.flatnonzero(np.arange(len(rv.n))%9!=0))]:
            t=stop(r,z['one'],tau)-r.start+1
            params[key][mode]=h.schedules(r,z[key],q,t,j)
    cs=run(c,'calibration',sc,params);vs=run(v,'validation',sv,params)
    eligible=[k for k in vs if k.startswith('global_') and vs[k]['steps']<=vs['global_one']['steps']+.03 and vs[k]['edited']>=vs['global_one']['edited']-.005 and cs[k]['acc']>=cs['global_one']['acc']-.0025]
    pick=max(eligible,key=lambda k:(vs[k]['robust'],cs[k]['acc']))
    write(dict(params=params,rates=rates,sha=sha(D/'model.pt'),width=c[1].size(1),validation=vs,calibration=cs,eligible=eligible,choice=pick,seconds=time.time()-start),D/'frozen.json')
    print('pick',pick,rates,flush=True)
def test():
    start=time.time();f=read(D/'frozen.json')
    assert not (D/'results.json').exists() and sha(D/'model.pt')==f['sha']
    models=decode(torch.load(D/'model.pt',map_location='cpu',weights_only=True),f['width'])
    stats={}
    for tag in ('clean','third','second','4','12'):
        raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
        d=h.build(raw);stats[tag]=run(d,tag,scores(d,models,f['rates']),f['params'])
    write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    validate() if '--val' in sys.argv else test()
