"""Which training cost and which clean reference make a useful risk label?
All waiting and risk heads operate only on visible two-view scores."""
from study.joint42 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,network,score,calibrate,fit,value
D=Path('runs/price44');D.mkdir(exist_ok=True,parents=True)
P=Path('runs/joint42')
K=(2,3,5)
BASES=('one','cheap','mid','dear')
def decode(states,w):
    models={}
    for k,group in states.items():
        models[k]=[]
        for sd in group:
            v=network(w) if k in BASES else a.net(w,2)
            v.load_state_dict(sd);models[k].append(v.eval())
    return models
def train(raw):
    f=read(P/'frozen.json')
    assert sha(P/'model.pt')==f['sha']
    states=torch.load(P/'model.pt',map_location='cpu',weights_only=True)
    r,x,l,ids=h.build(raw)
    nets=decode({'one':states['one'],'mid':states['future'],'risk3':states['harm'],'fake3':states['shuffle']},x.size(1))
    hit=(l==np.repeat(r.y,r.n)).astype('f')
    end=np.repeat(r.end,r.n);idx=np.flatnonzero(r.idx<end)
    delta=np.zeros_like(hit);delta[idx]=hit[idx+1]-hit[idx]
    folds=np.repeat(np.random.default_rng(4141).permutation(len(ids))%2,r.n)
    nets['cheap']=[];nets['dear']=[]
    for seed in SEEDS:
        held=np.zeros_like(hit)
        for j in (0,1):
            model=fit(x,idx[folds[idx]!=j],delta,seed+j)
            held[folds==j]=value(model,x[folds==j])
        for name,price in [('cheap',.025),('dear',.15)]:
            ready=held<=price;ready[r.end]=True
            q=np.minimum.accumulate(np.where(ready,r.idx,len(x))[::-1])[::-1][idx+1]
            assert (q<=end[idx]).all()
            y=np.zeros_like(hit);y[idx]=hit[q]-hit[idx]-price*(q-idx-1)
            nets[name].append(fit(x,idx,y,seed))
        print('waiting',seed,flush=True)
    z=score(nets['one'],x)
    thresholds={k:calibrate(r,z,k) for k in K}
    assert thresholds[3]==f['meta']['reference']
    j=np.arange(10350).reshape(345,30)[:,:20].ravel()
    r,x,l,ids=h.build(subset(stress('val'),(j[:,None]*9+np.arange(9)).ravel()))
    assert (ids.reshape(-1,9)==ids[::9,None]).all()
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];t=i-r.start[draw]+1
    err=l[i]!=r.y[draw]
    key=345*t+r.y[draw];w=np.flatnonzero(err);left=w[key[w].argsort(kind='stable')]
    s=score(nets['one'],x);stats={}
    for k in K:
        old=stop(r,s,thresholds[k])[::9];good=l[old]==r.y[::9]
        limit=old-r.start[::9]+1
        harm=err & good[draw//9] & (t<limit[draw//9])
        stats[k]=dict(positives=int(harm.sum()),correct=int(good.sum()),steps=float(limit.mean()),q=thresholds[k])
        print('target',k,stats[k],flush=True)
        if k==3:
            assert int(harm.sum())==f['meta']['harm']
            continue
        nets[f'risk{k}']=[];nets[f'fake{k}']=[]
        for seed in SEEDS:
            perm=np.random.default_rng(seed).permutation(w)
            right=perm[key[perm].argsort(kind='stable')]
            fake=harm.copy();fake[left]=harm[right]
            assert np.array_equal(key[left],key[right]) and not (fake&~err).any()
            for name,tg in [(f'risk{k}',harm),(f'fake{k}',fake)]:
                labels=torch.tensor(np.column_stack((err,tg)),dtype=torch.float32)
                nets[name].append(a.train(x[i],labels,2,seed))
    torch.save({k:[v.state_dict() for v in group] for k,group in nets.items()},D/'model.pt')
    return nets,dict(width=x.size(1),rows=len(i),errors=int(err.sum()),risks=stats)
@torch.inference_mode()
def scores(x,nets):
    z={}
    for k,group in nets.items():
        if k in BASES:z[k]=score(group,x)
        else:z[k]=np.mean([torch.cat([v(c)[:,1].sigmoid() for c in x.split(8192)]).numpy() for v in group],0)
    return z
def evaluate(raw,tag,nets,params=None):
    r,x,l,ids=h.build(raw)
    z=scores(x,nets);fitq=params is None
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'));stats={}
    if fitq:params={}
    for k in K:
        if fitq:
            ref=(z['one']-z['risk3'])/2
            base=stop(r,ref,calibrate(r,ref,k))-r.start+1
        for core in BASES:
            for risk in dict.fromkeys(['none','risk3',f'risk{k}',f'fake{k}']):
                v=z[core] if risk=='none' else (z[core]-z[risk])/2
                key=f'{k}_{core}_{risk}'
                if fitq:
                    q=calibrate(r,v,k)
                    params[key]=dict(time=[],default=float(q))
                    params[key+'_pace']=h.schedules(r,v,q,base,np.arange(len(ids)),12)
                for label in (key,key+'_pace'):
                    j=h.replay(r,v,params[label])
                    t=j-r.start+1;ok=l[j]==r.y
                    out[label+'_t']=t.astype('int16')
                    stats[label]=dict(acc=float(ok.mean()),steps=float(t.mean()))
                    if tag not in ('calibration','clean'):
                        ok=ok.reshape(-1,9);t=t.reshape(-1,9)
                        stats[label].update(plain=float(ok[:,0].mean()),edited=float(ok[:,1:].mean()),spent=float(t[:,1:].mean()),robust=int(ok.all(1).sum()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
    with np.load(P/(tag+'.npz')) as ref:
        for key,prior in [('3_one_none','one'),('3_one_risk3','one_harm'),('3_one_fake3','one_shuffle'),('3_mid_none','future'),('3_mid_risk3','future_harm')]:
            assert np.array_equal(ref[prior+'_t'],out[key+'_t'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['5_cheap_risk5'],flush=True)
    return stats,params
def main():
    start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        cl,_,cal,va=b.parts()
        nets,meta=train(cl)
        cs,params=evaluate(cal,'calibration',nets)
        vs,_=evaluate(va,'validation',nets,params)
        picks={};eligible={}
        for k in K:
            ref=f'{k}_one_risk3';budget=np.minimum(cal[1],k).mean()
            allowed=[v for v in cs if v.startswith(str(k)+'_') and not v.endswith('_pace') and abs(cs[v]['steps']-budget)<.005 and cs[v]['acc']>=cs[ref]['acc']-.0025 and vs[v]['edited']>=vs[ref]['edited']-.0025 and vs[v]['spent']<=vs[ref]['spent']+.02]
            assert ref in allowed
            picks[k]=max(allowed,key=lambda v:(vs[v]['robust'],vs[v]['edited']))
            eligible[k]=allowed
        write(dict(choices=picks,eligible=eligible,params=params,calibration=cs,validation=vs,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='5_cheap_risk5 vs 5_cheap_risk3 and fake5, 5_mid_risk5; replicate with paced exits. Clean costs calibrated; verify shifted cost and common-correct early failure.'),D/'frozen.json')
        print('frozen',picks,flush=True)
    else:
        f=read(D/'frozen.json');assert sha(D/'model.pt')==f['sha'] and not (D/'results.json').exists()
        nets=decode(torch.load(D/'model.pt',map_location='cpu',weights_only=True),f['meta']['width'])
        stats={}
        for tag in ('clean','third','second','4','12'):
            raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
            stats[tag]=evaluate(raw,tag,nets,f['params'])[0]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);main()
