"""Stop-only comparison on the two frozen experts. Learn a trajectory objective
and a separate risk of stopping earlier and wrong, on disjoint original IDs."""
from study import retain38 as b
from study.retain38 import a,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS
from study.look30 import fit,value,network
from study.wait29 import calibrate
from copy import deepcopy
D=Path('runs/joint42');D.mkdir(exist_ok=True,parents=True)
CORE=('one','extra','soft','future')
RISK=('shuffle','harm')
C=.075
def refine(net,r,x,hit,target,seed,soft):
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.03)
    groups=np.array_split(np.argsort(r.n),135)
    gen=np.random.default_rng(seed)
    for epoch in range(5):
        for bidx in gen.permutation(len(groups)):
            u=groups[bidx]
            if max(r.n[u])==1:continue
            t=np.arange(max(r.n[u]))[None,:]
            j=np.minimum(r.start[u,None]+t,r.end[u,None])
            live=torch.from_numpy(t<r.n[u,None]-1)
            score=net(x[j]).squeeze(-1)
            if soft:
                last=torch.from_numpy(t==r.n[u,None]-1)
                hazard=torch.where(live,((C-score)/.05).sigmoid(),last.float())
                p=hazard*torch.cat((torch.ones_like(score[:,:1]),(1-hazard[:,:-1]).cumprod(1)),1)
                assert torch.allclose(p.sum(1),torch.ones(len(u)),atol=2e-6)
                loss=(p*torch.tensor(1-hit[j]+C*t,dtype=torch.float32)).sum(1).mean()
            else:
                loss=(score[live]-torch.from_numpy(target[j])[live]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()
def score(nets,x):
    return -np.mean([value(net,x) for net in nets],axis=0)
def train(d,nd):
    r,x,l,ids=d
    hit=(l==np.repeat(r.y,r.n)).astype('f')
    idx=np.flatnonzero(r.idx<np.repeat(r.end,r.n))
    target=np.zeros_like(hit);target[idx]=hit[idx+1]-hit[idx]
    folds=np.repeat(np.random.default_rng(4141).permutation(len(ids))%2,r.n)
    models={k:[] for k in CORE+RISK}
    for seed in SEEDS:
        base=fit(x,idx,target,seed)
        models['one'].append(base)
        for name in ('extra','soft'):
            models[name].append(refine(deepcopy(base),r,x,hit,target,seed,name=='soft'))
        held=np.zeros_like(hit)
        for k in (0,1):
            f=fit(x,idx[folds[idx]!=k],target,seed+k)
            held[folds==k]=value(f,x[folds==k])
        ready=held<=C;ready[r.end]=True
        j=np.minimum.accumulate(np.where(ready,r.idx,len(x))[::-1])[::-1][idx+1]
        assert (j<=np.repeat(r.end,r.n)[idx]).all()
        reward=np.zeros_like(hit);reward[idx]=hit[j]-hit[idx]-C*(j-idx-1)
        models['future'].append(fit(x,idx,reward,seed))
        print('core',seed,flush=True)
    q=calibrate(r,score(models['one'],x),3)
    r,x,l,ids=nd
    assert (ids.reshape(-1,9)==ids[::9,None]).all()
    old=stop(r,score(models['one'],x),q)[::9]
    good=l[old]==r.y[::9];limit=old-r.start[::9]+1
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];s=i-r.start[draw]+1
    wrong=l[i]!=r.y[draw]
    harm=wrong & good[draw//9] & (s<limit[draw//9])
    key=s*345+r.y[draw]
    w=np.flatnonzero(wrong)
    lhs=w[key[w].argsort(kind='stable')]
    print('risk',len(i),wrong.sum(),harm.sum(),flush=True)
    for seed in SEEDS:
        perm=np.random.default_rng(seed).permutation(w)
        rhs=perm[key[perm].argsort(kind='stable')]
        assert np.array_equal(key[lhs],key[rhs])
        fake=harm.copy();fake[lhs]=harm[rhs]
        assert fake.sum()==harm.sum() and not (fake&~wrong).any()
        for name,y in zip(RISK,[fake,harm]):
            labels=torch.tensor(np.column_stack((wrong,y)),dtype=torch.float32)
            models[name].append(a.train(x[i],labels,2,seed))
    torch.save({k:[v.state_dict() for v in group] for k,group in models.items()},D/'model.pt')
    return models,dict(rows=len(i),wrong=int(wrong.sum()),harm=int(harm.sum()),reference=q,width=x.size(1))
@torch.inference_mode()
def scores(d,models):
    r,x,l,ids=d
    z={k:score(models[k],x) for k in CORE}
    for name in RISK:
        g=np.mean([torch.cat([net(chunk)[:,1].sigmoid() for chunk in x.split(8192)]).numpy() for net in models[name]],0)
        for k in CORE:z[k+'_'+name]=(z[k]-g)/2
    return z
def evaluate(d,tag,models,qs=None):
    r,x,l,ids=d
    z=scores(d,models)
    if qs is None:qs={k:calibrate(r,v,3) for k,v in z.items()}
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'))
    stats={}
    for k,v in z.items():
        j=stop(r,v,qs[k]);t=j-r.start+1;ok=l[j]==r.y
        out[k+'_t']=t.astype('int16')
        stats[k]=dict(acc=float(ok.mean()),steps=float(t.mean()))
        if tag in ('validation','second','third','4','12'):
            assert (ids.reshape(-1,9)==ids[::9,None]).all()
            ok=ok.reshape(-1,9);t=t.reshape(-1,9)
            stats[k].update(plain=float(ok[:,0].mean()),edited=float(ok[:,1:].mean()),robust=int(ok.all(1).sum()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
        if tag=='calibration':assert abs(t.mean()-np.minimum(3,r.n).mean())<.005
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['one'],flush=True)
    return stats,qs
def validate():
    start=time.time()
    assert not (D/'frozen.json').exists()
    cl,_,cal,va=b.parts()
    j=np.arange(10350).reshape(345,30)[:,:20].ravel()
    noisy=subset(stress('val'),(j[:,None]*9+np.arange(9)).ravel())
    assert len(np.unique(np.r_[cl[0],noisy[0],va[0],cal[0]]))==103500
    d=h.build(cal)
    n=cal[1][:1500];trim=np.minimum(n,np.arange(len(n))%4+1)
    sel=np.flatnonzero(np.arange(n.sum())-np.repeat(n.cumsum()-n,n)<np.repeat(trim,n))
    small=h.build((cal[0][:len(n)][::-1],trim,(cal[2][:len(n)]+4)%345,cal[3][sel],cal[4][sel]))
    assert torch.allclose(d[1][sel],small[1],atol=2e-5) and np.array_equal(d[2][sel],small[2])
    print('causal',len(sel),flush=True)
    models,meta=train(h.build(cl),h.build(noisy))
    cs,qs=evaluate(d,'calibration',models)
    vs,_=evaluate(h.build(va),'validation',models,qs)
    eligible=[k for k,v in vs.items() if v['steps']<=vs['one']['steps']+.03 and v['edited']>=vs['one']['edited']-.005 and cs[k]['acc']>=cs['one']['acc']-.0025]
    choice=max(eligible,key=lambda k:(vs[k]['robust'],cs[k]['acc']))
    core=max(CORE,key=lambda k:cs[k]['acc'])
    write(dict(meta=meta,sha=sha(D/'model.pt'),thresholds=qs,calibration=cs,validation=vs,eligible=eligible,core=core,choice=choice,seconds=time.time()-start),D/'frozen.json')
    print('frozen',core,choice,flush=True)
def test():
    start=time.time();f=read(D/'frozen.json')
    assert not (D/'results.json').exists() and sha(D/'model.pt')==f['sha']
    models={}
    for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        models[k]=[]
        for sd in group:
            w=f['meta']['width']
            v=network(w) if k in CORE else a.net(w,2)
            v.load_state_dict(sd);models[k].append(v.eval())
    stats={}
    for tag in ('clean','third','second','4','12'):
        raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
        stats[tag]=evaluate(h.build(raw),tag,models,f['thresholds'])[0]
    write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    validate() if '--val' in sys.argv else test()
