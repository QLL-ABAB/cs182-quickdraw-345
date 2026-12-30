"""Cross-fitted stopping policy improvement at three stroke prices. No new votes."""
from study import clock41b as c
from study.clock41b import np,torch,Path,sys,sha,time,read,write,SEEDS,network,fit,value,load,v,calibrate,stop
D=Path('runs/roll43');D.mkdir(exist_ok=True,parents=True)
R=Path('runs/clock41b')
K=(2,3,5)
ARMS=('both','future','cheap','dear','iter','mean','unit','ratio','free','two')
def training(data):
    ids,r,new,_,x=data
    h=(new==np.repeat(r.y,r.n)).astype('f')
    end=np.repeat(r.end,r.n)
    idx=r.idx[r.idx<end]
    fold=np.random.default_rng(4141).permutation(len(ids))%2
    assert not np.intersect1d(ids[fold==0],ids[fold==1]).size
    folds=np.repeat(fold,r.n)
    delta=np.zeros_like(h);delta[idx]=h[idx+1]-h[idx]
    def rollout(z,price):
        ready=z<=price;ready[r.end]=True
        j=np.minimum.accumulate(np.where(ready,r.idx,len(h))[::-1])[::-1][idx+1]
        assert (j>idx).all() and (j<=end[idx]).all()
        return h[j]-h[idx],j-idx
    def array(v):
        tmp=np.zeros_like(h);tmp[idx]=v;return tmp
    models={name:{} for name in ARMS if name!='ratio'};models['cost']={}
    for seed in SEEDS:
        held=np.zeros_like(h);second=held.copy()
        for f in (0,1):
            train=idx[folds[idx]!=f]
            base=fit(x,train,delta,seed+f)
            u=value(base,x)
            held[folds==f]=u[folds==f]
            # Inner update only uses outcomes from the training half.
            g,t=rollout(u,.075)
            updated=fit(x,train,array(g-.075*(t-1)),seed+f)
            second[folds==f]=value(updated,x[folds==f])
        gain,spent=rollout(held,.075)
        g2,t2=rollout(second,.075)
        targets=dict(both=delta,future=array(gain-.075*(spent-1)),iter=array(g2-.075*(t2-1)),
            free=array(gain),cost=array(spent-1),unit=array(gain/spent),
            two=array(h[np.minimum(idx+2,end[idx])]-h[idx]-.075*(end[idx]>idx+1)))
        for name,price in [('cheap',.025),('dear',.15)]:
            g,t=rollout(held,price);targets[name]=array(g-price*(t-1))
        targets['mean']=(targets['cheap']+targets['future']+targets['dear'])/3
        for key,label in targets.items():
            models[key][seed]=fit(x,idx,label,seed)
        print(seed,'rollout mean steps',float(spent.mean()),float(t2.mean()),flush=True)
    return models
def evaluate(d,models,tag,params=None):
    ids,r,new,_,x=d
    out=dict(ids=ids,n=r.n,y=r.y,new=new)
    settings={};stats={}
    with np.load(R/(tag+'.npz')) as ref:
        for k,item in out.items():assert np.array_equal(ref[k],item)
        for seed in SEEDS:
            scores={k:-value(group[seed],x) for k,group in models.items()}
            scores['ratio']=scores['free']/(1+np.maximum(0,-scores['cost']))
            for arm in ARMS:
                s=scores[arm]
                for k in K:
                    key=f'{arm}_{seed}_{k}'
                    q=calibrate(r,s,k) if params is None else params[key]
                    j=stop(r,s,q);t=j-r.start+1
                    if params is None and abs(t.mean()-np.minimum(r.n,k).mean())>=.005:
                        print('mismatch',key,float(q),float(t.mean()),float(np.minimum(r.n,k).mean()),float(s.min()),float(s.max()),flush=True)
                    if arm in ('both','future'):assert np.array_equal(t,ref[key])
                    settings[key]=float(q)
                    out[key]=t.astype('int16')
                    stats[key]=[int((new[j]==r.y).sum()),int(t.sum())]
    np.savez_compressed(D/(tag+'.npz'),**out)
    return settings,stats
def reload_models():
    models={}
    for arm,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        models[arm]={}
        for seed,state in states.items():
            net=network(state['0.weight'].size(1));net.load_state_dict(state)
            models[arm][seed]=net.eval()
    return models
def main():
    start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        tr=load('train');cal=load('cal')
        assert not np.intersect1d(tr[0],cal[0]).size
        if '--diagnose' in sys.argv:
            evaluate(cal,reload_models(),'cal')
            return
        cached=(D/'model.pt').exists()
        if cached:models=reload_models()
        else:
            models=training(tr)
            torch.save({k:{seed:net.state_dict() for seed,net in group.items()} for k,group in models.items()},D/'model.pt')
        settings,stats=evaluate(cal,models,'cal')
        eligible={k:[a for a in ARMS if all(abs(stats[f'{a}_{s}_{k}'][1]/len(cal[0])-np.minimum(cal[1].n,k).mean())<.005 for s in SEEDS)] for k in K}
        choices={k:max(eligible[k],key=lambda a:sum(stats[f'{a}_{s}_{k}'][0] for s in SEEDS)) for k in K}
        write(dict(seeds=SEEDS,eligible=eligible,cached=cached,settings=settings,stats=stats,choices=choices,sha=sha(D/'model.pt'),seconds=time.time()-start,
            primary='K3 validation winner vs previous future; iter vs future; ratio vs unit. Three seeds averaged over same originals.'),D/'frozen.json')
        print('locked',choices,{a:sum(stats[f'{a}_{s}_3'][0] for s in SEEDS) for a in ARMS},flush=True)
    else:
        f=read(D/'frozen.json');assert f['sha']==sha(D/'model.pt') and not (D/'results.json').exists()
        models={}
        for arm,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            models[arm]={}
            for seed,state in states.items():
                net=network(state['0.weight'].size(1));net.load_state_dict(state)
                models[arm][seed]=net.eval()
        d=load('test')
        for tag in ('train','cal'):assert not np.intersect1d(d[0],v.cached(tag)[0]).size
        _,stats=evaluate(d,models,'test',f['settings'])
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
        print('done',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);main()
