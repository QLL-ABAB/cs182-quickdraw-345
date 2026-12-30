"""Validation-fixed operation points for an offline comparison of the two frontiers.
Mixture values derived from aggregate costs are never deployed."""
from study import roll43 as p,clock41b as c,horizon37 as h
from study.roll43 import np,torch,Path,sys,sha,time,read,write,SEEDS,network,value,load,stop,K
D=Path('runs/curve43');D.mkdir(exist_ok=True,parents=True)
def budget(r,s,t):
    lo,hi=-1.01,1.01;best=(1e30,None)
    for j in range(30):
        q=(lo+hi)/2;mean=stop(r,s,q).mean()-r.start.mean()+1
        best=min(best,(abs(mean-t),q))
        if mean<t:lo=q
        else:hi=q
    assert best[0]<.005
    return dict(default=best[1],time=[])
def main():
    start=time.time();val='--val' in sys.argv;tag='cal' if val else 'test'
    if val:assert not (D/'frozen.json').exists()
    else:assert (D/'frozen.json').exists() and not (D/'results.json').exists()
    d=load(tag);ids,r,new,_,x=d
    old=read(c.D/'frozen.json');cfg=read(p.D/'frozen.json')
    assert sha(c.D/'model.pt')==old['sha'] and sha(p.D/'model.pt')==cfg['sha']
    models=p.reload_models()
    states=torch.load(c.D/'model.pt',map_location='cpu',weights_only=True)
    if val:
        torch.save(dict(previous=old['sha'],current=cfg['sha']),D/'model.pt')
    else:
        assert torch.load(D/'model.pt',map_location='cpu',weights_only=True)==dict(previous=old['sha'],current=cfg['sha'])
    params={} if val else read(D/'frozen.json')['params']
    out=dict(ids=ids,n=r.n,y=r.y,new=new)
    stats={}
    with np.load(c.D/(tag+'.npz')) as ref,np.load(p.D/(tag+'.npz')) as check:
        for k in K:
            a,b=old['choices'][str(k)],cfg['choices'][str(k)]
            target=np.minimum(r.n,k).mean()
            for seed in SEEDS:
                sd=states[a][seed];net=network(sd['0.weight'].size(1));net.load_state_dict(sd)
                A=c.scores(d,{a:{seed:net.eval()}},a,seed)
                if b=='ratio':B=-value(models['free'][seed],x)/(1+np.maximum(0,value(models['cost'][seed],x)))
                else:B=-value(models[b][seed],x)
                key=f'{k}_{seed}_'
                if val:
                    params[key+'old']=dict(default=old['settings'][f'{a}_{seed}_{k}'],time=[])
                    params[key+'new']=dict(default=cfg['settings'][f'{b}_{seed}_{k}'],time=[])
                    params[key+'tight']=budget(r,B,target-.01)
                    base=ref[f'{a}_{seed}_{k}']
                    params[key+'pace']=h.schedules(r,B,params[key+'new']['default'],base,np.arange(len(ids)),10)
                    for name,s in [('old',A),('new',B)]:
                        for side,delta in [('lo',-.04),('hi',.04)]:params[key+name+side]=budget(r,s,target+delta)
                for name in ('old','new','tight','pace','oldlo','oldhi','newlo','newhi'):
                    j=h.replay(r,A if name.startswith('old') else B,params[key+name])
                    t=j-r.start+1
                    if name=='old':assert np.array_equal(t,ref[f'{a}_{seed}_{k}'])
                    if name=='new':assert np.array_equal(t,check[f'{b}_{seed}_{k}'])
                    out[key+name]=t.astype('int16')
                    stats[key+name]=[int((new[j]==r.y).sum()),int(t.sum())]
    np.savez_compressed(D/(tag+'.npz'),**out)
    if val:
        write(dict(params=params,stats=stats,sha=sha(D/'model.pt'),seconds=time.time()-start,
          primary='fixed test predictions from validation operating points. Offline only, interpolate between nearest bracketing points at fixed-k average without labels. Also show deployable fixed price tighter by 0.01 and prior exit schedule.'),D/'frozen.json')
    else:
        write(dict(stats=stats,seconds=time.time()-start,files={q.name:sha(q) for q in D.glob('*.npz')}),D/'results.json')
    print(tag,'finished',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);main()
