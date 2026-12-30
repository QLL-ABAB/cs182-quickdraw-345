"""At matched base policy and optimizer, do we need changed training inputs?
When training the clean comparison, the original substitutes for all eight edits."""
from study.price44 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,score,calibrate,decode,K
D=Path('runs/proxy44');D.mkdir(exist_ok=True,parents=True)
P=Path('runs/price44')
CORE={2:'mid',3:'dear',5:'cheap'}
def train():
    f=read(P/'frozen.json');assert sha(P/'model.pt')==f['sha']
    nets=decode(torch.load(P/'model.pt',map_location='cpu',weights_only=True),f['meta']['width'])
    ix=np.arange(10350).reshape(345,30)[:,:20].ravel()
    r,x,l,ids=h.build(subset(stress('val'),(ix[:,None]*9+np.arange(9)).ravel()))
    assert (r.n.reshape(-1,9)==r.n[::9,None]).all()
    own=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((own%9!=0)&(r.idx<r.end[own]))
    draw=own[i];t=i-r.start[draw]+1;src=draw//9
    at=r.start[9*src]+t-1
    assert np.array_equal(ids[draw],ids[9*src])
    wrong=l[i]!=r.y[draw];err=l[at]!=r.y[draw]
    v=score(nets['one'],x);meta={}
    for k in K:
        q=f['meta']['risks'][str(k)]['q']
        j=stop(r,v,q)[::9]
        good=l[j]==r.y[::9];budget=j-r.start[::9]+1
        available=good[src]&(t<budget[src])
        harm=available&wrong;clean=available&err
        assert int(harm.sum())==f['meta']['risks'][str(k)]['positives']
        assert np.array_equal(np.bincount(at)[np.unique(at)],np.full(len(np.unique(at)),8))
        labels=torch.tensor(np.column_stack((err,clean)),dtype=torch.float32)
        nets[f'clean{k}']=[a.train(x[at],labels,2,seed) for seed in SEEDS]
        # Estimate budget-specific opportunity among ALL clean, still-unfinished
        # drawings at each lift. Denominator and numerator both use 8 replicas.
        rate=np.bincount(t,weights=available)/np.maximum(np.bincount(t),1)
        meta[str(k)]=dict(rate=rate.tolist(),nonzero=int(clean.sum()),paired=int(harm.sum()))
        print('trained clean',k,int(clean.sum()),int(harm.sum()),flush=True)
    torch.save({k:[v.state_dict() for v in group] for k,group in nets.items()},D/'model.pt')
    return nets,meta
@torch.inference_mode()
def evaluate(raw,tag,nets,meta,params=None):
    r,x,l,ids=h.build(raw)
    pos=r.idx-np.repeat(r.start,r.n)+1
    def head(k):
        return np.mean([torch.cat([v(c).sigmoid() for c in x.split(8192)]).numpy() for v in nets[k]],0)
    def table(k):
        g=np.asarray(meta[str(k)]['rate']+[0],dtype='f')
        return g[np.minimum(pos,len(g)-1)]
    fitq=params is None
    if fitq:params={}
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'));stats={}
    prior=head('risk3')
    with np.load(P/(tag+'.npz')) as ref:
        for k in K:
            base=score(nets[CORE[k]],x)
            current=head(f'risk{k}');fake=head(f'fake{k}');clean=head(f'clean{k}')
            group={'paired':current[:,1],'fake':fake[:,1],'prior':prior[:,1],'clean':clean[:,1],
                  'plain':np.zeros(len(x),'f'),'cleanrate':clean[:,0]*table(k),'editrate':prior[:,0]*table(k),
                  'mass':prior[:,1]*float(meta[str(k)]['paired']/meta['3']['paired'])}
            if fitq:
                z=(base-current[:,1])/2
                target=stop(r,z,calibrate(r,z,k))-r.start+1
            for name,p in group.items():
                v=base if name=='plain' else (base-p)/2
                key=f'{k}_{name}'
                if fitq:
                    q=calibrate(r,v,k)
                    params[key]=dict(time=[],default=float(q))
                    params[key+'_pace']=h.schedules(r,v,q,target,np.arange(len(ids)),12)
                for lab in (key,key+'_pace'):
                    j=h.replay(r,v,params[lab]);t=j-r.start+1;ok=l[j]==r.y
                    out[lab+'_t']=t.astype('int16')
                    stats[lab]=dict(acc=float(ok.mean()),steps=float(t.mean()))
                    if tag not in ('calibration','clean'):
                        ok=ok.reshape(-1,9);t=t.reshape(-1,9)
                        stats[lab].update(plain=float(ok[:,0].mean()),edited=float(ok[:,1:].mean()),spent=float(t[:,1:].mean()),robust=int(ok.all(1).sum()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
                if name in ('paired','prior','fake','plain'):
                    field={'paired':f'risk{k}','fake':f'fake{k}','prior':'risk3','plain':'none'}[name]
                    assert np.array_equal(ref[f'{k}_{CORE[k]}_{field}_t'],out[key+'_t'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['5_clean'],flush=True)
    return stats,params
def main():
    start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        nets,meta=train();_,_,cal,va=b.parts()
        cs,params=evaluate(cal,'calibration',nets,meta)
        vs,_=evaluate(va,'validation',nets,meta,params)
        picks={};eligible={}
        for k in K:
            ref=f'{k}_paired';budget=np.minimum(cal[1],k).mean()
            allowed=[v for v in cs if v.startswith(str(k)+'_') and not v.endswith('_pace') and abs(cs[v]['steps']-budget)<.005 and cs[v]['acc']>=cs[ref]['acc']-.0025 and vs[v]['edited']>=vs[ref]['edited']-.0025 and vs[v]['spent']<=vs[ref]['spent']+.02]
            assert ref in allowed
            picks[k]=max(allowed,key=lambda v:(vs[v]['robust'],vs[v]['edited']))
            eligible[k]=allowed
        write(dict(choices=picks,eligible=eligible,params=params,calibration=cs,validation=vs,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='paired vs clean and global mass, k5 then other budgets, plus same exits. Same count of gradient steps.'),D/'frozen.json')
        print('frozen',picks,flush=True)
    else:
        f=read(D/'frozen.json');assert sha(D/'model.pt')==f['sha'] and not (D/'results.json').exists()
        nets=decode(torch.load(D/'model.pt',map_location='cpu',weights_only=True),read(P/'frozen.json')['meta']['width'])
        stats={}
        for tag in ('clean','third','second','4','12'):
            raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
            stats[tag]=evaluate(raw,tag,nets,f['meta'],f['params'])[0]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);main()
