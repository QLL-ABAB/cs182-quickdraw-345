"""Can waiting repair the edited drawing at the original decision time?
All future/counterfactual views are offline targets, and never inputs."""
from study.rough45 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,score,calibrate,decode,K,origin,order44,prior
D=Path('runs/rescue46');D.mkdir(exist_ok=True,parents=True)
def training(models,raw):
    r,x,l,ids=h.build(raw)
    assert (ids.reshape(-1,9)==ids[::9,None]).all() and (r.n.reshape(-1,9)==r.n[::9,None]).all()
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];step=i-r.start[draw]+1;src=draw//9
    same=r.start[src*9]+step-1
    err=l[i]!=r.y[draw]
    ref=read(origin.P/'frozen.json')['meta']['risks']
    z=score(models['one'],x)
    meta=dict(width=x.size(1),count=len(i),targets={})
    nets={}
    for k in K:
        t=stop(r,z,ref[str(k)]['q'])[::9]
        hit=l[t]==r.y[::9];lim=t-r.start[::9]+1
        risk=err&hit[src]&(step<lim[src])
        assert risk.sum()==ref[str(k)]['positives']
        later=r.start[draw]+lim[src]-1
        assert np.all(later<=r.end[draw]) and (later[risk]>i[risk]).all()
        save=risk&(l[later]==r.y[draw])
        stuck=risk&~save
        key=same[risk]
        count=np.bincount(key);n=np.bincount(same[save],minlength=len(count))
        mixed=(n>0)&(n<count)
        mean=np.zeros_like(err,dtype='f');mean[risk]=n[key]/count[key]
        # Within a drawing and step, marginalize the identity of the changed version.
        assert np.allclose(mean.sum(),save.sum())
        meta['targets'][k]=dict(risk=int(risk.sum()),save=int(save.sum()),stuck=int(stuck.sum()),mixed=int(mixed.sum()),groups=int((count>0).sum()),different=int(mixed[key].sum()))
        print('stats',k,meta['targets'][k],flush=True)
        for name,target in [('rescue',save),('pooled',mean),('stuck',stuck)]:
            labels=torch.tensor(np.column_stack((err,target)),dtype=torch.float32)
            nets[name+str(k)]=[a.train(x[i],labels,2,seed) for seed in SEEDS]
            print('fitted',name,k,flush=True)
    torch.save({k:[v.state_dict() for v in group] for k,group in nets.items()},D/'model.pt')
    return nets,meta
@torch.inference_mode()
def evaluate(raw,tag,models,nets,meta,params=None):
    r,x,l,ids=h.build(raw)
    def head(group):
        return np.mean([torch.cat([v(chunk).sigmoid() for chunk in x.split(8192)]).numpy() for v in group],0)[:,1]
    fitq=params is None
    if fitq:params={}
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'));stats={}
    for k in K:
        base=score(models[origin.CORE[k]],x)
        counts=meta['targets'][str(k)] if str(k) in meta['targets'] else meta['targets'][k]
        alpha=counts['save']/counts['risk']
        risk=head(models[f'risk{k}'])
        p={key:head(nets[key+str(k)]) for key in ('rescue','pooled','stuck')}
        p.update(paired=risk,scaled=risk*alpha,reweight=p['rescue']/alpha,
                 combined=p['rescue']+p['stuck'],diff=risk+p['rescue']-p['pooled'])
        z={key:(base-val)/2 for key,val in p.items()}
        z['plain']=base
        if fitq:
            t=stop(r,z['paired'],calibrate(r,z['paired'],k))-r.start+1
        for name,s in z.items():
            key=f'{k}_{name}'
            if fitq:
                q=calibrate(r,s,k)
                params[key]=dict(time=[],default=float(q))
                params[key+'_pace']=h.schedules(r,s,q,t,np.arange(len(ids)),12)
            for lab in (key,key+'_pace'):
                j=h.replay(r,s,params[lab]);tm=j-r.start+1;ok=l[j]==r.y
                out[lab+'_t']=tm.astype('int16')
                stats[lab]=dict(acc=float(ok.mean()),steps=float(tm.mean()))
                if tag not in ('calibration','clean'):
                    ok=ok.reshape(-1,9);tm=tm.reshape(-1,9)
                    stats[lab].update(plain=float(ok[:,0].mean()),edited=float(ok[:,1:].mean()),spent=float(tm[:,1:].mean()),robust=int(ok.all(1).sum()),early=float((~ok[:,1:]&(tm[:,1:]<tm[:,:1])).any(1)[ok[:,0]].mean()))
    ref=order44.D if tag in ('iid','cluster') else origin.D
    with np.load(ref/(tag+'.npz')) as old:
        for k in K:
            for name in ('paired','plain'):assert np.array_equal(out[f'{k}_{name}_t'],old[f'{k}_{name}_t'])
        for name in ('ids','n','y','latest'):assert np.array_equal(out[name],old[name])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['3_rescue'],flush=True)
    return stats,params
def main():
    models=prior();start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        _,_,cal,va=b.parts()
        e=stress('val')
        j=np.arange(10350).reshape(345,30)
        sel=lambda t:(j[:,t].reshape(-1,1)*9+np.arange(9)).ravel()
        tr=sel(slice(None,20));v=sel(slice(20,None))
        assert np.array_equal(e[0][v],va[0]) and not np.intersect1d(e[0][tr],va[0]).size
        nets,meta=training(models,subset(e,tr))
        cs,params=evaluate(cal,'calibration',models,nets,meta)
        vs,_=evaluate(va,'validation',models,nets,meta,params)
        picks={};eligible={}
        for k in K:
            ref=f'{k}_paired';budget=np.minimum(cal[1],k).mean()
            allowed=[v for v in cs if v.startswith(str(k)+'_') and not v.endswith('_pace') and abs(cs[v]['steps']-budget)<.005 and cs[v]['acc']>=cs[ref]['acc']-.0025 and vs[v]['edited']>=vs[ref]['edited']-.0025 and vs[v]['spent']<=vs[ref]['spent']+.02]
            assert ref in allowed
            picks[k]=max(allowed,key=lambda v:(vs[v]['robust'],vs[v]['edited']))
            eligible[k]=allowed
        write(dict(choices=picks,eligible=eligible,params=params,calibration=cs,validation=vs,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='3_rescue versus 3_pooled, 3_scaled, 3_paired. Reference-time correction at fixed mean clean budget. Exploratory re-use of known stress groups.',script=sha(Path(__file__))),D/'frozen.json')
        print('locked',picks,flush=True)
    else:
        f=read(D/'frozen.json');assert f['script']==sha(Path(__file__)) and sha(D/'model.pt')==f['sha'] and not (D/'results.json').exists()
        nets={}
        for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            nets[k]=[]
            for sd in group:
                net=a.net(f['meta']['width'],2);net.load_state_dict(sd);nets[k].append(net.eval())
        stats={}
        for tag in ('clean','third','second','4','12','iid','cluster'):
            if tag=='clean':
                raw=m.clean('test')
            elif tag in ('iid','cluster'):
                if tag=='iid':
                    assert sha(order44.D/'both.npz')==read(order44.D/'ready.json')['sha']
                    with np.load(order44.D/'both.npz') as z:full=tuple(z[k] for k in ['ids','n','y','top','prob'])

                startpos=1 if tag=='iid' else 9
                index=(17*np.arange(10350)[:,None]+np.r_[0,np.arange(startpos,startpos+8)]).ravel()
                raw=subset(full,index)
            else:
                raw=stress(tag) if tag in ('third','second') else m.cache(tag)
            stats[tag]=evaluate(raw,tag,models,nets,f['meta'],f['params'])[0]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);main()

