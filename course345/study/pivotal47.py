"""Does a wait protect the last remaining mistake? Only other versions' offline
outcomes change the regression label. No sibling is available at inference."""
from study.rough45 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,score,calibrate,decode,K,origin,order44,prior
from study.look30 import network,fit
D=Path('runs/pivotal47');D.mkdir(exist_ok=True,parents=True)
def training(models,raw):
    r,x,l,ids=h.build(raw)
    assert (ids.reshape(-1,9)==ids[::9,None]).all() and (r.n.reshape(-1,9)==r.n[::9,None]).all()
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];step=i-r.start[draw]+1
    hit=l==np.repeat(r.y,r.n)
    ref=read(origin.P/'frozen.json')['meta']['risks']
    z=score(models['one'],x)
    meta=dict(width=x.size(1),count=len(i),targets={})
    nets={}
    for k in K:
        q=ref[str(k)]['q']
        j=stop(r,z,q)
        correct=hit[j].astype(int)
        # Consider changing this one decision, keeping all other versions fixed.
        other=correct.reshape(-1,9).sum(1)[draw//9]-correct[draw]
        assert (other>=0).all() and (other<=8).all()
        ready=z>=q;ready[r.end]=True
        later=np.minimum.accumulate(np.where(ready,r.idx,len(l))[::-1])[::-1][i+1]
        assert (later>i).all() and (later<=r.end[draw]).all()
        gain=hit[later].astype(int)-hit[i].astype(int)
        pivotal=other==8
        # Multiply by indicator for all siblings correct, exact difference of two conjunctions.
        assert np.array_equal(gain*pivotal,((other+hit[later])==9).astype(int)-((other+hit[i])==9).astype(int))
        group=(step*345+r.y[draw].astype(int))*3+gain+1
        left=np.argsort(group,kind='stable')
        meta['targets'][k]=dict(repair=int((gain>0).sum()),spoil=int((gain<0).sum()),critical=int(pivotal.sum()),
           saved=int((pivotal&(gain>0)).sum()),broken=int((pivotal&(gain<0)).sum()))
        print('targets',k,meta['targets'][k],flush=True)
        for name in ['average','critical','fake','fraction']:
            nets[name+str(k)]=[]
            for seed in SEEDS:
                src=np.random.default_rng(seed).permutation(len(i))
                right=src[np.argsort(group[src],kind='stable')]
                shuffled=pivotal.copy();shuffled[left]=pivotal[right]
                assert np.array_equal(group[left],group[right])
                weight=dict(average=1,critical=pivotal,fake=shuffled,fraction=other/8)[name]
                y=np.zeros(len(l),'f');y[i]=gain*weight
                nets[name+str(k)].append(fit(x,i,y,seed))
            print('fit',name,k,flush=True)
    torch.save({k:[v.state_dict() for v in group] for k,group in nets.items()},D/'model.pt')
    return nets,meta
@torch.inference_mode()
def evaluate(raw,tag,models,nets,meta,params=None):
    r,x,l,ids=h.build(raw)
    fitq=params is None
    if fitq:params={}
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'));stats={}
    for k in K:
        base=score(models[origin.CORE[k]],x)
        p=np.mean([torch.cat([v(chunk).sigmoid() for chunk in x.split(8192)]).numpy() for v in models[f'risk{k}']],0)[:,1]
        ref=base-p
        z={'plain':base,'paired':ref/2}
        vals={name:score(nets[name+str(k)],x) for name in ('average','critical','fake','fraction')}
        for name,v in vals.items():z[name]=(ref+v)/3
        z['residual']=(ref+vals['critical']-vals['fake'])/3
        z['hybrid']=(ref+.5*(vals['critical']+vals['average']))/3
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
    print(tag,stats['3_critical'],flush=True)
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
        write(dict(choices=picks,eligible=eligible,params=params,calibration=cs,validation=vs,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='3_critical vs 3_fake and 3_average on same edits. Compare paired, added losses, per-edit accuracy and all-nine. Known groups exploratory.',script=sha(Path(__file__))),D/'frozen.json')
        print('locked',picks,flush=True)
    else:
        f=read(D/'frozen.json');assert f['script']==sha(Path(__file__)) and sha(D/'model.pt')==f['sha'] and not (D/'results.json').exists()
        nets={}
        for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            nets[k]=[]
            for sd in group:
                net=network(f['meta']['width']);net.load_state_dict(sd);nets[k].append(net.eval())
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

