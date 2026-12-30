"""Forecast premature errors from the visible first stroke. Geometry is computed
on the current version alone, never by comparing to an unedited reference."""
from study.price44 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,score,calibrate,decode,K
from study import proxy44 as origin,order44,stress29,unseen32,check31
D=Path('runs/rough45');D.mkdir(exist_ok=True,parents=True)
ARMS=['zeros','size','rough','shuffle']
def first_features(lines):
    # No use of any points after the first pen lift.
    n=np.asarray([len(x) for x in lines])
    u=np.concatenate(lines).astype('f')
    e=n.cumsum()-1;s=e+1-n
    delta=np.diff(u,axis=0,prepend=u[:1]);delta[s]=0
    dist=np.linalg.norm(delta,axis=1)
    total=np.add.reduceat(dist,s);largest=np.maximum.reduceat(dist,s)
    span=np.maximum.reduceat(u,s)-np.minimum.reduceat(u,s)
    scale=np.maximum(1,span.max(1))
    path=np.linalg.norm(u[e]-u[s],axis=1)
    unit=delta/np.maximum(1e-5,dist[:,None])
    cos=(unit*np.roll(unit,1,axis=0)).sum(1).clip(-1,1)
    keep=(dist>0)&(np.roll(dist,1)>0)
    den=np.maximum(1,np.add.reduceat(keep.astype(int),s))
    sharp=(1-cos)*keep
    seg=np.roll(dist,1)
    err=(dist+seg-np.linalg.norm(delta+np.roll(delta,1,axis=0),axis=1))*keep
    return np.column_stack([np.log1p(n),np.log1p(total),np.log1p(scale),np.log1p(total/scale),
             path/np.maximum(total,1),largest/scale,np.add.reduceat(sharp,s)/den,
             np.maximum.reduceat(sharp,s),np.add.reduceat((keep&(cos<0)).astype(int),s)/den,
             np.add.reduceat(err,s)/np.maximum(1,total),np.maximum.reduceat(err,s)/scale]).astype('f')
def derive(stream,ids):
    pending=[];rows=[];out=[]
    for uid,y,x,s,_ in stream:
        rows.append(uid);pending.append(x[:s[0]])
        if len(pending)==4096:out.append(first_features(pending));pending=[]
    if pending:out.append(first_features(pending))
    assert np.array_equal(ids,rows)
    return np.concatenate(out)
def cleanfeat(split,ids):
    found={}
    for k in range(345):
        with np.load(f'fastdata/{split}/{k:03}.npz') as z:
            s=z['sizes'];n=z['n'];xy=z['xy']
            begin=np.r_[0,s.cumsum()]
            x=first_features([xy[begin[i]:begin[i+1]] for i in n.cumsum()-n])
            found.update(zip(z['ids'],x))
    return np.stack([found[k] for k in ids])
def prior():
    d=origin.D;f=read(d/'frozen.json');assert sha(d/'model.pt')==f['sha']
    return decode(torch.load(d/'model.pt',map_location='cpu',weights_only=True),read(origin.P/'frozen.json')['meta']['width'])
def expand(x,g,owner,kind):
    if kind=='zeros':g=np.zeros_like(g)
    if kind=='size':
        g=g.copy();g[:,3:]=0
    return torch.cat((x,torch.from_numpy(g[owner])),dim=1)
def training(models,raw,g):
    r,x,l,ids=h.build(raw)
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    draw=owner[i];step=i-r.start[draw]+1
    err=l[i]!=r.y[draw];targets=[err]
    ref=read(origin.P/'frozen.json')['meta']['risks']
    z=score(models['one'],x)
    for k in K:
        t=stop(r,z,ref[str(k)]['q'])[::9]
        hit=l[t]==r.y[::9];lim=t-r.start[::9]+1
        mask=err&hit[draw//9]&(step<lim[draw//9])
        assert mask.sum()==ref[str(k)]['positives']
        targets.append(mask)
    labels=torch.tensor(np.column_stack(targets),dtype=torch.float32)
    edited=np.arange(len(ids))%9!=0
    mu=g[edited].mean(0);sd=g[edited].std(0).clip(.05)
    g=((g-mu)/sd).clip(-5,5)
    nets={}
    for kind in ARMS:
        nets[kind]=[]
        for seed in SEEDS:
            v=g.copy()
            if kind=='shuffle':
                zz=g[edited].reshape(-1,8,g.shape[1])
                order=np.random.default_rng(4500+seed).random(zz.shape[:2]).argsort(1)
                v[edited]=np.take_along_axis(zz,order[:,:,None],axis=1).reshape(-1,g.shape[1])
            xx=expand(x[i],v,draw,kind)
            nets[kind].append(a.train(xx,labels,4,seed))
        print('trained',kind,flush=True)
    torch.save({k:[v.state_dict() for v in group] for k,group in nets.items()},D/'model.pt')
    return nets,dict(width=xx.size(1),mu=mu.tolist(),sd=sd.tolist())
@torch.inference_mode()
def evaluate(raw,g,tag,models,nets,meta,params=None):
    r,x,l,ids=h.build(raw)
    owner=np.repeat(np.arange(len(ids)),r.n)
    g=((g-np.array(meta['mu'],'f'))/np.array(meta['sd'],'f')).clip(-5,5)
    assert np.isfinite(g).all()
    if tag=='calibration':
        assert np.allclose(g[:128],((cleanfeat('val',ids[:128])-np.array(meta['mu'],'f'))/np.array(meta['sd'],'f')).clip(-5,5),atol=1e-5)
    def head(group,xx):
        return np.mean([torch.cat([v(chunk).sigmoid() for chunk in xx.split(8192)]).numpy() for v in group],0)
    p={kind:head(group,expand(x,g,owner,kind)) for kind,group in nets.items()}
    fitq=params is None
    if fitq:params={}
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'));stats={}
    for col,k in enumerate(K,1):
        base=score(models[origin.CORE[k]],x)
        z={key:(base-val[:,col])/2 for key,val in p.items()}
        z['paired']=(base-head(models[f'risk{k}'],x)[:,1])/2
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
    print(tag,stats['2_rough'],flush=True)
    return stats,params
def main():
    models=prior();start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        _,_,cal,va=b.parts()
        e=stress('val');feat=derive(stress29.samples('val'),e[0])
        j=np.arange(10350).reshape(345,30)
        sel=lambda t:(j[:,t].reshape(-1,1)*9+np.arange(9)).ravel()
        tr=sel(slice(None,20));v=sel(slice(20,None))
        assert np.array_equal(e[0][v],va[0]) and not np.intersect1d(e[0][tr],va[0]).size
        nets,meta=training(models,subset(e,tr),feat[tr])
        cs,params=evaluate(cal,cleanfeat('val',cal[0]),'calibration',models,nets,meta)
        vs,_=evaluate(va,feat[v],'validation',models,nets,meta,params)
        picks={};eligible={}
        for k in K:
            ref=f'{k}_paired';budget=np.minimum(cal[1],k).mean()
            allowed=[v for v in cs if v.startswith(str(k)+'_') and not v.endswith('_pace') and abs(cs[v]['steps']-budget)<.005 and cs[v]['acc']>=cs[ref]['acc']-.0025 and vs[v]['edited']>=vs[ref]['edited']-.0025 and vs[v]['spent']<=vs[ref]['spent']+.02]
            assert ref in allowed
            picks[k]=max(allowed,key=lambda v:(vs[v]['robust'],vs[v]['edited']))
            eligible[k]=allowed
        write(dict(choices=picks,eligible=eligible,params=params,calibration=cs,validation=vs,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='2_rough vs 2_shuffle and 2_zeros on both fourth-group arrangements; compare to old paired too; same calibration pace. No use of reference geometry at inference.'),D/'frozen.json')
        print('locked',picks,flush=True)
    else:
        f=read(D/'frozen.json');assert sha(D/'model.pt')==f['sha'] and not (D/'results.json').exists()
        nets={}
        for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            nets[k]=[]
            for sd in group:
                net=a.net(f['meta']['width'],4);net.load_state_dict(sd);nets[k].append(net.eval())
        stats={}
        for tag in ('clean','third','second','4','12','iid','cluster'):
            if tag=='clean':
                raw=m.clean('test');g=cleanfeat('test',raw[0])
            elif tag in ('iid','cluster'):
                if tag=='iid':
                    assert sha(order44.D/'both.npz')==read(order44.D/'ready.json')['sha']
                    with np.load(order44.D/'both.npz') as z:full=tuple(z[k] for k in ['ids','n','y','top','prob'])
                    allg=derive(order44.stream(),full[0])
                startpos=1 if tag=='iid' else 9
                index=(17*np.arange(10350)[:,None]+np.r_[0,np.arange(startpos,startpos+8)]).ravel()
                raw=subset(full,index);g=allg[index]
            else:
                raw=stress(tag) if tag in ('third','second') else m.cache(tag)
                stream=unseen32.samples('test',8) if tag=='third' else check31.samples('test',8 if tag=='second' else int(tag))
                g=derive(stream,raw[0])
            stats[tag]=evaluate(raw,g,tag,models,nets,f['meta'],f['params'])[0]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);main()
