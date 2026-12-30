"""Learn only the subset of premature errors a delayed decision could fix.
Conditional shuffling preserves exact counts within (corrupted, class, lift, premature error)."""
from study.joint42 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,network,score,calibrate
D=Path('runs/rescue43');D.mkdir(exist_ok=True,parents=True)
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
    yy=r.y[draw].astype(int)
    j=np.minimum(r.end[draw],r.start[draw]+limit[draw//9]-1)
    assert (j[harm]>i[harm]).all()
    # Frozen stepwise policy on perturbed training records, after forcing one further step.
    ready=score(ref,x)>=f['meta']['reference'];ready[r.end]=True
    again=np.minimum.accumulate(np.where(ready,r.idx,len(l))[::-1])[::-1][i+1]
    assert (again<=r.end[draw]).all() and (again>i).all()
    hit=l==np.repeat(r.y,r.n)
    ysets={'next':harm&hit[i+1],'resume':harm&hit[again],'oldtime':harm&hit[j]}
    key=345*s+yy
    w=np.flatnonzero(harm);left=w[np.argsort(key[w],kind='stable')]
    meta=dict(eligible=len(w),counts={},changed={},width=x.size(1),split='train=6900x8, calibration=24150, validation=3450x9')
    xi=x[i]
    for k,y in ysets.items():
        meta['counts'][k]=int(y.sum())
        meta['changed'][k]=[]
        states[k]=[];states[k+'_shuf']=[]
        for seed in SEEDS:
            p=np.random.default_rng(4300+seed).permutation(w)
            right=p[np.argsort(key[p],kind='stable')]
            assert np.array_equal(key[left],key[right])
            fake=y.copy();fake[left]=y[right]
            assert fake.sum()==y.sum() and not (fake&~harm).any()
            meta['changed'][k].append(int((y!=fake).sum()))
            for name,tg in [(k,y),(k+'_shuf',fake)]:
                lab=torch.tensor(np.column_stack((wrong,tg)),dtype=torch.float32)
                states[name].append(a.train(xi,lab,2,seed).state_dict())
        print(k,meta,flush=True)
    torch.save(states,D/'model.pt')
    return decode(states,x.size(1)),meta
@torch.inference_mode()
def scores(d,models):
    r,x,l,ids=d
    z={'plain':score(models['one'],x)}
    for name,group in models.items():
        if name=='one':continue
        g=np.mean([torch.cat([net(chunk)[:,1].sigmoid() for chunk in x.split(8192)]).numpy() for net in group],0)
        z[name]=(z['plain']-g)/2
    return z
def predict(raw,models,tag,params=None):
    d=h.build(raw);r,x,l,ids=d
    z=scores(d,models)
    if params is None:
        # The reference schedule comes from the previous clean calibration data only.
        ref=read(Path('runs/prior42/frozen.json'))['params']['shuffle']['global']
        t=h.replay(r,z['shuffle'],ref)-r.start+1
        params={'shuffle':ref}
        for k,v in z.items():
            if k!='shuffle':params[k]=h.schedules(r,v,calibrate(r,v,3),t,np.arange(len(ids)),10)
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'))
    stats={}
    for k,v in z.items():
        j=h.replay(r,v,params[k]);t=j-r.start+1;ok=l[j]==r.y
        out[k+'_t']=t.astype('int16')
        stats[k]=dict(acc=float(ok.mean()),steps=float(t.mean()),exit_counts=np.bincount(t,minlength=12)[:11].tolist())
        if tag not in ('calibration','clean'):
            ok=ok.reshape(-1,9);t=t.reshape(-1,9)
            stats[k].update(robust=int(ok.all(1).sum()),edited=float(ok[:,1:].mean()),spent=float(t[:,1:].mean()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
    with np.load(Path('runs/swap42')/(tag+'.npz')) as ref:
        for k,rk in [('plain','plain'),('harm','real'),('shuffle','ref')]:
            assert np.array_equal(ref[rk+'_t'],out[k+'_t'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['resume'],flush=True)
    return params,stats
def main():
    start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        models,meta=train();_,_,c,va=b.parts()
        params,cs=predict(c,models,'calibration')
        _,vs=predict(va,models,'validation',params)
        # Primary outcome shared accuracy under all nine variants.
        eligible=[k for k in vs if vs[k]['spent']<=vs['harm']['spent']+.02 and vs[k]['edited']>=vs['harm']['edited']-.001 and cs[k]['acc']>=cs['harm']['acc']-.001 and abs(cs[k]['steps']-cs['harm']['steps'])<.004]
        pick=max(eligible,key=lambda k:(vs[k]['robust'],vs[k]['edited']))
        write(dict(params=params,meta=meta,validation=vs,calibration=cs,eligible=eligible,choice=pick,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='resume vs resume_shuf and harm, third + second groups, all nine, common-correct early failure, edited cost'),D/'frozen.json')
        print('frozen',pick,eligible,flush=True)
    else:
        f=read(D/'frozen.json')
        assert f['sha']==sha(D/'model.pt') and not (D/'results.json').exists()
        states=torch.load(D/'model.pt',map_location='cpu',weights_only=True)
        models=decode(states,f['meta']['width']);stats={}
        for tag in ('clean','third','second','4','12'):
            raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
            stats[tag]=predict(raw,models,tag,f['params'])[1]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    main()
