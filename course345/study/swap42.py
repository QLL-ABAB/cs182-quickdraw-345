"""Freeze the per-lift exit pattern of the shuffled risk head. Change who exits."""
from study.prior42 import Path,read,sha,write,torch,np,time,sys,h,b,decode,scores,m,stress
D=Path('runs/swap42');D.mkdir(exist_ok=True,parents=True)
R=Path('runs/prior42')
def setup():
    f=read(R/'frozen.json')
    assert sha(R/'model.pt')==f['sha']
    net=decode(torch.load(R/'model.pt',map_location='cpu',weights_only=True),f['width'])
    return net,f
def predict(raw,mods,f,tag,params=None):
    d=h.build(raw);r,x,l,ids=d
    v=scores(d,mods,f['rates'])
    z={'ref':v['shuffle'],'plain':v['one'],'real':v['harm'],'time':v['time'],'lookup':v['lookup'],'same':v['shuffle']}
    # For equal mixture subtract half of the mean of the two risk scores.
    z['mix']=(v['shuffle']+v['harm'])/2
    z['weak']=(v['harm']+v['one']/2)/1.5
    z['strong']=(3*v['harm']-v['one']/2)/2.5
    if params is None:
        idx=np.arange(len(ids))
        ref=f['params']['shuffle']['global']
        t=h.replay(r,z['ref'],ref)-r.start+1
        params={'ref':ref}
        for k,vv in z.items():
            if k=='ref':continue
            # Retain threshold matching at longer lengths too, with a fallback beyond lift 10.
            q=h.a.calibrate(r,vv,3)
            params[k]=h.schedules(r,vv,q,t,idx,10)
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'))
    stats={}
    for k,vv in z.items():
        j=h.replay(r,vv,params[k]);t=j-r.start+1
        ok=l[j]==r.y
        out[k+'_t']=t.astype('int16')
        stats[k]=dict(acc=float(ok.mean()),steps=float(t.mean()),exit_counts=np.bincount(t,minlength=12)[:11].tolist())
        if tag not in ('calibration','clean'):
            ok=ok.reshape(-1,9);t=t.reshape(-1,9)
            stats[k].update(robust=int(ok.all(1).sum()),edited=float(ok[:,1:].mean()),spent=float(t[:,1:].mean()),early=float((~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1)[ok[:,0]].mean()))
    with np.load(R/(tag+'.npz')) as ref:
        assert np.array_equal(ref['global_shuffle_t'],out['ref_t'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,stats['real'],flush=True)
    return params,stats
def main():
    start=time.time();mods,f=setup()
    if not (D/'model.pt').exists():(D/'model.pt').write_bytes((R/'model.pt').read_bytes())
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        _,_,c,v=b.parts()
        params,cs=predict(c,mods,f,'calibration')
        _,vs=predict(v,mods,f,'validation',params)
        candidates=[k for k in vs if vs[k]['spent']<=vs['ref']['spent']+.03 and vs[k]['edited']>=vs['ref']['edited']-.001 and cs[k]['acc']>=cs['ref']['acc']-.001 and abs(cs[k]['steps']-cs['ref']['steps'])<.004]
        choice=max(candidates,key=lambda k:(vs[k]['robust'],vs[k]['edited']))
        write(dict(params=params,validation=vs,calibration=cs,choice=choice,eligible=candidates,primary='real and plain vs ref, third and second, common early risk, all-nine, mean accuracy',sha=f['sha'],seconds=time.time()-start),D/'frozen.json')
        print(choice,candidates)
    else:
        fixed=read(D/'frozen.json')
        assert fixed['sha']==f['sha'] and not (D/'results.json').exists()
        stats={}
        for tag in ('clean','third','second','4','12'):
            raw=m.clean('test') if tag=='clean' else stress(tag) if tag in ('third','second') else m.cache(tag)
            stats[tag]=predict(raw,mods,f,tag,fixed['params'])[1]
        write(dict(stats=stats,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    main()
