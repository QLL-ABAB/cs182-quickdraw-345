"""Learn to score current candidates from two experts. Fixed stopping times.
Train on edits or on an exactly matched number of clean replays."""
from study.rough45 import b,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS,a,score,calibrate,decode,K,origin,order44,prior
from study.vote48 import pos,model,train,predict
D=Path('runs/pair48');D.mkdir(exist_ok=True,parents=True)
ARMS=['current','sorted','same','clean','prior']
def features(raw):
    ids,n,y,c,p=raw;step=pos(n);last=np.arange(len(step))-(step>0)
    rr=torch.empty((len(c),10),dtype=torch.int16);u=torch.zeros((len(c),10,2));v=torch.zeros_like(u)
    for lo in range(0,len(c),4096):
        sl=slice(lo,lo+4096);q=torch.from_numpy(c[sl]).long();s=torch.from_numpy(p[sl].astype('f'))
        total=torch.zeros((len(q),345)).scatter_add_(1,q.flatten(1),s.flatten(1))
        k=total.topk(10).indices;rr[sl]=k.short()
        for out,ix in [(u,sl),(v,last[sl])]:
            w=torch.zeros((len(q),2,345)).scatter_(2,torch.from_numpy(c[ix]).long(),torch.from_numpy(p[ix].astype('f')))
            out[sl]=w.gather(2,k[:,None].expand(-1,2,-1)).transpose(1,2)
    conf=torch.from_numpy(p[:,:,:2].astype('f')).flatten(1)
    context=torch.cat([torch.from_numpy(np.log1p(step+1).astype('f'))[:,None],conf],1)
    return rr,u,v,context
def build(feat,name):
    rr,u,v,ctx=feat
    a=u.sqrt();z=v.sqrt()
    delta={'current':torch.zeros_like(a),'sorted':a.sort(2).values-z.sort(2).values,'prior':z,'same':a-z,'clean':a-z}[name]
    x=torch.cat([a,u,torch.log1p(100*u),delta,ctx[:,None,:].expand(-1,10,-1)],2)
    return x,u.sum(2)>0
def fit(tr,ed):
    nets={};meta={}
    raw0=stress('val')
    choose=np.arange(10350).reshape(345,30)[:,:20].ravel()*9
    clean=subset(raw0,np.repeat(choose,8))
    assert all(np.array_equal(i,j) for i,j in zip(clean[:3],ed[:3]))
    for d,names in [(ed,['current','sorted','same','prior']),(clean,['clean'])]:
        raw=tuple(np.concatenate([x,y],0) for x,y in zip(tr,d))
        ids,n,y=raw[:3]
        feat=features(raw);r=feat[0]
        label=torch.from_numpy(np.repeat(y,n)).long()
        for name in names:
            x,valid=build(feat,name)
            good=(r.long()==label[:,None])&valid
            y0=torch.where(good.any(1),good.long().argmax(1),-1)
            nets[name]=[train(x,valid,y0,seed) for seed in SEEDS]
            meta[name]=dict(prefix=len(x),covered=int((y0>=0).sum()))
            print('fit',name,meta[name],flush=True)
    torch.save({k:[m.state_dict() for m in group] for k,group in nets.items()},D/'model.pt')
    return nets,meta
def evaluate(raw,tag,nets):
    ids,n,y=raw[:3];start=n.cumsum()-n
    r=order44.D if tag in ('iid','cluster') else origin.D
    out=dict(ids=ids,n=n,y=y)
    with np.load(r/(tag+'.npz')) as z:
        for k in out:assert np.array_equal(z[k],out[k])
        out['old']=z['latest']
        for k in K:
            for rule in ('plain','paired'):
                key=f'{k}_{rule}_t';out[key]=z[key]
    feat=features(raw)
    for name in ARMS:
        x,valid=build(feat,name)
        top,_=predict(x,valid,feat[0],nets[name])
        out[name]=top[:,0]
    stats={}
    for name in ['old']+ARMS:
        p=out[name];idx=start+out['3_paired_t']-1
        hit=p[idx]==y
        stats[name]=dict(correct=int(hit.sum()),fixed=int((p[start+np.minimum(n,3)-1]==y).sum()),full=int((p[start+n-1]==y).sum()))
        if tag not in ('clean','calibration'):
            hh=hit.reshape(-1,9)
            stats[name].update(robust=int(hh.all(1).sum()),edited=int(hh[:,1:].sum()))
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,{k:(v['correct'],v.get('robust')) for k,v in stats.items()},flush=True)
    return stats
def main():
    torch.set_num_threads(2);start=time.time()
    sig=dict(code=sha(Path(__file__)),core=sha(Path('study/vote48.py')))
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        tr,ed,cal,va=b.parts()
        train_ids=np.r_[tr[0],ed[0]]
        assert not np.intersect1d(train_ids,np.r_[cal[0],va[0]]).size
        nets,meta=fit(tr,ed)
        cs=evaluate(cal,'calibration',nets);vs=evaluate(va,'validation',nets)
        allowed=[k for k in cs if cs[k]['correct']>=cs['old']['correct']-.0025*len(cal[0]) and vs[k]['edited']>=vs['old']['edited']-.0025*len(va[0])*8/9]
        pick=max(allowed,key=lambda k:(vs[k]['robust'],cs[k]['correct']))
        write(dict(**sig,stats=dict(calibration=cs,validation=vs),selected=pick,eligible=allowed,meta=meta,sha=sha(D/'model.pt'),seconds=time.time()-start,primary='Same minus sorted and clean at original 3_paired times, common clean-correct drawings; diagnostic fourth group.'),D/'frozen.json')
        print('locked',pick,flush=True)
    else:
        f=read(D/'frozen.json')
        assert all(f[k]==v for k,v in sig.items()) and f['sha']==sha(D/'model.pt') and not (D/'results.json').exists()
        nets={}
        for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            nets[k]=[]
            for sd in group:
                net=model(sd['0.weight'].size(1));net.load_state_dict(sd);nets[k].append(net.eval())
        stats={}
        for tag in ['clean','second','third','iid','cluster']:
            if tag=='clean':raw=m.clean('test')
            elif tag in ('iid','cluster'):
                if tag=='iid':
                    path=order44.D/'both.npz';assert sha(path)==read(order44.D/'ready.json')['sha']
                    with np.load(path) as z:full=tuple(z[k] for k in ('ids','n','y','top','prob'))
                startpos=1 if tag=='iid' else 9
                raw=subset(full,(17*np.arange(10350)[:,None]+np.r_[0,np.arange(startpos,startpos+8)]).ravel())
            else:raw=stress(tag)
            stats[tag]=evaluate(raw,tag,nets)
        write(dict(stats=stats,files={p.name:sha(p) for p in D.glob('*.npz')},seconds=time.time()-start),D/'results.json')
if __name__=='__main__':main()
