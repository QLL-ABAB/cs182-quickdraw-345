"""Old votes are re-used, no additional classifiers. Separate answer, labels, features and lookahead.
Frozen ranker trained on disjoint 150/class; wait training 80/class; calibration 70/class."""
from study import memory38 as m,vote35 as v
from study.vote35 import np,torch,Path,sys,sha,time,read,write,SEEDS,network,fit,value
from study.look30 import pursuit
from study.wait29 import calibrate,stop
D=Path('runs/clock41b');D.mkdir(exist_ok=True,parents=True)
ARMS=('orig','label','input','both','trust','future','persist')
K=(2,3,5)
def design(raw,top,p):
    old=v.pack(raw,None,(top,p));ids,r=old[:2]
    cats=[];prob=[]
    for i in range(0,len(top),3072):
        sl=slice(i,i+3072);row=np.arange(len(top[sl]))[:,None]
        z=np.zeros((len(row),345),'f');z[row,top[sl]]=p[sl]
        old3=np.zeros((len(row),3,345),'f')
        old3[row[:,:,None],np.arange(3)[None,:,None],raw[3][sl,:3]]=raw[4][sl,:3]
        z+=.5*old3.mean(1)
        best=z.argmax(1);tie=z[row[:,0],top[sl,0]]==z[row[:,0],best];best[tie]=top[sl,0][tie]
        rank=np.argpartition(-z,4,axis=1)[:,:5]
        rank=np.take_along_axis(rank,(-z[row,rank]).argsort(1,kind='stable'),axis=1)
        diff=rank[:,0]!=best
        if diff.any():
            # Keep the original winner for exact ties.
            j=np.flatnonzero(diff)
            pos=(rank[j]==best[j,None]).argmax(1)
            orig=rank[j,0].copy();rank[j,pos]=orig;rank[j,0]=best[j]
        cats.append(rank.astype('int16'));prob.append(z[row,rank]/1.5)
    new=v.pack(raw,None,(np.concatenate(cats),np.concatenate(prob)))
    return ids,r,new[1].top[:,0],v.design(old,'family_history'),v.design(new,'family_history')
def load(tag):
    raw,top,p=m.dat(tag);z=design(raw,top,p)
    if tag=='cal':
        ids,n,y,c,w=raw
        n=n[:1200];trim=np.minimum(n,np.arange(len(n))%4+1)
        q=np.flatnonzero(np.arange(n.sum())-np.repeat(n.cumsum()-n,n)<np.repeat(trim,n))
        small=design((ids[:len(n)][::-1],trim,(y[:len(n)]+3)%345,c[q],w[q]),top[q],p[q])
        assert np.array_equal(z[2][q],small[2])
        for k in (3,4):assert torch.allclose(z[k][q],small[k],atol=2e-5)
        print('causal check',len(q),int((n!=trim).sum()),flush=True)
    if tag!='train':
        with np.load('runs/step40/'+tag+'.npz') as ref:
            assert np.array_equal(ref['ids'],z[0]) and np.array_equal(ref['repeat'][:,5],z[2])
    if tag!='test':
        known=v.cached(tag)
        assert torch.allclose(z[3],v.design(known,'family_history'),atol=2e-5)
    return z
def training(data):
    ids,r,new,oldx,newx=data
    y=np.repeat(r.y,r.n);h=(new==y).astype('f');a=(r.top[:,0]==y).astype('f')
    idx=r.idx[r.idx<np.repeat(r.end,r.n)]
    def delta(u):
        target=np.zeros_like(h);target[idx]=u[idx+1]-u[idx];return target
    targets={'orig':delta(a),'label':delta(h),'input':delta(a),'both':delta(h),'trust':-h}
    models={k:{} for k in targets};models['future']={}
    draw_fold=np.random.default_rng(4141).permutation(len(ids))%2
    folds=np.repeat(draw_fold,r.n)
    assert not np.intersect1d(ids[draw_fold==0],ids[draw_fold==1]).size
    for seed in SEEDS:
        for k,label in targets.items():
            models[k][seed]=fit(oldx if k in ('orig','label') else newx,idx,label,seed)
        held=np.zeros_like(h)
        for k in (0,1):
            f=fit(newx,idx[folds[idx]!=k],targets['both'],seed+k)
            held[folds==k]=value(f,newx[folds==k])
        # Counterfactual continuation under out-of-fold one-lift estimates
        # after paying for at least one additional stroke.
        ready=held<=.075;ready[r.end]=True
        j=np.minimum.accumulate(np.where(ready,r.idx,len(held))[::-1])[::-1][idx+1]
        assert (j<=np.repeat(r.end,r.n)[idx]).all()
        target=np.zeros_like(h);target[idx]=h[j]-h[idx]-.075*(j-idx-1)
        models['future'][seed]=fit(newx,idx,target,seed)
        print('fitted',seed,flush=True)
    return models
def scores(data,models,arm,seed):
    ids,r,new,oldx,newx=data
    k='both' if arm=='persist' else arm
    v=-value(models[k][seed],oldx if k in ('orig','label') else newx)
    if arm=='trust':v=v-.5  # larger predicted probability of being right => earlier stop
    if arm=='persist':
        prior=r.idx>np.repeat(r.start,r.n)
        v=v-.05*(prior&(new!=new[np.maximum(r.idx-1,0)]))
    return v
def evaluate(d,nets,tag,params=None):
    ids,r,new=d[:3]
    out=dict(ids=ids,n=r.n,y=r.y,old=r.top[:,0],new=new)
    settings={};stats={}
    for arm in ARMS:
        for seed in SEEDS:
            s=scores(d,nets,arm,seed)
            for k in K:
                key=f'{arm}_{seed}_{k}'
                q=calibrate(r,s,k) if params is None else params[key]
                idx=stop(r,s,q);t=idx-r.start+1
                if params is None:
                    assert abs(t.sum()-np.minimum(k,r.n).sum())<.005*len(t),(key,t.mean())
                settings[key]=float(q)
                out[key]=t.astype('int16')
                stats[key]=[int((new[idx]==r.y).sum()),int(t.sum()),int((r.top[idx,0]==r.y).sum())]
    np.savez_compressed(D/(tag+'.npz'),**out)
    return settings,stats
def train():
    start=time.time();tr=load('train');cal=load('cal')
    assert not np.intersect1d(tr[0],cal[0]).size
    models=training(tr)
    torch.save({arm:{s:v.state_dict() for s,v in group.items()} for arm,group in models.items()},D/'model.pt')
    settings,stats=evaluate(cal,models,'cal')
    choices={k:max(ARMS,key=lambda a:sum(stats[f'{a}_{s}_{k}'][0] for s in SEEDS)) for k in K}
    write(dict(seeds=SEEDS,settings=settings,stats=stats,choices=choices,sha=sha(D/'model.pt'),seconds=time.time()-start,
        primary='k3 validation choice minus orig, both vs label vs input. Same answers. Plus future OOF vs both and soft persistence. No extra networks at inference except the stopping head.'),D/'frozen.json')
    print('locked',choices,{a:sum(stats[f'{a}_{s}_3'][0] for s in SEEDS) for a in ARMS},flush=True)
def test():
    begin=time.time();f=read(D/'frozen.json');assert f['sha']==sha(D/'model.pt')
    models={}
    for arm,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        models[arm]={}
        for s,state in states.items():
            net=network(state['0.weight'].size(1));net.load_state_dict(state)
            models[arm][s]=net.eval()
    d=load('test')
    for tag in ('train','cal'):assert not np.intersect1d(d[0],v.cached(tag)[0]).size
    _,stats=evaluate(d,models,'test',f['settings'])
    write(dict(stats=stats,seconds=time.time()-begin,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
    print('done',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
