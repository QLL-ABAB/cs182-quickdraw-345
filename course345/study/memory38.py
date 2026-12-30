"""Transfer a one-lift retention decision to the frozen 25-view online system."""
from study import vote35 as v
from study.retain38 import a,torch,np,Path,read,sha,write,time,sys,SEEDS
D=Path('runs/memory38');D.mkdir(exist_ok=True,parents=True)
VAR=('latest','history','cross','pooled','random','family')
def dat(tag):
    cfg=read(v.BASE/'frozen.json');assert cfg['sha256']==sha(v.BASE/'model.pt')
    paths=list(map(Path,cfg['models']))
    raw=v.s.load('test' if tag=='test' else 'val',paths)
    if tag=='test':
        with np.load(v.BASE/'test.npz') as z:
            assert all(np.array_equal(raw[i],z[k]) for i,k in enumerate(('ids','n','y')))
            top=z['top'];p=z['prob']
    else:
        order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
        q=order[:,150:230] if tag=='train' else order[:,230:]
        raw=v.s.subset(raw,q.ravel())
        rank=v.s.Rank(25);rank.load_state_dict(torch.load(v.BASE/'model.pt',map_location='cpu',weights_only=True)['net']);rank.eval()
        n=raw[1];step=np.arange(len(raw[3]))-np.repeat(n.cumsum()-n,n)+1
        labels=[];probs=[]
        with torch.inference_mode():
            for off in range(0,len(step),1536):
                j=slice(off,off+1536)
                k,z,_=rank(torch.from_numpy(raw[3][j]).long(),torch.from_numpy(raw[4][j]),torch.from_numpy(step[j]))
                a0,b=z.softmax(1)[:,:-1].topk(5)
                labels.append(k.gather(1,b).short().numpy());probs.append(a0.numpy())
        top=np.concatenate(labels);p=np.concatenate(probs)
        with np.load(v.D/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'],raw[0]) and np.array_equal(top,z['top'])
    return raw,top,p
def features(raw,top,p):
    ids,n,y,c,w=raw
    start=n.cumsum()-n
    pos=np.arange(len(c))-np.repeat(start,n)
    best=top[:,0];i=np.flatnonzero((pos>0)&(best!=np.roll(best,1)));j=i-1
    new,old=best[i],best[j]
    def support(row,who):
        return np.sum(p[row]*(top[row]==who[:,None]),axis=1)
    prior=np.column_stack((np.log1p(pos[i]),p[i],p[j]))
    reverse=np.column_stack([support(i,old),support(j,new)])
    panels=[]
    for rows in (i,j):
        for cand in (old,new):
            part=[]
            for k in range(0,len(i),4096):
                sl=slice(k,k+4096);r=rows[sl]
                part.append(((c[r]==cand[sl,None,None])*w[r]).sum(2))
            panels.append(np.concatenate(part))
    # Same representation size, different information on which experts agree.
    mats=np.stack(panels,2)
    out={}
    for tag in VAR[1:]:
        if tag=='pooled':z=np.tile(mats.mean(1),(1,3))
        elif tag in ('random','family'):
            groups=v.groups if tag=='family' else v.random_groups
            z=np.column_stack([mats[:,g].mean(1) for g in groups])
        else:z=np.zeros((len(i),12),'f')
        out[tag]=torch.from_numpy(np.column_stack((prior,reverse if tag!='history' else reverse*0,z)).astype('f'))
    return best,i,old,out
def data(tag):
    raw,top,p=dat(tag)
    best,i,old,x=features(raw,top,p)
    ids,n,y=raw[:3]
    if tag=='cal':
        short=np.minimum(n[:1500],1+np.arange(1500)%5)
        ix=np.flatnonzero(np.arange(n[:1500].sum())-np.repeat(n[:1500].cumsum()-n[:1500],n[:1500])<np.repeat(short,n[:1500]))
        sub=(ids[:1500][::-1],short,(y[:1500]+37)%345,raw[3][ix],raw[4][ix])
        _,small,cl,xx=features(sub,top[ix],p[ix])
        use=np.isin(i,ix)
        assert np.array_equal(ix[small],i[use]) and np.array_equal(cl,old[use])
        for k in xx:assert torch.allclose(xx[k],x[k][use],atol=2e-6)
    return ids,n,y,best,i,old,x
@torch.inference_mode()
def replay(tag,data,nets):
    ids,n,y,best,i,old,x=data
    out=dict(ids=ids,n=n,y=y,latest=best.astype('int16'))
    for k,group in nets.items():
        prob=sum(net(x[k]).softmax(1) for net in group)
        sel=(prob[:,2]>prob[:,0]).numpy()
        out[k]=out['latest'].copy();out[k][i[sel]]=old[sel]
    np.savez_compressed(D/(tag+'.npz'),**out)
    start=n.cumsum()-n;fixed=start+np.minimum(n,3)-1
    return {k:[int((out[k][n.cumsum()-1]==y).sum()),int((out[k][fixed]==y).sum())] for k in VAR}
def train():
    begin=time.time()
    ids,n,y,best,i,old,x=data('train');truth=np.repeat(y,n)[i]
    target=torch.as_tensor(1+(old==truth).astype('i')-(best[i]==truth).astype('i'),dtype=torch.long)
    nets={}
    for k in VAR[1:]:
        nets[k]=[a.train(x[k],target,3,seed) for seed in SEEDS]
        print(k,len(i),flush=True)
    torch.save({k:[net.state_dict() for net in group] for k,group in nets.items()},D/'model.pt')
    cal=data('cal');assert not np.intersect1d(ids,cal[0]).size
    counts=replay('cal',cal,nets)
    choice=max(VAR,key=lambda k:sum(counts[k]))
    write(dict(sha=sha(D/'model.pt'),counts=counts,choice=choice,changes=len(i),seconds=time.time()-begin,
        primary='selected vs latest on complete and fixed 3, identical stopping times in family_history and roll for 3 seeds. Also family vs random. No online threshold change.'),D/'frozen.json')
    print('locked',counts,choice,flush=True)
def test():
    f=read(D/'frozen.json');assert sha(D/'model.pt')==f['sha']
    begin=time.time();nets={}
    for k,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        nets[k]=[]
        for state in states:
            model=a.net(state['0.weight'].size(1),3);model.load_state_dict(state);nets[k].append(model.eval())
    d=data('test')
    for tag in ('train','cal'):
        with np.load(v.D/(tag+'.npz')) as z:assert not np.intersect1d(d[0],z['ids']).size
    with np.load(v.D/'pred.npz') as z:
        assert np.array_equal(d[0],z['ids']) and np.array_equal(d[3],z['top1'])
    res=replay('test',d,nets)
    write(dict(files={p.name:sha(p) for p in D.glob('*.npz')},stats=res,seconds=time.time()-begin),D/'results.json')
    print(res,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
