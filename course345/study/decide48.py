"""At an existing stopping time, can we trust a prefix specialist over the original winner?
Fit only on the disjoint 80/class slice. No end flags or future predictions."""
from study.route48 import q,m,Path,SEEDS,sha,read,write,sys,np,torch,time,oldpair
from torch import nn
D=Path('runs/decide48');D.mkdir(exist_ok=True,parents=True)
MODES=['confidence','whole','prior','shuffled']
GRID=[0.,.02,.05,.10,.20,.40,1.]
def priors():
    out=[]
    for k in range(345):
        with np.load(f'fastdata/train/{k:03}.npz') as z:hist=np.bincount(z['n'].clip(0,32).astype(int),minlength=33)
        assert hist.sum()==1400
        freq=hist+1
        alive=np.cumsum(freq[::-1])[::-1]
        out.append(np.stack([np.log(alive/1400),np.log(freq/alive)],1))
    return np.stack(out).astype('f')
def load(tag):
    raw,top,p=m.dat(tag)
    a,ap=oldpair(raw,top,p)
    ids,n,y=raw[:3]
    if tag=='train':
        d=q.raw('wait')
        assert np.array_equal(d[0],ids)
        feat=q.features(d,39);x,valid=q.build(feat,'base39');group=[]
        f=q.D/'base39.pt';assert sha(f)==read(q.D/'trained.json')['models']['base39']['sha']
        for sd in torch.load(f,weights_only=True,map_location='cpu'):
            net=q.model(x.size(-1));net.load_state_dict(sd);group.append(net.eval())
        b,bp=q.predict(x,valid,feat[0],group)
    else:
        with np.load(q.D/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['old'],a[:,0])
            b,bp=z['base39'],z['base39_p']
    return ids,n,y,a,ap,b,bp
def design(d):
    ids,n,y,a,ap,b,bp=d
    step=q.pos(n)+1;idx=np.flatnonzero(a[:,0]!=b[:,0]);past=idx-(step[idx]>1)
    ca=a[idx,0];cb=b[idx,0]
    def support(c,p,j):
        return np.column_stack([(p[j]*(c[j]==k[:,None])).sum(1) for k in [ca,cb]])
    level=np.column_stack([np.log1p(step[idx]),ap[idx,0],bp[idx,0],ap[idx,0]-ap[idx,1],bp[idx,0]-bp[idx,1]])
    current=np.column_stack([support(c,p,idx) for c,p in [(a,ap),(b,bp)]])
    old=np.column_stack([support(c,p,past) for c,p in [(a,ap),(b,bp)]])
    whole=np.column_stack([current,old,current-old,np.log1p(100*current),np.log1p(100*old),ap[idx].sum(1),bp[idx].sum(1)])
    pr=priors();shuff=np.random.default_rng(4811).permutation(345)
    def prior(order):
        u,v=[pr[order[k],step[idx].clip(0,32)] for k in (ca,cb)]
        return np.column_stack([u,v,u-v])
    return idx,level.astype('f'),whole.astype('f'),prior(np.arange(345)),prior(shuff)
def inputs(parts,name):
    idx,level,whole,p,s=parts
    return np.column_stack([level,whole if name!='confidence' else np.zeros_like(whole),
        p if name=='prior' else s if name=='shuffled' else np.zeros_like(p)]).astype('f')
def model(w):
    return nn.Sequential(nn.Linear(w,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,3))
def train():
    d=load('train');ids,n,y,a,ap,b,bp=d
    parts=design(d);idx=parts[0];true=np.repeat(y,n)[idx]
    labels=torch.as_tensor(np.where(a[idx,0]==true,0,np.where(b[idx,0]==true,1,2)),dtype=torch.long)
    out={};mu={}
    for name in MODES:
        ar=inputs(parts,name);center=ar.mean(0);scale=ar.std(0).clip(.01)
        x=torch.from_numpy((ar-center)/scale)
        mu[name]=[center.tolist(),scale.tolist()];out[name]=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            net=model(x.size(1));opt=torch.optim.AdamW(net.parameters(),lr=.003)
            for ep in range(12):
                for j in torch.randperm(len(x)).split(512):
                    loss=nn.functional.cross_entropy(net(x[j]),labels[j])
                    opt.zero_grad();loss.backward();opt.step()
            out[name].append(net.state_dict())
    torch.save(out,D/'model.pt')
    print('training counts',torch.bincount(labels).tolist(),flush=True)
    return dict(mu=mu,counts=torch.bincount(labels).tolist())
@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    val='--val' in sys.argv
    tag='cal' if val else 'test'
    sig=dict(code=sha(Path(__file__)),rank=sha(q.D/'trained.json'),route=sha(Path('study/route48.py')))
    if val:
        assert not (D/'frozen.json').exists()
        with torch.inference_mode(False):meta=train()
    else:
        f=read(D/'frozen.json')
        assert not (D/'results.json').exists() and all(f[k]==v for k,v in sig.items()) and f['model']==sha(D/'model.pt')
        meta=f['meta']
    d=load(tag);ids,n,y,a,ap,b,bp=d
    parts=design(d);idx=parts[0]
    if val:
        small=n[:1800];trim=np.minimum(small,np.arange(len(small))%4+1)
        ix=np.flatnonzero(q.pos(small)<np.repeat(trim,small))
        cut=design((ids[:1800][::-1],trim,(y[:1800]+5)%345,a[ix],ap[ix],b[ix],bp[ix]))
        src=np.searchsorted(idx,ix[cut[0]])
        for x,z in zip(parts[1:],cut[1:]):assert np.allclose(x[src],z)
        print('truncation',len(src),int((small!=trim).sum()),flush=True)
    startpos=n.cumsum()-n
    with np.load(q.P/(tag+'.npz')) as z:
        assert np.array_equal(z['ids'],ids) and np.array_equal(z['new'],a[:,0])
        times={k:np.stack([z[f'future_{s}_{k}'] for s in SEEDS],1) for k in [2,3,5]}
    out=dict(ids=ids,n=n,y=y,old=a[:,0],other=b[:,0],idx=idx)
    stats={};weights={};arms=['old']+MODES
    for name,group in torch.load(D/'model.pt',weights_only=True,map_location='cpu').items():
        center,scale=np.asarray(meta['mu'][name],dtype='f')
        x=torch.from_numpy((inputs(parts,name)-center)/scale);pred=[]
        for sd in group:
            net=model(x.size(1));net.load_state_dict(sd);net.eval()
            pred.append(net(x).softmax(1).numpy())
        pr=np.mean(pred,0)
        out[name]=pr[:,1]-pr[:,0]
    for k in times:
        at=startpos[:,None]+times[k]-1
        score={}
        for name in arms:
            pool=([1.] if name=='old' else GRID) if val else [f['weights'][str(k)][name]]
            vals={}
            for level in pool:
                label=out['old'].copy()
                if name!='old':
                    loc=idx[out[name]>level];label[loc]=out['other'][loc]
                vals[level]=int((label[at]==y[:,None]).sum())
            score[name]=vals
        stats[k]=score;weights[k]={name:max(vals,key=vals.get) for name,vals in score.items()}
    path=D/(tag+'.npz')
    np.savez_compressed(path,**out)
    conf=dict(**sig,stats=stats,seconds=time.time()-start,digest=sha(path),weights=weights)
    if val:
        pick={k:max(arms,key=lambda a:stats[k][a][weights[k][a]]) for k in times}
        write(dict(**conf,model=sha(D/'model.pt'),meta=meta,selected=pick,primary='K3 original stop. prior vs shuffled and whole. Compare no change. No end flags.'),D/'frozen.json')
        print('locked',pick,weights[3],flush=True)
    else:
        write(conf,D/'results.json');print('done',stats[3],flush=True)
if __name__=='__main__':main()
