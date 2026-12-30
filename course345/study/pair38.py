"""Complete only. Fixed top two. Does one exemplar matching both views matter?
Use true pairs, random within-class pairs and independent neighborhoods.
"""
from study import rival36 as old
from study.rival36 import torch,readbank,parts,np,time,sys,sha,read,write
from pathlib import Path
D=Path('runs/pair38');D.mkdir(exist_ok=True,parents=True)
WEIGHTS=(0.,.025,.05,.1,.2,.4)
NAMES=('independent','shuffled','paired','excess','excess_shuffle')
def load(d,s):
    with np.load(old.D/(s+'_features.npz')) as z:a=dict(z)
    j=parts()[1].numpy() if s=='val' else np.arange(len(a['n']))
    assert all(np.array_equal(d[k][j],a[k]) for k in ('ids','y','n'))
    ix=d['n'].cumsum()[j]-1
    assert (d['t'][ix]==a['n']).all() and (d['rows'][ix]==j).all()
    return a,ix
def compute(s):
    tr,x=readbank('train')
    assert len(tr['ids'])==483000 and (tr['rows'][:483000]==np.arange(483000)).all()
    assert (tr['t'][:483000]==tr['n']).all() and (np.bincount(tr['y'])==1400).all()
    m,q=readbank(s);d,ix=load(m,s)
    assert not np.intersect1d(d['ids'],tr['ids']).size
    bank=torch.load(old.D/'bank.pt',map_location='cpu',weights_only=True)
    mu=bank['mu']
    def embed(x):
        return [torch.nn.functional.normalize(b) for b in (torch.from_numpy(x.astype('f'))-mu).split([384,512],1)]
    z=embed(q[ix]);cand=np.stack([d['first'],d['second']],1)
    assert ((cand[:,0]!=cand[:,1])|(d['p'][:,1]==0)).all()
    scores=np.full((len(ix),2,3),np.nan,'f');rng=np.random.default_rng(3838)
    def local(x):return x.topk(16,1).values.mean(1)
    for label in range(345):
        train=np.flatnonzero(tr['y']==label)
        u,v=embed(x[train])
        shuffle=torch.from_numpy(rng.permutation(len(train)))
        i,j=np.where(cand==label)
        for t in range(0,len(i),512):
            a=i[t:t+512];b=j[t:t+512]
            left=z[0][a]@u.T;right=z[1][a]@v.T
            sep=.5*(local(left)+local(right))
            joint=.5*local(left+right)
            random=.5*local(left+right[:,shuffle])
            assert (joint<=sep+1e-5).all()
            scores[a,b]=torch.stack([sep,random,joint],1).numpy()
    assert np.isfinite(scores).all()
    np.savez_compressed(D/(s+'.npz'),scores=scores,ids=d['ids'])
    return d,scores
def measure(d,scores,cfg=None):
    b=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
    hits=d['y']==d['first'];alt=d['y']==d['second']
    pool=(hits|alt)&(b<=2.)&(d['p'][:,1]>0)
    diff=scores[:,1]-scores[:,0]
    variants=[*diff.T,diff[:,2]-diff[:,0],diff[:,1]-diff[:,0]]
    report={}
    for name,v in zip(NAMES,variants):
        if cfg is None:
            scale=float(np.sqrt(np.mean(v[pool]**2)))
            z=np.clip(v/scale,-3,3)
            # Conditional log loss within the two-class contest. Zero remains a valid arm.
            losses=[np.logaddexp(0,np.where(hits[pool],w*z[pool]-b[pool],b[pool]-w*z[pool])).mean() for w in WEIGHTS]
            weight=WEIGHTS[int(np.argmin(losses))]
        else:
            scale=cfg[name]['scale'];weight=cfg[name]['weight']
            z=np.clip(v/scale,-3,3);losses=[]
        pred=lambda w:np.where((w*z>b)&(d['p'][:,1]>0),alt,hits)
        report[name]=dict(scale=scale,weight=weight,loss=list(map(float,losses)),correct=int(pred(weight).sum()),fixed=int(pred(.1).sum()))
    return report
if __name__=='__main__':
    torch.set_num_threads(2);start=time.time()
    if not (D/'frozen.json').exists():
        cfg=measure(*compute('val'));winner=min(NAMES,key=lambda k:min(cfg[k]['loss']))
        write(dict(cfg=cfg,winner=winner,weights=WEIGHTS,primary='paired minus shuffled at equal standardized strength 0.10, selected vs unchanged separately',seconds=time.time()-start,bank=sha(old.D/'bank.pt')),D/'frozen.json')
        print('locked',winner,[(k,v['weight'],v['correct']) for k,v in cfg.items()],flush=True)
    if '--val' not in sys.argv and not (D/'results.json').exists():
        start=time.time();f=read(D/'frozen.json');assert sha(old.D/'bank.pt')==f['bank']
        res=measure(*compute('test'),f['cfg'])
        write(dict(results=res,files={p.name:sha(p) for p in D.glob('*.npz')},seconds=time.time()-start),D/'results.json')
        print('tested',[(k,v['correct']) for k,v in res.items()],flush=True)
