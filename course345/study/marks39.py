"""Full drawings only. Can the first/last mark break ties the visual ensemble cannot?
Matched control: a random pair, in the same drawing, with identical global features.
"""
from pathlib import Path
from study.rival36_data import torch,np,time,read,write,sha
import sys
from torch import nn
D=Path('runs/marks39');D.mkdir(exist_ok=True,parents=True)
R=Path('runs/rival36')
ARMS=('count','shape','random','edges','end')
GRID=(0.,.01,.025,.05,.1,.2,.4)
def matrix(z,rng):
    n=z['n'];size=z['sizes'];xy=z['xy'].astype('f')
    assert n.sum()==len(size) and size.sum()==len(xy) and min(size)>0
    st=size.cumsum()-size;en=st+size-1;first=n.cumsum()-n;last=first+n-1
    lo=np.minimum.reduceat(xy,st,axis=0);hi=np.maximum.reduceat(xy,st,axis=0)
    dlo=np.minimum.reduceat(lo,first,axis=0);dhi=np.maximum.reduceat(hi,first,axis=0)
    wh=dhi-dlo;box=wh+1
    delta=xy-np.roll(xy,1,axis=0);delta[st]=0
    norm=lambda x:np.sqrt(np.square(x).sum(-1))
    length=np.add.reduceat(norm(delta),st)
    span=norm(xy[en]-xy[st]);curve=span/(1+length)
    straight=curve>.9
    dot=length<6
    close=(curve<.12)&~dot
    total=lambda x:np.add.reduceat(x,first)
    avg=lambda x:total(x*1.)/n
    path=total(length);points=total(size)
    longest=np.maximum.reduceat(length,first)
    scale=1+norm(wh)
    base=np.column_stack([np.log1p(n),np.log1p(points),np.log1p(path),np.log(box[:,0]/box[:,1]),path/scale,
        points/n,longest/(1+path),avg(dot),avg(straight),avg(close),avg(curve),avg((hi[:,0]-lo[:,0])>(hi[:,1]-lo[:,1]))])
    def mark(j):
        vector=(xy[en[j]]-xy[st[j]])/box
        mid=((hi[j]+lo[j])*.5-dlo)/box
        fraction=(hi[j]-lo[j])/box
        return np.column_stack([length[j]/(1+path),size[j]/points,curve[j],dot[j],close[j],vector,mid,fraction])
    a=first+rng.integers(n);b=first+(a-first+1+rng.integers(np.maximum(1,n-1)))%n
    assert ((a==b)==(n==1)).all()
    return np.column_stack((base,mark(a),mark(b),mark(first),mark(last))).astype('f')
def dataset(tag):
    rng=np.random.default_rng(dict(train=3900,val=3901,test=3902)[tag])
    ids=[];items=[];y=[]
    for k in range(345):
        with np.load(Path('fastdata')/tag/f'{k:03}.npz') as z:
            ids.append(z['ids']);items.append(matrix(z,rng));y.extend([k]*len(ids[-1]))
    ids=np.concatenate(ids);x=np.vstack(items);y=np.asarray(y)
    assert np.isfinite(x).all() and x.shape==(len(ids),56) and np.unique(ids).size==len(ids)
    if tag=='train':
        assert len(y)==483000 and (np.bincount(y)==1400).all()
        return ids,torch.from_numpy(x),torch.from_numpy(y)
    with np.load(R/(tag+'_features.npz')) as z:d=dict(z)
    order=np.argsort(ids);j=order[np.searchsorted(ids[order],d['ids'])]
    assert np.array_equal(ids[j],d['ids']) and np.array_equal(y[j],d['y'])
    assert np.allclose(x[j,0],np.log1p(d['n']))
    return d,torch.from_numpy(x[j])
def select(x,k):
    z=torch.zeros((len(x),34));z[:,:12]=x[:,:12]
    if k=='count':z[:,1:]=0
    if k=='random':z[:,12:]=x[:,12:34]
    if k=='edges':z[:,12:]=x[:,34:]
    if k=='end':z[:,23:]=x[:,45:]
    return z
def net():
    return nn.Sequential(nn.Linear(34,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,345))
def fit(x,y):
    torch.manual_seed(3939)
    model=net();opt=torch.optim.AdamW(model.parameters(),lr=.005)
    for ep in range(12):
        if ep==10:opt.param_groups[0]['lr']=.001
        for j in torch.randperm(len(x)).split(4096):
            loss=nn.functional.cross_entropy(model(x[j]),y[j])
            opt.zero_grad();loss.backward();opt.step()
    return model.eval()
@torch.inference_mode()
def evaluate(tag,pack,data,scale,cfg=None):
    d,x=data;mu,std=scale
    x=((x-mu)/std).clamp(-6,6)
    out={'ids':d['ids']};metrics={}
    row=np.arange(len(x));alt=d['second']==d['y'];hits=d['first']==d['y']
    gap=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
    pool=(alt|hits)&(gap<=2.)&(d['p'][:,1]>0)
    for k,model in pack.items():
        logits=model(select(x,k)).numpy()
        score=logits[row,d['second']]-logits[row,d['first']]
        out[k]=score;out[k+'_top']=logits.argmax(1).astype('int16')
        norm=float(np.sqrt(np.mean(score[pool]**2))) if cfg is None else cfg[k]['norm']
        v=np.clip(score/norm,-3,3)
        if cfg is None:
            loss=[float(np.logaddexp(0,np.where(hits[pool],w*v[pool]-gap[pool],gap[pool]-w*v[pool])).mean()) for w in GRID]
            w=GRID[int(np.argmin(loss))]
        else:w=cfg[k]['w'];loss=[]
        pred=lambda w:np.where((v*w>gap)&(d['p'][:,1]>0),alt,hits)
        metrics[k]=dict(norm=norm,w=w,loss=loss,standalone=int((out[k+'_top']==d['y']).sum()),
            count=int(pred(w).sum()),fixed=int(pred(.1).sum()))
    np.savez_compressed(D/(tag+'.npz'),**out)
    return metrics
def train():
    start=time.time();ids,x,y=dataset('train')
    d=dataset('val');assert not np.intersect1d(ids,d[0]['ids']).size
    mu=x.mean(0);std=x.std(0).clamp_min(.001);x=((x-mu)/std).clamp(-6,6)
    pack={}
    for k in ARMS:
        pack[k]=fit(select(x,k),y);print(k,time.time()-start,flush=True)
    cfg=evaluate('val',pack,d,(mu,std));choice=min(ARMS,key=lambda k:min(cfg[k]['loss']))
    torch.save(dict(nets={k:v.state_dict() for k,v in pack.items()},mu=mu,std=std),D/'model.pt')
    np.save(D/'train_ids.npy',ids)
    write(dict(seconds=time.time()-start,sha=sha(D/'model.pt'),cfg=cfg,winner=choice,grid=GRID,
        primary='edges minus random at fixed strength .10. Selected terminal ensemble vs unchanged. No online use.'),D/'frozen.json')
    print('locked',choice,[(k,v['standalone'],v['w'],v['count']) for k,v in cfg.items()],flush=True)
def test():
    start=time.time();cfg=read(D/'frozen.json');assert sha(D/'model.pt')==cfg['sha']
    p=torch.load(D/'model.pt',map_location='cpu',weights_only=True)
    data=dataset('test');ids=data[0]['ids']
    assert not np.intersect1d(ids,np.load(D/'train_ids.npy')).size
    with np.load(D/'val.npz') as z:assert not np.intersect1d(z['ids'],ids).size
    models={}
    for k,state in p['nets'].items():
        model=net();model.load_state_dict(state);models[k]=model.eval()
    out=evaluate('test',models,data,(p['mu'],p['std']),cfg['cfg'])
    write(dict(stats=out,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
    print('tested',[(k,v['standalone'],v['count']) for k,v in out.items()],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
