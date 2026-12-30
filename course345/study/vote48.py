"""Causal rescoring at every prefix on CPU; no end marker or total stroke count.
A support change always follows the same class, not the slot occupied by that class."""
import numpy as np,torch,sys,time,gc,os
from torch import nn
from study.vote35_data import sha,read,write,Path,BASE
from study.wait29 import subset
D=Path('runs/vote48');D.mkdir(exist_ok=True,parents=True)
Q=Path('runs/top1_qd47');P=Path('runs/roll43')
ARMS=['base25','base39','sorted','same','history']
SEEDS=[42,73]
def sources():
    old=read(BASE/'frozen.json')['models']
    q=read(Q/'lock.json')['paths']['clean']
    paths=old+[a for a in q if a not in old]
    assert len(set(paths))==len(paths)==39 and set(paths)==set(q)
    return paths
def sel(tag):
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    if tag=='test':return np.arange(103500)
    return {'train':order[:,:150],'cal':order[:,230:],'wait':order[:,150:230]}[tag].ravel()
def raw(tag):
    j=sel(tag);split='test' if tag=='test' else 'val'
    c=p=None
    for k,path in enumerate(sources()):
        f=Path(path)/(split+'.npz')
        with np.load(f) as z:
            ids,n,y,t,w=subset(tuple(z[m] for m in ('ids','n','y','top','prob')),j)
        if k==0:
            ref=(ids,n,y)
            c=np.empty((int(n.sum()),39,5),np.int16);p=np.empty_like(c,dtype='f')
        assert all(np.array_equal(v,u) for v,u in zip(ref,(ids,n,y))),path
        assert np.isfinite(w).all() and (w>=0).all() and (w<=1).all() and t.max()<345
        c[:,k]=t;p[:,k]=w
    assert len(np.unique(ids))==len(ids)
    return ids,n,y,c,p
def pos(n):return np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
def features(d,width):
    ids,n,y,c,p=d
    step=pos(n);idx=np.arange(len(c));last=idx-(step>0)
    # A common 10-candidate pool from all CURRENT experts for the given width.
    rr=torch.empty((len(c),10),dtype=torch.int16)
    u=torch.zeros((len(c),10,39),dtype=torch.float32)
    v=torch.zeros_like(u)
    for i in range(0,len(c),1024):
        j=slice(i,i+1024);q=torch.from_numpy(c[j,:width]).long();s=torch.from_numpy(p[j,:width])
        h=torch.zeros((len(q),345)).scatter_add_(1,q.flatten(1),s.flatten(1))
        k=h.topk(10).indices
        rr[j]=k.short()
        for out,ix in [(u,j),(v,last[j])]:
            z=torch.zeros((len(q),width,345)).scatter_(2,torch.from_numpy(c[ix,:width]).long(),torch.from_numpy(p[ix,:width]))
            out[j,:,:width]=z.gather(2,k[:,None].expand(-1,width,-1)).transpose(1,2)
    strength=u.sum(2)/width
    context=torch.from_numpy(np.log1p(step+1).astype('f'))[:,None]
    return rr,u,v,strength,context
def build(feat,name):
    r,u,v,h,t=feat
    a=u.sqrt()
    if name=='same':change=a-v.sqrt()
    elif name=='history':change=v.sqrt()
    elif name=='sorted':change=a.sort(2).values-v.sqrt().sort(2).values
    else:change=torch.zeros_like(a)
    # Same dimensions and optimizer for controls. Padding for the original 25.
    z=torch.cat((a,u,change,t[:,:,None].expand(-1,10,1),h[:,:,None],torch.log1p(100*h[:,:,None]),u.amax(2,keepdim=True),(u>0).float().mean(2,keepdim=True)),2)
    return z,h>0
def model(w):
    return nn.Sequential(nn.Linear(w,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
def train(x,valid,y,seed):
    torch.manual_seed(seed);m=model(x.size(-1))
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    for ep in range(8):
        if ep in (5,7):opt.param_groups[0]['lr']*=.25
        for j in torch.randperm(len(x)).split(2048):
            pred=m(x[j])[:,:,0].masked_fill(~valid[j],-100.)
            loss=nn.functional.cross_entropy(pred,y[j],ignore_index=-1)
            opt.zero_grad();loss.backward();opt.step()
    return m.eval()
@torch.inference_mode()
def predict(x,valid,r,group):
    scores=[]
    for i in range(0,len(r),4096):
        sl=slice(i,i+4096)
        p=sum(m(x[sl])[:,:,0].masked_fill(~valid[sl],-100.).softmax(1) for m in group)/len(group)
        scores.append(p)
    prob,idx=torch.cat(scores).topk(5)
    return r.gather(1,idx).numpy(),prob.numpy()
def verify(d):
    ids,n,y,c,p=d
    n=n[:900];cut=np.minimum(n,np.arange(len(n))%5+1)
    j=np.flatnonzero(pos(n)<np.repeat(cut,n))
    for w in (25,39):
        a=features((ids[:len(n)],n,y[:len(n)],c[:n.sum()],p[:n.sum()]),w)
        b=features((ids[:len(n)][::-1],cut,(y[:len(n)]+9)%345,c[j],p[j]),w)
        for left,right in zip(a,b):assert torch.equal(left[j],right)
    return int((n!=cut).sum())
def fit():
    start=time.time()
    d=raw('train');test=verify(d)
    print('prefix test',test,flush=True)
    y=torch.from_numpy(np.repeat(d[2],d[1])).long()
    meta={}
    for w,names in [(25,ARMS[:1]),(39,ARMS[1:])]:
        feat=features(d,w);r=feat[0];present=r.long()==y[:,None]
        for name in names:
            f=D/(name+'.pt')
            if f.exists():
                info=read(D/(name+'.json'))
                assert info['sha']==sha(f) and info['code']==sha(Path(__file__))
                meta[name]=info
                continue
            t0=time.time();x,valid=build(feat,name)
            ok=present&valid
            label=torch.where(ok.any(1),ok.long().argmax(1),-1)
            group=[]
            for seed in SEEDS:
                group.append(train(x,valid,label,seed).state_dict())
                print(name,seed,time.time()-t0,flush=True)
            tmp=f.with_suffix('.part');torch.save(group,tmp);tmp.replace(f)
            meta[name]=dict(seconds=time.time()-t0,sha=sha(f),code=sha(Path(__file__)),width=x.size(2),samples=len(x),covered=int((label>=0).sum()))
            write(meta[name],D/(name+'.json'));del x,valid
        del feat,r;gc.collect()
    write(dict(models=meta,code=sha(Path(__file__)),sources=sources(),truncated=test,seconds=time.time()-start),D/'trained.json')
def run(tag):
    now=time.time()
    info=read(D/'trained.json');assert info['code']==sha(Path(__file__)) and info['sources']==sources()
    d=raw(tag);ids,n,y=d[:3]
    with np.load(P/(tag+'.npz')) as z:
        assert all(np.array_equal(a,z[k]) for a,k in zip(d,('ids','n','y')))
        old=z['new'];times={key:z[key] for key in z.files if key.startswith('future_')}
    out=dict(ids=ids,n=n,y=y,old=old)
    stats={}
    def measure(label):
        ok=label==np.repeat(y,n);first=n.cumsum()-n
        def acc(j):return float(ok[j].mean())
        return dict(full=acc(first+n-1),fixed=acc(first+np.minimum(n,3)-1),first=acc(first),mean=float(np.add.reduceat(ok.astype(int),first).__truediv__(n).mean()),**{str(b):float(np.mean([acc(first+t-1) for key,t in times.items() if key.endswith('_'+str(b))])) for b in (2,3,5)})
    stats['old']=measure(old)
    for w,names in [(25,ARMS[:1]),(39,ARMS[1:])]:
        feat=features(d,w)
        for name in names:
            cfg=info['models'][name];f=D/(name+'.pt');assert cfg['sha']==sha(f)
            x,valid=build(feat,name);group=[]
            for sd in torch.load(f,weights_only=True,map_location='cpu'):
                m=model(cfg['width']);m.load_state_dict(sd);group.append(m.eval())
            top,p=predict(x,valid,feat[0],group)
            out[name]=top;out[name+'_p']=p
            stats[name]=measure(top[:,0])
            print(tag,name,stats[name],flush=True);del x,valid,group
        del feat;gc.collect()
    dst=D/(tag+'.npz')
    np.savez_compressed(dst,**out)
    return dict(seconds=time.time()-now,stats=stats,digest=sha(dst))
def main():
    torch.set_num_threads(2)
    assert not np.intersect1d(sel('train'),sel('cal')).size
    assert not np.intersect1d(sel('wait'),np.r_[sel('train'),sel('cal')]).size
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        if not (D/'trained.json').exists():fit()
        z=run('cal')
        pick=max(z['stats'],key=lambda k:z['stats'][k]['3'])
        write(dict(**z,selected=pick,code=sha(Path(__file__)),primary='same vs sorted and base39 at frozen future_3; select by mean over original three stopping seeds. No end-of-input signal.'),D/'frozen.json')
        print('frozen',pick,flush=True)
    else:
        assert not (D/'results.json').exists() and read(D/'frozen.json')['code']==sha(Path(__file__))
        z=run('test');write(z,D/'results.json')
if __name__=='__main__':main()