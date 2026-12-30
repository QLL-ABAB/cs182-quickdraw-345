"""CPU inference on a frozen 25-source reranker. No evaluation split until a policy is frozen."""
from pathlib import Path
import torch,numpy as np,json,hashlib,time
from study import stack30 as s
from study.look30 import geom,lookup,fit,value
from study.fast_eval import Replay,write
D=Path('runs/vote35');D.mkdir(exist_ok=True,parents=True)
BASE=Path('runs/mgroup32')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
SEEDS=(42,73,91)
groups=[[0,4,6,7,8,12,13,14,18,19,24],[1,2,3,5,9,10,20,21,22,23],[11,15,16,17]]
assert sorted(sum(groups,[]))==list(range(25))
random_groups=[g.tolist() for g in np.split(np.random.default_rng(3501).permutation(25),[11,21])]
def summary(c,p,top,g):
    # Per-group support for ranker's answer and the strongest competing class.
    row=torch.arange(len(c))
    support=[]
    for members in g:
        ix=c[:,members];z=p[:,members]
        pooled=torch.zeros(len(c),345).scatter_add_(1,ix.flatten(1),z.flatten(1))/len(members)
        winner=pooled.argmax(1);mass=pooled[row,top].clone();pooled[row,top]=-1
        margin=mass-pooled.max(1).values
        frac=(ix[:,:,0]==top[:,None]).float().mean(1)
        support.extend([mass,margin,frac,(winner==top).float()])
    a,b= support[1],support[5]
    return torch.stack(support+[a-b,abs(a-b),(a*b<0).float(),torch.minimum(a,b)],1).numpy()
@torch.inference_mode()
def pack(d,rank,reference=None):
    ids,n,y,c,p=d
    step=np.arange(len(c))-np.repeat(n.cumsum()-n,n)+1
    cats=[];probs=[];vote=[];res=[[],[]]
    for start in range(0,len(c),1536):
        j=slice(start,start+1536)
        labels=torch.from_numpy(c[j]).long();weights=torch.from_numpy(p[j])
        if reference is None:
            k,z,_=rank(labels,weights,torch.from_numpy(step[j]))
            q,r=z.softmax(1)[:,:-1].topk(5)
            pred=k.gather(1,r)
        else:
            pred=torch.from_numpy(reference[0][j]).long();q=torch.from_numpy(reference[1][j])
        cats.append(pred.short().numpy());probs.append(q.numpy())
        vote.append((labels[:,:,0]==pred[:,:1]).float().mean(1).numpy())
        for out,g in zip(res,[groups,random_groups]):out.append(summary(labels,weights,pred[:,0],g))
    c0,p0=np.concatenate(cats),np.concatenate(probs)
    r=Replay(n,y,c0,p0)
    def xx(i):return s.features(n,np.stack([c0,c[:,i]],1),np.stack([p0,p[:,i]],1))[0]
    x=torch.from_numpy(np.column_stack((xx(0),xx(1)[:,10:],np.concatenate(vote))).astype('f'))
    x=geom(r,x,p0,lookup())
    return ids,r,x,*[np.concatenate(g) for g in res]
def data(split):
    cfg=read(BASE/'frozen.json');assert cfg['sha256']==sha(BASE/'model.pt')
    paths=list(map(Path,cfg['models']));assert len(paths)==25
    rank=s.Rank(25)
    rank.load_state_dict(torch.load(BASE/'model.pt',map_location='cpu',weights_only=True)['net']);rank.eval()
    raw=s.load(split,paths)
    if split=='val':
        order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
        sets=[s.subset(raw,order[:,i:j].ravel()) for i,j in [(150,230),(230,300)]]
        assert not np.intersect1d(sets[0][0],sets[1][0]).size
        del raw
        return tuple(pack(g,rank) for g in sets)
    assert (D/'frozen.json').is_file()
    with np.load(BASE/'test.npz') as z:
        assert all(np.array_equal(raw[i],z[k]) for i,k in enumerate(('ids','n','y')))
        ref=(z['top'],z['prob'])
    # Original GPU cache is authoritative for fixed answers, including ties.
    return pack(raw,rank,ref)
def diagnostics(obj):
    ids,r,x,z,rnd=obj
    row=np.repeat(np.arange(len(ids)),r.n)
    step=r.idx-r.start[row]+1
    hit=(r.top[:,0]==r.y[row]).astype('i')
    out=[]
    for t in (1,2,3):
        for lo,hi in ((0,.4),(.4,.7),(.7,1.01)):
            for discordant in (False,True):
                ix=np.flatnonzero((step==t)&(r.idx<r.end[row])&(r.confidence>=lo)&(r.confidence<hi)&((z[:,14]>0)==discordant))
                if not len(ix):continue
                delta=hit[ix+1]-hit[ix]
                out.append(dict(t=t,lo=lo,hi=hi,discordant=discordant,n=len(ix),right=int(hit[ix].sum()),gain=int(delta.sum()),repair=int((delta>0).sum()),loss=int((delta<0).sum())))
    return out
def prepare():
    tr,cal=data('val')
    for name,a in zip(('train','cal'),(tr,cal)):
        ids,r,x,g,b=a
        np.savez(D/(name+'.npz'),ids=ids,n=r.n,y=r.y,top=r.top,prob=r.confidence,x=x.numpy(),group=g,random=b)
    info=dict(groups=groups,random=random_groups,paths=read(BASE/'frozen.json')['models'],train=diagnostics(tr),cal=diagnostics(cal))
    write(info,D/'diagnostic.json')
    print('done',time.ctime(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'diagnostic.json').exists():prepare()
