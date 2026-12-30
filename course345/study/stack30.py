"""Learn to rerank a union of cached class predictions. No refitting on test.
Train on 150 held-out drawings per class, learn policy on a further 80, calibrate on 70.
"""
from pathlib import Path
import json,time,sys,hashlib
import torch,numpy as np
from torch import nn
from study.fast_eval import Replay,write
from study.fast_train import log
from study.aug29 import save
from study.wait29 import subset,features,calibrate,stop
from study.long_compare import paired

L=Path('long50/runs')
V=Path('runs')
src=[V/'aug29/geometry',L/'resnet18',L/'vit',L/'densenet',L/'gru',L/'convnext',V/'stroke29/mixed']
BUD=(2,3,5,7)
def history_input(c,p,n,mode):
    # Causal: gather only the current row and immediately preceding visible prefix of the same ID.
    start=n.cumsum()-n
    prev=np.arange(len(c))
    if mode=='history':
        prev-=1
        prev[start]=start
    elif mode!='repeat':raise ValueError(mode)
    return np.concatenate((c,c[prev]),1),np.concatenate((p,p[prev]),1)

def load(split,paths,mode='single'):
    tops=[];probs=[];ref=None
    for path in paths:
        with np.load(path/(split+'.npz')) as z:
            meta=[z[k] for k in ('ids','n','y')]
            if ref is None:ref=meta
            assert all(np.array_equal(a,b) for a,b in zip(ref,meta)),str(path)
            tops.append(z['top'].astype('int16'));probs.append(z['prob'].astype('f'))
            assert tops[-1].shape==(ref[1].sum(),5) and np.isfinite(probs[-1]).all()
    assert len(np.unique(ref[0]))==103500
    c,p=np.stack(tops,1),np.stack(probs,1)
    if mode!='single':
        c,p=history_input(c,p,ref[1],mode)
    return *ref,c,p

def feats(c,p,t):
    # At most 12 distinct candidates. Missing probability mass gets a separate training target.
    b,m,_=c.shape
    pool=p.new_zeros((b,345)).scatter_add_(1,c.flatten(1),p.flatten(1))
    total,k=pool.topk(12)
    v=p.new_zeros((b,m,345)).scatter_(2,c,p).gather(2,k[:,None].expand(-1,m,-1)).transpose(1,2)
    best=(c[:,:,0,None]==k[:,None]).transpose(1,2).float()
    count=t.float().log1p()[:,None]
    context=torch.cat((count,p[:,:,0],p[:,:,0]-p[:,:,1],p.sum(2)),1)
    x=torch.cat((v,v.sqrt(),torch.log1p(100*v),(v>0).float(),best,
        context[:,None].expand(-1,k.size(1),-1)),2)
    return k,x,context,total
class Rank(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(8*m+1,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.misc=nn.Sequential(nn.Linear(3*m+1,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,c,p,t):
        k,x,context,total=feats(c,p,t)
        a=self.local(x).squeeze(-1).masked_fill(total<=0,-100.)
        return k,torch.cat((a,self.misc(context)),1),total

def chunks(d):
    ids,n,y,c,p=d[:5]
    t=np.arange(len(c))-np.repeat(n.cumsum()-n,n)+1
    if len(d)==6:t=np.column_stack((t,d[5]))
    return [torch.as_tensor(z,device='cuda') for z in (c.astype('int64'),p,t,np.repeat(y,n))]
def train(d,net=None):
    if net is None:net=Rank(d[3].shape[1])
    net=net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01,fused=True)
    c,p,t,y=chunks(d)
    for ep in range(14):
        if ep in (9,12):opt.param_groups[0]['lr']*=.25
        total=0
        for j in torch.randperm(len(c),device='cuda').split(2048):
            k,a,_=net(c[j],p[j],t[j])
            match=k==y[j,None]
            target=torch.where(match.any(1),match.long().argmax(1),k.size(1))
            loss=nn.functional.cross_entropy(a,target)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=loss.detach()*len(j)
        log(epoch=ep+1,loss=float(total)/len(c),peak_MB=torch.cuda.max_memory_allocated()//2**20)
    return net.eval()

@torch.inference_mode()
def infer(d,net):
    c,p,t,_=chunks(d)
    cats=[];pr=[];votes=[]
    for j in torch.arange(len(c),device='cuda').split(4096):
        k,z,total=net(c[j],p[j],t[j])
        q,r=z.softmax(1)[:,:-1].topk(5)
        cats.append(k.gather(1,r).cpu().numpy().astype('int16'))
        pr.append(q.cpu().numpy())
        votes.append((c[j,:,0]==k.gather(1,r[:,:1])).float().mean(1).cpu().numpy())
    c0=np.concatenate(cats);p0=np.concatenate(pr)
    # Stop input: ranker history and agreement of the two main modalities with it.
    r=Replay(d[1],d[2],c0,p0)
    xt,_=features(d[1],np.stack([c0,d[3][:,0]],1),np.stack([p0,d[4][:,0]],1))
    xb,_=features(d[1],np.stack([c0,d[3][:,1]],1),np.stack([p0,d[4][:,1]],1))
    return r,p0,torch.from_numpy(np.column_stack((xt,xb[:,10:],np.concatenate(votes))).astype('f'))
def trainwait(d,net):
    r,_,x=infer(d,net)
    m=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
    a=(r.top[:,0]==np.repeat(r.y,r.n)).astype('int64')
    keep=np.ones(len(a),bool);keep[r.end]=False
    j=np.flatnonzero(keep)
    y=torch.from_numpy(a[j+1]-a[j]+1)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(12):
        for i in torch.randperm(len(j)).split(2048):
            loss=nn.functional.cross_entropy(m(x[j[i.numpy()]]),y[i])
            opt.zero_grad();loss.backward();opt.step()
    return m.eval()

@torch.inference_mode()
def evalsplit(d,net,m,params=None):
    r,p,x=infer(d,net)
    w=m(x).softmax(1).numpy()
    scores={'confidence':r.confidence,'value':w[:,0]-w[:,2]}
    if params is None:
        params=[dict(rule=rule,k=k,q=calibrate(r,v,k)) for rule,v in scores.items() for k in BUD]
    acts=[stop(r,scores[u['rule']],u['q']) for u in params]
    metrics=dict(curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']],
                 policies=[dict(**u,**r.measure(i)) for u,i in zip(params,acts)])
    return metrics,params,r,p,acts

def main(mode="single"):
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(.067)
    paths=src+[Path(p) for p in sys.argv[2:]]
    val=load('val',paths,mode)
    idx=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    assert len(np.unique(idx))==103500
    net=train(subset(val,idx[:,:150].ravel()))
    m=trainwait(subset(val,idx[:,150:230].ravel()),net)
    a,params,*_=evalsplit(subset(val,idx[:,230:].ravel()),net,m)
    save(dict(net=net.state_dict(),wait=m.state_dict()),out/'model.pt')
    write(dict(seed=42,split_seed=3042,mode=mode,models=list(map(str,paths)),thresholds=params,calibration=a,
        sha256=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()),out/'frozen.json')
    log(calibration=a['curves'][-1])
    test=load('test',paths,mode)
    assert not np.intersect1d(test[0],val[0]).size
    result,_,r,p,acts=evalsplit(test,net,m,params)
    with np.load(V/'aug29_fusion/geometry/test.npz') as z:
        assert np.array_equal(test[0],z['ids'])
        base=Replay(z['n'],z['y'],z['top'],z['prob'])
        for item in result['curves']:
            k=item['k']
            item['paired_vs_trv_geometry']=paired(base.top[base.fixed(k),0]==base.y,r.top[r.fixed(k),0]==r.y)
    for item,j in zip(result['policies'],acts):
        item['vs_fixed']=paired(r.top[r.fixed(item['k']),0]==r.y,r.top[j,0]==r.y)
    np.savez(out/'test.npz',ids=test[0],n=test[1],y=test[2],top=r.top,prob=p,stops=np.stack(acts))
    write(result,out/'results.json')
    log(full=result['curves'][-1],k3=result['curves'][2],value=result['policies'][5])
if __name__=='__main__':main()