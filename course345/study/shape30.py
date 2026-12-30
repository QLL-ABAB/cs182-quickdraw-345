"""Finished-drawing ablation: do class-conditional drawing statistics help rerank?
Train class histograms strictly on 483k training originals. Never used for online decisions.
"""
import numpy as np, json, torch, time,sys,hashlib
from torch import nn
from pathlib import Path
from study.stack30 import feats,load,src,save
from study.done30 import extra,mirrors,write,paired
R=Path('runs')
D=R/'shape30'
def descriptors(i,split):
    with np.load(Path('fastdata')/split/f'{i:03}.npz') as z:
        xy=z['xy'].astype('f');n=z['n'];size=z['sizes'];ids=z['ids']
    last=n.cumsum()-1;first=last-n+1
    ends=size.cumsum()-1;starts=ends-size+1
    a=starts[first];b=ends[last]
    assert np.all(b>=a)
    def length(x):return np.sqrt(np.square(x).sum(-1))
    step=xy-np.roll(xy,1,axis=0);step[starts]=0
    w=length(step)
    ls=np.add.reduceat(w,starts)
    lens=np.add.reduceat(ls,first)
    extent=np.maximum.reduceat(xy,a)-np.minimum.reduceat(xy,a)
    delta=xy[ends]-xy[starts]
    d=length(delta)
    closed=np.add.reduceat((d<.2*ls)&(size>3),first)
    ns=xy[starts];ne=xy[ends]
    dots=np.add.reduceat(size<=2,first)
    aspect=(extent[:,0]+4)/(extent[:,1]+4)
    return ids,np.column_stack([n,b-a+1,size[last],size[first],aspect,lens,ls[last],ls[first],dots,closed,
        ns[first]/255.,ne[last]/255.,ls[last]/(lens+1),d[last]/(ls[last]+1),d[first]/(ls[first]+1),
        np.add.reduceat(abs(step[:,0]),a)/(lens+1),np.add.reduceat(d,first)/(lens+1),
        (b-a+1)/n]).astype('f')
def raw(split):
    ids,stats=zip(*(descriptors(i,split) for i in range(345)))
    return np.concatenate(ids),np.concatenate(stats)
def train_stats():
    ids,x=raw('train')
    assert len(np.unique(ids))==483000
    bins=np.quantile(x,np.arange(1,16)/16,axis=0).astype('f')
    tables=[]
    for j in range(x.shape[1]):
        idx=np.searchsorted(bins[:,j],x[:,j])
        ct=np.bincount(np.arange(len(x))//1400*16+idx,minlength=345*16).reshape(345,16)+5.
        tables.append(np.log(ct/ct.mean(0)))
    return ids,bins,np.stack(tables).astype('f')
def prepare(models,split,bins,tables):
    d=load(split,models)
    ids,g=raw(split)
    assert np.array_equal(ids,d[0])
    js=np.stack([np.searchsorted(bins[:,j],g[:,j]) for j in range(g.shape[1])],1)
    idx=d[1].cumsum()-1
    now=d[3][idx].astype('int64');p=d[4][idx];end=d[1]
    prev=idx-(end>1)
    c2=d[3][prev];p2=d[4][prev]
    rows=np.arange(len(ids))
    cols=[];ctx=[];kl=[]
    for start in range(0,len(idx),2048):
        r=rows[start:start+2048]
        c=torch.as_tensor(now[r],device='cuda')
        f=torch.as_tensor(p[r],device='cuda')
        k,x,context,tot=feats(c,f,torch.as_tensor(end[r],device='cuda'))
        # Previous two steps and historical peak/average for current candidate classes.
        candidates=k.cpu().numpy()
        last=np.zeros((len(r),345),'f')
        np.add.at(last,(np.arange(len(r))[:,None],c2[r].reshape(len(r),-1)),p2[r].reshape(len(r),-1)/c.size(1))
        col=np.take_along_axis(last,candidates,1)
        curr=tot.cpu().numpy()/c.size(1)
        # Only gather the earlier observations of each individual drawing.
        st=idx[r]-end[r]+1
        hist=[]
        for off in (2,3):
            z=np.maximum(idx[r]-off,st)
            votes=np.zeros_like(last)
            np.add.at(votes,(np.arange(len(r))[:,None],d[3][z].reshape(len(r),-1)),d[4][z].reshape(len(r),-1)/c.size(1))
            hist.append(np.take_along_axis(votes,candidates,1))
        scalar=np.stack([curr,col,curr-col,np.sqrt(col),np.log1p(curr*100)-np.log1p(col*100),*hist],-1)
        values=tables[np.arange(len(tables))[None,None,:],candidates[:,:,None],js[r,None,:]]
        x0=x.cpu().numpy()
        cols.append(np.concatenate((x0,scalar,values),2).astype('f'))
        ctx.append(context.cpu().numpy());kl.append(candidates)
    return ids,d[2],np.vstack(kl),np.vstack(cols),np.vstack(ctx)
class Head(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(w,96),nn.SiLU(),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        return self.head(x).squeeze(-1).masked_fill(x.abs().sum(-1)==0,-100.)
def tensor(d,nv,include):
    ids,y,k,x,ctx=d
    xx=x.copy()
    if not include:xx[:,:,-nv:]=0
    # Entries with no prediction from any component aren't legitimate candidates.
    m=(ctx.shape[-1]-1)//3
    xx[xx[:,:,:m].sum(-1)==0]=0.
    return [torch.as_tensor(z,device='cuda') for z in (y,k,xx)]
@torch.inference_mode()
def predict(net,y,k,x,s):
    pred=[]
    for j in s.split(2048):
        pred.append(k[j].gather(1,net(x[j]).argmax(1,keepdim=True))[:,0])
    return torch.cat(pred)
def fit(d,nv,include):
    torch.manual_seed(42)
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    a,b=[torch.as_tensor(idx.ravel(),device='cuda') for idx in [order[:,:200],order[:,200:]]]
    y,k,x=tensor(d,nv,include)
    eq=k==y[:,None];a=a[eq[a].any(1)];target=eq.long().argmax(1)
    net=Head(x.size(2)).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05,fused=True)
    best=-1;stats=[]
    for ep in range(20):
        if ep in (11,17):opt.param_groups[0]['lr']*=.35
        net.train()
        for j in a[torch.randperm(len(a),device='cuda')].split(1024):
            loss=nn.functional.cross_entropy(net(x[j]),target[j])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if ep in (6,10,16,19):
            net.eval()
            h=predict(net,y,k,x,b)==y[b]
            v=int(h.sum())
            stats.append(dict(epoch=ep+1,val_correct=v,val_acc=v/len(b)))
            if v>best:
                best=v;chosen=ep+1;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval(),dict(training_candidates=len(a),epoch=chosen,curve=stats,acc=best/len(b))
def run(name,plus,trainids,bins,tables):
    out=D/name;out.mkdir(exist_ok=True,parents=True)
    models=src+[R/k for k in plus]
    d=prepare(models,'val',bins,tables)
    ids=d[0]
    nets={};meta={}
    modes={'history':False,'with_geometry':True}
    for tag,val in modes.items():
        nets[tag],meta[tag]=fit(d,len(tables),val)
        print(name,tag,meta[tag],flush=True)
    del d
    selected=max(meta,key=lambda tag:meta[tag]['acc'])
    save(dict(models={tag:net.state_dict() for tag,net in nets.items()},bins=torch.from_numpy(bins),tables=torch.from_numpy(tables)),out/'model.pt')
    write(dict(bins=16,source=list(map(str,models)),selected=selected,summary=meta,sha256=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()),out/'frozen.json')
    d=prepare(models,'test',bins,tables)
    assert len(np.unique(np.concatenate((ids,trainids,d[0]))))==690000
    old=np.load('runs/aug29_fusion/geometry/test.npz')
    assert np.array_equal(old['ids'],d[0])
    orig=old['top'][old['n'].cumsum()-1,0]==old['y']
    report={};pred={}
    for tag,val in modes.items():
        y,k,x=tensor(d,len(tables),val)
        pred[tag]=predict(nets[tag],y,k,x,torch.arange(len(y),device='cuda')).cpu().numpy()
        h=pred[tag]==d[1]
        report[tag]=dict(acc=h.mean(),correct=int(h.sum()),n=len(h),vs_8224=paired(orig,h))
        del x
    np.savez_compressed(out/'decisions.npz',ids=d[0],y=d[1],old=orig,**pred)
    write(dict(selected=selected,results=report,paired=paired(pred['history']==d[1],pred['with_geometry']==d[1])),out/'results.json')
    print(name,selected,report,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.056)
    stats=train_stats()
    for name,plus in [('seven',[]),('flips',mirrors),('extended',extra)]:
        if (D/name/'results.json').exists():continue
        for _ in range(900):
            if (R/'done30'/name/'results.json').exists():break
            time.sleep(25)
        else:raise TimeoutError(name)
        run(name,plus,*stats)