"""Full drawings only. Class-specific correction and changes in votes, on the same held-out originals as done30."""
from pathlib import Path
import time,hashlib,json
import numpy as np
import torch
from torch import nn
from study import stack30 as s, done30 as d
from study.long_compare import paired
from study.fast_eval import write
R=Path("runs")
OUT=R/"expert31"
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def lasttwo(paths,split):
    ids,n,y,c,p=s.load(split,paths)
    assert np.array_equal(y,np.repeat(np.arange(345),300))
    j=n.cumsum()-1
    rows=np.column_stack([j,j-(n>1)])
    assert (rows[:,1]>=j-n+1).all()
    return ids,y,n,c[rows].reshape(len(y),-1,5),p[rows].reshape(len(y),-1,5)

class Specialist(s.Rank):
    def __init__(self,m,personal):
        super().__init__(m)
        self.personal=personal
        self.delta=nn.Sequential(nn.Linear(2*m+4,32),nn.SiLU(),nn.Linear(32,1))
        self.affinity=nn.Embedding(345,m+1)
        nn.init.zeros_(self.affinity.weight)
    def forward(self,c,p,t):
        k,x,ctx,total=s.feats(c,p,t)
        m=c.size(1)
        v=x[:,:,:m];a,b=v.chunk(2,dim=2)
        change=a-b
        prev=torch.cat([change,change.abs(),torch.log1p(100*a)-torch.log1p(100*b),a*b,
           a.mean(-1,keepdim=True),b.mean(-1,keepdim=True),change.amax(-1,keepdim=True),change.amin(-1,keepdim=True)],2)
        logits=self.local(x).squeeze(-1)+self.delta(prev).squeeze(-1)
        if self.personal:
            # Class-specific offsets learn which class each component tends to over-report.
            bias=self.affinity(k)
            logits=logits+bias[:,:,0]+((v-v.mean(-1,keepdim=True))*bias[:,:,1:]).sum(-1)/m**.5
        logits=logits.masked_fill(total<=0,-100.)
        return k,torch.cat((logits,self.misc(ctx)),1),total

@torch.inference_mode()
def scores(net,pack,j):
    c,p,t,y=pack
    vals=[]
    for b in j.split(1024):
        k,z,_=net(c[b],p[b],t[b])
        prob=z.softmax(-1)[:,:-1]
        vals.append(prob.new_zeros(len(b),345).scatter_(1,k,prob).cpu().numpy())
    return np.vstack(vals)
def data(a):
    return [torch.as_tensor(x,device='cuda') for x in (a[3].astype('int64'),a[4],a[2],a[1])]
def fit(pack,train,val,seed,personal):
    torch.manual_seed(seed)
    c,p,t,y=pack
    net=Specialist(c.size(1),personal).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03,fused=True)
    best=-1;curve=[]
    for e in range(22):
        if e in (14,19):opt.param_groups[0]['lr']*=.30
        net.train()
        for j in train[torch.randperm(len(train),device='cuda')].split(1024):
            k,z,_=net(c[j],p[j],t[j]);eq=k==y[j,None]
            loss=nn.functional.cross_entropy(z,torch.where(eq.any(1),eq.long().argmax(1),k.size(1)))
            if personal:loss=loss+.02*net.affinity.weight.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if e in (7,13,18,21):
            net.eval()
            result=scores(net,pack,val)
            h=int((result.argmax(1)==y[val].cpu().numpy()).sum())
            curve.append([e+1,h])
            if h>best:
                state={k:v.cpu().clone() for k,v in net.state_dict().items()}
                best=h;epoch=e+1
    print('val',personal,seed,epoch,best/len(val),flush=True)
    net.load_state_dict(state)
    return net.eval(),dict(seed=seed,epoch=epoch,curve=curve)
def groups(models,pack,j):
    base=scores(models['baseline'],pack,j)
    yield 'baseline',base
    for tag in ['change','specialist']:
        prob=sum(scores(models[tag+str(seed)],pack,j) for seed in (42,73,91))/3
        yield tag,prob
        yield 'blend_'+tag,(prob+base)/2
def run(name):
    orig=R/'done30'/name
    dest=OUT/name
    dest.mkdir(exist_ok=True,parents=True)
    cfg=read(orig/'frozen.json')
    assert cfg['sha256']==sha(orig/'model.pt')
    paths=list(map(Path,cfg['paths']))
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    train,val=[torch.as_tensor(i.ravel(),device='cuda') for i in [order[:,:200],order[:,200:]]]
    v=lasttwo(paths,'val')
    valid=v[0];pack=data(v)
    base=s.Rank(2*len(paths)).cuda()
    base.load_state_dict(torch.load(orig/'model.pt',map_location='cpu',weights_only=True)['history'])
    models={'baseline':base.eval()};meta={}
    for tag in ['change','specialist']:
        for seed in (42,73,91):
            key=tag+str(seed)
            models[key],meta[key]=fit(pack,train,val,seed,tag=='specialist')
    acc={k:float((p.argmax(1)==v[1][order[:,200:].ravel()]).mean()) for k,p in groups(models,pack,val)}
    assert abs(acc['baseline']-cfg['summary']['history']['acc'])<1.e-7
    selected=max(acc,key=acc.get)
    s.save({k:net.state_dict() for k,net in models.items()},dest/'model.pt')
    write(dict(paths=cfg['paths'],fit_per_class=200,hold_per_class=100,seed=3042,models=meta,validation=acc,selected=selected,sha256=sha(dest/'model.pt')),dest/'frozen.json')
    print(name,'frozen',acc,selected,flush=True)
    del v,pack
    test=lasttwo(paths,'test');assert not np.intersect1d(valid,test[0]).size
    pack=data(test);y=test[1]
    preds={k:p.argmax(1).astype('int16') for k,p in groups(models,pack,torch.arange(len(y),device='cuda'))}
    with np.load(orig/'decisions.npz') as z:
        assert np.array_equal(z['ids'],test[0]) and np.array_equal(z['history'],preds['baseline'])
    result={k:paired(preds['baseline']==y,p==y) for k,p in preds.items()}
    np.savez_compressed(dest/'decisions.npz',ids=test[0],y=y,**preds)
    write(dict(selected=selected,results=result),dest/'results.json')
    print(name,'test',selected,result[selected],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.078)
    for name in ['addmatched30','purejoint30','addall30']:
        for _ in range(480):
            if (R/'done30'/name/'results.json').exists():break
            time.sleep(30)
        else:raise TimeoutError(name)
        if not (OUT/name/'results.json').exists():run(name)