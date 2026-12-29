"""Feature-level fusion of a frozen Transformer and ResNet. Train on train only.
The two linear heads supply an initialization anchor. A shared 896 -> 512
nonlinear projection learns a residual and an input-dependent view weight.
"""
import json, time, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.joint30_cache import OUT, SOURCES, init, networks, sha, log, write
from study.fast_eval import Replay, BUDGETS

class Joint(nn.Module):
    def __init__(self,heads):
        super().__init__()
        self.t,self.r=heads
        self.t.requires_grad_(False);self.r.requires_grad_(False)
        self.norm1=nn.LayerNorm(384)
        self.norm2=nn.LayerNorm(512)
        self.features=nn.Sequential(nn.Dropout(.18),nn.Linear(896,512),
                                    nn.LayerNorm(512),nn.GELU(),nn.Dropout(.35))
        self.readout=nn.Linear(512,346)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
    def forward(self,z,mode='learned'):
        x,y=z.split((384,512),dim=1)
        a,b=self.t(x).float(),self.r(y).float()
        if mode=='late':return ((a.softmax(1)+b.softmax(1))*.5).clamp_min(1e-20).log()
        if mode=='logits':return (a+b)*.5
        v=torch.cat([self.norm1(x),self.norm2(y)],dim=1)
        delta=self.readout(self.features(v)).float()
        g=.5+.3*delta[:,345:].tanh()
        return g*a+(1-g)*b+delta[:,:345]

def load(split):
    for _ in range(1800):
        if (OUT/(split+'.json')).is_file():break
        time.sleep(3)
    data=dict(np.load(OUT/(split+'.meta.npz')))
    h=np.load(OUT/(split+'.npy'),mmap_mode='c')
    assert h.shape==(len(data['rows']),896)
    if split!='train':
        assert np.array_equal(data['rows'],np.repeat(np.arange(len(data['n'])),data['n']))
        assert np.array_equal(data['t'],np.arange(len(h))-(data['n'].cumsum()-data['n'])[data['rows']]+1)
    return data,torch.from_numpy(h).cuda()

def save(obj,p):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,p)

@torch.inference_mode()
def validate(net,data,h,mode='learned'):
    net.eval()
    n=data['n']; y=torch.as_tensor(data['y'],device='cuda')
    res={}
    for key,k in [('k3',3),('full',None)]:
        index=n.cumsum()-1 if not k else n.cumsum()-n+np.minimum(n,k)-1
        pred=[]
        for j in torch.as_tensor(index,device='cuda').split(4096):
            pred.append(net(h[j].float(),mode).argmax(1))
        res[key]=float((torch.cat(pred)==y).float().mean())
    res['objective']=(res['k3']+res['full'])/2
    return res

def replay(work,split,data,probs):
    v,c=probs.topk(5)
    top=c.cpu().numpy().astype('int16');prob=v.cpu().numpy()
    np.savez(work/(split+'.npz'),ids=data['ids'],y=data['y'],n=data['n'],top=top,prob=prob)
    rep=Replay(data['n'],data['y'],top,prob)
    if split=='val':
        thresholds=[dict(rule='confidence',k=k,q=rep.fit('confidence',k)) for k in BUDGETS]
        saveinfo={'thresholds':thresholds}
        if (work/'model.pt').exists():saveinfo['sha256']=sha(work/'model.pt')
        write(saveinfo,work/'frozen.json')
    else:thresholds=json.loads((work/'frozen.json').read_text())['thresholds']
    curves=[dict(k=k,**rep.measure(rep.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**p,**rep.measure(rep.stop(p['rule'],p['q']))) for p in thresholds]
    result=dict(name=work.name,split=split,curves=curves,policies=policies)
    write(result,work/('results.json' if split=='test' else 'validation.json'))
    log(mode=work.name,split=split,k3=curves[2]['acc'],full=curves[-1]['acc'],early=policies[1]['acc'])

@torch.inference_mode()
def evaluate(net,data,h,mode,split):
    net.eval()
    work=OUT/mode
    work.mkdir(exist_ok=True)
    p=torch.cat([net(z.float(),mode).softmax(1) for z in h.split(4096)])
    replay(work,split,data,p)

def main():
    init();torch.manual_seed(3030)
    enc,heads,source=networks()
    del enc
    net=Joint(heads).cuda()
    work=OUT/'learned'
    work.mkdir(parents=True,exist_ok=True)
    args=dict(source=source,seed=3030,epochs=6,batch=2048,lr=.001,wd=.045,smoothing=.015,
              select='mean of val k3 and val full',trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    write(args,work/'config.json')
    train,X=load('train')
    y=torch.as_tensor(train['y'][train['rows']],device='cuda')
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=args['lr'],weight_decay=args['wd'],fused=True)
    best=-1
    for epoch in range(1,1+args['epochs']):
        net.train();started=time.time()
        batches=torch.randperm(len(y),device='cuda').split(args['batch'])
        total=0
        for j,idx in enumerate(batches):
            frac=(epoch-1+j/len(batches))/args['epochs']
            opt.param_groups[0]['lr']=args['lr']*(.06+.94*(1+math.cos(math.pi*frac))/2)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(X[idx].float())
                loss=F.cross_entropy(pred,y[idx],label_smoothing=args['smoothing'])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=loss.detach()*len(idx)
            if j in [0,100]:log(epoch=epoch,batch=j,loss=float(loss.detach()))
        if epoch==1:
            val,V=load('val')
            assert not np.intersect1d(val['ids'],train['ids']).size
            for mode in ('late','logits'):log(mode=mode,split='val',**validate(net,val,V,mode))
        metrics=validate(net,val,V)
        row=dict(epoch=epoch,seconds=time.time()-started,loss=float(total)/len(y),train_n=len(y),val_n=len(val['ids']),
                 peakMiB=torch.cuda.max_memory_reserved()//2**20,**metrics)
        log(**row)
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if metrics['objective']>best:
            best=metrics['objective'];save(net.state_dict(),work/'model.pt');write(row,work/'chosen.json')
    del X,train
    net.load_state_dict(torch.load(work/'model.pt',weights_only=True,map_location='cpu'))
    for mode in ('late','logits','learned'):evaluate(net,val,V,mode,'val')
    del V
    test,T=load('test')
    assert not np.intersect1d(val['ids'],test['ids']).size
    for mode in ('late','logits','learned'):evaluate(net,test,T,mode,'test')
    print('done',flush=True)

if __name__=='__main__':main()
