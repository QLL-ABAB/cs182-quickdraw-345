"""A tiny controller for the same two frozen encoders as joint30.
Unlike the feature head it sees only current scores and t. It cannot see n.
"""
import time, json, math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from study.joint30 import init, networks, OUT, log, write, save, replay, load

class Route(nn.Module):
    def __init__(self,heads):
        super().__init__()
        self.a,self.b=heads
        self.a.requires_grad_(False);self.b.requires_grad_(False)
        self.gate=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,h,t):
        x,y=h.float().split([384,512],1)
        a,b=self.a(x),self.b(y)
        p,q=a.softmax(1),b.softmax(1)
        pa,ia=p.topk(2)
        pb,ib=q.topk(2)
        v=torch.stack((t.float().log1p(),pa[:,0],pb[:,0],
                       pa[:,0]-pa[:,1],pb[:,0]-pb[:,1],(ia[:,0]==ib[:,0]).float(),
                       p.gather(1,ib[:,:1]).squeeze(1),q.gather(1,ia[:,:1]).squeeze(1),
                       (pa[:,0]-pb[:,0]).abs(),(p*q).sum(1)),1)
        z=self.gate(v)
        g=z[:,:1].sigmoid()
        scale=1.+.75*z[:,1:].tanh()
        return scale*(g*a+(1.-g)*b),g[:,0]

@torch.inference_mode()
def predict(net,meta,X,index):
    net.eval()
    t=torch.as_tensor(meta['t'],device='cuda')
    logits=[];gate=[]
    for j in torch.as_tensor(index,device='cuda').split(4096):
        a,g=net(X[j],t[j]);logits.append(a);gate.append(g)
    return torch.cat(logits),torch.cat(gate)

def main():
    init();torch.manual_seed(3030)
    enc,heads,source=networks()
    del enc
    net=Route(heads).cuda()
    work=OUT/'route'
    work.mkdir(exist_ok=True,parents=True)
    args=dict(source=source,seed=3030,epochs=6,batch=2048,lr=.006,wd=.045,smoothing=.015,
              select='mean of val k3 and val full',trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    write(args,work/'config.json')
    for _ in range(2400):
        if (OUT/'learned/results.json').is_file():break
        time.sleep(2)
    assert (OUT/'learned/results.json').is_file()
    train,X=load('train')
    val,V=load('val')
    assert not np.intersect1d(val['ids'],train['ids']).size
    y=torch.as_tensor(train['y'][train['rows']],device='cuda')
    t=torch.as_tensor(train['t'],device='cuda')
    opt=torch.optim.AdamW(net.gate.parameters(),lr=args['lr'],weight_decay=args['wd'],fused=True)
    best=-1
    for epoch in range(1,1+args['epochs']):
        net.train();start=time.time()
        batches=torch.randperm(len(y),device='cuda').split(args['batch'])
        total=0
        for j,idx in enumerate(batches):
            frac=(epoch-1+j/len(batches))/args['epochs']
            opt.param_groups[0]['lr']=args['lr']*(.06+.94*(1+math.cos(math.pi*frac))/2)
            pred,g=net(X[idx],t[idx])
            loss=F.cross_entropy(pred,y[idx],label_smoothing=args['smoothing'])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=loss.detach()*len(idx)
        stats={}
        n=val['n']
        for key,index in [('k3',n.cumsum()-n+np.minimum(n,3)-1),('full',n.cumsum()-1)]:
            pred,g=predict(net,val,V,index)
            stats[key]=float((pred.argmax(1).cpu().numpy()==val['y']).mean())
            stats['point_weight_'+key]=float(g.mean())
        stats['objective']=(stats['k3']+stats['full'])/2
        row=dict(epoch=epoch,seconds=time.time()-start,loss=float(total)/len(y),train_n=len(y),val_n=len(n),
                 peakMiB=torch.cuda.max_memory_reserved()//2**20,**stats)
        log(**row)
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if row['objective']>best:
            best=row['objective'];save(net.state_dict(),work/'model.pt');write(row,work/'chosen.json')
    del X
    net.load_state_dict(torch.load(work/'model.pt',weights_only=True,map_location='cpu'))
    def final(split,data,h):
        a,g=predict(net,data,h,np.arange(len(h)))
        replay(work,split,data,a.softmax(1))
        ww={str(k):dict(n=int((data['t']==k).sum()),point=float(g[torch.as_tensor(data['t']==k,device='cuda')].mean())) for k in range(1,11)}
        write(ww,work/(split+'_weight.json'))
    final('val',val,V)
    del V
    test,T=load('test')
    for prev in (train,val):assert not np.intersect1d(prev['ids'],test['ids']).size
    final('test',test,T)
    print('done',flush=True)

if __name__=='__main__':main()
