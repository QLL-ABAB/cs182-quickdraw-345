"""Shared class scorer. Input is only the available prefix, previous prefix and budget."""
import torch
from torch import nn
from torch.nn import functional as F

K=16
ARMS=("now","history","count","both")
SINGLE=("coord_now","coord_both")

def encode(z,steps,k3):
    """z: B x 2 x 3 x 345 logits, current then previous. steps is the visible stroke count."""
    p=z.softmax(-1)
    cur,prev=p.unbind(1)
    avg=.4*cur[:,0]+.4*cur[:,1]+.2*cur[:,2]
    mass,ids=avg.topk(K,1)
    ix=ids[:,None,None,:].expand(-1,2,3,-1)
    prob=p.gather(3,ix).transpose(2,3)
    gap=(z.gather(3,ix)-z.amax(-1,keepdim=True)).transpose(2,3)/6.
    best=p.topk(2,dim=3).values.flatten(2)
    a,b=prob.unbind(1)
    u,v=gap.unbind(1)
    common=torch.cat((a,u,torch.log1p(100*a)/4.6),2)
    history=torch.cat((b,v,a-b,u-v,torch.log1p(100*b)/4.6),2)
    t=steps.float()
    context=torch.cat((best[:,0],torch.log1p(t)[:,None],(t==1).float()[:,None],
                       torch.full_like(t[:,None],float(k3)),best[:,1]),1)
    # 0..11 for complete drawings; 12..14 for the capped task. Never read future n.
    bucket=(steps-1).clamp(0,2)+12 if k3 else (steps-1).clamp(0,11)
    # Aggregate omitted probability as an auxiliary outcome, retaining all training labels.
    base=torch.cat((mass,(1-mass.sum(1,keepdim=True)).clamp_min(1.e-7)),1).clamp_min(1.e-9).log()
    return torch.cat([common,history],2),context,bucket,ids,base

class Head(nn.Module):
    def __init__(self,arm):
        super().__init__()
        key=arm.removeprefix("coord_")
        self.history=key in ("history","both")
        self.count=key in ("count","both")
        self.ctx=nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,64))
        self.inp=nn.Linear(24,32)
        self.rank=nn.Sequential(nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
        self.offset=nn.Embedding(345,15)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)

    def forward(self,x,ctx,bucket,ids,base):
        if not self.history:
            x=torch.cat([x[:,:,:9],torch.zeros_like(x[:,:,9:])],2)
            ctx=torch.cat([ctx[:,:9],torch.zeros_like(ctx[:,9:])],1)
        shift,gate=self.ctx(ctx).chunk(2,1)
        h=F.silu(self.inp(x)+shift[:,None])
        diff=(h-h.amax(1,keepdim=True))*gate[:,None].sigmoid()
        adj=self.rank(torch.cat([h,diff],2)).squeeze(2)
        if self.count:
            adj=adj+self.offset.weight[ids,bucket[:,None]]
        return base+F.pad(adj,(0,1))
