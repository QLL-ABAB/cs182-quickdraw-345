"""Independent course-scale implementation of Qu et al., SketchXAI (CVPR 2023).
Visible prefix -> per-stroke BiLSTM + starting position + ordinal -> Tiny ViT.
No downloaded weights. All points, even in long strokes, are retained.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence


class Drawings:
    def __init__(self, split, device="cuda", arrays=None):
        if arrays is None:
            buffers={k:[] for k in ("ids","xy","n","sizes")}
            for i in range(345):
                with np.load(Path("fastdata")/split/f"{i:03d}.npz") as f:
                    for k in buffers:
                        buffers[k].append(f[k])
            arrays={k:np.concatenate(v) for k,v in buffers.items()}
            arrays["y"]=np.repeat(np.arange(345),len(arrays["n"])//345)
            assert len(arrays["n"])==(483000 if split=="train" else 103500)
        self.ids,self.y=arrays["ids"],arrays["y"]
        self.n=arrays["n"].astype(np.int64)
        self.s=arrays["sizes"].astype(np.int64)
        self.first=self.n.cumsum()-self.n
        self.begin=self.s.cumsum()-self.s
        self.device=device
        self.xy=torch.as_tensor(arrays["xy"],device=device)
        assert self.s.sum()==len(self.xy) and self.n.sum()==len(self.s)
        assert self.n.max()<=196 and self.s.min()>=1

    def batches(self, rows, t, batch, rng=None):
        # Groups affect padding only. No length of an unseen stroke enters a model.
        cost=self.begin[self.first[rows]+t-1]+self.s[self.first[rows]+t-1]-self.begin[self.first[rows]]
        group=np.searchsorted([4,8,16,32,64,128],t)
        chunks=[]
        for g in np.unique(group):
            take=np.flatnonzero(group==g)
            points=np.cumsum(cost[take])
            j=0
            while j<len(take):
                limit=48000+(points[j-1] if j else 0)
                h=min(len(take),j+batch,max(j+1,int(np.searchsorted(points,limit,side='right'))))
                chunks.append(take[j:h])
                j=h
        if rng is not None:rng.shuffle(chunks)
        return chunks

    def make(self, rows, t, augment=False):
        # Build a time-major packed batch directly; no padding inside strokes.
        b=len(rows)
        owner=np.repeat(np.arange(b),t)
        rank=np.arange(len(owner))-np.repeat(t.cumsum()-t,t)
        st=self.first[rows[owner]]+rank
        size=self.s[st]
        order=np.argsort(-size,kind="stable")
        hist=np.bincount(size)
        counts=hist[:0:-1].cumsum()[::-1].copy()
        time=np.repeat(np.arange(len(counts)),counts)
        which=order[np.arange(len(time))-np.repeat(counts.cumsum()-counts,counts)]
        idx=self.begin[st[which]]+time
        # One host->device transfer per index group.
        def put(a):return torch.as_tensor(a,device=self.device)
        stroke,first,last,pos=put(np.stack([which,time==0,time==size[which]-1,idx]))
        who,ordinal,start=put(np.stack([owner,rank,self.begin[st]]))
        pts=self.xy[pos].float()
        groups=who[stroke]
        index=groups[:,None].expand(-1,2)
        lo=pts.new_full((b,2),256).scatter_reduce_(0,index,pts,reduce='amin')
        hi=pts.new_full((b,2),-1).scatter_reduce_(0,index,pts,reduce='amax')
        scale=(hi-lo).amax(1,keepdim=True).clamp_min(1)
        xy=(2*self.xy[start].float()-lo[who]-hi[who])/scale[who]
        # At pen-down the relative displacement is zero, never a jump to the next stroke.
        prev=self.xy[(pos-1).clamp_min(0)].float()
        delta=(pts-prev)*(1-first[:,None])*2/scale[groups]
        if augment:
            ang=(torch.rand(b,device=self.device)-.5)*.28
            c,s=ang.cos(),ang.sin()
            rot=torch.stack([c,s,-s,c],1).view(b,2,2)
            def turn(a,i):return (a[:,:,None]*rot[i]).sum(1)
            xy=turn(xy,who)
            delta=turn(delta,groups)
        packed=torch.cat([delta,(1-last[:,None]).float(),last[:,None].float()],1)
        return (packed,torch.from_numpy(counts),stroke,xy,who,ordinal,put(t),int(t.max()))


class Block(nn.Module):
    def __init__(self,w=192):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.qkv=nn.Linear(w,3*w)
        self.out=nn.Linear(w,w)
        self.ff=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,4*w),nn.GELU(),nn.Linear(4*w,w))

    def forward(self,h,mask):
        b,n,w=h.shape
        q,k,v=self.qkv(self.norm(h)).reshape(b,n,3,3,w//3).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        h=h+self.out(z.transpose(1,2).reshape(b,n,w))
        return h+self.ff(h)


class StrokeTiny(nn.Module):
    def __init__(self,drop='none',w=192):
        super().__init__()
        assert drop in ('none','shape','location','order')
        self.drop=drop
        self.rnn=nn.LSTM(4,w//2,2,bidirectional=True)
        self.where=nn.Linear(2,w)
        self.when=nn.Embedding(196,w)
        self.cls=nn.Parameter(torch.zeros(1,1,w))
        self.layers=nn.ModuleList([Block(w) for _ in range(12)])
        self.norm=nn.LayerNorm(w)
        self.head=nn.Linear(w,345)
        nn.init.normal_(self.when.weight,std=.02)
        nn.init.normal_(self.cls,std=.02)
        nn.init.zeros_(self.where.bias)
        nn.init.normal_(self.where.weight,std=.15)
        for mod,key in [(self.rnn,'shape'),(self.where,'location'),(self.when,'order')]:
            if key==drop:mod.requires_grad_(False)

    def forward(self,p,counts,stroke,xy,who,rank,t,n,features=False):
        b=len(t)
        z=xy.new_zeros((len(xy),self.cls.shape[-1]))
        if self.drop!='shape':
            with torch.autocast(p.device.type,enabled=False):
                out,_=self.rnn(PackedSequence(p.float(),counts))
                z=z.index_add_(0,stroke,out.data)
        if self.drop!='location':z=z+self.where(xy)
        if self.drop!='order':z=z+self.when(rank)
        h=z.new_zeros((b,n,z.size(1)))
        h[who,rank]=z
        h=torch.cat([self.cls.expand(b,-1,-1),h],dim=1)
        mask=(torch.arange(n+1,device=h.device)[None,:]<=t[:,None])[:,None,None,:]
        for block in self.layers:
            h=block(h,mask)
        f=self.norm(h[:,0])
        return (self.head(f),f) if features else self.head(f)
