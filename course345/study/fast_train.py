"""CUDA training, transparent data split and checkpoint state for the 345-way task."""
import argparse, json, os, time, math, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from study.seq_fast import build_seq
from study.vision_fast import build_image

POINTS={'gru','transformer'}
def log(**row):
    print(json.dumps(row),flush=True)

class Data:
    def __init__(self,split,seq,side=64):
        self.seq=seq
        counts=[]; samples=[]; sizes=[]; ids=[]
        for i in range(345):
            f=Path('fastdata')/split/f'{i:03}.npz'
            with np.load(f) as z:
                counts.append(z['n']); ids.append(z['ids'])
                if seq:
                    sizes.append(z['sizes']); samples.append(z['xy'])
                elif side!=128:
                    samples.append(np.load(f.with_suffix(f'.{side}.npy'),mmap_mode='r'))
        self.ids=np.concatenate(ids)
        self.n=np.concatenate(counts).astype('int64')
        self.y=np.repeat(np.arange(345),len(self.n)//345)
        self.end=self.n.cumsum()
        self.first=self.end-self.n
        if seq:
            self.b=np.r_[0,np.concatenate(sizes).cumsum()]
            self.start=self.b[self.first]
            x=np.concatenate(samples)
            a=np.zeros((len(x)+1,3),np.uint8)
            a[:-1,:2]=x
            a[self.b[1:]-1,2]=1
            self.data=torch.as_tensor(a,device='cuda')
        elif side==128:
            cache=Path('fastdata')/f'{split}.gray128'
            assert cache.stat().st_size==int(self.end[-1])*128*128
            self.data=np.memmap(cache,mode='r',dtype=np.uint8,shape=(self.end[-1],128,128,1))
        else:
            self.data=np.concatenate(samples)
            assert len(self.data)==self.end[-1]
    def batches(self,rows,t,batch,rng=None):
        ix=self.first[rows]+t-1
        if not self.seq:
            for j in range(0,len(ix),batch):
                yield np.arange(j,min(j+batch,len(ix)))
            return
        n=self.b[ix+1]-self.start[rows]
        group=np.searchsorted([16,32,48,64,96,128,192,256,384,512],n)
        batches=[]
        for g in np.unique(group):
            pool=np.flatnonzero(group==g)
            size=min(batch,max(1,24576//int(n[pool].max())))
            batches.extend(pool[j:j+size] for j in range(0,len(pool),size))
        if rng is not None:rng.shuffle(batches)
        yield from batches
    def make(self,rows,t,aug=False,order=False):
        ix=self.first[rows]+t-1
        if self.seq:
            n=self.b[ix+1]-self.start[rows]
            step=torch.arange(int(n.max()),device='cuda')
            length=torch.as_tensor(n,device='cuda')
            start=torch.as_tensor(self.start[rows],device='cuda')
            valid=step[None,:]<length[:,None]
            indices=torch.where(valid,start[:,None]+step[None,:],len(self.data)-1)
            x=self.data[indices].float()
            if aug:
                angle=(torch.rand(len(rows),1,device='cuda')-.5)*.28
                c,s=angle.cos(),angle.sin()
                u,v=x[...,0]-128,x[...,1]-128
                x=torch.stack([c*u-s*v+128,s*u+c*v+128,x[...,2]],-1)
            return (x,length)
        x=torch.as_tensor(self.data[ix],device='cuda').permute(0,3,1,2).float()/255.
        if x.size(1)==1:
            assert not order
            x=x.expand(-1,2,-1,-1)
        elif not order:x[:,1]=x[:,0]
        if aug:
            a,b,c,d,e,f=torch.rand(6,len(x),device='cuda')*2-1
            theta=torch.stack([1+.11*a,.15*b+.05*c,.085*d,-.15*b,1+.11*e,.085*f],1).view(-1,2,3)
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)
        return (x.contiguous(memory_format=torch.channels_last),)

def model(name,side):
    if name in POINTS:return build_seq(name).cuda()
    return build_image(name,side).cuda().to(memory_format=torch.channels_last)

@torch.no_grad()
def validate(net,data,batch,each=30,order=False):
    net.eval()
    rows=np.arange(len(data.n)).reshape(345,-1)[:,:each].reshape(-1)
    out={}
    for key,t in [('k3',np.minimum(3,data.n[rows])),('full',data.n[rows])]:
        good=0
        for j in data.batches(rows,t,batch):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(*data.make(rows[j],t[j],False,order))
            good+=int((pred.argmax(1).cpu().numpy()==data.y[rows[j]]).sum())
        out[key]=good/len(rows)
    return out

def resize_pos(p):
    grid=p.transpose(1,2).reshape(1,p.size(-1),8,8)
    return F.interpolate(grid,size=(16,16),mode='bicubic',align_corners=False).flatten(2).transpose(1,2).contiguous()

def train(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.manual_seed(args.seed)
    seq=args.name in POINTS
    assert not (seq and args.order)
    work=Path(args.work)
    work.mkdir(parents=True,exist_ok=True)
    net=model(args.name,args.side)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.025,fused=True)
    initial=0
    ck=work/'state.pt'
    parent=getattr(args,'extend_from',None)
    if parent:assert Path(parent).resolve()!=work.resolve()
    if ck.exists() or parent:
        inherit=not ck.exists()
        state=torch.load(Path(parent)/'state.pt' if inherit else ck,map_location='cpu',weights_only=True)
        if inherit:
            assert state['args']['epochs']==state['epoch']==16
            assert all(state['args'][k]==getattr(args,k) for k in ('name','order','limit','seed','batch','lr'))
            assert state['args']['side']==64 and args.side in (64,128)
            if args.side==128 and args.name=='vit':
                state['net']['pos']=resize_pos(state['net']['pos'])
                pid=state['opt']['param_groups'][0]['params'][list(dict(net.named_parameters())).index('pos')]
                mom=state['opt']['state'][pid]
                for field in ('exp_avg','exp_avg_sq'):
                    mom[field]=resize_pos(mom[field])
                mom['exp_avg_sq'].clamp_min_(0)
        else:
            assert all(state['args'].get(k)==v for k,v in vars(args).items() if k not in ('until','fraction','work','batch'))
        net.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
        initial=state['epoch']
        del state
    end=min(args.epochs,args.until)
    if initial>=end:return
    log(model=args.name,parameters=sum(p.numel() for p in net.parameters()),args=vars(args),start=initial,device=torch.cuda.get_device_name())
    start=time.time()
    data=Data('train',seq,args.side)
    val=Data('val',seq,args.side)
    log(loaded_seconds=time.time()-start,train=len(data.n),val=len(val.n))
    for epoch in range(initial+1,end+1):
        torch.manual_seed(args.seed+epoch)
        rng=np.random.default_rng(args.seed+epoch)
        rows=rng.permutation(len(data.n))
        if args.limit:rows=rows[:args.limit]
        last=data.n[rows]
        t=np.where(rng.random(len(rows))<.4,last,1+(rng.random(len(rows))*last).astype('int64'))
        net.train()
        start=time.time()
        tot=0
        loss_sum=0.
        steps=list(data.batches(rows,t,args.batch,rng))
        for step,j in enumerate(steps):
            x=data.make(rows[j],t[j],True,args.order)
            y=torch.as_tensor(data.y[rows[j]],device='cuda')
            frac=(epoch-1+step/len(steps))/args.epochs
            scale=.12+.88*frac/.08 if frac<.08 else .015+.985*(1+math.cos(math.pi*(frac-.08)/.92))*.5
            opt.param_groups[0]['lr']=args.lr*(.015 if parent else scale)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(*x)
                loss=F.cross_entropy(pred,y,label_smoothing=.03)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            tot+=len(j);loss_sum+=loss.detach()*len(j)
            if step in (0,49) or (step+1)%300==0 or step+1==len(steps):
                avg=float(loss_sum)/tot
                assert np.isfinite(avg)
                log(epoch=epoch,step=step+1,steps=len(steps),seen=tot,loss=round(avg,5),seconds=round(time.time()-start,2),peakMB=torch.cuda.max_memory_allocated()//2**20)
        metrics=validate(net,val,args.batch,30,args.order)
        record=dict(epoch=epoch,train_n=tot,loss=avg,seconds=time.time()-start,val_n=10350,lr=opt.param_groups[0]['lr'],**metrics)
        log(**record)
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch,args=vars(args)),work/'state.tmp')
        os.replace(work/'state.tmp',ck)
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        (work/'epoch').write_text(str(epoch))
        if parent and epoch in (17,20,32,50):
            torch.save(net.state_dict(),work/'milestone.tmp')
            os.replace(work/'milestone.tmp',work/f'epoch{epoch}.pt')
    if end==args.epochs:
        torch.save(net.state_dict(),work/'model.tmp')
        os.replace(work/'model.tmp',work/'model.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--work',required=True)
    p.add_argument('--extend-from')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=384)
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--until',type=int,default=1000)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--order',action='store_true')
    p.add_argument('--fraction',type=float,default=.26)
    p.add_argument('--limit',type=int,default=0)
    train(p.parse_args())

