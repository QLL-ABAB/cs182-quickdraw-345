import sys, time, json, os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.prepare import root, meta, images

B=768
def model(device='cuda'):
    layers=[]
    ci=2
    for co in (32,64,128,224):
        for j in range(2):
            layers.extend([nn.Conv2d(ci,co,3,padding=1,bias=False),nn.BatchNorm2d(co),nn.SiLU()])
            ci=co
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(896,345)).to(device,memory_format=torch.channels_last)

def setup():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.39)
    print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
    torch.backends.cudnn.allow_tf32=True

def transform(x):
    a,b,c,d,e,f=torch.rand(6,len(x),device='cuda')*2-1
    theta=torch.stack([1+.11*a,.15*b+.05*c,.085*d,-.15*b,1+.11*e,.085*f],1).view(-1,2,3)
    return F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)

def batch(x,gray):
    z=x.to('cuda',non_blocking=True).float()/255.
    return z[:,:1].expand(-1,2,-1,-1) if gray else z

def gpu_images(s,gray):
    _,_,_,b=meta(s)
    channels=1 if gray else 2
    data=torch.empty((int(b[-1]),channels,32,32),dtype=torch.uint8,device='cuda')
    start=0
    for i in range(345):
        u=np.load(root/s/f'{i:03}.npy')[:,:channels].copy()
        data[start:start+len(u)].copy_(torch.from_numpy(u))
        start+=len(u)
    assert start==len(data)
    return data

def train(tag,epochs):
    start=time.time()
    seed=73 if tag in ('repeat','order73','aug73') else 91 if tag.endswith('91') else 42
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    gray=not tag.startswith('order')
    net=model()
    ids,n,y,b=meta('train')
    sub=np.arange(len(y))
    if tag=='shadow':
        sub=sub.reshape(345,-1)[:,140:].flatten()
    if tag.startswith('fold'):
        sub=sub[np.load(root/'fold.npy')!=int(tag[-1])]
    x=gpu_images('train',gray)
    if tag.startswith('aug'): aux=gpu_images('aug',True)
    y=torch.from_numpy(y).cuda()
    _,vn,vy,vb=meta('val')
    sample=np.arange(len(vn)).reshape(345,-1)[:,:30].flatten()
    ix=np.r_[vb[sample+1]-1,vb[sample]+np.minimum(vn[sample],3)-1]
    val=gpu_images('val',gray)[ix]
    torch.cuda.empty_cache()
    truth=torch.from_numpy(np.tile(vy[sample],2)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True)
    steps=len(sub)//B
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.004,epochs=epochs,steps_per_epoch=steps,pct_start=.09)
    print('start',tag,len(sub),epochs,sum(p.numel() for p in net.parameters()),time.time()-start)
    for ep in range(epochs):
        net.train()
        rows=rng.permutation(sub)[:steps*B]
        offset=(rng.random(len(rows))*n[rows]).astype(int)
        index=np.where(rng.random(len(rows))<.40,b[rows+1]-1,b[rows]+offset)
        loss_sum=0
        for k in range(0,len(rows),B):
            idx=index[k:k+B]
            data=x[idx]
            if tag.startswith('aug'):
                m=rng.random(B)<.5
                data=torch.where(torch.as_tensor(m,device='cuda')[:,None,None,None],aux[idx],data)
            z=transform(batch(data,gray)).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(net(z),y[rows[k:k+B]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            loss_sum=loss_sum+loss.detach()
        net.eval()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=torch.cat([net(batch(u,gray)).argmax(1) for u in val.split(B)])
            acc=(pred==truth).float().view(2,-1).mean(1)
        print(json.dumps(dict(tag=tag,epoch=ep+1,loss=float(loss_sum)/steps,full=float(acc[0]),k3=float(acc[1]),sec=round(time.time()-start,2),MB=torch.cuda.max_memory_reserved()//2**20)))
        assert torch.isfinite(loss_sum)
        torch.save(net.state_dict(),root/(tag+'.tmp'))
        os.replace(root/(tag+'.tmp'),root/(tag+'.pt'))
    (root/(tag+'.done')).write_text(str(epochs))

if __name__=='__main__':
    setup()
    train(sys.argv[1],int(sys.argv[2]))

