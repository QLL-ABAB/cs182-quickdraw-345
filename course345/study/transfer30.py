"""Pretrained image-side control. On-line grayscale views, no extra sketch data."""
import math,json,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from long50.study.fast_train import Data,log,validate
from study.fast_eval import Replay,write
from study.aug29 import save,checksum
D=Path('runs/transfer30')
SRC=Path.home()/'.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth'
SHA='11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'
class Raster(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=resnet50(weights=None)
        if not SRC.exists():
            SRC.parent.mkdir(exist_ok=True,parents=True)
            torch.hub.download_url_to_file('https://download.pytorch.org/models/'+SRC.name,str(SRC),hash_prefix=SHA)
        assert checksum(SRC)==SHA
        self.net.load_state_dict(torch.load(SRC,map_location='cpu',weights_only=True))
        self.net.fc=nn.Linear(2048,345)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('sd',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=x[:,:1]
        if self.training:
            # Preserve direction most of the time, vary pen thickness by blending a one-pixel dilation.
            flip,w=torch.rand(2,len(x),1,1,1,device=x.device)
            x=torch.where(flip<.25,x.flip(3),x)
            x=x+((w-.6).relu()*1.5)*(F.max_pool2d(x,3,1,1)-x)
        x=((1-x-self.mean)/self.sd).contiguous(memory_format=torch.channels_last)
        return self.net(x)

@torch.inference_mode()
def replay(m,d,split):
    m.eval()
    rows=np.repeat(np.arange(len(d.n)),d.n)
    t=np.arange(len(rows))-d.first[rows]+1
    c=np.empty((len(t),5),'int16');p=np.empty((len(t),5),'f')
    for i,j in enumerate(d.batches(rows,t,256)):
        with torch.autocast('cuda',dtype=torch.bfloat16):out=m(*d.make(rows[j],t[j]))
        v,a=out.float().softmax(1).topk(5)
        c[j]=a.cpu().numpy();p[j]=v.cpu().numpy()
        if i%500==0:log(split=split,step=i)
    np.savez(D/(split+'.npz'),ids=d.ids,n=d.n,y=d.y,top=c,prob=p)
    return Replay(d.n,d.y,c,p)

def main(batch=224):
    torch.set_num_threads(2);torch.manual_seed(3042)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.135)
    m=Raster().to('cuda',memory_format=torch.channels_last)
    train=Data('train',False,128);val=Data('val',False,128)
    assert not np.intersect1d(train.ids,val.ids).size
    body=[p for k,p in m.net.named_parameters() if not k.startswith('fc.')]
    opt=torch.optim.AdamW([{'params':body},{'params':m.net.fc.parameters()}],lr=.00025,weight_decay=.025,fused=True)
    cfg=dict(batch=batch,source=SHA,seed=3042,epochs=10,side=128,lr=[.00025,.002],validation='mean of k3 and full on fixed 10350',horizontal_flip=.25)
    write(cfg,D/'config.json')
    ck=D/'state.pt';hist=[]
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['cfg']==cfg
        hist=z['hist'];m.load_state_dict(z['net']);opt.load_state_dict(z['opt']);del z
    for e in range(1+len(hist),cfg['epochs']+1):
        start=time.time();rng=np.random.default_rng(3042+e);torch.manual_seed(3042+e)
        rows=rng.permutation(len(train.y))
        n=train.n[rows];t=np.where(rng.random(len(n))<.45,n,1+(rng.random(len(n))*n).astype('int64'))
        m.train();s=0.;seen=0
        steps=list(train.batches(rows,t,cfg['batch']))
        for i,j in enumerate(steps):
            u=e-1+(i+1)/len(steps)
            scale=.12+.88*u if u<=1 else .03+.485*(1+math.cos(math.pi*(u-1)/(cfg['epochs']-1)))
            for g,lr in zip(opt.param_groups,cfg['lr']):g['lr']=lr*scale
            y=torch.as_tensor(train.y[rows[j]],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=m(*train.make(rows[j],t[j],True))
                loss=F.cross_entropy(out,y,label_smoothing=.03)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step()
            s+=loss.detach()*len(j);seen+=len(j)
            if i in (0,24,99) or (i+1)%400==0:
                log(epoch=e,step=i+1,steps=len(steps),loss=float(s)/seen,time=round(time.time()-start,1),peakMB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(s)
        assert seen==483000
        metrics=validate(m,val,256)
        rec=dict(epoch=e,train_n=seen,loss=float(s)/seen,**metrics,val_n=10350,seconds=time.time()-start,score=(metrics['k3']+metrics['full'])/2)
        hist.append(rec);log(**rec)
        if rec==max(hist,key=lambda v:v['score']):save(m.state_dict(),D/'best.pt')
        save(dict(cfg=cfg,net=m.state_dict(),opt=opt.state_dict(),hist=hist),ck);write(hist,D/'history.json')
    m.load_state_dict(torch.load(D/'best.pt',map_location='cpu',weights_only=True))
    save(m.state_dict(),D/'model.pt')
    r=replay(m,val,'val')
    qs=[dict(rule='confidence',k=k,q=r.fit('confidence',k)) for k in (2,3,4,5,7)]
    write(dict(sha256=checksum(D/'model.pt'),chosen=max(hist,key=lambda v:v['score']),thresholds=qs),D/'frozen.json')
    test=Data('test',False,128)
    assert not np.intersect1d(val.ids,test.ids).size and not np.intersect1d(train.ids,test.ids).size
    r=replay(m,test,'test')
    write(dict(curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']],
        policies=[dict(**q,**r.measure(r.stop(q['rule'],q['q']))) for q in qs]),D/'results.json')
    log(done=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    if not (D/'results.json').exists():main()