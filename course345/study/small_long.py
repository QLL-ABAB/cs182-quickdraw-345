"""Continue original seed-42 classifiers with matched sampling at 32 and 128."""
import argparse,os,time,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.fast_eval import Replay,write,BUDGETS,RULES

TAGS=('gray','order','aug')
B=768

def build(side):
    layers=[]
    ci=2
    for co in (32,64,128,224):
        for j in range(2):
            layers.extend([nn.Conv2d(ci,co,3,padding=1,bias=False),nn.BatchNorm2d(co),nn.SiLU()])
            ci=co
        layers.append(nn.MaxPool2d(2))
    if side==128:
        # Preserve the original 896-to-345 layer and all its keys.
        layers[-1]=nn.Sequential(layers[-1],nn.AdaptiveAvgPool2d((2,2)))
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(896,345)).to('cuda',memory_format=torch.channels_last)

def folder(tag,side):
    return Path('runs')/f'small_{tag}_{side}'

def weights(tag,side,epoch):
    return Path('small16')/(tag+'.pt') if epoch==16 else folder(tag,side)/f'epoch{epoch}.pt'

class Raster:
    def __init__(self,split,side,tags):
        self.side=side
        ids=[];n=[]
        for i in range(345):
            with np.load(f'fastdata/{split}/{i:03}.npz') as z:
                ids.append(z['ids']);n.append(z['n'])
        self.ids=np.concatenate(ids)
        self.n=np.concatenate(n).astype('int64')
        self.y=np.repeat(np.arange(345),len(self.n)//345)
        self.first=self.n.cumsum()-self.n
        self.arr={}
        for k in TAGS:
            if k=='aug' and split!='train':continue
            if k!='gray' and k not in tags:continue
            f=Path('fastdata' if k=='gray' and side==128 else 'small_cache')/f'{split}.{k}{side}'
            assert f.stat().st_size==int(self.n.sum())*side*side
            self.arr[k]=np.memmap(f,dtype=np.uint8,mode='r',shape=(int(self.n.sum()),side,side))
    def make(self,idx,tag,rng=None):
        x=self.arr['gray'][idx]
        if rng is not None and tag=='aug':
            mask=rng.random(len(idx))<.5
            x[mask]=self.arr['aug'][idx[mask]]
        ink=torch.as_tensor(x,device='cuda').float()/255.
        b=torch.as_tensor(self.arr['order'][idx],device='cuda').float()/255. if tag=='order' else ink
        x=torch.stack((ink,b),1)
        if rng is not None:
            a,b,c,d,e,f=torch.rand(6,len(x),device='cuda')*2-1
            theta=torch.stack([1+.11*a,.15*b+.05*c,.085*d,-.15*b,1+.11*e,.085*f],1).view(-1,2,3)
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)
        return x.contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def validate(net,data,tag):
    net.eval()
    rows=np.arange(len(data.n)).reshape(345,-1)[:,:30].reshape(-1)
    scores={}
    for name,t in [('k3',np.minimum(data.n[rows],3)),('full',data.n[rows])]:
        ix=data.first[rows]+t-1
        pred=[]
        for j in range(0,len(rows),192):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred.append(net(data.make(ix[j:j+192],tag)).argmax(1))
        scores[name]=float((torch.cat(pred).cpu().numpy()==data.y[rows]).mean())
    return scores

def train(tag,side,end,micro):
    torch.manual_seed(42)
    work=folder(tag,side)
    work.mkdir(exist_ok=True,parents=True)
    net=build(side)
    opt=torch.optim.AdamW(net.parameters(),lr=.00003,weight_decay=.02,fused=True)
    path=work/'state.pt'
    if path.exists():
        s=torch.load(path,map_location='cpu',weights_only=True)
        assert s['tag']==tag and s['side']==side
        net.load_state_dict(s['net']);opt.load_state_dict(s['opt']);start=s['epoch']
    else:
        net.load_state_dict(torch.load(weights(tag,side,16),map_location='cpu',weights_only=True))
        start=16
    if start>=end:return
    print(tag,side,start,end,flush=True)
    data=Raster('train',side,[tag]);val=Raster('val',side,[tag])
    if start==16:
        write(dict(epoch=16,**validate(net,val,tag)),work/'initial.json')
    assert B%micro==0
    steps=len(data.y)//B
    rng=np.random.default_rng(42)
    # Restore original sampling stream, including the augmentation coin flips.
    for ep in range(1,end+1):
        rows=rng.permutation(len(data.y))[:steps*B]
        offset=(rng.random(len(rows))*data.n[rows]).astype(int)
        ix=np.where(rng.random(len(rows))<.4,data.first[rows]+data.n[rows]-1,data.first[rows]+offset)
        if ep<=start:
            if tag=='aug':rng.random(len(rows))
            continue
        torch.manual_seed(42+ep)
        net.train(); t=time.time();losses=0.
        for k in range(steps):
            opt.zero_grad(set_to_none=True)
            for j in range(k*B,(k+1)*B,micro):
                x=data.make(ix[j:j+micro],tag,rng)
                y=torch.as_tensor(data.y[rows[j:j+micro]],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=F.cross_entropy(net(x),y)*(micro/B)
                loss.backward()
                losses+=loss.detach()
            opt.step()
            if k in (0,99,299,499):
                print(ep,k+1,round(float(losses)/(k+1),5),round(time.time()-t,2),flush=True)
        score=validate(net,val,tag)
        record=dict(epoch=ep,train_n=len(ix),loss=float(losses)/steps,seconds=time.time()-t,
                    val_n=10350,lr=.00003,micro=micro,**score)
        assert np.isfinite(record['loss'])
        print(json.dumps(record),flush=True)
        if ep in (17,20,32,50):
            torch.save(net.state_dict(),work/'milestone.tmp')
            os.replace(work/'milestone.tmp',weights(tag,side,ep))
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=ep,side=side,tag=tag),work/'state.tmp')
        os.replace(work/'state.tmp',path)
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        (work/'epoch').write_text(str(ep))

@torch.inference_mode()
def run_eval(side,epoch):
    nets={}
    for tag in TAGS:
        net=build(side)
        net.load_state_dict(torch.load(weights(tag,side,epoch),map_location='cpu',weights_only=True))
        nets[tag]=net.eval()
    tags=[*TAGS,'ensemble']
    qs={}
    for split in ('val','test'):
        data=Raster(split,side,tags)
        n=int(data.n.sum())
        top={t:np.empty((n,5),np.int16) for t in tags}
        prob={t:np.empty((n,5),np.float32) for t in tags}
        for i in range(0,n,384):
            ix=np.arange(i,min(i+384,n))
            x=data.make(ix,'order')
            gray=x[:,0:1].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred={t:nets[t](x if t=='order' else gray).float().softmax(1) for t in TAGS}
            pred['ensemble']=torch.stack(list(pred.values())).mean(0)
            for t,p in pred.items():
                v,idx=p.topk(5)
                top[t][ix]=idx.cpu().numpy()
                prob[t][ix]=v.cpu().numpy()
        for tag in tags:
            work=folder(tag,side)
            work.mkdir(parents=True,exist_ok=True)
            r=Replay(data.n,data.y,top[tag],prob[tag])
            if split=='val':
                qs[tag]=[dict(rule=rule,k=k,q=r.fit(rule,k)) for rule in RULES for k in BUDGETS]
                write(dict(epoch=epoch,thresholds=qs[tag]),work/f'frozen{epoch}.json')
            else:
                curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']]
                policies=[dict(**x,**r.measure(r.stop(x['rule'],x['q']))) for x in qs[tag]]
                write(dict(name=tag,side=side,epoch=epoch,curves=curves,policies=policies),work/f'results{epoch}.json')
                np.savez(work/f'test{epoch}.npz',ids=data.ids,y=data.y,n=data.n,top=top[tag],prob=prob[tag])
                print(side,epoch,tag,curves[2],curves[-1],flush=True)
        del data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=[*TAGS,'eval'])
    p.add_argument('side',type=int,choices=(32,128))
    p.add_argument('epoch',type=int,choices=(16,17,20,32,50))
    p.add_argument('--micro',type=int,default=192)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    if a.tag=='eval':run_eval(a.side,a.epoch)
    else:train(a.tag,a.side,a.epoch,a.micro)

