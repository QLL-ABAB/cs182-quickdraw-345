"""Fine-tune all layers of the two encoders and their feature-level joint head.

Use the frozen phase's winner on validation (never on test). Keep the original
linear readouts and BatchNorm running statistics stable for this two-epoch run.
"""
import sys,time,math,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.joint30 import Joint,init,networks,OUT,log,save,write,sha
from study.joint30_cache import both
from study.fast_eval import Replay,BUDGETS

WORK=OUT/'e2e'
RATES=[.000022,.00001,.000065]
SEED=430

class System(nn.Module):
    def __init__(self,enc,head):
        super().__init__()
        self.point,self.image=enc
        self.head=head
    def forward(self,x,n,img):
        h1=self.point(x,n)
        h2=self.image(img)
        result=self.head(torch.cat((h1,h2),1))
        return result,h1,h2

def pair(a,b,rows,t,aug=False):
    x,n=a.make(rows,t)
    img,=b.make(rows,t)
    if aug:
        # The raster samples the inverse rotation at each output pixel.
        theta=(torch.rand(len(rows),device=x.device)-.5)*.28
        c=theta.cos()[:,None];s=theta.sin()[:,None]
        u,v=x[...,0]-128,x[...,1]-128
        x=torch.stack([c*u-s*v+128,s*u+c*v+128,x[...,2]],-1)
        zeros=torch.zeros_like(c)
        tt=torch.cat([c,s,zeros,-s,c,zeros],1).view(-1,2,3)
        img=F.grid_sample(img,F.affine_grid(tt,img.shape,align_corners=False),align_corners=False)
        img=img.contiguous(memory_format=torch.channels_last)
    return x,n,img

@torch.inference_mode()
def monitor(net,ab,batch):
    a,b=ab
    rows=np.arange(len(a.n)).reshape(345,-1)[:,:30].ravel()
    net.eval()
    out={}
    for key,t in [('k3',np.minimum(3,a.n[rows])),('full',a.n[rows])]:
        correct=0
        for j in a.batches(rows,t,batch):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=net(*pair(a,b,rows[j],t[j]))[0]
            correct+=int((p.argmax(1).cpu().numpy()==a.y[rows[j]]).sum())
        out[key]=correct/len(rows)
    out['objective']=.5*(out['full']+out['k3'])
    return out

def fit(net,ab,V,batch):
    a,b=ab
    opt=torch.optim.AdamW([{'params':p.parameters(),'lr':lr}
                         for p,lr in zip([net.point,net.image,net.head],RATES)],fused=True,weight_decay=.025)
    initial=0;best=-1
    if (WORK/'state.pt').exists():
        state=torch.load(WORK/'state.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
        initial=state['epoch'];best=state['best']
        del state
    if initial==0:log(before=monitor(net,V,384))
    for epoch in range(initial+1,3):
        torch.manual_seed(SEED+epoch)
        rng=np.random.default_rng(SEED+epoch)
        rows=rng.permutation(len(a.n))
        last=a.n[rows]
        t=np.where(rng.random(len(rows))<.4,last,1+(rng.random(len(rows))*last).astype('int64'))
        steps=list(a.batches(rows,t,batch,rng))
        net.train()
        for layer in net.image.modules():
            if isinstance(layer,nn.BatchNorm2d):layer.eval()
        started=time.time();loss_sum=0.;total=0
        for i,j in enumerate(steps):
            progress=(epoch-1+i/len(steps))/2
            scale=.25+.75*progress/.05 if progress<.05 else .1+.9*(1+math.cos(math.pi*(progress-.05)/.95))*.5
            for group,lr in zip(opt.param_groups,RATES):group['lr']=scale*lr
            args=pair(a,b,rows[j],t[j],True)
            y=torch.as_tensor(a.y[rows[j]],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result,h1,h2=net(*args)
                def ce(x):return F.cross_entropy(x,y,label_smoothing=.015)
                loss=.8*ce(result)+.1*ce(net.head.t(h1))+.1*ce(net.head.r(h2))
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            loss_sum+=loss.detach()*len(j);total+=len(j)
            if i in (0,49) or (i+1)%250==0:
                val=float(loss_sum)/total
                assert np.isfinite(val)
                log(epoch=epoch,step=i+1,steps=len(steps),n=total,loss=val,seconds=time.time()-started,
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
        assert total==483000
        metrics=monitor(net,V,384)
        row=dict(epoch=epoch,train_n=total,loss=float(loss_sum)/total,val_n=10350,seconds=time.time()-started,
                 peak_mib=torch.cuda.max_memory_reserved()//2**20,**metrics)
        log(**row)
        if metrics['objective']>best:
            best=metrics['objective'];save(net.state_dict(),WORK/'model.pt');write(row,WORK/'chosen.json')
        with (WORK/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        save(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch,best=best),WORK/'state.pt')

@torch.inference_mode()
def evaluate(net,ab,split):
    net.eval()
    a,b=ab
    rows=np.repeat(np.arange(len(a.n)),a.n)
    t=np.arange(len(rows))-a.first[rows]+1
    top=np.empty((len(t),5),dtype='int16');prob=np.empty((len(t),5),dtype='float32')
    total=0;start=time.time()
    for i,j in enumerate(a.batches(rows,t,384)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=net(*pair(a,b,rows[j],t[j]))[0]
        p,c=result.float().softmax(1).topk(5)
        top[j]=c.cpu().numpy();prob[j]=p.cpu().numpy()
        total+=len(j)
        if i%350==0:log(split=split,n=total,seconds=time.time()-start)
    assert total==len(t)
    r=Replay(a.n,a.y,top,prob)
    np.savez(WORK/(split+'.npz'),ids=a.ids,y=a.y,n=a.n,top=top,prob=prob)
    if split=='val':
        q=[dict(rule='confidence',k=k,q=r.fit('confidence',k)) for k in BUDGETS]
        write(dict(sha256=sha(WORK/'model.pt'),thresholds=q),WORK/'frozen.json')
    else:q=json.loads((WORK/'frozen.json').read_text())['thresholds']
    curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**p,**r.measure(r.stop(p['rule'],p['q']))) for p in q]
    write(dict(name='e2e',split=split,curves=curves,policies=policies),
          WORK/('results.json' if split=='test' else 'validation.json'))
    log(split=split,full=curves[-1]['acc'],k3=curves[2]['acc'],early=policies[1]['acc'])

def main():
    init();WORK.mkdir(exist_ok=True)
    batch=int(sys.argv[1]) if sys.argv[1:] else 288
    enc,heads,source=networks()
    head=Joint(heads).cuda()
    ck=OUT/'learned/model.pt'
    assert sha(ck)==json.loads((OUT/'learned/frozen.json').read_text())['sha256']
    head.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'))
    net=System(enc,head)
    write(dict(source=source,head_sha256=sha(ck),seed=SEED,batch=batch,lr=RATES,epochs=2,select='val subset 10350, k3 and full average'),
          WORK/'config.json')
    train=both('train');val=both('val')
    assert not np.intersect1d(train[0].ids,val[0].ids).size
    fit(net,train,val,batch)
    train_ids=train[0].ids;del train
    torch.cuda.empty_cache()
    net.load_state_dict(torch.load(WORK/'model.pt',map_location='cpu',weights_only=True))
    evaluate(net,val,'val')
    test=both('test')
    for ids in (train_ids,val[0].ids):assert not np.intersect1d(ids,test[0].ids).size
    evaluate(net,test,'test')
    print('done',flush=True)
if __name__=='__main__':main()
