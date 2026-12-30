"""Paired training on two consecutive visible prefixes. Follow-up to validation top-two errors.
Monotonic-margin inspiration: Ma et al., CVPR 2016. The capped, correct-only loss
is a project intervention. No future prefix or end length is given to the classifier."""
import time,json,sys,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from study import transfer30 as e
from study.fast_eval import write,Replay
from study.aug29 import save,checksum
D=Path('runs/progress36');BASE=Path('runs/ink32/gray')
ARMS=('ce','monotone','capped')
read=lambda p:json.loads(p.read_text())
def pair_penalty(pre,cur,y,real,tag):
    def margin(z):
        positive=z.gather(1,y[:,None]).squeeze(1)
        competitor=z.scatter(1,y[:,None],-torch.inf).amax(1)
        return positive-competitor
    before=margin(pre.detach().float());after=margin(cur.float())
    if tag=='capped':
        active=real&(before>0)
        need=before.clamp(max=1.)
    else:
        active=real;need=before
    penalty=(F.relu(need-after)*active.float()).mean()
    return penalty*(0. if tag=='ce' else .12),((before>0)&(after<0)&real).sum().detach()
def data_pair(tr,rows,t):
    ix=tr.first[rows]+t-1
    prev=ix-(t>1)
    assert (prev>=tr.first[rows]).all() and (ix<tr.end[rows]).all()
    a=torch.as_tensor(tr.data[np.column_stack([prev,ix])][...,0],device='cuda').float()/255.
    b=len(a);sx,angle,shear,tx,sy,ty=torch.rand(6,b,device='cuda')*2-1
    theta=torch.stack([1+.11*sx,.15*angle+.05*shear,.085*tx,-.15*angle,1+.11*sy,.085*ty],1).view(-1,2,3)
    a=F.grid_sample(a,F.affine_grid(theta,a.shape,align_corners=False),align_corners=False)
    flip,w=torch.rand(2,b,1,1,1,device='cuda')
    a=torch.where(flip<.25,a.flip(3),a)
    a=a+(w-.6).relu()*1.5*(F.max_pool2d(a,3,1,1)-a)
    return torch.cat((a[:,:1],a[:,1:]),0)
def setup():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_float32_matmul_precision('high');torch.manual_seed(3636)
    assert checksum(e.SRC)==e.SHA
    return e.Raster().to('cuda',memory_format=torch.channels_last)
def train(tag):
    root=D/tag;root.mkdir(exist_ok=True,parents=True);e.D=root
    if (root/'frozen.json').is_file():return
    net=setup();sha=checksum(BASE/'model.pt')
    assert read(BASE/'frozen.json')['sha256']==sha
    net.load_state_dict(torch.load(BASE/'model.pt',map_location='cpu',weights_only=True))
    tr=e.Data('train',False,128);va=e.Data('val',False,128)
    assert len(tr.ids)==483000 and not np.intersect1d(tr.ids,va.ids).size
    cfg=dict(tag=tag,start=sha,seed=3636,batch=112,epochs=3,lr=.00008,source='ImageNet ResNet-50 via transfer30 and ink32/gray')
    write(cfg,root/'config.json')
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.025,fused=True)
    ck=root/'state.pt';history=[]
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['config']==cfg
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);history=z['history'];del z
    for epoch in range(len(history)+1,4):
        tick=time.time();net.train();rng=np.random.default_rng(3636+epoch);torch.manual_seed(3636+epoch)
        rows=rng.permutation(len(tr.n));n=tr.n[rows]
        t=np.where(rng.random(len(n))<.60,n,2+(rng.random(len(n))*np.maximum(n-1,1)).astype(int))
        t=np.minimum(n,t)
        signature=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()
        total=0.;nloss=0;seen=0
        num=math.ceil(len(rows)/cfg['batch'])
        for step,j in enumerate(tr.batches(rows,t,cfg['batch'])):
            opt.param_groups[0]['lr']=8e-6+3.6e-5*(1+math.cos(math.pi*(epoch-1+(step+1)/num)/3))
            opt.zero_grad(set_to_none=True)
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            x=data_pair(tr,rows[j],t[j])
            x=((1-x-net.mean)/net.sd).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net.net(x)
                ce=F.cross_entropy(z,y.repeat(2),label_smoothing=.03)
            penalty,flips=pair_penalty(*z.chunk(2,0),y,torch.as_tensor(t[j]>1,device='cuda'),tag)
            loss=ce+penalty;loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            seen+=len(j);total+=loss.detach()*len(j);nloss+=flips
            if step in (0,49) or (step+1)%600==0:
                e.log(tag=tag,epoch=epoch,step=step+1,of=num,loss=float(total)/seen,elapsed=time.time()-tick,peak_MB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(total)
        assert seen==483000
        row=dict(epoch=epoch,n=seen,views=2*seen,seconds=time.time()-tick,loss=float(total)/seen,flips=int(nloss),signature=signature,**e.validate(net,va,256))
        e.log(**row);history.append(row)
        save(dict(net=net.state_dict(),opt=opt.state_dict(),config=cfg,history=history),ck);write(history,root/'history.json')
    save(net.state_dict(),root/'model.pt')
    val=e.replay(net,va,'val')
    q=val.fit('confidence',3)
    write(dict(sha256=checksum(root/'model.pt'),q=float(q),full=val.measure(val.fixed('full')),fixed=val.measure(val.fixed(3)),policy=val.measure(val.stop('confidence',q))),root/'frozen.json')
def validate_arms():
    conf={arm:read(D/arm/'frozen.json') for arm in ARMS}
    hist=[[r['signature'] for r in read(D/k/'history.json')] for k in ARMS]
    assert hist[0]==hist[1]==hist[2] and len(hist[0])==3
    sel=max(ARMS,key=lambda k:conf[k]['full']['acc']+conf[k]['policy']['acc'])
    write(dict(arms=conf,selected=sel,primary='capped vs monotone on sequential correct to wrong transition rate and accuracy. Compare both against CE. Selection on val full plus val policy.'),D/'frozen.json')
def test(tag):
    root=D/tag;e.D=root
    if (root/'results.json').exists():return
    cfg=read(D/'frozen.json')['arms'][tag];assert cfg['sha256']==checksum(root/'model.pt')
    net=setup();net.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
    data=e.Data('test',False,128)
    with np.load(root/'val.npz') as z:assert not np.intersect1d(z['ids'],data.ids).size
    r=e.replay(net,data,'test')
    write(dict(full=r.measure(r.fixed('full')),fixed=r.measure(r.fixed(3)),policy=r.measure(r.stop('confidence',cfg['q']))),root/'results.json')
if __name__=='__main__':
    mode,tag=sys.argv[1:]
    assert tag in ARMS
    if mode=='train':train(tag)
    elif mode=='test':test(tag)
    else:raise ValueError(mode)
