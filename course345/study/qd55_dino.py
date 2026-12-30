"""Full-figure ViT-S/14 using general DINOv2 weights. One shared gray image;
contrast two soft, stroke-age weighted pools of patch vectors vs matched order-blind control."""
import os,sys,math,time,hashlib,json,shutil
from pathlib import Path
os.environ['XFORMERS_DISABLED']='1'
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from qd55_extract import FullSketchData,render_image_batch,sha,W
ROOT=Path.home()/'.cache/torch/hub'
D=ROOT/'checkpoints/dinov2_vits14_pretrain.pth'
SIDE=140
EPOCHS=8
BS=224
def dump(p,v):
    t=p.with_suffix('.new');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def save(p,v):
    t=p.with_suffix('.saving');torch.save(v,t);t.replace(p)
def read(p):return json.loads(p.read_text())
class Sketch(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=torch.hub.load(str(ROOT/'facebookresearch_dinov2_main'),'dinov2_vits14',source='local',pretrained=False)
        self.trunk.load_state_dict(torch.load(D,weights_only=True,map_location='cpu'),strict=True)
        self.head=nn.Sequential(nn.LayerNorm(384*3),nn.Dropout(.1),nn.Linear(384*3,345))
        self.norm=nn.LayerNorm(384)
        self.trace=nn.Sequential(nn.Linear(384*2,128),nn.GELU(),nn.Linear(128,1),nn.Sigmoid())
    def forward(self,img,ink,age,mode):
        f=self.trunk.forward_features(img);x=f['x_norm_patchtokens'].float();cls=f['x_norm_clstoken'].float()
        if mode=='gray':age=.5*ink
        elif mode=='reverse':age=ink-age
        elif mode=='shift':age=age.roll(1,0).clamp_max(ink)
        def pool(w):
            w=w/w.sum(1,keepdim=True).clamp_min(1.e-6)
            return (w[:,:,None]*x).sum(1)
        shape=pool(ink)
        change=pool(.08*ink+age)-pool(1.08*ink-age)
        gate=self.trace(torch.cat([cls,shape],1))
        return self.head(torch.cat([cls,shape,gate*self.norm(change)],1))
def build(data,rows,rng=None):
    train=rng is not None
    x,l,y=data.make_point_batch(rows,aug_mode='ours_drift32' if train else 'none',rng_gpu=rng)
    img=render_image_batch(x,l,mode='ours_3ch',side=SIDE,training=train,rng_gpu=rng)
    mean=img.new_tensor([.485,.456,.406])[None,:,None,None]
    std=img.new_tensor([.229,.224,.225])[None,:,None,None]
    ink=(1-(img*std+mean)).clamp(0,1)
    gray=(1-ink[:,:1]-mean)/std
    buckets=F.avg_pool2d(ink[:,:2],14,14).flatten(2)
    mass=buckets[:,0];age=torch.minimum(mass,buckets[:,1])
    return gray,mass,age,y
@torch.no_grad()
def predict(model,data,rows,mode):
    model.eval()
    values=np.empty((len(data.y),345),'f')
    for j,br in enumerate(data.length_batches(rows,BS)):
        a,b,c,y=build(data,br)
        with torch.autocast('cuda',dtype=torch.bfloat16):score=model(a,b,c,mode)
        values[br]=score.float().cpu().numpy()
        if j%35==0:time.sleep(.05)
    p=values[rows]
    assert np.isfinite(p).all()
    return p
def run(mode,until):
    assert mode in ['gray','age']
    torch.set_num_threads(2);torch.manual_seed(5503)
    torch.cuda.set_per_process_memory_fraction(.215)
    torch.backends.cuda.matmul.allow_tf32=True
    wd=W/mode;wd.mkdir(exist_ok=True)
    f=wd/'state.pt'
    cfg=dict(encoder='dinov2_vits14',init=sha(D),code=sha(Path(__file__)),mode=mode,batch=BS,epochs=EPOCHS,seed=5503,
             renderer=sha(Path('runs/paper_bench/data.py')),lr=[.00008,.0015],side=SIDE)
    if (wd/'spec.json').exists():assert read(wd/'spec.json')==cfg
    else:dump(wd/'spec.json',cfg)
    model=Sketch().cuda()
    opt=torch.optim.AdamW([dict(params=model.trunk.parameters()),dict(params=[p for k,p in model.named_parameters() if not k.startswith('trunk.')])],weight_decay=.035,fused=True)
    log=[];skip=0;running=0.
    if f.exists():
        z=torch.load(f,weights_only=True,map_location='cpu')
        assert z['cfg']==cfg
        model.load_state_dict(z['model']);opt.load_state_dict(z['opt'])
        log=z['log'];skip=z['skip'];running=z['loss'];del z
    val=FullSketchData('val','cuda')
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    # First 20 per class are used only to diagnose optimization. Fixed final epoch.
    diag=order[:,:20].flatten()
    if len(log)<until:
        tr=FullSketchData('train','cuda')
        assert not np.intersect1d(tr.ids,val.ids).size
        for ep in range(len(log),until):
            netstart=time.time();model.train();gen=torch.Generator(device='cuda')
            batches=tr.length_batches(np.arange(len(tr.y)),BS,np.random.default_rng(3401+ep))
            lossval=torch.tensor(running,device='cuda')
            seen=0
            for j,br in enumerate(batches):
                seen+=len(br)
                if j<skip:continue
                if j%40==0:
                    while torch.cuda.mem_get_info()[0]<12*1024**3 or shutil.disk_usage(W).free<2*1024**3:time.sleep(20)
                    time.sleep(.18)
                phase=(ep+j/len(batches))/EPOCHS
                mult=(.08+.92*phase/.09) if phase<.09 else .03+.97*.5*(1+math.cos(math.pi*(phase-.09)/.91))
                for group,peak in zip(opt.param_groups,cfg['lr']):group['lr']=peak*mult
                seed=55030000+ep*10000+j;gen.manual_seed(seed);torch.cuda.manual_seed(seed)
                a,b,c,y=build(tr,br,gen);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(a,b,c,mode)
                    loss=F.cross_entropy(out,y,label_smoothing=.04)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
                lossval+=loss.detach()*len(br)
                if j in (0,19,99) or (j+1)%250==0:
                    assert torch.isfinite(lossval)
                    print(time.strftime('%F %T'),mode,ep+1,j+1,len(batches),seen,float(lossval)/seen,round(time.time()-netstart,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
                if (j+1)%600==0 or (ep==0 and j==19):
                    save(f,dict(cfg=cfg,model=model.state_dict(),opt=opt.state_dict(),loss=float(lossval),log=log,skip=j+1))
            assert seen==483000
            p=predict(model,val,diag,mode)
            rec=dict(epoch=ep+1,examples=seen,loss=float(lossval)/seen,acc=float((p.argmax(1)==val.y[diag]).mean()),seconds=time.time()-netstart)
            log.append(rec);print(rec,flush=True)
            save(f,dict(cfg=cfg,model=model.state_dict(),opt=opt.state_dict(),loss=0.,log=log,skip=0))
            dump(wd/'history.json',log);skip=0;running=0.
        del tr
    if until==EPOCHS:
        save(wd/'model.pt',model.state_dict())
        for split in ['val','test']:
            if split=='val':ds=val;rows=order[:,200:].ravel()
            else:
                assert read(wd/'frozen.json')['model']==sha(wd/'model.pt')
                ds=FullSketchData('test','cuda');rows=np.arange(len(ds.y))
                assert not np.intersect1d(ds.ids,val.ids).size
            results={}
            for key in ([mode,'gray','reverse','shift'] if mode=='age' else [mode]):
                v=predict(model,ds,rows,key)
                results[key]=dict(n=len(v),correct=int((v.argmax(1)==ds.y[rows]).sum()))
                if key==mode:
                    np.savez(W/f'{split}_dino_{mode}.npz',ids=ds.ids[rows],y=ds.y[rows],s=v,model=sha(wd/'model.pt'))
            dump(wd/('frozen.json' if split=='val' else 'test.json'),dict(model=sha(wd/'model.pt'),results=results))
            print(split,results,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
