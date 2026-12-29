"""Course-only stroke inputs, generic ImageNet Transformer initialization.

Run from the data root with python -u -m study.sx30 tiny (or base).
Checkpoints are pinned; never import QuickDraw-pretrained representations.
"""
import argparse,hashlib,json,math,time,urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.stroke29 import StrokeTiny,Drawings
from study.stroke29_train import log,save,score,predict
from study.fast_eval import write,BUDGETS,RULES

ROOT=Path('runs/sx30')
URL={
 'tiny':'https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth',
 'base':'https://download.pytorch.org/models/vit_b_16-c867db91.pth'}
SHA={
 'tiny':'a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97',
 'base':'c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9'}

def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def source(arm):
    p=ROOT/(arm+'.pth')
    if not p.exists():
        tmp=ROOT/(arm+'.pth.part')
        if not tmp.exists():urllib.request.urlretrieve(URL[arm],tmp)
        assert checksum(tmp)==SHA[arm]
        tmp.replace(p)
    assert checksum(p)==SHA[arm]
    return torch.load(p,map_location='cpu',weights_only=True)

class PretrainedBlock(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.norm,self.qkv,self.out,self.ff=old.norm,old.qkv,old.out,old.ff
        self.norm.eps=self.ff[0].eps=1e-6
    def forward(self,h,mask):
        b,n,w=h.shape
        q,k,v=self.qkv(self.norm(h)).reshape(b,n,3,w//64,64).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        h=h+self.out(z.transpose(1,2).reshape(b,n,w))
        return h+self.ff(h)

def model(arm):
    m=StrokeTiny(w=192 if arm=='tiny' else 768)
    m.layers=nn.ModuleList(PretrainedBlock(x) for x in m.layers)
    m.norm.eps=1e-6
    return m

def transfer(m,arm):
    weights=source(arm)
    tiny=arm=='tiny'
    if tiny:weights=weights['model']
    # Separate learnable stroke ordinals replace raster patch positions.
    d={'cls':weights['cls_token' if tiny else 'class_token']+
             weights['pos_embed' if tiny else 'encoder.pos_embedding'][:,:1]}
    for suffix in ('weight','bias'):
        d['norm.'+suffix]=weights[('norm.' if tiny else 'encoder.ln.')+suffix]
        for i in range(12):
            for target,left,right in [
                ('norm','norm1.','ln_1.'),('qkv','attn.qkv.','self_attention.in_proj_'),
                ('out','attn.proj.','self_attention.out_proj.'),('ff.0','norm2.','ln_2.'),
                ('ff.1','mlp.fc1.','mlp.linear_1.'),('ff.3','mlp.fc2.','mlp.linear_2.')]:
                key=(f'blocks.{i}.'+left if tiny else f'encoder.layers.encoder_layer_{i}.'+right)+suffix
                d[f'layers.{i}.{target}.'+suffix]=weights[key]
    assert set(d)=={k for k in m.state_dict() if k.startswith(('layers.','norm.','cls'))}
    missing,extra=m.load_state_dict(d,strict=False)
    assert not extra and all(k.startswith(('where.','head.','when.','rnn.')) for k in missing)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in d.items())
    return dict(source=URL[arm],sha256=SHA[arm],loaded_tensors=len(d),
                loaded=sum(x.numel() for x in d.values()),params=sum(x.numel() for x in m.parameters()),
                new_layers=missing,heads=3 if tiny else 12)

def train(a,work):
    torch.manual_seed(42)
    m=model(a.arm)
    info=transfer(m,a.arm)
    write(dict(**info,**vars(a)),work/'init.json')
    m.cuda()
    trunk=[p for k,p in m.named_parameters() if k.startswith(('layers.','norm.','cls'))]
    new=[p for k,p in m.named_parameters() if not k.startswith(('layers.','norm.','cls'))]
    opt=torch.optim.AdamW([dict(params=trunk),dict(params=new)],weight_decay=.03,fused=True)
    state=work/'state.pt'
    start=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        assert ck['args']==vars(a)
        m.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);start=ck['epoch']
        del ck
    log(**info,start=start,args=vars(a))
    tr,va=Drawings('train'),Drawings('val')
    assert not np.intersect1d(tr.ids,va.ids).size
    for e in range(start+1,a.epochs+1):
        tick=time.monotonic();m.train()
        torch.manual_seed(4200+e)
        rng=np.random.default_rng(4200+e)
        rows=rng.permutation(len(tr.n))
        n=tr.n[rows]
        t=np.where(rng.random(len(rows))<.4,n,1+(rng.random(len(rows))*n).astype(int))
        steps=tr.batches(rows,t,a.batch,rng)
        losses=torch.zeros((),device='cuda');seen=0
        for i,idx in enumerate(steps):
            u=e-1+(i+1)/len(steps)
            scale=.1+.9*u/2 if u<2 else .05+.475*(1+math.cos(math.pi*(u-2)/(a.epochs-2)))
            for group,peak in zip(opt.param_groups,(a.lr,a.new_lr)):group['lr']=peak*scale
            opt.zero_grad(set_to_none=True)
            # Bound padded token count for long sketches, retaining the optimizer batch.
            cap=max(1,6900//(1+int(t[idx].max()))) if a.arm=='base' else len(idx)
            for j in range(0,len(idx),cap):
                sub=idx[j:j+cap]
                r=rows[sub]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=m(*tr.make(r,t[sub],True))
                    loss=F.cross_entropy(logits,torch.as_tensor(tr.y[r],device='cuda'),label_smoothing=.03)
                (loss*(len(sub)/len(idx))).backward()
                losses+=loss.detach()*len(r);seen+=len(r)
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            if i in [0,24,99] or (i+1)%200==0:
                log(epoch=e,step=i+1,steps=len(steps),loss=round(float(losses)/seen,5),
                    elapsed=round(time.monotonic()-tick,1),peak_MB=int(torch.cuda.max_memory_allocated()/1e6))
                assert torch.isfinite(losses)
        assert seen==483000
        row=dict(epoch=e,n=seen,loss=float(losses)/seen,full=score(m,va,196),k3=score(m,va,3),
                 val_n=10350,seconds=time.monotonic()-tick,lr=a.lr*scale)
        assert math.isfinite(row['loss']);log(**row)
        save(dict(net=m.state_dict(),opt=opt.state_dict(),epoch=e,args=vars(a)),state)
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if e in (4,10):save(m.state_dict(),work/f'e{e}.pt')
    save(m.state_dict(),work/'model.pt')

def evaluate(a,work):
    m=model(a.arm)
    m.load_state_dict(torch.load(work/'model.pt',map_location='cpu',weights_only=True))
    m=m.cuda().eval()
    v=predict(m,Drawings('val'),work,'val')
    qs=[dict(rule=r,k=k,q=v.fit(r,k)) for r in RULES for k in BUDGETS]
    write(dict(thresholds=qs,sha256=checksum(work/'model.pt')),work/'frozen.json')
    r=predict(m,Drawings('test'),work,'test')
    curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**q,**r.measure(r.stop(q['rule'],q['q']))) for q in qs]
    write(dict(name='sx30_'+a.arm,curves=curves,policies=policies),work/'results.json')
    log(full=curves[-1],k3=curves[2])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['tiny','base'])
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=768)
    p.add_argument('--lr',type=float)
    p.add_argument('--new-lr',type=float,default=.0006)
    a=p.parse_args()
    a.lr=a.lr or (.00015 if a.arm=='tiny' else .00006)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.105 if a.arm=='tiny' else .33)
    torch.set_float32_matmul_precision('high')
    work=ROOT/a.arm
    work.mkdir(parents=True,exist_ok=True)
    if not (work/'model.pt').exists():train(a,work)
    if not (work/'results.json').exists():evaluate(a,work)
