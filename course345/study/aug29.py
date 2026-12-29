"""Matched online training views for the course coordinate Transformer, seed 42."""
from pathlib import Path
import os,math,time,json,hashlib,sys
import numpy as np
import torch
from torch.nn import functional as F
from study.fast_train import Data,model,validate,log
from study.fast_eval import write,predict,Replay,BUDGETS,RULES
from study.long_compare import paired
BASE=Path('long50/runs/transformer')
ROOT=Path('runs/aug29')
ARMS=('base','geometry','ink')
BATCH=384
END=66

def view(points,n,kind,rng):
    """The original rotation was already applied by Data.make. No access to hidden strokes."""
    if kind=='base':return points,n
    b,l=points.shape[:2]
    def rand(*shape):
        return torch.rand(*shape,device=n.device,generator=rng)
    j=torch.arange(l,device=n.device)[None,:]
    visible=j<n[:,None]
    end=points[...,2].bool() & visible
    start=F.pad(end[:,:-1],(1,0),value=True)&visible
    # Keep a quarter of examples free of the extra global transform.
    p,sx,sy,sh=rand(4,b,1)
    use=(p<.75).float()
    u,v=(points[:,:,:2]-128).unbind(-1)
    xy=torch.stack([u*(1+.15*use*(sx*2-1))+.10*use*(sh*2-1)*v,
                    v*(1+.15*use*(sy*2-1))],-1)+128
    # Thin redundant samples only on near-straight segments. Never remove pen transitions.
    delta=F.normalize(xy[:,1:]-xy[:,:-1],dim=-1)
    similarity=F.pad((delta[:,1:]*delta[:,:-1]).sum(-1),(1,1))[:,:l]
    remove=(rand(b,l)<.18)&(similarity>.90)&visible&~start&~end
    if kind=='ink':
        # Random nonempty stroke of the visible prefix. Apply a bounded local deformation.
        pick,anchor,flip,size=rand(4,b,1)
        no=start.long().cumsum(1)-1
        selected=(no==(end.sum(1,keepdim=True)*pick).long())&visible
        first=selected.long().argmax(1,keepdim=True)
        length=selected.sum(1,keepdim=True)
        left=first+((length-8+1).clamp_min(1)*anchor).long()
        area=selected&(j>=left)&(j<left+8)&(flip<.40)
        offset=torch.where(size<.5,4.,8.)
        noise=(rand(b,l,2)<.5).float()*2-1
        xy=xy+area[:,:,None]*noise*offset[:,:,None]
    keep=visible&~remove
    # Stable compaction; unused slots follow the valid data.
    order=torch.where(keep,keep.long().cumsum(1)-1,keep.sum(1,keepdim=True)+(~keep).long().cumsum(1)-1)
    batch=torch.cat([xy,end.float()[:,:,None]],-1)*keep[:,:,None]
    return torch.zeros_like(batch).scatter_(1,order[:,:,None].expand_as(batch),batch),keep.sum(1)

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def checksum(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def train(kind,folder):
    torch.manual_seed(42)
    m=model('transformer',64)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.025,fused=True)
    ck=folder/'state.pt'
    source=BASE/'state.pt'
    init=json.loads((BASE/'frozen.json').read_text())
    assert init['args']['seed']==42 and init['args']['epochs']==50
    state=torch.load(ck if ck.exists() else source,map_location='cpu',weights_only=True)
    if ck.exists():assert state['kind']==kind
    else:
        assert state['epoch']==50 and state['args']['name']=='transformer'
        original=torch.load(BASE/'model.pt',map_location='cpu',weights_only=True)
        assert checksum(BASE/'model.pt')==init['sha256']
        assert all(torch.equal(original[k],v) for k,v in state['net'].items())
    meta=dict(kind=kind,seed=42,batch=BATCH,from_epoch=50,until=END,parent_sha256=init['sha256'],
              optimizer_start_sha256=checksum(source),lr_max=.00025,lr_min=.00002)
    write(meta,folder/'config.json')
    m.load_state_dict(state['net'])
    opt.load_state_dict(state['opt'])
    start=state['epoch']; del state
    tr=Data('train',True);va=Data('val',True)
    assert len(tr.n)==483000 and len(va.n)==103500
    log(**meta,start=start)
    for ep in range(start+1,END+1):
        tick=time.monotonic()
        torch.manual_seed(42+ep)
        rng=np.random.default_rng(42+ep)
        gen=torch.Generator(device='cuda').manual_seed(29000+ep)
        rows=rng.permutation(len(tr.y))
        n=tr.n[rows]
        t=np.where(rng.random(len(rows))<.4,n,1+(rng.random(len(rows))*n).astype('int64'))
        steps=list(tr.batches(rows,t,BATCH,rng))
        signature=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()
        m.train();losses=0.;seen=0;removed=0;before=0
        for i,j in enumerate(steps):
            progress=ep-51+(i+1)/len(steps)
            lr=.00003+.00022*progress if progress<1 else .00002+.000115*(1+math.cos(math.pi*(progress-1)/15))
            opt.param_groups[0]['lr']=lr
            x,length=tr.make(rows[j],t[j],True)
            # Same geometric random numbers in the two intervention arms at every step.
            gen.manual_seed(ep*100000+i)
            inp,used=view(x,length,kind,gen)
            removed+=(length-used).sum()
            before+=length.sum()
            labels=torch.as_tensor(tr.y[rows[j]],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(m(inp,used),labels,label_smoothing=.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            opt.step()
            losses+=loss.detach()*len(j);seen+=len(j)
            if i in (0,49) or (i+1)%400==0:
                log(epoch=ep,step=i+1,steps=len(steps),seconds=round(time.monotonic()-tick,2),
                    seen=seen,loss=round(float(losses)/seen,5),peak_MB=int(torch.cuda.max_memory_allocated()/1e6))
                assert torch.isfinite(losses)
        assert seen==483000
        score=validate(m,va,BATCH,30,False)
        record=dict(epoch=ep,train_n=seen,full_views=int((t==n).sum()),prefix_signature=signature,
                 lr=lr,loss=float(losses)/seen,seconds=time.monotonic()-tick,points=int(before),
                 deleted=int(removed),val_n=10350,**score)
        log(**record)
        save(dict(kind=kind,epoch=ep,net=m.state_dict(),opt=opt.state_dict()),ck)
        with (folder/'history.jsonl').open('a') as fp:fp.write(json.dumps(record)+'\n')
        if ep in (51,54,58,62,66):save(m.state_dict(),folder/f'e{ep}.pt')
    save(m.state_dict(),folder/'model.pt')

def evaluate(folder):
    m=model('transformer',64)
    m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
    m.eval()
    val=predict(m,'val',True,False,64,folder)
    q=[dict(rule=r,k=k,q=val.fit(r,k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder/'model.pt'),thresholds=q),folder/'frozen.json')
    test=predict(m,'test',True,False,64,folder)
    metrics=[dict(k=k,**test.measure(test.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**p,**test.measure(test.stop(p['rule'],p['q']))) for p in q]
    write(dict(curves=metrics,policies=policies),folder/'results.json')
    log(full=metrics[-1],k3=metrics[2])

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.125)
    kind=sys.argv[1];assert kind in ARMS
    folder=ROOT/kind
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/'model.pt').exists():train(kind,folder)
    if not (folder/'results.json').exists():evaluate(folder)
