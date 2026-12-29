"""Check paired training views and perform early same-image validation."""
import time,json
import torch
import numpy as np
from study.aug29 import BATCH,BASE,ROOT,ARMS,Data,model,view,write,paired

def sanity():
    train=Data('train',True)
    rng=np.random.default_rng(9)
    r=rng.permutation(len(train.y))[:8192]
    t=1+(rng.random(len(r))*train.n[r]).astype('int64')
    points=removed=edited=0
    for i,j in enumerate(train.batches(r,t,BATCH)):
        torch.manual_seed(i)
        raw,n=train.make(r[j],t[j],True)
        def apply(kind):
            return view(raw,n,kind,torch.Generator(device='cuda').manual_seed(120+i))
        a,u=apply('base');b,v=apply('geometry');c,w=apply('ink')
        assert torch.equal(a,raw) and torch.equal(n,u)
        assert torch.equal(v,w) and torch.equal(b[...,2],c[...,2])
        assert torch.equal(c[...,2].sum(1).long().cpu(),torch.from_numpy(t[j]))
        assert torch.isfinite(c).all() and (v<=n).all()
        delta=(b[:,:,:2]-c[:,:,:2]).abs().amax(-1)
        changed=delta>.01
        assert delta.max()<=8.001 and changed.sum(1).max()<=8
        points+=int(u.sum());removed+=int((u-v).sum());edited+=int(changed.any(1).sum())
        for x,count in ((a,u),(b,v),(c,w)):
            assert (x[torch.arange(len(x)),count-1,2]==1).all()
        # A change to padding should not affect the valid prefix.
        pad=torch.arange(raw.size(1),device='cuda')[None,:]>=n[:,None]
        raw[pad]=99
        z,h=apply('ink')
        assert torch.equal(c,z) and torch.equal(w,h)
    assert removed>0 and edited>0
    write(dict(checked=len(r),input_points=points,removed=removed,edited=edited,
               base_unchanged=True,stroke_count_preserved=True,unseen_padding_ignored=True),ROOT/'checks.json')

@torch.inference_mode()
def measure(data,arm,epoch):
    m=model('transformer',64)
    m.load_state_dict(torch.load(ROOT/arm/f'e{epoch}.pt',map_location='cpu',weights_only=True))
    m.eval()
    out={}
    rows=np.arange(len(data.y))
    for key,t in [('full',data.n),('k3',np.minimum(data.n,3))]:
        hit=np.empty(len(rows),bool)
        for j in data.batches(rows,t,BATCH):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=m(*data.make(rows[j],t[j]))
            hit[j]=logits.float().softmax(1).topk(5).indices[:,0].cpu().numpy()==data.y[j]
        out[key]=hit
    return out

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.08)
    sanity()
    print('checks passed',flush=True)
    data=Data('val',True)
    with np.load(BASE/'val.npz') as z:
        assert len(data.n)==103500 and np.array_equal(z['ids'],data.ids)
        ref={k:z['top'][data.first+t-1,0]==data.y for k,t in [('full',data.n),('k3',np.minimum(data.n,3))]}
    for e in [51,54,58,62]:
        while not all((ROOT/a/f'e{e}.pt').exists() for a in ARMS):time.sleep(10)
        dst=ROOT/f'validation{e}.json'
        if dst.exists():continue
        pred={a:measure(data,a,e) for a in ARMS}
        pred['original']=ref
        table={}
        for a,b in [('original','base'),('base','geometry'),('base','ink'),('geometry','ink')]:
            table[b+'_vs_'+a]={k:paired(pred[a][k],pred[b][k]) for k in ref}
        write(table,dst)
        print(e,{a:[round(float(x.mean())*100,4) for x in v.values()] for a,v in pred.items()},flush=True)
if __name__=='__main__':main()
