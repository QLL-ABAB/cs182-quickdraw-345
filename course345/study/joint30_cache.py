"""Cache same-prefix feature pairs. Run under cs182_fast345_dec28."""
from pathlib import Path
import hashlib, json, time, os
import torch
import numpy as np
from torch import nn
try:
    from long50.study.fast_train import Data, model, log
except ImportError:
    from study.fast_train import Data, model, log
from study.fast_eval import write

OUT=Path('runs/joint30')
SOURCES=[Path('runs/aug29/base'),Path('long50/runs/resnet18')]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.123)

def networks():
    enc=[model('transformer',64),model('resnet18',128)]
    source=[]
    for branch,p in zip(enc,SOURCES):
        ck=p/'model.pt'
        expected=json.loads((p/'frozen.json').read_text())['sha256']
        assert sha(ck)==expected
        branch.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'))
        branch.eval()
        source.append({'checkpoint':str(ck),'sha256':expected})
    h1,h2=enc[0].head[-1],enc[1][-1][-1]
    enc[0].head[-1]=nn.Identity()
    enc[1][-1][-1]=nn.Identity()
    return enc,[h1,h2],source

def both(split):
    a=Data(split,True,64); b=Data(split,False,128)
    for key in ('n','ids','y'):
        assert np.array_equal(getattr(a,key),getattr(b,key))
    assert len(a.ids)==len(np.unique(a.ids))==(483000 if split=='train' else 103500)
    return a,b

@torch.inference_mode()
def cache(split,enc,source):
    prefix=OUT/split
    if prefix.with_suffix('.json').exists():
        assert json.loads(prefix.with_suffix('.json').read_text())['source']==source
        return
    a,b=both(split)
    if split=='train':
        rng=np.random.default_rng(42030)
        take=np.flatnonzero(a.n>=2)
        rows=np.r_[np.arange(len(a.n)),take]
        t=np.r_[a.n,rng.integers(1,a.n[take])]
    else:
        rows=np.repeat(np.arange(len(a.n)),a.n)
        t=np.arange(len(rows))-a.first[rows]+1
    f=np.lib.format.open_memmap(prefix.with_suffix('.tmp.npy'),mode='w+',dtype='float16',shape=(len(rows),896))
    seen=np.zeros(len(rows),bool)
    start=time.time()
    log(cache=split,n=len(rows))
    for step,j in enumerate(a.batches(rows,t,384)):
        i=rows[j];k=t[j]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h1=enc[0](*a.make(i,k))
            h2=enc[1](*b.make(i,k))
        f[j]=torch.cat([h1,h2],1).half().cpu().numpy()
        assert not seen[j].any()
        seen[j]=True
        if step%350==0:
            log(step=step,cached=int(seen.sum()),peakMiB=torch.cuda.max_memory_reserved()//2**20,seconds=time.time()-start)
    assert seen.all()
    f.flush()
    del f
    os.replace(prefix.with_suffix('.tmp.npy'),prefix.with_suffix('.npy'))
    np.savez(prefix.with_suffix('.meta.npz'),ids=a.ids,y=a.y,n=a.n,rows=rows,t=t)
    stats=dict(cache=split,source=source,n=len(rows),drawings=len(a.n),seconds=time.time()-start)
    write(stats,prefix.with_suffix('.json'));log(**stats)

if __name__=='__main__':
    init();OUT.mkdir(exist_ok=True,parents=True)
    enc,_,source=networks()
    for split in ('train','val','test'):
        cache(split,enc,source)
    print('done',flush=True)
