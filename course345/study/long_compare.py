"""Pair checkpoints on all validation drawings; do not tune with test results."""
import json, time, argparse, sys, traceback, gc
from pathlib import Path
import torch
import numpy as np
from study.fast_train import Data, model, POINTS
from study.fast_eval import write

NAMES=['transformer','gru','resnet18','convnext','vit','densenet']

def paired(ref,now):
    assert ref.shape==now.shape
    diff=now.astype(float)-ref
    se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
    return dict(n=len(ref),old=float(ref.mean()),new=float(now.mean()),delta=float(diff.mean()),
        lost=int((ref & ~now).sum()),gained=int((now & ~ref).sum()),
        lo=float(diff.mean()-1.96*se),hi=float(diff.mean()+1.96*se))

@torch.inference_mode()
def predict_ck(m,side,weights,data):
    net=model(m,side)
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.eval()
    rows=np.arange(len(data.n))
    p={}
    for key,t in [('k3',np.minimum(data.n,3)),('full',data.n)]:
        hit=np.zeros(len(rows),bool)
        for j in data.batches(rows,t,384):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(*data.make(rows[j],t[j]))
            # Match stored baseline probabilities and tie breaking.
            hit[j]=(logits.float().softmax(1).topk(5).indices[:,0].cpu().numpy()==data.y[j])
        p[key]=hit
    return p

def check(m,epoch,ctrl=False):
    folder=Path('runs')/(m+('_64' if ctrl else ''))
    side=64 if ctrl or m in POINTS else 128
    weights=folder/f'epoch{epoch}.pt'
    outfile=folder/f'pairs{epoch}.json'
    if outfile.exists():return True
    if not weights.exists():return False
    print(time.ctime(),folder,epoch,flush=True)
    with np.load(Path('base16')/m/'val.npz') as z:
        ids=z['ids'];y=z['y'];n=z['n'];top=z['top'][:,0]
    end=n.cumsum()-1
    ref={'full':top[end]==y,'k3':top[np.minimum(end-n+3,end)]==y}
    assert len(ids)==103500
    data=Data('val',m in POINTS,side)
    assert all(np.array_equal(a,b) for a,b in [(data.ids,ids),(data.y,y),(data.n,n)])
    p=predict_ck(m,side,weights,data)
    del data
    np.savez(folder/f'val{epoch}.npz',ids=ids,**p)
    out={'vs16':{k:paired(ref[k],p[k]) for k in p}}
    if not ctrl and m not in POINTS and epoch<=20:
        f=Path('runs')/(m+'_64')/f'val{epoch}.npz'
        if f.exists():
            with np.load(f) as c:
                assert np.array_equal(c['ids'],ids)
                out['vs64']={k:paired(c[k],p[k]) for k in p}
    print(json.dumps(out),flush=True)
    write(out,outfile)
    return True

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.17)
    start=time.monotonic()
    pending=[(m,e,c) for e in [17,20,32] for m in NAMES for c in ([True,False] if m not in POINTS and e<=20 else [False])]
    while pending and time.monotonic()-start<43200:
        for job in list(pending):
            try:
                if check(*job):
                    pending.remove(job)
                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception:
                traceback.print_exc()
                pending.remove(job)
        if pending:time.sleep(35)
    print('remaining',pending)

