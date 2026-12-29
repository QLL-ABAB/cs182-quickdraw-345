"""Recompute full softmax before averaging. Invoke from long50, e.g.
python -m study.fuse29_full --frozen ../fuse29/frozen.json
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from study.fast_train import Data, model, POINTS
from study.fast_eval import Replay, BUDGETS, write


NAMES = ('transformer','resnet18','vit')
WEIGHTS = {'tr':[.5,.5,0.], 'trv':[.4,.4,.2]}


def log(*x):
    print(time.strftime('%F %T'), *x, flush=True)


@torch.inference_mode()
def forward(name, folder, split, batch, scratch):
    ckpt = folder / 'model.pt'
    info = json.loads((folder/'frozen.json').read_text())
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == info['sha256']
    args = info['args']
    assert args['name']==name and args['epochs']==50 and not args['order']
    net = model(name,args['side'])
    net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    net.eval()
    data = Data(split,name in POINTS,args['side'])
    with np.load(folder/(split+'.npz')) as old:
        for key in ['ids','n','y']:
            assert np.array_equal(old[key],getattr(data,key))
        top,prob=old['top'],old['prob']
    assert len(data.ids)==len(np.unique(data.ids))==103500
    rows=np.repeat(np.arange(len(data.n)),data.n)
    t=np.arange(len(rows))-data.first[rows]+1
    output=np.lib.format.open_memmap(scratch,mode='w+',dtype='float32',shape=(len(rows),345))
    changed=0
    max_error=0.
    for iteration,j in enumerate(data.batches(rows,t,batch)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=net(*data.make(rows[j],t[j],False,False)).float().softmax(1)
        p5,labels=p.topk(5)
        output[j]=p.cpu().numpy()
        changed += int((labels.cpu().numpy()[:,0]!=top[j,0]).sum())
        max_error=max(max_error,float(np.max(np.abs(p5.cpu().numpy()-prob[j]))))
        if iteration%400==0:
            log(split,name,iteration,'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),changed)
    output.flush()
    assert np.allclose(np.sum(output,1),1.,rtol=1.e-5)
    log(split,name,'done',changed,max_error)
    return dict(ids=data.ids,n=data.n,y=data.y),dict(
        sha256=info['sha256'],n_prefixes=len(rows),top1_changed=changed,
        max_top5_score_error=max_error,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))


def fuse(work,split,meta,paths):
    arrays=[np.load(p,mmap_mode='r') for p in paths]
    reps={}
    for tag,w in WEIGHTS.items():
        n=len(arrays[0])
        top=np.empty((n,5),np.int16)
        prob=np.empty((n,5),np.float32)
        for start in range(0,n,8192):
            sl=slice(start,start+8192)
            p=sum(a[sl]*v for a,v in zip(arrays,w) if v)
            labels=np.argsort(-p,axis=1,kind='stable')[:,:5]
            top[sl]=labels
            prob[sl]=np.take_along_axis(p,labels,axis=1)
        out=work/tag
        out.mkdir(exist_ok=True)
        np.savez(out/(split+'.npz'),**meta,top=top,prob=prob)
        reps[tag]=Replay(meta['n'],meta['y'],top,prob)
    return reps


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--source',type=Path,default=Path('runs'))
    arg.add_argument('--frozen',type=Path,default=Path('../fuse29/frozen.json'))
    arg.add_argument('--out',type=Path,default=Path('runs/fuse29_full'))
    arg.add_argument('--batch',type=int,default=384)
    args=arg.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.08)
    original=json.loads(args.frozen.read_text())
    assert original['models']==list(NAMES)
    assert all(original['weights'][k]==v for k,v in WEIGHTS.items())
    args.out.mkdir(parents=True,exist_ok=True)
    checks={}
    for split in ('val','test'):
        paths=[]
        meta=None
        for name in NAMES:
            torch.cuda.empty_cache()
            path=args.out/f'{split}-{name}.tmp.npy'
            data,check=forward(name,args.source/name,split,args.batch,path)
            checks[split+'_'+name]=check
            write(checks,args.out/'checks.json')
            if meta is not None:
                assert all(np.array_equal(meta[k],v) for k,v in data.items())
            meta=data
            paths.append(path)
        reps=fuse(args.out,split,meta,paths)
        for path in paths:
            path.unlink()
        if split=='val':
            ids=meta['ids']
            frozen={}
            for k,rep in reps.items():
                frozen[k]=[dict(rule='confidence',k=i,q=rep.fit('confidence',i)) for i in BUDGETS]
                write(dict(models=NAMES,weights=WEIGHTS[k],thresholds=frozen[k],batch=args.batch),
                      args.out/k/'frozen.json')
        else:
            assert not np.intersect1d(ids,meta['ids']).size
            for k,rep in reps.items():
                curves=[dict(k=i,**rep.measure(rep.fixed(i))) for i in [*range(1,16),'full']]
                policies=[dict(**p,**rep.measure(rep.stop(p['rule'],p['q']))) for p in frozen[k]]
                write(dict(name=k,curves=curves,policies=policies),args.out/k/'results.json')
                log(k,curves[2],curves[-1],policies[1])
    log('completed')


if __name__=='__main__':
    main()
