"""Export train-only teacher distributions (T/R/V = 4:4:2, frozen epoch 50)."""
from pathlib import Path
import time,json,os
import numpy as np
import torch
from study.aug29 import Data,model,checksum,write,log
if Path('long50/study/fast_train.py').is_file():
    # On the original training host the root loader predates the 128px memmap.
    from long50.study.fast_train import Data

ROOT=Path('runs/kd30')
LONG=Path('long50/runs')
WEIGHTS=dict(transformer=.4,resnet18=.4,vit=.2)

@torch.inference_mode()
def export():
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.12)
    hashes={}
    start=time.monotonic()
    def load(name):
        p=LONG/name
        cfg=json.loads((p/'frozen.json').read_text())
        assert checksum(p/'model.pt')==cfg['sha256']
        assert cfg['args']['epochs']==50 and not cfg['args']['order']
        hashes[name]=cfg['sha256']
        m=model(name,cfg['args']['side'])
        m.load_state_dict(torch.load(p/'model.pt',weights_only=True,map_location='cpu'))
        return m.eval()
    per_model={}
    for seq,names in [(True,['transformer']),(False,['resnet18','vit'])]:
        data=Data('train',seq,64 if seq else 128)
        rows=np.arange(len(data.n))
        if seq:
            assert len(rows)==len(np.unique(data.ids))==483000
            ids,n,y=data.ids,data.n,data.y
            for split in ['val','test']:
                with np.load(LONG/'transformer'/(split+'.npz')) as z:
                    assert not np.intersect1d(z['ids'],ids).size
            np.savez(ROOT/'train_rows.npz',ids=ids,n=n,y=y)
            prob=np.zeros((len(rows),345),dtype='float32')
        else:
            for key,a in zip(('ids','n','y'),(ids,n,y)):
                assert np.array_equal(getattr(data,key),a)
        nets={name:load(name) for name in names}
        stats={name:0 for name in names}
        seen=np.zeros(len(rows),dtype=np.int16)
        for step,j in enumerate(data.batches(rows,n,384)):
            x=data.make(j,n[j])
            seen[j]+=1
            for name,net in nets.items():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    p=net(*x).float().softmax(1)
                a=p.cpu().numpy()
                prob[j]+=WEIGHTS[name]*a
                stats[name]+=int((a.argmax(1)==y[j]).sum())
            if step%200==0:
                log(models=names,step=step,elapsed=round(time.monotonic()-start,2),
                    peak_mib=torch.cuda.max_memory_reserved()//1048576)
        assert np.all(seen==1)
        per_model.update(stats)
        del nets,data,net
        torch.cuda.empty_cache()
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=2e-6)
    np.save(ROOT/'train.tmp.npy',prob)
    os.replace(ROOT/'train.tmp.npy',ROOT/'train.npy')
    info=dict(weights=WEIGHTS,sha256=hashes,train_n=len(n),train_correct=int((prob.argmax(1)==y).sum()),
              correct_per_model=per_model,cache_hash=checksum(ROOT/'train.npy'),
              row_hash=checksum(ROOT/'train_rows.npz'),elapsed=time.monotonic()-start)
    write(info,ROOT/'teacher.json')
    log(**info)

if __name__=='__main__':export()
