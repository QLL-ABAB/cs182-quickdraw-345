"""Horizontal reflection at inference only. Keep both views for validation-trained reranking."""
from pathlib import Path
import torch,numpy as np,json,time,sys,hashlib
from study.stack30 import src, L,V
from long50.study.fast_train import Data, model, log
from study.fast_eval import write,Replay
from study.aug29 import checksum
from study.wait29 import subset
BASE=V/'mirror30'
paths={'transformer':src[0],'resnet18':src[1],'vit':src[2],'gru':src[4]}
@torch.inference_mode()
def view(d,models,rows,t):
    seq=d.seq
    tops={a:np.empty((len(rows),5),np.int16) for a in models}
    probs={a:np.empty((len(rows),5),np.float32) for a in models}
    tick=time.monotonic()
    for i,j in enumerate(d.batches(rows,t,384)):
        inp=d.make(rows[j],t[j])
        if seq:
            x,n=inp
            mask=torch.arange(x.size(1),device=x.device)[None,:]<n[:,None]
            x[:,:,0]=(255.-x[:,:,0])*mask
        else:inp=(inp[0].flip(3),)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for a,net in models.items():
                v,k=net(*inp).float().softmax(1).topk(5)
                tops[a][j]=k.cpu().numpy();probs[a][j]=v.cpu().numpy()
        if i%300==0:log(models=list(models),step=i,seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated()//2**20)
    return tops,probs

def summary(x,y,p,q,truth):
    scores=np.zeros((len(x),345),np.float32)
    ix=np.arange(len(x))[:,None]
    scores[ix,x]+=p
    scores[ix,y]+=q
    return dict(original=float((x[:,0]==truth).mean()),mirror=float((y[:,0]==truth).mean()),
        pooled=float((scores.argmax(1)==truth).mean()),match=float((x[:,0]==y[:,0]).mean()))

def run(seq,names):
    paths0={name:paths[name] for name in names}
    nets={}
    for name,path in paths0.items():
        net=model(name,128)
        assert checksum(path/'model.pt')==json.loads((path/'frozen.json').read_text())['sha256']
        net.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));nets[name]=net.eval()
    for split in ['val','test']:
        if all((BASE/a/(split+'.npz')).exists() for a in nets):continue
        d=Data(split,seq,128)
        if split=='val':
            # Screen on a subset of the stacker's fitting split, never on test.
            rows=(np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None])[:,:30].ravel()
            sums={a:{} for a in nets}
            for k,t in [('k3',np.minimum(3,d.n[rows])),('full',d.n[rows])]:
                tops,probs=view(d,nets,rows,t)
                j=d.first[rows]+t-1
                for a in nets:
                    with np.load(paths[a]/'val.npz') as z:
                        assert np.array_equal(d.ids,z['ids'])
                        sums[a][k]=summary(z['top'][j],tops[a],z['prob'][j],probs[a],d.y[rows])
                    log(arm=a,k=k,**sums[a][k])
            for a in nets:
                (BASE/a).mkdir(exist_ok=True,parents=True)
                write(sums[a],BASE/a/'pilot.json')
        rows=np.repeat(np.arange(len(d.n)),d.n)
        t=np.arange(len(rows))-d.first[rows]+1
        tops,probs=view(d,nets,rows,t)
        for a in nets:
            f=BASE/a/(split+'.npz')
            tmp=f.with_suffix('.tmp.npz')
            np.savez(tmp,ids=d.ids,y=d.y,n=d.n,top=tops[a],prob=probs[a])
            tmp.replace(f);log(model=a,split=split,n=len(rows))
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.065)
    run(True,['transformer','gru'])
    torch.cuda.empty_cache()
    run(False,['resnet18','vit'])
    log(done=True)