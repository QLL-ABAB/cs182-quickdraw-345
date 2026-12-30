"""Explicit full-drawing-only benchmark. Never tell an online classifier the eventual length."""
from pathlib import Path
import json,sys,time,subprocess,hashlib
import numpy as np, torch
from study import stack30 as s
from study.trail30 import mirrors,extra
from study.fast_eval import write
from study.long_compare import paired
ROOT=Path('runs/done30')
# Predetermined variants. Compare same candidates, different calibration and preceding scores.
def finish(d):
    ids,n,y,c,p=d
    j=n.cumsum()-1
    return ids,np.ones_like(n),y,c[j],p[j],n
def cut(d,rows):return tuple(v[rows] for v in d)
def pack(d):
    ids,n,y,c,p,t=d
    return [torch.as_tensor(a,device='cuda') for a in [c.astype('int64'),p,t,y]]
@torch.inference_mode()
def evaluate(net,d):
    c,p,t,y=pack(d)
    hits=[]
    for j in torch.arange(len(y),device='cuda').split(1024):
        k,z,_=net(c[j],p[j],t[j])
        hits.append(k.gather(1,z[:,:-1].argmax(1,keepdim=True))[:,0].cpu().numpy())
    return np.concatenate(hits)
def train(d,hold):
    torch.manual_seed(42)
    c,p,t,y=pack(d)
    net=s.Rank(c.size(1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03,fused=True)
    track=[];best=0
    for ep in range(22):
        if ep in (14,19):opt.param_groups[0]['lr']*=.3
        net.train()
        for j in torch.randperm(len(c),device='cuda').split(1024):
            k,z,_=net(c[j],p[j],t[j])
            eq=k==y[j,None]
            loss=torch.nn.functional.cross_entropy(z,torch.where(eq.any(1),eq.long().argmax(1),k.size(1)))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if ep in [7,13,18,21]:
            net.eval()
            h=evaluate(net,hold)==hold[2]
            track.append({'epoch':ep+1,'val_acc':h.mean()})
            if h.mean()>best:
                best=h.mean();chosen=ep+1
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval(),dict(curve=track,epoch=chosen,acc=best)
def run(name,plus):
    dest=ROOT/name
    dest.mkdir(exist_ok=True,parents=True)
    models=s.src+[Path('runs')/x for x in plus]
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    fit=order[:,:200].ravel();hold=order[:,200:].ravel()
    nets={};meta={}
    for mode in ['single','history']:
        d=finish(s.load('val',models,mode))
        valids=d[0]
        net,summary=train(cut(d,fit),cut(d,hold))
        nets[mode]=net;meta[mode]=summary
        print(mode,summary,flush=True)
    selected=max(meta,key=lambda a:meta[a]['acc'])
    s.save({k:net.state_dict() for k,net in nets.items()},dest/'model.pt')
    write(dict(selected=selected,summary=meta,paths=list(map(str,models)),seed=3042,sha256=hashlib.sha256((dest/'model.pt').read_bytes()).hexdigest()),dest/'frozen.json')
    old=np.load('runs/aug29_fusion/geometry/test.npz')
    orig=old['top'][old['n'].cumsum()-1,0]==old['y']
    report={};pred={}
    for mode,net in nets.items():
        d=finish(s.load('test',models,mode))
        assert np.array_equal(old['ids'],d[0]) and not np.intersect1d(valids,d[0]).size
        pred[mode]=evaluate(net,d)
        h=pred[mode]==d[2]
        report[mode]=dict(acc=h.mean(),correct=int(h.sum()),n=len(h),vs_8224=paired(orig,h))
    np.savez_compressed(dest/'decisions.npz',ids=d[0],y=d[2],old=orig,**pred)
    write(dict(selected=selected,results=report,paired=paired(pred['single']==d[2],pred['history']==d[2])),dest/'results.json')
    print(name,selected,report,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.05)
    paths={'seven':[],'flips':mirrors,'extended':extra}
    for name,plus in paths.items():
        if (ROOT/name/'results.json').exists():continue
        for _ in range(900):
            if all((Path('runs')/a/'test.npz').exists() and ('mirror' in a or (Path('runs')/a/'results.json').exists()) for a in plus):break
            time.sleep(25)
        else:raise TimeoutError(name)
        run(name,plus)