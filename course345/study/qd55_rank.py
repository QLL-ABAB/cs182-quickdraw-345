"""QD55. Match per-picture and per-candidate reliability across sketch views.
Only holdout rows from QD48 are used here for fitting. Test is a frozen replay.
"""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
W=Path(__file__).resolve().parent
R=Path('runs/top1_qd48')
names=['ours_coord','ours_convnext','ours_r50','vanilla_r50','ours_convnext_zoom','ours_r50_zoom']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,o):
    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False));tmp.replace(f)
def load(split):
    with np.load(R/f'replay_{split}.npz') as z:
        ids,y,n,old,plus=[torch.from_numpy(z[k].astype('int64')) for k in ['ids','y','n','neither','plus']]
    assert ids.unique().numel()==len(ids) and torch.all(y.bincount()==len(ids)//345)
    scores=[];checks={}
    for key in names:
        with np.load(W/f'{split}_{key}.npz') as z:
            assert np.array_equal(z['ids'],ids.numpy()) and np.array_equal(z['y'],y.numpy())
            scores.append(torch.tensor(z['s'],dtype=torch.float32));checks[key]=str(z['model'])
    return ids,y,n,old,plus,scores,checks
def model(dim,linear):
    if linear:return nn.Linear(dim,1,bias=False)
    return nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,12),nn.SiLU(),nn.Linear(12,1,bias=False))
def feats(n,old,scores,mode):
    # Restrict inputs by arm before nominating candidates.
    ps=[s.softmax(1) for s in scores]
    rank=torch.zeros_like(ps[0]).scatter_(1,old,torch.tensor([1.,.34,.15,.08,.04])[None,:].expand(len(old),-1))
    ink=mode!='images'
    z=ps[:4] if ink else ps[1:4]
    if mode in ['cross','zoom']:z=z+ps[4:6]
    if mode=='dino':z=z+ps[4:]
    mix=sum(z)/len(z)
    if ink:mix=.5*(mix+rank)
    cats=mix.topk(12,1).indices
    take=lambda p:p.gather(1,cats)
    f=[]
    if ink:
        r=take(rank)
        f+=[r,(r>0).float(),(r==1).float()]
    outputs=[]
    for p in z:
        a=take(p);win=p.max(1).values[:,None]
        gap=(a.clamp_min(1e-8).log()-win.log()).clamp_min(-12)
        f.extend([a.sqrt(),gap/6,(a==win).float()])
        outputs.append(a)
    if mode in ['cross','dino']:
        # Estimate if support is robust to changing spatial resolution, with and without stroke information.
        v=torch.stack(outputs,2);agree=(v==v.amax(1,keepdim=True)).float().mean(2)
        f+=[agree,v.mean(2),v.std(2),torch.log1p(n.float())[:,None].expand_as(agree)/3]
        for a,b in [(1,4),(2,5),(1,0),(2,3)]:
            base,extra=outputs[a],outputs[b]
            f.extend([(base*extra).sqrt(),(base.sqrt()-extra.sqrt()).abs(),torch.minimum(base,extra)])
        for p in z:
            top=p.topk(2,1).values
            f.extend([(top[:,0]-top[:,1])[:,None].expand_as(agree),take(p)*agree])
    return cats,torch.stack(f,2),mix
def fit(x,c,y,j,linear):
    torch.set_num_threads(2)
    target=(c==y[:,None]).long();j=j[target[j].sum(1)>0]
    target=target.argmax(1)
    pack=[]
    for seed in ([5501] if linear else [5501,5502,5503]):
        torch.manual_seed(seed);net=model(x.shape[-1],linear)
        opt=torch.optim.AdamW(net.parameters(),lr=.06 if linear else .006,weight_decay=.02)
        for ep in range(12 if linear else 9):
            for ii in j[torch.randperm(len(j))].split(512):
                loss=F.cross_entropy(net(x[ii]).squeeze(-1),target[ii])
                opt.zero_grad();loss.backward();opt.step()
        pack.append(net.state_dict())
    return pack
@torch.no_grad()
def predict(x,c,states,linear):
    votes=[]
    for state in states:
        net=model(x.shape[-1],linear);net.load_state_dict(state)
        votes.append(torch.cat([net(t).squeeze(-1).softmax(1) for t in x.split(2048)]))
    return c.gather(1,torch.stack(votes).mean(0).topk(5,1).indices)
def evaluate(split):
    start=time.time();torch.set_num_threads(2)
    isval=split=='val';stamp=W/'lock.json'
    if isval:assert not stamp.exists()
    else:
        lock=json.loads(stamp.read_text());assert lock['code']==sha(Path(__file__)) and lock['weights']==sha(W/'heads.pt')
        assert lock['extract']==sha(W/'qd55_extract.py')
    ids,y,n,old,plus,scores,checks=load(split)
    models={} if isval else torch.load(W/'heads.pt',map_location='cpu',weights_only=True)
    if isval:
        assert len(y)==34500
        o=np.random.default_rng(5500).random((345,100)).argsort(1)+np.arange(345)[:,None]*100
        fitidx,hold=map(lambda v:torch.tensor(v.flatten()),(o[:,:70],o[:,70:]))
        assert torch.all(y[hold].bincount()==30)
    else:
        assert len(y)==103500 and lock['sources']==checks
        assert not np.intersect1d(ids.numpy(),np.load(W/'validation.npz')['ids']).size
        hold=torch.arange(len(y))
    tops={'base':old,'plus_reference':plus}
    for a,p in zip(names,scores):tops[a]=p.topk(5,1).indices
    for mode in ['images','plain','zoom','cross']:
        c,x,mix=feats(n,old,scores,mode)
        tops['mean_'+mode]=mix.topk(5,1).indices
        for linear in [True,False]:
            key=mode+('_linear' if linear else '_mlp')
            if isval:models[key]=fit(x,c,y,fitidx,linear)
            tops[key]=predict(x,c,models[key],linear)
        print(mode,round(time.time()-start,1),flush=True)
    stats={}
    def diff(a,b):
        d=a.float()-b.float();err=196*d.std().item()/len(d)**.5
        return dict(gained=int((d>0).sum()),lost=int((d<0).sum()),pp=100*float(d.mean()),radius=err)
    for k,p in tops.items():
        hit=p[hold]==y[hold,None]
        stats[k]=dict(correct=int(hit[:,0].sum()),top5=int(hit.any(1).sum()),vs_base=diff(hit[:,0],old[hold,0]==y[hold]),vs_plus=diff(hit[:,0],plus[hold,0]==y[hold]))
    if isval:
        chosen=max(['base','plain_linear','plain_mlp','zoom_mlp','cross_linear','cross_mlp'],key=lambda k:stats[k]['correct'])
        np.savez_compressed(W/'validation.npz',ids=ids.numpy(),hold=hold.numpy())
        torch.save(models,W/'heads.pt')
        save(stamp,dict(selected=chosen,code=sha(Path(__file__)),sources=checks,extract=sha(W/'qd55_extract.py'),weights=sha(W/'heads.pt'),protocol='Independent of external sketch weights. 70/30 per class within 100 validation holdout. plus only for comparison.',stats=stats))
    else:
        chosen=lock['selected']
        assert stats['base']['correct']==88016 and stats['plus_reference']['correct']==88283
        np.savez_compressed(W/'trace.npz',ids=ids.numpy(),y=y.numpy(),**{k:v.numpy().astype('int16') for k,v in tops.items()})
        save(W/'result.json',dict(selected=chosen,lock=sha(stamp),trace=sha(W/'trace.npz'),stats=stats))
    print('selected',chosen,[(k,v['correct']) for k,v in stats.items()],flush=True)
if __name__=='__main__':evaluate(sys.argv[1])
