"""Exploratory pair test. Refit only on prior selection rows, test frozen.
The external baseline has no role in the decision or the candidate scores."""
from qd55_rank import *
P=Path('runs/top1_qd46')
D=W/'pairs'
D.mkdir(exist_ok=True)
torch.set_num_threads(2)
def dataset(split):
    ids,y,n,old,_,s,_=load(split)
    with np.load(W/f'base_{split}.npz') as z:
        assert np.array_equal(ids,z['ids'])
        p=torch.from_numpy(z['s']).clamp_min(0);p=p/p.sum(1,keepdim=True).clamp_min(.001)
    c,x,_=feats(n,old,s,'cross')
    a=p.gather(1,c)
    x=torch.cat([x,torch.stack([a.sqrt(),a,(a+.0001).log()/6],2)],2)
    states=torch.load(W/'fusion_base/heads.pt',map_location='cpu',weights_only=True)['score_mlp']
    votes=[]
    with torch.no_grad():
        for st in states:
            net=model(x.shape[-1],False);net.load_state_dict(st)
            votes.append(torch.cat([net(z).squeeze(-1).softmax(1) for z in x.split(2048)]))
    v,k=torch.stack(votes).mean(0).topk(5,1)
    top=c.gather(1,k)
    if split=='test':
        assert np.array_equal(np.load(W/'fusion_base/trace.npz')['score_mlp'],top)
    rows=np.arange(len(ids))
    if split=='val':rows=(np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None])[:,200:].ravel()
    with np.load(P/f'{split}_index.npz') as z:
        assert np.array_equal(ids,z['ids'][rows])
        loc=z['loc'][rows,:2];assert np.array_equal(z['steps'][loc[:,0]],n) and np.array_equal(z['steps'][loc[:,1]],np.maximum(1,n.numpy()-1))
    diff=lambda q:q[:,1]-q[:,0]
    take=lambda q:q.gather(1,top[:,:2])
    now=[diff(v.log()),diff(take(p))];delta=[]
    for f in s:now.append(diff(take(f)))
    for key in ['transformer','resnet18','vit']:
        logits=torch.from_numpy(np.load(P/f'{split}_{key}.npy',mmap_mode='r')[loc].astype('f'))
        last,prev=[diff(take(b)) for b in logits.unbind(1)]
        now.append(last);delta.extend([prev,last-prev])
    nscale=(n.float().log1p()-1.5)
    def feat(o):
        f=torch.stack(o,1).double()
        return torch.cat([f,f*nscale[:,None]],1)
    return ids,y,top,feat(now),feat(delta)
def train(x,y):
    scale=x.square().mean(0).sqrt().clamp_min(.02)
    x=x/scale
    beta=torch.zeros(x.shape[1],dtype=torch.double,requires_grad=True)
    opt=torch.optim.LBFGS([beta],max_iter=100,line_search_fn='strong_wolfe')
    def step():
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(x@beta,y.double(),reduction='sum')+32*beta.square().sum()
        loss.backward();return loss
    opt.step(step)
    return (beta.detach()/scale)
for split in ['val','test']:
    fitmode=split=='val'
    if fitmode:
        assert not (D/'lock.json').exists()
    else:
        lock=json.loads((D/'lock.json').read_text())
        assert lock['code']==sha(Path(__file__)) and lock['parent']==sha(W/'fusion_base/lock.json')
    ids,y,top,now,delta=dataset(split)
    rows=torch.arange(len(y))
    if fitmode:
        v=torch.from_numpy(np.load(W/'validation.npz')['hold']).view(345,30)
        fit,rows=v[:,:20].flatten(),v[:,20:].flatten()
        fit=fit[(top[fit,:2]==y[fit,None]).any(1)]
        weights={}
    else:weights=lock['weights']
    out={};traces={}
    for method,x in [('keep',now),('current',now),('last_change',torch.cat([now,delta],1))]:
        if fitmode and method!='keep':weights[method]=train(x[fit],top[fit,1]==y[fit]).tolist()
        swap=(x@torch.tensor(weights[method],dtype=torch.double)>0) if method!='keep' else torch.zeros(len(x),dtype=torch.bool)
        pred=top[:,0].clone();pred[swap]=top[swap,1];traces[method]=pred.numpy()
        d=(pred[rows]==y[rows]).double()-(top[rows,0]==y[rows]).double()
        out[method]=dict(n=len(rows),correct=int((pred[rows]==y[rows]).sum()),swaps=int(swap[rows].sum()),won=int((d>0).sum()),lost=int((d<0).sum()),pp=float(d.mean()*100),radius=float(196*d.std()/len(rows)**.5))
    if fitmode:
        winner=max(out,key=lambda k:out[k]['correct'])
        save(D/'lock.json',dict(selected=winner,stats=out,weights=weights,code=sha(Path(__file__)),parent=sha(W/'fusion_base/lock.json')))
    else:
        assert winner==lock['selected']
        np.savez_compressed(D/'pred.npz',ids=ids.numpy(),y=y.numpy(),**traces)
        save(D/'paired.json',dict(selected=winner,stats=out,lock=sha(D/'lock.json'),pred=sha(D/'pred.npz')))
    print(split,winner,out,flush=True)