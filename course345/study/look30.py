"""A longer-horizon waiting policy, compared with one-step on exactly the same frozen predictions.
Use only the 80+70 per class rows held out from the ranker. No test-dependent tuning.
"""
import time,sys,json,hashlib
from pathlib import Path
import numpy as np, torch
from torch import nn
from study import stack30 as s
from study.fast_eval import write
from study.long_compare import paired
R=Path('runs')
K=(2,3,5,7)
def lookup():
    n=[]
    for i in range(345):
        with np.load(Path('fastdata/train')/f'{i:03}.npz') as z:n.append(z['n'])
    n=np.stack(n)
    return np.stack([((n>=j).sum(1)+1)/1401 for j in range(1,35)]).astype('f')

def geom(r,x,p,surv):
    # Class-wise stroke survival estimated from training drawings only.
    t=np.arange(len(x))-np.repeat(r.start,r.n)
    k=t.clip(max=31)
    a=surv[k[:,None],r.top]
    b=surv[k[:,None]+1,r.top]
    c=surv[k[:,None]+2,r.top]
    return torch.cat((x,torch.from_numpy(np.column_stack([a,b/a,c/a,(p*(b/a)).sum(1)]))),1)
def network(w):
    return nn.Sequential(nn.Linear(w,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
def fit(x,j,y,seed):
    torch.manual_seed(seed)
    net=network(x.size(1));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
    label=torch.from_numpy(y.astype('f'))
    for ep in range(10):
        for i in torch.randperm(len(j)).split(2048):
            ii=j[i.numpy()]
            loss=(net(x[ii])[:,0]-label[ii]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()

@torch.inference_mode()
def value(m,x):
    return torch.cat([m(z) for z in x.split(8192)])[:,0].numpy()

def pursuit(r,x,seed=42,matched=False):
    hit=(r.top[:,0]==np.repeat(r.y,r.n)).astype('f')
    valid=np.ones(len(x),bool);valid[r.end]=False
    idx=np.flatnonzero(valid)
    y=np.zeros(len(x),'f');y[idx]=hit[idx+1]-hit[idx]
    base=fit(x,idx,y,seed)
    # Divide by original drawing. Simulate rollouts using frozen policies trained on the opposite half.
    fold=np.repeat(np.random.default_rng(42).permutation(len(r.y))%2,r.n)
    held=np.zeros(len(x),'f')
    for k in (0,1):
        model=fit(x,idx[fold[idx]!=k],y,seed+k)
        held[fold==k]=value(model,x[fold==k])
    # For each observation price, use the gain from continuing under the one-step rule.
    nets={'single':base}
    for i,cost in enumerate([.025,.075,.14,.23]):
        next_ok=(held<=cost);next_ok[r.end]=True
        first=np.minimum.accumulate(np.where(next_ok,r.idx,len(x))[::-1])[::-1]
        visit=first[idx+1]
        assert np.all(visit<=np.repeat(r.end,r.n)[idx])
        new_y=np.zeros_like(y)
        new_y[idx]=hit[visit]-hit[idx]-cost*(visit-idx-1)
        nets[f'roll_{cost}']=fit(x,idx,new_y,seed)
    if matched:
        blank=x.clone();blank[:,-16:]=0
        nets['without']=fit(blank,idx,y,seed)
    return nets

def run(key):
    root=R/key; dest=R/'look30'/key
    dest.mkdir(exist_ok=True,parents=True)
    config=json.loads((root/'frozen.json').read_text());weights=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    paths=list(map(Path,config['models']))
    mode=config.get('mode','single')
    assert mode=='single'
    net=s.Rank(len(paths)).cuda()
    net.load_state_dict(weights['net']);net.eval()
    w=weights['wait']
    m=nn.Sequential(nn.Linear(w['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
    m.load_state_dict(w);m.eval()
    v=s.load('val',paths)
    idx=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    surv=lookup()
    train=s.subset(v,idx[:,150:230].ravel())
    r,p,x=s.infer(train,net)
    nets=pursuit(r,geom(r,x,p,surv))
    val=s.subset(v,idx[:,230:].ravel())
    r,p,x=s.infer(val,net);feat=geom(r,x,p,surv)
    valq={};best={}
    for k in K:
        valq[k]={}
        for name,a in nets.items():
            v0=-value(a,feat)
            q=s.calibrate(r,v0,k)
            valq[k][name]=dict(q=q,**r.measure(s.stop(r,v0,q)))
        best[k]=max((j for j in nets if j.startswith('roll')),key=lambda j:valq[k][j]['acc'])
    s.save({k:v.state_dict() for k,v in nets.items()},dest/'model.pt')
    write(dict(calibration=valq,chosen=best,sha256=hashlib.sha256((dest/'model.pt').read_bytes()).hexdigest()),dest/'frozen.json')
    test=s.load('test',paths)
    assert not np.intersect1d(test[0],v[0]).size
    r,p,x=s.infer(test,net);feat=geom(r,x,p,surv)
    new={};dec={}
    with np.load(root/'test.npz') as z:
        assert np.array_equal(z['ids'],test[0]) and np.array_equal(z['top'][:,0],r.top[:,0])
        prior=z['stops'][-4:]
    for i,k in enumerate(K):
        def get(name):return s.stop(r,-value(nets[name],feat),valq[k][name]['q'])
        j={'baseline':prior[i],'survival':get('single'),'continuation':get(best[k])}
        for name,v0 in j.items():
            assert ((v0>=r.start)&(v0<=r.end)).all()
            dec[f'{name}_{k}']=v0-r.start+1
        h={name:r.top[jj,0]==r.y for name,jj in j.items()}
        new[k]={name:r.measure(vv) for name,vv in j.items()}
        new[k]['paired']=paired(h['baseline'],h['continuation'])
        print(key,k,[(name,round(new[k][name]['acc']*100,3),round(new[k][name]['mean'],3)) for name in j],flush=True)
    np.savez_compressed(dest/'decisions.npz',**dec,ids=test[0])
    write(new,dest/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.055)
    for key in ['stack30','flip30','wide30','final30']:
        if (R/'look30'/key/'results.json').exists():continue
        for _ in range(1152):
            if (R/key/'results.json').exists():break
            time.sleep(25)
        else:raise TimeoutError(key)
        run(key)