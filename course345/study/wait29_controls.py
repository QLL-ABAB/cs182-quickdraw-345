"""Same-width ablations and transfer to frozen three-way fusion.
The only change within a seed is which feature columns are zeroed out.
"""
import sys,time,hashlib
from study.wait29 import views,features,stop,calibrate,paired,Replay,write,Path,nn,np,torch
B=Path('runs/stroke29')
FUSION=Path('long50/runs/fuse29_full/trv')
SEEDS=(42,73,91)
def load(split,mode):
    ids,n,y,c,p=views(split)
    x,k=features(n,c,p)
    if mode=='trv':
        with np.load(FUSION/(split+'.npz')) as z:
            assert all(np.array_equal(z[key],a) for key,a in zip(('ids','n','y'),(ids,n,y)))
            top,prob=z['top'],z['prob']
        t=np.arange(len(x))-np.repeat(n.cumsum()-n,n)
        prev=np.arange(len(x))-(t>0)
        base=np.column_stack([x[:,0],prob,prob.sum(1),prob[:,0]-prob[:,1],
                              prob[:,0]-prob[prev,0],top[:,0]==top[prev,0]]).astype('f')
        x=np.column_stack([base,x[:,1:]])
        k=base.shape[1]
    else:
        top,prob=c[:,0],p[:,0]
    replay=Replay(n,y,top,prob)
    replay.prob=prob
    return ids,replay,torch.from_numpy(x),k

def cut(d,rows):
    ids,r,x,k=d
    n=r.n[rows]
    j=np.arange(n.sum())+np.repeat(r.start[rows]-(n.cumsum()-n),n)
    return ids[rows],Replay(n,r.y[rows],r.top[j],r.prob[j]),x[j],k

def fit(d,seed,width):
    _,r,x,k=d
    x=x.clone();x[:,width:]=0
    hit=(r.top[:,0]==np.repeat(r.y,r.n)).astype(np.int64)
    mask=np.ones(len(x),bool);mask[r.end]=False
    ix=np.flatnonzero(mask)
    y=torch.from_numpy(hit[ix+1]-hit[ix]+1)
    z=x[ix]
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(12):
        for j in torch.randperm(len(z)).split(2048):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(net(z[j]),y[j])
            loss.backward();opt.step()
    return net.eval()

@torch.inference_mode()
def score(d,net,width):
    x=d[2].clone();x[:,width:]=0
    p=net(x).softmax(1)
    return (p[:,0]-p[:,2]).numpy()

def main(mode):
    torch.set_num_threads(3)
    out=B/('control_'+mode)
    out.mkdir(exist_ok=True)
    if mode=='trv':
        for _ in range(1200):
            if (FUSION/'results.json').exists():break
            time.sleep(10)
    val=load('val',mode)
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    tr=cut(val,order[:,:200].ravel()); cal=cut(val,order[:,200:].ravel())
    assert not np.intersect1d(tr[0],cal[0]).size
    widths={'self':val[3],'scores':val[2].size(1)-6,'agreement':val[2].size(1)}
    nets={};frozen={}
    budgets=[2,3,5,7]
    for seed in SEEDS:
        for key,w in widths.items():
            net=fit(tr,seed,w)
            v=score(cal,net,w)
            name=key+str(seed)
            nets[name]=net
            path=out/(name+'.pt')
            torch.save(net.state_dict(),path)
            frozen[name]=dict(width=w,seed=seed,q={k:calibrate(cal[1],v,k) for k in budgets},
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(mode,name,frozen[name]['q'],flush=True)
    write(frozen,out/'frozen.json')
    test=load('test',mode)
    assert not np.intersect1d(test[0],val[0]).size
    r=test[1]
    scores={name:score(test,net,frozen[name]['width']) for name,net in nets.items()}
    report={}
    for k in budgets:
        ref=r.fixed(k)
        fixed_hit=(r.top[ref,0]==r.y)
        report[k]={'fixed':r.measure(ref)}
        for seed in SEEDS:
            row={};hits={}
            for key in widths:
                name=key+str(seed)
                j=stop(r,scores[name],frozen[name]['q'][k])
                hits[key]=(r.top[j,0]==r.y)
                row[key]=dict(**r.measure(j),vs_fixed=paired(fixed_hit,hits[key]))
            row['both_vs_single']=paired(hits['self'],hits['agreement'])
            row['agreement_vs_scores']=paired(hits['scores'],hits['agreement'])
            report[k][seed]=row
            print(mode,k,seed,[round(row[z]['acc']*100,4) for z in widths],flush=True)
    write(report,out/'controls.json')

if __name__=='__main__':
    assert sys.argv[1] in ('trv','point')
    main(sys.argv[1])
