"""Rank who should see the next pen lift. Exact allocation diagnostic and online policies.
RankNet-style auxiliary loss. Equality of cost is enforced only in the batch diagnostic.
"""
import sys,time
from study import horizon37 as h
from study.horizon37 import a,m,torch,np,Path,read,sha,write,subset,stop,stress
from torch.nn import functional as F
D=Path('runs/priority37');D.mkdir(exist_ok=True,parents=True)
MODES=('ce','mixed','step')
SEEDS=(42,73,91)
def rows(d):
    r,x,l,_=d
    y=np.repeat(r.y,r.n);hit=(l==y).astype('i')
    i=r.idx[r.idx<np.repeat(r.end,r.n)]
    t=(i-np.repeat(r.start,r.n)[i]+1)
    return x[i],torch.as_tensor(hit[i+1]-hit[i],dtype=torch.long),torch.as_tensor(t)
def fit(x,y,t,seed,mode):
    torch.manual_seed(seed)
    net=a.net(x.shape[1],3);opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(12):
        for i in torch.randperm(len(x)).split(2048):
            logits=net(x[i]);g=y[i]
            loss=F.cross_entropy(logits,g+1)
            if mode!='ce':
                # Pairs use the same random minibatch. Change only which comparisons count.
                order=torch.argsort(t[i],stable=True) if mode=='step' else torch.arange(len(i))
                j,k=order[:2*(len(i)//2)].reshape(-1,2).T
                if mode=='step':
                    ok=t[i][j]==t[i][k];j,k=j[ok],k[ok]
                p=logits.softmax(1)
                value=p[:,2]-p[:,0]
                target=(g[j]-g[k]).float()
                term=F.softplus(-3.*target.sign()*(value[j]-value[k]))
                loss=loss+.5*(term*target.abs()).sum()/target.abs().sum().clamp_min(1.)
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()
@torch.inference_mode()
def score(d,heads):
    f=read(h.D/'frozen.json')
    assert f['sha']==sha(h.D/'model.pt')
    extra=[]
    for state in torch.load(h.D/'model.pt',map_location='cpu',weights_only=True):
        model=a.net(d[1].shape[1],2);model.load_state_dict(state);extra.append(model.eval())
    ss=h.scores(d,h.old(),extra)
    for mode,nets in heads.items():
        ss[mode]=sum(a.score(d[1],v) for v in nets)/len(nets)
    return ss
def train():
    start=time.time()
    c=m.clean('val');q=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    tr,cal,v=h.split()
    ed=stress('val')
    # Use the same 6,900 paired training originals, eight edits only.
    ix=np.arange(10350).reshape(345,30)[:,:20].ravel()
    pert=h.build(subset(ed,(ix[:,None]*9+np.arange(1,9)).ravel()))
    clean=h.build(subset(c,q.ravel()))
    assert not np.intersect1d(pert[3],clean[3]).size
    assert not np.intersect1d(np.r_[pert[3],clean[3]],np.r_[cal[3],v[3]]).size
    x,y,t=[torch.cat(z) for z in zip(rows(clean),rows(pert))]
    print('counts',x.shape,y.bincount() if int(y.min())>=0 else (y+1).bincount(),flush=True)
    heads={};states={}
    for tag in MODES:
        heads[tag]=[fit(x,y,t,seed,tag) for seed in SEEDS]
        states[tag]=[net.state_dict() for net in heads[tag]]
        print(time.ctime(),tag,flush=True)
    torch.save(states,D/'model.pt')
    thresholds={key:a.calibrate(cal[0],s,3) for key,s in score(cal,heads).items()}
    for key in h.ARMS:assert abs(thresholds[key]-read(h.D/'frozen.json')['policies']['global_'+key]['default'])<1e-6
    validation=evaluate(v,9,'validation',heads,thresholds)
    write(dict(thresholds=thresholds,sha=sha(D/'model.pt'),validation=validation,
               primary='third panel, fixed t=2 plus one extra for half of eligible, step minus ce, edited mean. Matched compute. Also compare independent per-drawing threshold. No selection from tests.',
               seconds=time.time()-start,block=64,order=3737),D/'frozen.json')
    print('locked',thresholds,flush=True)
def evaluate(data,k,tag,heads,thresholds):
    r,x,l,ids=data;ss=score(data,heads)
    n=r.n[::k]
    assert (r.n.reshape(-1,k)==n[:,None]).all() and (ids.reshape(-1,k)==ids[::k,None]).all()
    out=dict(y=r.y[::k],ids=ids[::k],n=n)
    for key,z in ss.items():
        j=stop(r,z,thresholds[key])
        out[key+'_t']=(j-r.start+1).reshape(-1,k).astype('int16')
        out[key+'_h']=(l[j]==r.y).reshape(-1,k)
    with np.load(h.D/(tag+'.npz')) as ref:
        assert np.array_equal(ids,ref['ids'])
        for key in h.ARMS:
            assert np.array_equal(out[key+'_t'].ravel(),ref['global_'+key+'_t'])
            assert np.array_equal(out[key+'_h'].ravel(),ref['global_'+key+'_p']==r.y)
    for t in (1,2,3,4):
        # First reveal at most t for each drawing. Ended drawings are excluded from the extra round.
        alive=np.flatnonzero(n>t)
        order=np.random.default_rng(3737+t).permutation(alive)
        row=r.fixed(t);after=r.fixed(t+1)
        out[f'h{t}']=(l[row]==r.y).reshape(-1,k)
        out[f'h{t+1}']=(l[after]==r.y).reshape(-1,k)
        for key,z in ss.items():
            cost=np.zeros((len(n),k),bool)
            sc=z[row].reshape(-1,k)
            for left in range(0,len(order),64):
                block=order[left:left+64];take=len(block)//2
                # One version per original in each replay. Same original permutation across versions.
                loc=np.argsort(sc[block],axis=0,kind='stable')[:take]
                cost[block[loc],np.arange(k)[None,:]]=True
            assert (cost.sum(0)==len(alive)//2).all()
            out[f'{key}_{t}']=cost
    np.savez_compressed(D/(tag+'.npz'),**out)
    return {key:float(np.where(out[key+'_2'],out['h3'],out['h2'])[:,1 if k>1 else 0:].mean()) for key in ss}
def test():
    start=time.time();cfg=read(D/'frozen.json');assert sha(D/'model.pt')==cfg['sha']
    heads={}
    for mode,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        heads[mode]=[]
        for state in group:
            net=a.net(state['0.weight'].size(1),3);net.load_state_dict(state);heads[mode].append(net.eval())
    out={};val=m.views('val')[0]
    for name in ('clean','third','second'):
        d=h.build(m.clean('test') if name=='clean' else stress(name))
        assert not np.intersect1d(d[3],val).size
        out[name]=evaluate(d,1 if name=='clean' else 9,name,heads,cfg['thresholds'])
        print(name,out[name],flush=True)
    write(dict(stats=out,files={p.name:sha(p) for p in D.glob('*.npz')},seconds=time.time()-start),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
