"""Decision to increase image weight ONLY where that changes the prediction.
All systems stop at the locked quarter-risk time. Training-only paired targets
use other same-prefix edits; deployment evaluates a single observed sketch."""
from study import amp35 as m
from study.amp35 import a,torch,np,Path,time,read,sha,write,sys,subset
from torch import nn
D=Path('runs/switch36');D.mkdir(exist_ok=True,parents=True)
B=Path('runs/blend35/focus')
SEEDS=(42,73,91)
MODES=('single','shuffled','siblings')
def stress(tag):
    base=Path('runs/blend34');name=tag+'_focus.npz'
    assert sha(base/name)==read(base/'ready.json')[name]
    with np.load(base/name) as z:return tuple(z[k] for k in ('ids','n','y','top','prob'))
def build(d):
    r,x,labels,ids=m.make(d)
    c,p=d[3:];previous=np.maximum(r.idx-1,np.repeat(r.start,r.n))
    cols=[]
    for key in ('quarter','half'):
        winner=labels[key]
        for ix in (r.idx,previous):
            for source in (0,1):
                cols.extend([(c[ix,source,0]==winner).astype('f'),(p[ix,source]*(c[ix,source]==winner[:,None])).sum(1)])
    return r,torch.cat((x,torch.from_numpy(np.column_stack(cols).astype('f'))),1),labels,ids,x
def rows(d,repeat):
    r,x,l,ids,_=d;h=np.repeat(r.y,r.n)
    g=(l['half']==h).astype('f')-(l['quarter']==h).astype('f')
    i=np.flatnonzero(l['half']!=l['quarter'])
    if repeat:
        assert (ids.reshape(-1,9)==ids[::9,None]).all()
        assert (r.n.reshape(-1,9)==r.n[::9,None]).all()
        b=np.repeat(np.arange(len(ids)),r.n)[i]
        t=i-r.start[b];ix=r.start[(b//9*9)[:,None]+np.arange(9)]+t[:,None]
        # Extra targets use ONLY same-t outcomes over the other eight versions.
        assert (ix<=(r.end[(b//9*9)[:,None]+np.arange(9)])).all()
        peer=(g[ix].sum(1)-g[i])/8.
        # Preserve the peer target distribution per stroke and clean/edit stratum.
        placebo=peer.copy();rng=np.random.default_rng(3681)
        bucket=t*2+(b%9!=0)
        for v in np.unique(bucket):
            j=np.flatnonzero(bucket==v);placebo[j]=rng.permutation(peer[j])
        assert np.array_equal(np.sort(peer),np.sort(placebo))
    else:peer=placebo=g[i]
    return x[i],torch.from_numpy(np.stack([g[i],.5*(g[i]+placebo),.5*(g[i]+peer)],1))
def model(width):return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
def learn(data):
    x=torch.cat([d[0] for d in data]);y=torch.cat([d[1] for d in data])
    print('different answers',len(x),[len(d[0]) for d in data],flush=True)
    state={}
    for col,key in enumerate(MODES):
        state[key]=[]
        for seed in SEEDS:
            torch.manual_seed(seed);net=model(x.shape[1])
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
            for e in range(12):
                for i in torch.randperm(len(x)).split(1024):
                    loss=((net(x[i]).flatten()-y[i,col])**2).mean()
                    opt.zero_grad();loss.backward();opt.step()
            state[key].append(net.state_dict())
    return state
@torch.inference_mode()
def infer(d,states,tag):
    r,x,l,ids,z=d
    panel=B if tag not in ('4','12') else m.D
    f=read(panel/'frozen.json')
    assert f['sha256']['quarter']==sha(panel/'quarter.pt')
    model0,nets,qs=a.load(panel/'quarter.pt')
    idx=m.stop(r,m.score(z,model0,nets)[1],qs[1])
    out=dict(ids=ids,n=r.n,y=r.y,t=(idx-r.start+1).astype('int16'))
    for key in ('quarter','half','persist','reverse'):out[key]=l[key][idx].astype('int16')
    source=panel/(tag+'_decisions.npz' if tag in ('4','12') else tag+'.npz')
    with np.load(source) as ref:
        for name in ('ids','n','y'):assert np.array_equal(out[name],ref[name])
        assert np.array_equal(out['t'],ref['quarter_risk_t'])
        assert np.array_equal(out['quarter'],ref['quarter_risk_p'])
    for key,nets in states.items():
        diff=0.
        for st in nets:
            net=model(x.size(1));net.load_state_dict(st)
            diff=diff+net.eval()(x[idx]).flatten().numpy()
        out[key]=np.where(diff>0,out['half'],out['quarter'])
    return out
def summary(d,k):
    y=d['y'].reshape(-1,k)
    t=d['t'].reshape(-1,k)
    anchor=(d['quarter'].reshape(-1,k)==y)[:,0]
    out={}
    for key in ('quarter','half','persist','reverse',*MODES):
        hit=d[key].reshape(-1,k)==y
        z=dict(clean=float(hit[:,0].mean()))
        if k==9:
            z.update(robust=float(hit.all(1).mean()),edit=float(hit[:,1:].mean()),early=float((~hit[:,1:]&(t[:,1:]<t[:,:1])).any(1)[anchor].mean()))
            z['utility']=z['clean']+z['robust']+z['edit']-z['early']
        out[key]=z
    return out
def train():
    start=time.time();v=m.clean('val');d=stress('val')
    ix=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    assert not np.intersect1d(v[0][ix.ravel()],d[0]).size
    def part(i,j):
        rows=np.arange(10350).reshape(345,30)[:,i:j].ravel()
        return subset(d,(9*rows[:,None]+np.arange(9)).ravel())
    train=part(0,20);held=part(20,30)
    assert not np.intersect1d(train[0],held[0]).size
    state=learn([rows(build(subset(v,ix.ravel())),False),rows(build(train),True)])
    torch.save(state,D/'model.pt')
    out=infer(build(held),state,'validation')
    np.savez_compressed(D/'validation.npz',**out)
    val=summary(out,9);sel=max(val,key=lambda k:val[k]['utility'])
    write(dict(val=val,selected=sel,seconds=time.time()-start,sha=sha(D/'model.pt'),primary='third group at 8: all-nine correctness paired siblings minus shuffled. Frozen stop, same instantaneous evidence and compute. Secondary: across amplitudes, only compare within each protocol.'),D/'frozen.json')
    print('locked',sel,val[sel],flush=True)
def test():
    f=read(D/'frozen.json');assert sha(D/'model.pt')==f['sha']
    states=torch.load(D/'model.pt',map_location='cpu',weights_only=True)
    metrics={};start=time.time();valid=m.views('val')[0]
    for tag in ('clean','third','second','4','12'):
        raw=m.clean('test') if tag=='clean' else (m.cache(tag) if tag in ('4','12') else stress(tag))
        assert not np.intersect1d(raw[0],valid).size
        out=infer(build(raw),states,tag)
        np.savez_compressed(D/(tag+'.npz'),**out)
        metrics[tag]=summary(out,1 if tag=='clean' else 9)
        print(tag,metrics[tag][f['selected']],flush=True)
    write(dict(seconds=time.time()-start,stats=metrics),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
