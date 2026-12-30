"""Model the marginal utility of asking for another stroke if the stream may
already be exhausted. No true end flag, terminal answer or length enters scoring."""
from study import roll43 as p
from study.roll43 import np,Path,stop,torch,read,write,time,value,sha,SEEDS,K,sys
from study.eof47 import A
from torch import nn
D=Path('runs/request47');D.mkdir(exist_ok=True,parents=True)
def data(tag):
    ids,r,l,_,x=p.load(tag)
    split='val' if tag=='cal' else 'test'
    f=A/('replay_'+split+'.npz')
    assert sha(f)==read(Path('runs/eof47')/('frozen.json' if tag=='cal' else 'results.json'))['replay']
    with np.load(f) as z:
        o=z['ids'].argsort();idx=o[np.searchsorted(z['ids'][o],ids)]
        for k,u in [('ids',ids),('n',r.n),('y',r.y)]:assert np.array_equal(u,z[k][idx])
        full=z['plus'][idx,0]
    return ids,r,l,x,full
def network(w):return nn.Sequential(nn.Linear(w,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
def train(d):
    ids,r,l,x,full=d
    ix=np.zeros(len(ids),bool)
    for c in range(345):
        j=np.flatnonzero(r.y==c);assert len(j)==70
        ix[np.random.default_rng([47,c]).permutation(j)[:35]]=True
    t=np.flatnonzero(ix);rows=np.flatnonzero(np.repeat(ix,r.n))
    # Class 0 = not ended. Classes 1,2,3 = ended with same correctness, improvement, harm.
    y=np.zeros(len(x),'i8');a=l[r.end]==r.y;b=full==r.y
    y[r.end]=1+(~a&b).astype(int)+2*(a&~b).astype(int)
    head={}
    key=r.n[t]
    left=t[key.argsort(kind='stable')]
    counts=np.bincount(y[rows],minlength=4)
    for name in ('actual','fake'):
        head[name]=[]
        for seed in SEEDS:
            g=y.copy()
            if name=='fake':
                src=np.random.default_rng(seed).permutation(t)
                right=src[r.n[src].argsort(kind='stable')]
                assert np.array_equal(r.n[left],r.n[right])
                g[r.end[left]]=y[r.end[right]]
            assert np.array_equal(counts,np.bincount(g[rows],minlength=4))
            torch.manual_seed(seed)
            target=torch.tensor(g[rows]);inputs=x[rows]
            model=network(x.size(1));opt=torch.optim.AdamW(model.parameters(),lr=.003)
            for ep in range(10):
                for j in torch.randperm(len(inputs)).split(1024):
                    loss=nn.functional.cross_entropy(model(inputs[j]),target[j])
                    opt.zero_grad();loss.backward();opt.step()
            head[name].append(model.eval())
        print(name,counts,flush=True)
    torch.save({k:[v.state_dict() for v in g] for k,g in head.items()},D/'model.pt')
    return head,dict(counts=counts.tolist(),width=x.size(1)),~ix
def getq(r,s,k,sel):
    target=int(r.fixed(k)[sel].sum());lo=-2.;hi=2.;best=(1e20,0)
    for it in range(29):
        q=(lo+hi)/2;observed=int(stop(r,s,q)[sel].sum());best=min(best,(abs(observed-target),q))
        if observed<target:lo=q
        else:hi=q
    return best[1]
@torch.inference_mode()
def evaluate(d,head,sel,tag,cfg=None):
    ids,r,l,x,full=d
    def prob(key):return np.mean([torch.cat([v(c).softmax(1) for c in x.split(8192)]).numpy() for v in head[key]],0)
    a=prob('actual');b=prob('fake')
    def netgain(z):return z[:,2]-z[:,3]
    def odds(z):return (netgain(z)/np.maximum(.20,z[:,0])).clip(-.4,.4)
    adjustments=dict(original=0,net=netgain(a),fake=netgain(b),odds=odds(a),sham=odds(b),gain=a[:,2],half=.5*odds(a))
    nets=p.reload_models()
    base={seed:-value(nets['future'][seed],x) for seed in SEEDS}
    out=dict(ids=ids[sel],n=r.n[sel],y=r.y[sel],expert=full[sel],estimated=a[np.repeat(sel,r.n)])
    params={};summary={};picks={}
    for k in K:
        for name,delta in adjustments.items():
            key=str(k)+'_'+name;times=[];asks=[];qs=[]
            for j,seed in enumerate(SEEDS):
                s=base[seed]-delta
                q=getq(r,s,k,sel) if cfg is None else cfg['params'][key][j]
                ix=stop(r,s,q)
                ask=s[ix]<q
                assert (r.end[ask]==ix[ask]).all()
                qs.append(float(q));times.append((ix-r.start+1)[sel]);asks.append(ask[sel])
            t=np.stack(times,1);ask=np.stack(asks,1)
            pred=l[r.start[sel,None]+t-1];final=np.where(ask,full[sel,None],pred)
            out[key+'_t']=t.astype('int16');out[key+'_ask']=ask
            params[key]=qs
            summary[key]=dict(acc=float((final==r.y[sel,None]).mean()),raw=float((pred==r.y[sel,None]).mean()),calls=float(ask.mean()),steps=float(t.mean()),error=float(np.max(np.abs(t.mean(0)-np.minimum(r.n[sel],k).mean()))))
        choices=[v for v in summary if v.startswith(str(k)+'_') and summary[v]['error']<.005]
        if cfg is None:picks[k]=max(choices,key=lambda v:summary[v]['acc'])
    f=D/(tag+'.npz')
    np.savez_compressed(f,**out)
    return dict(stats=summary,choices=picks,params=params,digest=sha(f))
def main():
    start=time.time();torch.set_num_threads(2)
    frozen=D/'frozen.json'
    sig=dict(script=sha(Path(__file__)),expert=sha(A/'lock.json'),wait=sha(p.D/'model.pt'))
    if '--val' in sys.argv:
        assert not frozen.exists()
        d=data('cal')
        head,meta,sel=train(d)
        res=evaluate(d,head,sel,'cal')
        write(dict(**res,**sig,meta=meta,model=sha(D/'model.pt'),seconds=time.time()-start,primary='Three stroke re-calibrated future. actual vs fake, odds vs sham and original. 35/class fit 35/class calibrate and choose. Only use the end expert after an unsuccessful read.'),frozen)
        print('frozen',res['choices'],flush=True)
    else:
        cfg=read(frozen)
        assert all(cfg[k]==v for k,v in sig.items()) and cfg['model']==sha(D/'model.pt') and not (D/'results.json').exists()
        d=data('test');head={}
        for name,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            head[name]=[]
            for sd in group:
                v=network(cfg['meta']['width']);v.load_state_dict(sd);head[name].append(v.eval())
        res=evaluate(d,head,np.ones(len(d[0]),bool),'test',cfg)
        assert res['params']==cfg['params']
        write(dict(**res,**sig,seconds=time.time()-start),D/'results.json')
        print('finished',res['stats'][cfg['choices']['3']],flush=True)
if __name__=='__main__':main()