"""Evaluate policy/answer mismatch. The old, new and blended predictions all
use visible prefixes only. Same expert outputs, crossed with frozen old decision times."""
from study import vote48 as q,clock41b as c,roll43 as base
from study.clock41b import m,v,Path,np,torch,time,sys,sha,read,write,SEEDS,network,fit,value,calibrate,stop
D=Path('runs/route48');D.mkdir(exist_ok=True,parents=True)
NAMES=['base39','mix25','mix39','mixhistory']
def oldpair(raw,top,p):
    cats=[];prob=[]
    for i in range(0,len(top),3072):
        sl=slice(i,i+3072);row=np.arange(len(top[sl]))[:,None]
        z=np.zeros((len(row),345),'f');z[row,top[sl]]=p[sl]
        old3=np.zeros((len(row),3,345),'f')
        old3[row[:,:,None],np.arange(3)[None,:,None],raw[3][sl,:3]]=raw[4][sl,:3]
        z+=.5*old3.mean(1)
        best=z.argmax(1);tie=z[row[:,0],top[sl,0]]==z[row[:,0],best];best[tie]=top[sl,0][tie]
        rank=np.argpartition(-z,4,axis=1)[:,:5]
        rank=np.take_along_axis(rank,(-z[row,rank]).argsort(1,kind='stable'),axis=1)
        diff=rank[:,0]!=best
        if diff.any():
            # Keep the original winner for exact ties.
            j=np.flatnonzero(diff)
            pos=(rank[j]==best[j,None]).argmax(1)
            orig=rank[j,0].copy();rank[j,pos]=orig;rank[j,0]=best[j]
        cats.append(rank.astype('int16'));prob.append(z[row,rank]/1.5)
    return np.concatenate(cats),np.concatenate(prob)
def blend(a,b):
    top,p=a;other,s=b;out=[];prob=[]
    for i in range(0,len(p),2048):
        j=slice(i,i+2048);row=np.arange(len(top[j]))[:,None]
        w=np.zeros((len(row),345),'f')
        w[row,top[j]]+=.5*p[j];w[row,other[j]]+=.5*s[j]
        ix=np.argpartition(-w,4,axis=1)[:,:5]
        ix=np.take_along_axis(ix,(-w[row,ix]).argsort(1,kind='stable'),axis=1)
        out.append(ix.astype('int16'));prob.append(w[row,ix])
    return np.concatenate(out),np.concatenate(prob)
def evidence(tag):
    if tag=='train':
        raw=q.raw('wait');d=dict(zip(('ids','n','y'),raw))
        for w,names in [(25,['base25']),(39,['base39','history'])]:
            feat=q.features(raw,w)
            for name in names:
                x,valid=q.build(feat,name);group=[]
                assert sha(q.D/(name+'.pt'))==read(q.D/(name+'.json'))['sha']
                for sd in torch.load(q.D/(name+'.pt'),map_location='cpu',weights_only=True):
                    net=q.model(x.size(-1));net.load_state_dict(sd);group.append(net.eval())
                d[name],d[name+'_p']=q.predict(x,valid,feat[0],group);del x
            del feat
        del raw
    else:
        f=read(q.D/('frozen.json' if tag=='cal' else 'results.json'))
        assert sha(q.D/(tag+'.npz'))==f['digest']
        with np.load(q.D/(tag+'.npz')) as z:d=dict(z)
    raw,top,p=m.dat(tag)
    for i,key in enumerate(('ids','n','y')):assert np.array_equal(raw[i],d[key])
    ref=oldpair(raw,top,p)
    if tag!='train':assert np.array_equal(ref[0][:,0],d['old'])
    for name,key in zip(NAMES,['base39','base25','base39','history']):
        pair=d[key],d[key+'_p']
        if name.startswith('mix'):pair=blend(ref,pair)
        pack=v.pack(raw,None,pair)
        yield name,raw[0],pack[1],v.design(pack,'family_history')
def train():
    states={}
    for name,ids,r,x in evidence('train'):
        h=(r.top[:,0]==np.repeat(r.y,r.n)).astype('f')
        idx=r.idx[r.idx<np.repeat(r.end,r.n)]
        delta=np.zeros_like(h);delta[idx]=h[idx+1]-h[idx]
        folds=np.repeat(np.random.default_rng(4141).permutation(len(ids))%2,r.n)
        states[name]={}
        for seed in SEEDS:
            held=np.zeros_like(h)
            for k in (0,1):
                f=fit(x,idx[folds[idx]!=k],delta,seed+k)
                held[folds==k]=value(f,x[folds==k])
            ready=held<=.075;ready[r.end]=True
            j=np.minimum.accumulate(np.where(ready,r.idx,len(held))[::-1])[::-1][idx+1]
            assert (j<=np.repeat(r.end,r.n)[idx]).all()
            target=np.zeros_like(h);target[idx]=h[j]-h[idx]-.075*(j-idx-1)
            states[name][seed]=fit(x,idx,target,seed).state_dict()
        print('trained',name,time.ctime(),flush=True)
    torch.save(states,D/'model.pt');np.save(D/'train_ids.npy',ids)
def evaluate(tag,config=None):
    nets=torch.load(D/'model.pt',weights_only=True,map_location='cpu')
    with np.load(base.D/(tag+'.npz')) as z:
        out={k:z[k] for k in z.files if k in ['ids','n','y','new'] or k.startswith('future_')}
    cfg={};stats={};arms=['new']+NAMES
    for name,ids,r,x in evidence(tag):
        assert np.array_equal(ids,out['ids']) and not np.intersect1d(ids,np.load(D/'train_ids.npy')).size
        out[name]=r.top[:,0].astype('int16')
        for seed in SEEDS:
            net=network(x.size(1));net.load_state_dict(nets[name][seed]);net.eval()
            z=-value(net,x)
            for k in (2,3,5):
                key=f'{name}_{seed}_{k}'
                th=calibrate(r,z,k) if config is None else config[key]
                cfg[key]=th
                j=stop(r,z,th)
                out[key]=(j-r.start+1).astype('int16')
        if name=='base39':
            with np.load(q.D/(tag+'.npz')) as z:assert np.array_equal(r.top[:,0],z[name][:,0])
    selection={}
    for k in (2,3,5):
        items={}
        for a in arms:
            key='future' if a=='new' else a
            t=np.column_stack([out[f'{key}_{seed}_{k}'] for seed in SEEDS])
            ok=out[a][r.start[:,None]+t-1]==r.y[:,None]
            items[a]=dict(acc=float(ok.mean()),steps=float(t.mean()),err=float(abs(t.mean(0)-np.minimum(k,r.n).mean()).max()))
        stats[k]=items
        if config is None:selection[k]=max((a for a in arms if items[a]['err']<.005),key=lambda a:items[a]['acc'])
    np.savez_compressed(D/(tag+'.npz'),**out)
    return dict(stats=stats,selected=selection,thresholds=cfg,sha=sha(D/(tag+'.npz')))
def main():
    start=time.time();torch.set_num_threads(2)
    sig=dict(code=sha(Path(__file__)),backbone=sha(Path('study/vote48.py')),weights=sha(q.D/'trained.json'))
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        train()
        s=evaluate('cal')
        write(dict(**sig,**s,model=sha(D/'model.pt'),seconds=time.time()-start,primary='K3 on separately fit policy vs frozen policy. Both crossed directions. No EOF call.'),D/'frozen.json')
        print('locked',s['selected'],s['stats'][3],flush=True)
    else:
        f=read(D/'frozen.json')
        assert all(f[k]==v for k,v in sig.items()) and f['model']==sha(D/'model.pt') and not (D/'results.json').exists()
        s=evaluate('test',f['thresholds'])
        write(dict(**s,seconds=time.time()-start),D/'results.json')
        print('complete',f['selected'],s['stats'][3],flush=True)
if __name__=='__main__':main()