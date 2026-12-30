"""Can a perturbed wrong decision actually be repaired at the next pen lift?
Use exactly one risk32 network for all three readouts, and one unmodified decision model.
"""
import json,numpy as np,torch,time,hashlib
from torch import nn
from pathlib import Path
from study.risk31 import prepare,unpack,read_models,stop,views,subset,calibrate,write,save
D=Path('runs/recover32')
TAGS=['wait','harm','repair','net']
SEEDS=[42,73,91]
def make(d,models):
    r,s,x=prepare(d,models)
    return r,s['two'],x
def targets(d,q):
    r,v,x=d
    a=np.arange(0,len(r.n),9)
    assert len(a)==6900
    j=stop(r,v,q)[a]
    cw=r.top[j,0]==r.y[a];limit=j-r.start[a]+1
    row=np.repeat(np.arange(len(r.n)),r.n)
    idx=np.flatnonzero((row%9!=0)&(r.idx<r.end[row]))
    assert np.array_equal(row[idx],row[idx+1])
    t=idx-r.start[row[idx]]+1
    right=r.top[idx,0]==r.y[row[idx]]
    after=r.top[idx+1,0]==r.y[row[idx]]
    harm=(~right)&cw[row[idx]//9]&(t<limit[row[idx]//9])
    fix=harm&after
    loss=right&~after
    assert (fix<=harm).all()
    return x[idx],torch.tensor(np.column_stack([harm,fix,loss]),dtype=torch.float32)
def fit(x,z,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(10):
        for j in torch.randperm(len(x)).split(2048):
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[j]),z[j])
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()
@torch.inference_mode()
def readouts(data,nets):
    r,v,x=data
    h,f,c=(sum(net(x).sigmoid() for net in nets)/len(nets)).numpy().T
    return r,v,dict(wait=np.zeros_like(h),harm=h,repair=f,net=f-c)
def step(v,delta,w):
    return (v-w*delta)/(1+w)
def decide(data,name,w,q):
    r,v,g=data
    j=stop(r,step(v,g[name],w),q)
    assert ((j>=r.start)&(j<=r.end)).all()
    return r.top[j,0]==r.y,(j-r.start+1).astype('int32')
def cases(d,idx,models):
    ids,n,y,c,p=d
    assert all(np.all(a.reshape(-1,9)==a[::9,None]) for a in (ids,n,y))
    j=n.cumsum()-n+np.minimum(n,3)-1
    hard=1+np.where(c[j,0,0]!=y,p[j,0,0],-p[j,0,0]).reshape(-1,9)[:,1:].argmax(1)
    return {tag:make(subset(d,idx*9+u),models) for tag,u in [('clean',0),('random',1),('targeted',hard[idx])]},hard[idx]
def main():
    torch.set_num_threads(2);D.mkdir(exist_ok=True,parents=True)
    models=read_models();val=views('val');a=unpack('stress_val')
    if (D/'frozen.json').exists():
        meta=json.loads((D/'frozen.json').read_text())
        assert meta['sha256']==hashlib.sha256((D/'model.pt').read_bytes()).hexdigest()
        config={int(k):v for k,v in meta['config'].items()}
        allnets={}
        for k,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
            nets=[]
            for state in group:
                model=nn.Sequential(nn.Linear(state['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
                model.load_state_dict(state);nets.append(model.eval())
            allnets[int(k)]=nets
        print('Reusing frozen configuration',meta['sha256'],flush=True)
    else:
        order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
        old=val[0][order[:,:200].ravel()]
        assert not np.intersect1d(old,a[0]).size
        hold=np.flatnonzero(~np.isin(val[0],np.r_[a[0],old]))
        assert np.all(np.bincount(val[2][hold])==70)
        cal=make(subset(val,hold),models)
        idx=np.arange(10350).reshape(345,30)
        tr=subset(a,(9*idx[:,:20].ravel()[:,None]+np.arange(9)).ravel())
        assert not np.intersect1d(tr[0],a[0][9*idx[:,20:]]).size
        learn=make(tr,models)
        tune,_=cases(a,idx[:,20:].ravel(),models)
        allnets={};config={}
        for k in [3,2,5]:
            orig=calibrate(cal[0],cal[1],k)
            x,z=targets(learn,orig)
            nets=[fit(x,z,seed) for seed in SEEDS];allnets[k]=nets
            c=readouts(cal,nets)
            v={a:readouts(b,nets) for a,b in tune.items()}
            correct,ref=decide(v['clean'],'wait',0,orig)
            cfg={}
            for name in TAGS:
                trials=[]
                for w in ([0.] if name=='wait' else [0.,.1,.3,1.,3.]):
                    q=calibrate(c[0],step(c[1],c[2][name],w),k)
                    h,t=decide(c,name,w,q);wrong,u=decide(v['targeted'],name,w,q)
                    early=(correct&~wrong&(u<ref)).sum()/correct.sum()
                    # Fixed clean reference prevents improving the measured rate by spoiling clean hits.
                    utility=h.mean()+wrong.mean()-early-.12*max(0,u.mean()-t.mean())
                    trials.append(dict(w=w,q=q,acc_clean=float(h.mean()),target=float(wrong.mean()),mean=float(u.mean()),early=float(early),utility=float(utility)))
                cfg[name]=dict(best=max(trials,key=lambda a:a['utility']),trials=trials)
            config[k]=dict(parameters=cfg,positives=z.sum(0).int().tolist(),training=len(z))
            print('val',k,z.sum(0).int().tolist(),[cfg[n]['best']['w'] for n in TAGS],flush=True)
        save({str(k):[m.state_dict() for m in nets] for k,nets in allnets.items()},D/'model.pt')
        write(dict(config=config,seeds=SEEDS,sha256=hashlib.sha256((D/'model.pt').read_bytes()).hexdigest(),primary='new/3/targeted; fixed clean wait anchor; held out arm weights'),D/'frozen.json')
    seen=set()
    for label,folder in [('first','stroke29/stress'),('second','check31/8'),('new','recover32/new')]:
        for _ in range(240):
            if (Path('runs')/folder/'replay.json').exists():break
            time.sleep(10)
        with np.load(Path('runs')/folder/'replay.npz') as z:
            d=tuple(z[key] for key in ('ids','n','y','top','prob'))
        ids=d[0][::9]
        assert not np.intersect1d(ids,val[0]).size and len(set(ids))==10350 and not seen.intersection(ids)
        seen.update(ids)
        t,hard=cases(d,np.arange(len(ids)),models)
        states=dict(ids=ids,n=d[1][::9],y=d[2][::9],hard=hard)
        for k in config:
            parts={tag:readouts(b,allnets[k]) for tag,b in t.items()}
            for name in TAGS:
                cfg=config[k]['parameters'][name]['best']
                for tag,block in parts.items():
                    h,u=decide(block,name,cfg['w'],cfg['q'])
                    prefix=f'{k}_{name}_{tag}'
                    states[prefix+'_h']=h;states[prefix+'_t']=u
                if k==3:
                    c=states['3_wait_clean_h'];s=states['3_wait_clean_t']
                    print(label,k,name,h.mean(),u.mean(),(c&~h&(u<s)).sum()/c.sum(),flush=True)
        np.savez_compressed(D/(label+'.npz'),**states)
    write(dict(n=len(seen),groups=3),D/'results.json')
if __name__=='__main__':
    if not (D/'results.json').exists():main()