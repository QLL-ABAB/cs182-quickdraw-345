"""Fixed equal pool. Cross two training targets with and without vote sensitivity.
No label, future stroke, original version or perturbation flag is used at prediction."""
import numpy as np,torch,time,sys,hashlib,json
from torch import nn
from study.route34 import Path,read,sha,write,views,subset,calibrate,stop,unpack
from study.wait29 import policy
D=Path('runs/align34');D.mkdir(exist_ok=True,parents=True)
R=Path('runs/route34')
ARMS=('point','point_s','pool','pool_s')
def build(d):
    ids,n,y,c,p=d
    r,(x,_)=policy(d)
    step=r.idx-np.repeat(r.start,r.n)+1
    prev=r.idx-(step>1)
    a,b=c[:,0,0],c[:,1,0]
    chunks=[]
    for i in range(0,len(c),8192):
        sl=slice(i,i+8192);cats=c[sl];prob=p[sl].astype('f')
        rows=np.arange(len(cats))[:,None]
        cols=[]
        for scale in (25,50,75):
            z=np.zeros((len(cats),345),'f')
            z[rows,cats[:,0]]=prob[:,0]*(100-scale)
            z[rows,cats[:,1]]+=prob[:,1]*scale
            cols.append(z.argmax(1))
        chunks.append(np.stack(cols,1))
    left,label,right=np.concatenate(chunks).T
    stable=(left==right)
    aux=np.column_stack([stable,stable[prev],left==label,right==label,label==label[prev],label==a,label==b,
        (label!=a)&(label!=b)]).astype('f')
    return r,torch.from_numpy(np.column_stack([x,aux])),label,ids
def inputs(x,arm):
    if arm.endswith('_s'):return x
    v=x.clone();v[:,-8:]=0.
    return v
def net(w,m):
    return nn.Sequential(nn.Linear(w,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,m))
def train(x,y,m,seed):
    torch.manual_seed(seed)
    model=net(x.shape[1],m);opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(12 if m==3 else 10):
        for ii in torch.randperm(len(x)).split(2048):
            pred=model(x[ii])
            loss=nn.functional.cross_entropy(pred,y[ii]) if m==3 else nn.functional.binary_cross_entropy_with_logits(pred,y[ii])
            opt.zero_grad();loss.backward();opt.step()
    return model.eval()
@torch.inference_mode()
def score(xs,model,nets=None):
    v=model(xs).softmax(1).numpy()
    w=v[:,0]-v[:,2]
    if not nets:return w
    risk=sum(m(xs).sigmoid()[:,1].numpy() for m in nets)/len(nets)
    return w,(w-risk)/2
def fit(arm,data,stress,cal):
    r,x,l,_=data
    def label(r,l):
        return (l if arm.startswith('pool') else r.top[:,0])==np.repeat(r.y,r.n)
    hit=label(r,l).astype('i')
    j=np.flatnonzero(r.idx<np.repeat(r.end,r.n))
    target=hit[j+1]-hit[j]+1
    value=train(inputs(x,arm)[j],torch.tensor(target).long(),3,42)
    rc,xc,_,_=cal
    wc=score(inputs(xc,arm),value)
    q=calibrate(rc,wc,3)
    r,x,l,_=stress;v=inputs(x,arm);good=label(r,l)
    old=stop(r,score(v,value),q)[::9];correct=good[old];limit=old-r.start[::9]+1
    rows=np.repeat(np.arange(len(r.n)),r.n)
    i=np.flatnonzero((rows%9!=0)&(r.idx<r.end[rows]))
    wrong=~good[i];t=i-r.start[rows[i]]+1
    harm=wrong&correct[rows[i]//9]&(t<limit[rows[i]//9])
    labels=torch.tensor(np.column_stack([wrong,harm]),dtype=torch.float32)
    nets=[train(v[i],labels,2,seed) for seed in (42,73,91)]
    wc,pc=score(inputs(xc,arm),value,nets)
    thresholds=[q,calibrate(rc,pc,3)]
    print(time.ctime(),arm,len(j),len(i),int(harm.sum()),thresholds,flush=True)
    return value,nets,thresholds
def infer(data,groups):
    r,x,l,ids=data
    out={'ids':ids,'y':r.y,'n':r.n}
    for arm,(model,nets,qs) in groups.items():
        for name,w,q in zip(('wait','risk'),score(inputs(x,arm),model,nets),qs):
            idx=stop(r,w,q)
            out[arm+'_'+name+'_t']=(idx-r.start+1).astype('int16')
            out[arm+'_'+name+'_p']=l[idx].astype('int16')
    out['full_p']=l[r.end].astype('int16');out['fixed_p']=l[r.fixed(3)].astype('int16')
    return out
def summarize(d,k):
    shape=(-1,k);rows={}
    t0=d['point_wait_t'].reshape(shape)[:,0]
    h0=(d['point_wait_p']==d['y']).reshape(shape)[:,0]
    for arm in ARMS:
        for pol in ('wait','risk'):
            pref=arm+'_'+pol
            h=(d[pref+'_p']==d['y']).reshape(shape);t=d[pref+'_t'].reshape(shape)
            row=dict(clean=float(h[:,0].mean()),clean_t=float(t[:,0].mean()))
            if k>1:
                event=(~h[:,1:]&(t[:,1:]<t0[:,None])).any(1)[h0]
                row.update(edit=float(h[:,1:].mean()),edit_t=float(t[:,1:].mean()),robust=float(h.all(1).mean()),early=float(event.mean()))
                row['utility']=row['clean']+row['edit']+row['robust']-row['early']-.15*max(0,row['edit_t']-2.7)
            rows[pref]=row
    return rows
def go():
    torch.set_num_threads(2);start=time.time()
    assert read(R/'frozen.json')['selected']=='avg50'
    val=views('val');a=unpack('stress_val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    ix=order[:,:200].ravel();h=np.flatnonzero(~np.isin(val[0],np.r_[val[0][ix],a[0]]))
    assert len(h)==24150 and not np.intersect1d(a[0],val[0][ix]).size
    def part(lo,hi):
        i=np.arange(10350).reshape(345,30)[:,lo:hi].ravel()
        return subset(a,(i[:,None]*9+np.arange(9)).ravel())
    if not (D/'frozen.json').exists():
        training,stress,cal,tune=map(build,(subset(val,ix),part(0,20),subset(val,h),part(20,30)))
        assert not np.intersect1d(stress[3],tune[3]).size
        groups={}
        for arm in ARMS:
            f=D/(arm+'.pt')
            if not f.exists():
                value,nets,qs=fit(arm,training,stress,cal)
                tmp=f.with_suffix('.part');torch.save((value.state_dict(),[m.state_dict() for m in nets],qs),tmp);tmp.replace(f)
            groups[arm]=load(f)
        loc=infer(tune,groups);np.savez_compressed(D/'validation.npz',**loc)
        stats=summarize(loc,9);sel=max(stats,key=lambda k:stats[k]['utility'])
        write(dict(selected=sel,val=stats,model={arm:sha(D/(arm+'.pt')) for arm in ARMS},seconds=time.time()-start,
          primary='pool_s_risk minus point_risk, third set, all9 and earlier wrong vs point_wait with pooled answer. Ablate target and sensitivity. Clean-calibrated thresholds; post-edit costs may drift.'),D/'frozen.json')
        print('locked',sel,stats[sel],flush=True)
        del training,stress,cal,tune,groups
    if '--val' in sys.argv:return
    conf=read(D/'frozen.json')
    groups={}
    for arm in ARMS:
        f=D/(arm+'.pt');assert sha(f)==conf['model'][arm]
        groups[arm]=load(f)
    res={}
    for name,base in [('clean',None),('third','recover32/new'),('second','check31/8')]:
        if base:
            with np.load('runs/'+base+'/replay.npz') as z:d=tuple(z[key] for key in ('ids','n','y','top','prob'))
        else:d=views('test')
        assert not np.intersect1d(val[0],d[0]).size
        out=infer(build(d),groups)
        with np.load(R/(name+'.npz')) as z:
            for key in ('ids','n','y'):assert np.array_equal(z[key],out[key])
            for key in ('fixed','full'):assert np.array_equal(z[key+'_avg50'],out[key+'_p'])
        np.savez_compressed(D/(name+'.npz'),**out)
        res[name]=summarize(out,9 if base else 1)
        print(name,res[name][conf['selected']],flush=True)
    write(dict(stats=res,seconds=time.time()-start),D/'results.json')
def load(f):
    a,b,qs=torch.load(f,map_location='cpu',weights_only=True)
    value=net(a['0.weight'].size(1),3);value.load_state_dict(a)
    nets=[]
    for s in b:
        m=net(a['0.weight'].size(1),2);m.load_state_dict(s);nets.append(m.eval())
    return value.eval(),nets,qs
if __name__=='__main__':go()
