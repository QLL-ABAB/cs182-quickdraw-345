"""Fixed classifier, four scoring rules, clean-calibrated vs shifted stopping schedules.
The future full drawing appears in a training target and in evaluation, never at inference.
"""
from study import amp35 as m
from study.amp35 import np,torch,Path,time,read,sha,write,sys,subset,a,stop
from study.switch36 import stress
D=Path('runs/horizon37');D.mkdir(exist_ok=True,parents=True)
B=Path('runs/blend35/focus')
ARMS=('wait','paired','terminal','both')
def old():
    f=read(B/'frozen.json')
    assert sha(B/'quarter.pt')==f['sha256']['quarter']
    return a.load(B/'quarter.pt')
def build(d):
    r,x,l,ids=m.make(d)
    return r,x,l['quarter'],ids
def split():
    clean=m.clean('val');p=stress('val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    calib=np.flatnonzero(~np.isin(clean[0],np.r_[clean[0][order.ravel()],p[0]]))
    assert len(calib)==24150 and not np.intersect1d(clean[0][order],p[0]).size
    def part(low,high):
        j=np.arange(10350).reshape(345,30)[:,low:high].ravel()
        return subset(p,(j[:,None]*9+np.arange(9)).ravel())
    tr=part(0,20);v=part(20,30)
    assert not np.intersect1d(tr[0],v[0]).size
    return build(tr),build(subset(clean,calib)),build(v)
def fit(train):
    r,x,label,ids=train
    owner=np.repeat(np.arange(len(ids)),r.n)
    i=np.flatnonzero((owner%9!=0)&(r.idx<r.end[owner]))
    y=r.y[owner[i]]
    err=label[i]!=y
    recoverable=err&(label[r.end[owner[i]]]==y)
    target=torch.tensor(np.column_stack((err,recoverable)),dtype=torch.float32)
    nets=[a.train(x[i],target,2,seed) for seed in (42,73,91)]
    torch.save([net.state_dict() for net in nets],D/'model.pt')
    return nets,dict(rows=len(i),wrong=int(err.sum()),positives=int(recoverable.sum()))
@torch.inference_mode()
def scores(d,orig,extra):
    r,x,l,ids=d
    w,p=a.score(x,*orig[:2])
    g=sum(net(x).sigmoid()[:,1].numpy() for net in extra)/len(extra)
    z=(w-g)/2
    return dict(wait=w,paired=p,terminal=z,both=(z+p)*.5)
def schedules(r,v,q,base,subset_ix,cut=6):
    # Target: on calibration, leave as many trajectories active after each lift
    # as the original wait policy. No quota or cross-example access at deployment.
    alive=np.ones(len(subset_ix),bool)
    chosen=[];checks=[]
    for t in range(1,cut+1):
        live=np.flatnonzero(alive&(r.n[subset_ix]>t));want=int((base[subset_ix]>t).sum())
        left=min(want,len(live));vals=v[r.start[subset_ix[live]]+t-1]
        if left==0:threshold=-2.
        elif left==len(live):threshold=2.
        else:
            ordered=np.sort(vals)
            threshold=float(ordered[left])
            if ordered[left]==ordered[left-1]:
                high=float(np.nextafter(ordered[left],np.float32(np.inf)))
                threshold=min((threshold,high),key=lambda s:abs(int((vals<s).sum())-want))
        alive[:]=False;alive[live[vals<threshold]]=True
        chosen.append(threshold);checks.append([want,int(alive.sum())])
    return dict(time=chosen,default=float(q),expected_actual=checks)
def replay(r,v,params):
    if not params['time']:return stop(r,v,params['default'])
    step=r.idx-np.repeat(r.start,r.n)
    q=np.asarray(params['time']+[params['default']],dtype='f')
    return stop(r,v,q[step.clip(max=len(q)-1)])
def infer(d,ss,policies):
    r,x,l,ids=d
    output={'ids':ids,'n':r.n,'y':r.y,'full':l[r.end],'fixed':l[r.fixed(3)]}
    for key,rule in policies.items():
        idx=replay(r,ss[rule['arm']],rule)
        t=idx-r.start+1;assert ((t>=1)&(t<=r.n)).all()
        output[key+'_p']=l[idx].astype('int16');output[key+'_t']=t.astype('int16')
    return output
def check(out,tag):
    with np.load(B/(tag+'.npz')) as z:
        for k in ['ids','y','n']:assert np.array_equal(out[k],z[k])
        for key,prior in [('wait','wait'),('paired','risk')]:
            for suffix in ['p','t']:assert np.array_equal(out['global_'+key+'_'+suffix],z['quarter_'+prior+'_'+suffix])
        for k in ['full','fixed']:assert np.array_equal(out[k],z['quarter_'+k])
def train():
    start=time.time();orig=old();tr,c,v=split();nets,meta=fit(tr)
    sc,sv=scores(c,orig,nets),scores(v,orig,nets)
    rc,rv=c[0],v[0];policies={}
    for key in ARMS:
        q=a.calibrate(rc,sc[key],3)
        if key in ('wait','paired'):assert abs(q-orig[-1][int(key=='paired')])<1e-7
        policies['global_'+key]=dict(arm=key,time=[],default=float(q))
        for name,r,ss,idx in [('clean',rc,sc,np.arange(len(rc.n))),('edited',rv,sv,np.flatnonzero(np.arange(len(rv.n))%9!=0))]:
            base=stop(r,ss['wait'],orig[-1][0])-r.start+1
            policies[name+'_'+key]=dict(arm=key,**schedules(r,ss[key],q,base,idx))
    out=infer(v,sv,policies);check(out,'validation')
    np.savez_compressed(D/'validation.npz',**out)
    np.savez_compressed(D/'calibration.npz',**infer(c,sc,policies))
    write(dict(primary='third group, clean_paired vs global_paired. Control distribution of stopping times. Compare nine-way success and average edited accuracy. Secondary: terminal target, and known shift calibration (edited). No test selection.',
               policies=policies,meta=meta,sha=sha(D/'model.pt'),source=sha(B/'quarter.pt'),seconds=time.time()-start),D/'frozen.json')
    print('frozen',meta,policies['clean_paired'],flush=True)
def test():
    start=time.time();cfg=read(D/'frozen.json');orig=old()
    assert sha(D/'model.pt')==cfg['sha'] and sha(B/'quarter.pt')==cfg['source']
    nets=[]
    for st in torch.load(D/'model.pt',map_location='cpu',weights_only=True):
        net=a.net(st['0.weight'].size(1),2);net.load_state_dict(st);nets.append(net.eval())
    val=m.views('val')[0]
    for key in ['clean','third','second']:
        d=build(m.clean('test') if key=='clean' else stress(key))
        assert not np.intersect1d(d[3],val).size
        out=infer(d,scores(d,orig,nets),cfg['policies']);check(out,key)
        np.savez_compressed(D/(key+'.npz'),**out)
        print(key,'verified',flush=True)
    write(dict(seconds=time.time()-start,files={k.name:sha(k) for k in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
