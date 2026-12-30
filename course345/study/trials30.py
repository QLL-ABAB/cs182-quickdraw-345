"""Matched feature ablation and three waiting-head seeds. Freeze on validation, test once per arm."""
from study.look30 import R,K,s,pursuit,value,geom,lookup,write,np,torch,nn,json,hashlib,paired,time
from study.fast_eval import Replay
seeds=(42,73,91)
modes=('without','single','roll')
def score_all(nets,x):
    plain=x.clone();plain[:,-16:]=0
    return {k:-value(m,plain if k=='without' else x) for k,m in nets.items()}
def run(key):
    root=R/key
    out=R/'trials30'/key;out.mkdir(exist_ok=True,parents=True)
    v=json.loads((root/'frozen.json').read_text())
    assert v.get('mode','single')=='single'
    models=[s.Path(p) for p in v['models']]
    state=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    rank=s.Rank(len(models)).cuda();rank.load_state_dict(state['net']);rank.eval()
    surv=lookup()
    val=s.load('val',models)
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    a=s.subset(val,order[:,150:230].ravel());b=s.subset(val,order[:,230:].ravel())
    assert not np.intersect1d(a[0],b[0]).size
    r0,p0,x0=s.infer(a,rank);tr=geom(r0,x0,p0,surv)
    r,p,x=s.infer(b,rank);cal=geom(r,x,p,surv)
    # Repeatable causality check. Replacing all unseen later frames by truncation must preserve scores at step 1.
    first=np.arange(128)
    one=(b[0][first],np.ones(len(first),dtype='int64'),b[2][first],b[3][r.start[first]],b[4][r.start[first]])
    ri,pi,xi=s.infer(one,rank)
    assert torch.allclose(geom(ri,xi,pi,surv),cal[r.start[first]],atol=2e-5)
    heads={};qs={}
    for seed in seeds:
        heads[seed]=nets=pursuit(r0,tr,seed,True)
        values=score_all(nets,cal)
        qs[seed]={}
        for k in K:
            v={}
            for name,score in values.items():
                q=s.calibrate(r,score,k)
                v[name]=dict(q=q,**r.measure(s.stop(r,score,q)))
            qs[seed][k]={tag:dict(name=m,**v[m]) for tag,m in [
                ('without','without'),('single','single'),('roll',max((z for z in nets if z.startswith('roll_')),key=lambda z:v[z]['acc']))]}
        print(time.ctime(),key,seed,'fit',flush=True)
    s.save(dict(heads={str(seed):{k:n.state_dict() for k,n in m.items()} for seed,m in heads.items()},
        survival=torch.from_numpy(surv)),out/'model.pt')
    write(dict(calibration=qs,sha256=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),causal_rows=len(first)),out/'frozen.json')
    test=s.load('test',models)
    assert not np.intersect1d(val[0],test[0]).size
    r,p,x=s.infer(test,rank);x=geom(r,x,p,surv)
    with np.load(root/'test.npz') as z:
        assert np.array_equal(r.top,z['top']) and np.array_equal(z['ids'],test[0])
    report={k:{} for k in K};jlog={}
    for seed in seeds:
        values=score_all(heads[seed],x)
        for k in K:
            rec={}
            for name,d in qs[seed][k].items():
                j=s.stop(r,values[d['name']],d['q'])
                jlog[f'{seed}_{k}_{name}']=(j-r.start+1).astype('int16')
                rec[name]=r.measure(j)
            report[k][seed]=rec
    for k in K:
        avg={};acc={}
        for mode in modes:
            draws=np.stack([jlog[f'{seed}_{k}_{mode}'] for seed in seeds])
            assert (draws>=1).all() and (draws<=r.n).all()
            acc[mode]=(r.top[draws+r.start-1,0]==r.y).mean(0)
            avg[mode]=dict(acc=acc[mode].mean(),mean=draws.mean(),sd_seed=float(np.std([report[k][seed][mode]['acc'] for seed in seeds],ddof=1)))
        report[k]['average']=avg
        for first,last in [('without','single'),('single','roll'),('without','roll')]:
            delta=acc[last]-acc[first];se=delta.std(ddof=1)/np.sqrt(len(delta))
            report[k][last+'_minus_'+first]=dict(delta=delta.mean(),lo=delta.mean()-1.96*se,hi=delta.mean()+1.96*se)
        print(key,k,[(m,round(z['acc']*100,3),round(z['mean'],4)) for m,z in avg.items()],flush=True)
    np.savez_compressed(out/'decisions.npz',ids=test[0],**jlog)
    write(report,out/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.052)
    for key in ['stack30','tri30','flip30','wide30','final30']:
        if (R/'trials30'/key/'results.json').exists():continue
        for _ in range(1200):
            if (R/key/'results.json').exists():break
            time.sleep(25)
        else:raise TimeoutError(key)
        run(key)