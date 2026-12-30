"""Exchange only the coordinate expert. Freeze matched clean thresholds before replaying any new stress test."""
from study.rough45 import b,h,m,torch,np,Path,read,sha,write,subset,stop,time,sys,score,calibrate,K,origin,order44,prior
from study.order44 import aug,gate
import subprocess as sp
D=Path('runs/path46');D.mkdir(exist_ok=True,parents=True)
P=Path('runs/path45')
ARMS=['iid','grouped','mix','short','long']
def source(arm):
    return Path('runs/cons32/focus') if arm=='iid' else P/arm
def plan():
    spec=dict(script=sha(Path(__file__)),sequence=sha(P/'plan.json'),data=sha(order44.D/'ready.json'),waiting=sha(origin.D/'model.pt'),
        primary='Short vs long under 3_paired. Compare all edits on identical 10350 drawings. Report clean, fixed3, full, per-edit, all-nine, early and strokes. Repeat both orders. Cost-calibration and fixed threshold controls. Reused fourth group is diagnostic.')
    if not (D/'plan.json').exists():write(spec,D/'plan.json')
    assert spec==read(D/'plan.json')
def change(raw,z):
    ids,n,y,t,p=raw
    for k,v in zip(('ids','n','y'),raw[:3]):assert np.array_equal(z[k],v)
    t=t.copy();p=p.copy()
    t[:,0]=z['top'];p[:,0]=z['prob']
    assert np.isfinite(p).all()
    return ids,n,y,t,p
def clean(arm,split):
    raw=m.clean(split)
    if arm=='iid':return raw
    with np.load(source(arm)/(split+'.npz')) as z:return change(raw,z)
@torch.inference_mode()
def output(raw,nets,params=None,common=None):
    r,x,l,ids=h.build(raw)
    out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'),solo=raw[3][:,0,0].astype('int16'))
    fit=params is None
    if fit:params={}
    for k in K:
        base=score(nets[origin.CORE[k]],x)
        p=np.mean([torch.cat([v(c).sigmoid() for c in x.split(8192)]).numpy() for v in nets[f'risk{k}']],0)[:,1]
        for name,z in [('plain',base),('paired',(base-p)/2)]:
            key=str(k)+'_'+name
            if fit:params[key]=float(calibrate(r,z,k))
            out[key+'_t']=(stop(r,z,params[key])-r.start+1).astype('int16')
            if common is not None:out[key+'_reference_t']=(stop(r,z,common[key])-r.start+1).astype('int16')
    return out,params
def calib(arm,nets):
    _,_,cal,_=b.parts()
    raw=clean(arm,'val')
    idx=np.flatnonzero(np.isin(raw[0],cal[0]))
    assert np.array_equal(raw[0][idx],cal[0])
    data,params=output(subset(raw,idx),nets)
    if arm=='iid':
        with np.load(origin.D/'calibration.npz') as z:
            for k in data:
                if k!='solo':assert np.array_equal(z[k],data[k]),k
    np.savez_compressed(D/(arm+'_cal.npz'),**data)
    return params
def edited():
    f=order44.D/'both.npz'
    assert sha(f)==read(order44.D/'ready.json')['sha']
    with np.load(f) as z:return tuple(z[k] for k in ['ids','n','y','top','prob'])
def replay(raw,nets,params,common,arm):
    for tag,start in [('iid',1),('cluster',9)]:
        j=(17*np.arange(10350)[:,None]+np.r_[0,np.arange(start,start+8)]).ravel()
        data,_=output(subset(raw,j),nets,params,common)
        if arm=='iid':
            with np.load(order44.D/(tag+'.npz')) as z:
                for k in data:
                    if k!='solo' and 'reference' not in k:assert np.array_equal(z[k],data[k]),k
        np.savez_compressed(D/(arm+'_'+tag+'.npz'),**data)
def check():
    start=time.time()
    nets=prior()
    params=calib('iid',nets)
    replay(edited(),nets,params,params,'iid')
    write(dict(params=params,seconds=time.time()-start),D/'verified.json')
    print('baseline verified',time.time()-start)
def freeze():
    start=time.time()
    nets=prior()
    cfg=read(P/'frozen.json')
    q={}
    for arm in ARMS:
        assert sha(source(arm)/'model.pt')==cfg['arms'][arm]['sha256']
        q[arm]=calib(arm,nets)
        print('calibration',arm,flush=True)
    assert q['iid']==read(D/'verified.json')['params']
    write(dict(q=q,weights=cfg,plan=sha(D/'plan.json'),seconds=time.time()-start),D/'frozen.json')
def infer(arm):
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_float32_matmul_precision('high')
    start=time.time()
    cfg=read(D/'frozen.json')
    assert cfg['plan']==sha(D/'plan.json') and sha(source(arm)/'model.pt')==cfg['weights']['arms'][arm]['sha256']
    aug.samples=order44.stream
    data=aug.examples();ids,y,n=data[:3]
    assert np.array_equal(ids,np.repeat(np.load(order44.D/'chosen.npy'),17))
    a,p=aug.run(data,source(arm),True)
    tmp=D/(arm+'.tmp.npz')
    np.savez(tmp,ids=ids,n=n,y=y,top=a,prob=p);tmp.replace(D/(arm+'.raw.npz'))
    write(dict(seconds=time.time()-start,MB=torch.cuda.max_memory_allocated()//2**20,sha=sha(D/(arm+'.raw.npz'))),D/(arm+'.json'))
def compute(arm):
    start=time.time();nets=prior()
    cfg=read(D/'frozen.json')
    assert cfg['plan']==sha(D/'plan.json')
    params=cfg['q'][arm];common=cfg['q']['iid']
    data,_=output(clean(arm,'test'),nets,params,common)
    np.savez_compressed(D/(arm+'_test.npz'),**data)
    if arm!='iid':
        f=D/(arm+'.raw.npz');assert sha(f)==read(D/(arm+'.json'))['sha']
        with np.load(f) as z:raw=change(edited(),z)
        replay(raw,nets,params,common,arm)
    files=[arm+'_'+tag+'.npz' for tag in ['iid','cluster','test','cal']]
    write(dict(seconds=time.time()-start,files={k:sha(D/k) for k in files}),D/(arm+'_checked.json'))
def run():
    limit=time.time()+10*3600
    while not all((source(arm)/'results.json').exists() for arm in ARMS):
        if time.time()>limit:raise TimeoutError('awaiting path45')
        print(time.ctime(),'await path45',flush=True);time.sleep(90)
    if not (D/'frozen.json').exists():freeze()
    for arm in ARMS:
        if (D/(arm+'_checked.json')).exists():continue
        if arm!='iid' and not (D/(arm+'.json')).exists():
            gate()
            print(time.ctime(),'gpu',arm,flush=True)
            sp.run([sys.executable,'-u','-m','study.path46','infer',arm],check=True)
        print(time.ctime(),'cpu',arm,flush=True)
        compute(arm)
    write({k:read(D/(k+'_checked.json')) for k in ARMS},D/'results.json')
    print(time.ctime(),'complete')
if __name__=='__main__':
    torch.set_num_threads(2)
    plan()
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='check':check()
    elif sys.argv[1]=='infer':infer(sys.argv[2])
