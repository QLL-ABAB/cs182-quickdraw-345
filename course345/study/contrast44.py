"""One deployed model. Separate the contribution of temporal pairing from extra gradients.
A = mean three temporal-loss checkpoints, B = mean three count-matched controls.
Controls act as a group, so no arbitrary pairing between the individual networks."""
import sys,time,subprocess as sp
from study import progress36 as p
from study.progress36_queue import gate
from study.progress36 import Path,torch,np,read,write,checksum,save,e
D=Path('runs/contrast44');D.mkdir(exist_ok=True,parents=True)
M=Path('runs/progress36');S=Path('runs/select42');T=Path('runs/protect41')
ROOT=dict(monotone=M,correct=T,rivals=T,random=S,near=S,hard=S)
ARMS=('six','three','raw','agree','placebo')
def blend(xs,tag,param,g):
    x=xs[0]
    if not x.is_floating_point():
        assert all(torch.equal(y,x) for y in xs)
        return x,None
    a=sum(xs[:3])/3;b=sum(xs[3:])/3
    if tag=='six':return (a+b)*.5,None
    if not param or tag=='three':return a,None
    step=a-b
    if tag=='raw':return a+.5*step,None
    # A coordinate must stay on the same side across all nine pairwise contrasts.
    lo,hi=xs[0],xs[0]
    for v in xs[1:3]:lo=torch.minimum(lo,v);hi=torch.maximum(hi,v)
    mask=(lo>torch.maximum(torch.maximum(xs[3],xs[4]),xs[5]))|(hi<torch.minimum(torch.minimum(xs[3],xs[4]),xs[5]))
    aligned=step*mask
    count=int(mask.sum())
    if tag=='placebo':
        j=torch.randperm(mask.numel(),generator=g)
        shuffled=mask.flatten()[j].reshape_as(mask)
        candidate=step*shuffled
        assert int(shuffled.sum())==count
        if candidate.norm()>0:aligned=candidate*(aligned.norm()/candidate.norm())
        else:assert aligned.norm()==0
    return a+.5*aligned,(count,mask.numel(),float(aligned.square().sum()),float(step.square().sum()))
def check():
    g=torch.Generator().manual_seed(44)
    xs=[torch.randn(100,19,generator=g) for _ in range(6)]
    u,a=blend(xs,'agree',True,g);v,b=blend(xs,'placebo',True,g)
    assert a[:2]==b[:2] and abs(a[2]-b[2])<1e-4 and 0<a[0]<a[1]
    assert torch.allclose(blend(xs,'six',True,g)[0],sum(xs)/6,atol=1e-6)
    assert torch.allclose(blend([xs[0]]*6,'agree',True,g)[0],xs[0],atol=1e-6)
    print('merge checks passed',a,b,flush=True)
def inputs():
    h={};base=read(M/'ce'/'history.json')
    for k,root in ROOT.items():
        dest=root/k;assert [r['signature'] for r in read(dest/'history.json')]==[r['signature'] for r in base]
        cfg=read(dest/'config.json');cfg['tag']='ce';assert cfg==read(M/'ce'/'config.json')
        h[k]=read(dest/'frozen.json')['sha256'];assert checksum(dest/'model.pt')==h[k]
    return h
def validate(tag):
    begin=time.time();net=p.setup();root=D/tag;root.mkdir(exist_ok=True,parents=True);e.D=root
    assert inputs()==read(D/'inputs.json')
    states=[torch.load(base/k/'model.pt',map_location='cpu',weights_only=True) for k,base in ROOT.items()]
    trainable=set(dict(net.named_parameters()));g=torch.Generator().manual_seed(4444)
    records=[];params={}
    for k in states[0]:
        t,stat=blend([s[k] for s in states],tag,k in trainable,g)
        assert torch.isfinite(t).all()
        if 'running_var' in k:assert (t>=0).all()
        params[k]=t
        if stat:records.append(stat)
    net.load_state_dict(params);del states
    save(params,root/'model.pt');del params
    val=e.replay(net,e.Data('val',False,128),'val')
    q=val.fit('confidence',3)
    write(dict(sha256=checksum(root/'model.pt'),q=float(q),full=val.measure(val.fixed('full')),fixed=val.measure(val.fixed(3)),policy=val.measure(val.stop('confidence',q)),seconds=time.time()-begin,
          mask=np.sum(records,axis=0).tolist() if records else []),root/'frozen.json')
def run(mode,k):
    if (D/k/('frozen.json' if mode=='val' else 'results.json')).exists():return
    gate()
    print(time.ctime(),'start',mode,k,flush=True)
    with (D/(k+'_'+mode+'.log')).open('a') as log:
        sp.run([sys.executable,'-u','-m','study.contrast44',mode,k],stdout=log,stderr=sp.STDOUT,check=True)
    print(time.ctime(),'done',mode,k,flush=True)
def main():
    check()
    plan=dict(arms=list(ARMS),sources=list(ROOT),primary='agree vs placebo and temporal mean, plus six and raw contrast. Fixed validation full plus confidence accuracy, including prior monotone. Check flip rates. Hold BatchNorm buffers at temporal average in all contrast arms.')
    if not (D/'plan.json').exists():write(plan,D/'plan.json')
    assert read(D/'plan.json')==plan
    until=time.time()+4*3600
    while not all((S/k/'results.json').exists() for k in ('random','near','hard')):
        if time.time()>until:raise TimeoutError('select42')
        print(time.ctime(),'await select42',flush=True);time.sleep(30)
    current=inputs()
    if not (D/'inputs.json').exists():write(current,D/'inputs.json')
    assert read(D/'inputs.json')==current
    for k in ARMS:run('val',k)
    if not (D/'frozen.json').exists():
        cfg={k:read(D/k/'frozen.json') for k in ARMS}
        for k,v in cfg.items():assert checksum(D/k/'model.pt')==v['sha256']
        assert np.allclose(cfg['agree']['mask'],cfg['placebo']['mask'],rtol=1e-5)
        cfg['monotone']=read(M/'monotone'/'frozen.json')
        pick=max(cfg,key=lambda k:cfg[k]['full']['acc']+cfg[k]['policy']['acc'])
        write(dict(arms=cfg,selected=pick),D/'frozen.json')
    for k in ARMS:run('test',k)
    print(time.ctime(),'all done',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='check':check()
    else:
        mode,k=sys.argv[1:];assert k in ARMS and mode in ('val','test')
        p.D=D
        if mode=='val':validate(k)
        else:p.test(k)
