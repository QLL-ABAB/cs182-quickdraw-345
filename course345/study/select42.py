"""Does it matter WHICH drawings receive the extra margin gradient?
All changes are confined to the auxiliary term. Deployment stays causal."""
import time,sys,subprocess as sp,torch
from study import progress36 as p
from study.progress36_queue import gate
D=p.Path('runs/select42');D.mkdir(exist_ok=True,parents=True)
BASE=p.Path('runs/progress36');PREV=p.Path('runs/protect41')
ARMS=('random','near','hard')
OLD=('ce','monotone')
COUNTS=None
def measure(pre,cur,y,real,tag):
    def margin(z):
        return z.gather(1,y[:,None]).squeeze(1)-z.scatter(1,y[:,None],-torch.inf).amax(1)
    before=margin(pre.detach().float());after=margin(cur.float())
    active=(before>after.detach())&real
    if tag=='paired':chosen=active
    else:
        if tag=='random':
            # Separate stream keeps the image transformations identical.
            global GEN
            priority=torch.rand(len(y),device=y.device,generator=GEN)
        elif tag=='hard':priority=after.detach()
        elif tag=='near':priority=after.detach().abs()
        else:raise ValueError(tag)
        ranks=torch.argsort(torch.argsort(priority.masked_fill(~real,torch.inf),stable=True))
        chosen=ranks<active.sum()
    return before,after,active,chosen
def penalty(pre,cur,y,real,tag):
    before,after,active,chosen=measure(pre,cur,y,real,tag)
    if COUNTS is not None:
        COUNTS.add_(torch.stack([real.sum(),active.sum(),chosen.sum(),(active&chosen).sum(),(chosen&(before>0)).sum(),(chosen&(after>0)).sum()]))
    # Detached target exactly one above current margin. This has the same
    # gradient as the active hinge but its scalar value is NOT comparable.
    aux=(torch.relu(after.detach()+1.-after)*chosen.float()).mean()*.12
    return aux,((before>0)&(after<0)&real).sum().detach()
def check():
    global GEN
    GEN=torch.Generator().manual_seed(342)
    torch.manual_seed(42)
    a=torch.randn(112,19,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    y=torch.arange(len(a))%19
    for valid in (y>2,y<0,y>=0):
        ref=p.pair_penalty(a,b,y,valid,'monotone')[0]
        actual=penalty(a,b,y,valid,'paired')[0]
        assert torch.equal(torch.autograd.grad(ref,b)[0],torch.autograd.grad(actual,b)[0])
        for k in ARMS:
            before,after,u,j=measure(a,b,y,valid,k)
            assert u.sum()==j.sum() and not (j&~valid).any()
            if j.any() and (valid&~j).any() and k!='random':
                v=after if k=='hard' else after.abs()
                assert v[j].max()<=v[valid&~j].min()
            z=penalty(a,b,y,valid,k)[0]
            left,right=torch.autograd.grad(z,(a,b),allow_unused=True)
            assert left is None and torch.isfinite(right).all() and not right[~valid].any()
            assert (right.abs().sum(1)>0).sum()==u.sum()
    print('gradient equality, eligibility, rank and count checks passed',flush=True)
def train(k):
    global COUNTS,GEN
    COUNTS=torch.zeros(6,dtype=torch.long,device='cuda');GEN=torch.Generator(device='cuda')
    old=p.data_pair;save=p.save
    def draw(data,rows,t):
        if draw.index%483000==0:COUNTS.zero_()
        GEN.manual_seed(42000+int(rows[0]))
        draw.index+=len(rows)
        return old(data,rows,t)
    draw.index=0
    def emit(obj,dest):
        if dest.name=='state.pt':
            nums=COUNTS.tolist()
            assert nums[1]==nums[2]
            p.write(dict(zip(['real','active','selected','overlap','before_correct','after_correct'],nums)),dest.parent/('count%d.json'%len(obj['history'])))
        save(obj,dest)
    p.data_pair=draw;p.save=emit;p.pair_penalty=penalty;p.train(k)
def freeze():
    conf={};ref=p.read(BASE/'ce'/'history.json')
    for k in OLD+ARMS:
        root=(BASE if k in OLD else D)/k
        rows=p.read(root/'history.json')
        assert [r['signature'] for r in rows]==[r['signature'] for r in ref] and len(rows)==3
        cfg=p.read(root/'config.json');cfg['tag']='ce'
        assert cfg==p.read(BASE/'ce'/'config.json')
        if k in ARMS:
            for j in (1,2,3):
                c=p.read(root/('count%d.json'%j))
                assert c['active']==c['selected'] and c['real']<=483000
        conf[k]=p.read(root/'frozen.json')
        assert conf[k]['sha256']==p.checksum(root/'model.pt')
    selected=max(conf,key=lambda k:conf[k]['full']['acc']+conf[k]['policy']['acc'])
    p.write(dict(arms=conf,selected=selected),D/'frozen.json')
def run(mode,k):
    if (D/k/('frozen.json' if mode=='train' else 'results.json')).exists():return
    gate()
    print(time.ctime(),mode,k,flush=True)
    with (D/(k+'_'+mode+'.log')).open('a') as log:
        sp.run([sys.executable,'-u','-m','study.select42',mode,k],stdout=log,stderr=sp.STDOUT,check=True)
def main():
    check()
    plan=dict(arms=ARMS,old=OLD,source=p.checksum(p.Path('study/progress36.py')),primary='monotone vs random, near and hard. Within each batch match the number of active margin gradients of that model. Selection by full + confidence validation. Audit true counts and flip rates. Auxiliary scalar not comparable.')
    if not (D/'plan.json').exists():p.write(plan,D/'plan.json')
    assert p.read(D/'plan.json')=={**plan,'arms':list(ARMS),'old':list(OLD)}
    until=time.time()+3*3600
    while not all((PREV/k/'results.json').exists() for k in ('correct','wrong','rivals')):
        if time.time()>until:raise TimeoutError('protect41 not finished')
        print(time.ctime(),'await protect41',flush=True);time.sleep(30)
    for k in ARMS:run('train',k)
    if not (D/'frozen.json').exists():freeze()
    for k in ARMS:run('test',k)
    print(time.ctime(),'all done',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='check':check()
    else:
        mode,k=sys.argv[1:]
        assert mode in ('train','test') and k in ARMS
        p.D=D
        if mode=='train':train(k)
        else:p.test(k)
