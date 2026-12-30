"""Disentangle the two design changes in capped. Only the penalty changes.
Reuse the exact trainer, fixed prefix pairs, seeds and initial weights from progress36.
"""
import sys,time,subprocess as sp,torch
from study import progress36 as p
from study.progress36_queue import gate
D=p.Path('runs/protect41');D.mkdir(parents=True,exist_ok=True)
R=p.Path('runs/progress36')
ARMS=('correct','wrong','rivals')
OLD=('ce','monotone','capped')
def penalty(pre,cur,y,real,tag):
    assert tag in ARMS
    a=pre.detach().float();b=cur.float()
    def rival(x):
        return x.scatter(1,y[:,None],-torch.inf).argmax(1)
    def lead(x,h):
        return (x.gather(1,y[:,None])-x.gather(1,h[:,None])).squeeze(1)
    i=rival(a);j=rival(b)
    before=lead(a,i);after=lead(b,j)
    if tag=='rivals':
        # On a competitor change, compare each of the two identities with itself across time.
        term=.5*(torch.relu(before-lead(b,i))+torch.relu(lead(a,j)-after))
    else:
        keep=before>0 if tag=='correct' else before<=0
        term=torch.relu(before-after)*keep.float()
    return (term*real.float()).mean()*.12,((before>0)&(after<0)&real).sum().detach()
def check():
    torch.manual_seed(41)
    a=torch.randn(90,11,requires_grad=True);b=torch.randn(90,11,requires_grad=True)
    y=torch.arange(90)%11;real=(y>1)
    ref=p.pair_penalty(a,b,y,real,'monotone')[0]
    x,z,v=[penalty(a,b,y,real,k)[0] for k in ARMS]
    assert torch.allclose(x+z,ref,atol=1e-7)
    v.backward()
    assert a.grad is None and (b.grad[~real]==0).all() and torch.isfinite(b.grad).all()
    assert penalty(a,a,y,real,'rivals')[0]==0
    print('disjoint penalties, padding and gradient checks passed',flush=True)
def freeze():
    conf={}
    ref=p.read(R/'ce'/'history.json')
    for k in OLD+ARMS:
        folder=(R if k in OLD else D)/k
        c=p.read(folder/'config.json')
        assert {key:val for key,val in c.items() if key!='tag'}=={key:val for key,val in p.read(R/'ce'/'config.json').items() if key!='tag'}
        hist=p.read(folder/'history.json')
        assert len(hist)==3 and [row['signature'] for row in hist]==[row['signature'] for row in ref]
        cfg=p.read(folder/'frozen.json')
        assert cfg['sha256']==p.checksum(folder/'model.pt')
        conf[k]=cfg
    sel=max(conf,key=lambda k:conf[k]['full']['acc']+conf[k]['policy']['acc'])
    p.write(dict(arms=conf,selected=sel,primary=p.read(D/'plan.json')['primary']),D/'frozen.json')
def run(mode,tag):
    if (D/tag/('frozen.json' if mode=='train' else 'results.json')).exists():return
    gate()
    print(time.ctime(),'start',mode,tag,flush=True)
    with (D/(tag+'_'+mode+'.log')).open('a') as log:
        sp.run([sys.executable,'-u','-m','study.protect41',mode,tag],stdout=log,stderr=sp.STDOUT,check=True)
    print(time.ctime(),'done',mode,tag,flush=True)
def main():
    check()
    if not (D/'plan.json').exists():
        p.write(dict(arms=ARMS,base=OLD,primary='correct vs capped isolates cap. Compare correct/wrong only with CE and monotone. Rival identity vs changing top rival. Paired flip rate, full, fixed3 and confidence. Same valid selection as round 36.',source=p.checksum(p.Path('study/progress36.py'))),D/'plan.json')
    assert p.read(D/'plan.json')['source']==p.checksum(p.Path('study/progress36.py'))
    until=time.time()+3*3600
    while not all((R/k/'results.json').exists() for k in OLD):
        if time.time()>until:raise TimeoutError('waiting for progress36')
        print(time.ctime(),'waiting for progress36',flush=True);time.sleep(30)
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
        p.D=D;p.pair_penalty=penalty
        (p.train if mode=='train' else p.test)(k)
