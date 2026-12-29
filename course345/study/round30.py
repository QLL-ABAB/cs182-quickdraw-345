"""Retain paired ablations at equal classifier count. Launch new mixtures only after caches finish."""
import time,sys,json,subprocess
from pathlib import Path
from study import stack30
from study.fast_eval import Replay,write
from study.wait29 import calibrate,stop
import numpy as np
from study.long_compare import paired
R=Path('runs')
def average():
    dest=R/'mean30';dest.mkdir(exist_ok=True)
    ids=None
    for split in ('val','test'):
        d=stack30.load(split,stack30.src)
        if ids is not None:assert not np.intersect1d(ids,d[0]).size
        ids,n,y,c,p=d
        top=np.empty((len(c),5),np.int16);prob=np.empty((len(c),5),'f')
        for i in range(0,len(c),4096):
            j=slice(i,i+4096)
            scores=np.zeros((len(c[j]),345),np.float32)
            # np.add.at correctly accumulates overlapping classes.
            np.add.at(scores,(np.arange(len(scores))[:,None],c[j].reshape(len(scores),-1)),p[j].reshape(len(scores),-1)/len(stack30.src))
            top[j]=np.argsort(-scores,axis=-1,kind='stable')[:,:5]
            prob[j]=np.take_along_axis(scores,top[j],1)
        r=Replay(n,y,top,prob)
        if split=='val':
            thresholds=[dict(rule='confidence',k=k,q=r.fit('confidence',k)) for k in stack30.BUD]
            write(dict(models=list(map(str,stack30.src)),thresholds=thresholds),dest/'frozen.json')
        else:
            out=dict(curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']],
                policies=[dict(**v,**r.measure(r.stop('confidence',v['q']))) for v in thresholds])
            write(out,dest/'results.json')
            np.savez(dest/'test.npz',ids=ids,n=n,y=y,top=top,prob=prob)
def run(key):
    mirrors=['mirror30/'+x for x in ['transformer','gru','resnet18','vit']]
    extras=['phase30/e58','phase30/e66','kd30/student','joint30/learned']
    paths={'tri30':[],'flip30':mirrors,'wide30':mirrors+extras,'all30':mirrors+extras+['sx30/base','sx30/tiny']}[key]
    if key=='tri30':stack30.src=stack30.src[:3]
    sys.argv=['stack30','runs/'+key]+['runs/'+x for x in paths]
    stack30.main()
def watch():
    todo={'tri30':[],'mean30':[],'flip30':['mirror30/vit/test.npz'],
        'wide30':['mirror30/vit/test.npz','kd30/student/results.json','phase30/e66/results.json','joint30/learned/results.json'],
        'all30':['wide30/results.json','sx30/tiny/results.json','sx30/base/results.json']}
    deadline=time.time()+6*3600
    attempts={}
    while time.time()<deadline:
        pending=[]
        for key,depends in todo.items():
            d=R/key
            if (d/'results.json').exists():continue
            pending.append(key)
            if any(not (R/x).is_file() for x in depends) or attempts.get(key,0)>=3:continue
            d.mkdir(exist_ok=True)
            with (d/'train.log').open('a') as f:
                print(time.ctime(),key,'start',flush=True)
                p=subprocess.run([sys.executable,'-u','-m','study.round30',key],stdout=f,stderr=subprocess.STDOUT)
                print(time.ctime(),key,p.returncode,flush=True)
            if p.returncode:attempts[key]=attempts.get(key,0)+1
        if not pending:return
        time.sleep(30)
if __name__=='__main__':
    if len(sys.argv)<2:watch()
    elif sys.argv[1]=='mean30':average()
    else:run(sys.argv[1])