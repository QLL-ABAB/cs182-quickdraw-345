"""Frozen stopping, changing only the answer. CPU replay on two fixed branches.
Two-stage routing is a baseline, see Mao et al. NeurIPS 2023. We additionally
reweight prefixes using *training-only* matched clean stopping times.
"""
import time,json,hashlib,sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from study.risk31 import prepare,estimate,score,read_models,views,subset,calibrate,write,unpack
from study.wait29 import stop
D=Path('runs/route34');R=Path('runs/risk31')
D.mkdir(parents=True,exist_ok=True)
K='3';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def frozen():
    cfg=read(R/'frozen.json')
    assert sha(R/'model.pt')==cfg['sha256']
    nets=[]
    for st in torch.load(R/'model.pt',weights_only=True,map_location='cpu')[K]:
        m=nn.Sequential(nn.Linear(st['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
        m.load_state_dict(st);nets.append(m.eval())
    return read_models(),nets,cfg['runs'][K]['settings']['risk']['best']
def replay(d):
    r,s,x=prepare(d,models)
    _,p=estimate((r,s,x),nets)
    j={'full':r.end,'fixed':r.fixed(3)}
    for label,v in [('confidence',s['confidence']),('wait',s['two']),('risk',score(p,'risk',prior['w']))]:
        j[label]=stop(r,v,qs[label])
    return r,x,j
def setup():
    global qs
    val=views('val');a=unpack('stress_val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    fit=val[0][order[:,:200].ravel()]
    hold=np.flatnonzero(~np.isin(val[0],np.r_[a[0],fit]))
    assert len(hold)==24150 and not np.intersect1d(fit,a[0]).size
    cal=prepare(subset(val,hold),models);r,s=estimate(cal,nets)
    qs={key:calibrate(r,v,3) for key,v in [('confidence',s['confidence']),('wait',s['two']),('risk',score(s,'risk',prior['w']))]}
    assert abs(qs['risk']-prior['clean_q'])<1e-6
    def part(lo,hi):
        loc=np.arange(10350).reshape(345,30)[:,lo:hi].ravel()
        return subset(a,(9*loc[:,None]+np.arange(9)).ravel())
    tr=part(0,20);tune=part(20,30)
    assert not np.intersect1d(tr[0],tune[0]).size
    return tr,tune,val[0]
def net(d):
    return nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
def train(d):
    r,x,j=replay(d);cl=np.arange(0,len(r.y),9);a=j['risk'][cl]
    good=r.top[a,0]==r.y[cl];t0=a-r.start[cl]+1
    rows=np.repeat(np.arange(len(r.y)),r.n)
    truth=r.y[rows];hits=d[3][:,:,0]==truth[:,None]
    # Train on decisive disagreements. Cases with equal reward cannot prefer one branch.
    i=np.flatnonzero(hits[:,0]!=hits[:,1]);y=torch.tensor(hits[i,1],dtype=torch.float32)
    rows=rows[i];t=i-r.start[rows]+1;x=x[i]
    extra=(rows%9!=0)&good[rows//9]&(t<t0[rows//9])
    shuffled=extra.copy()
    # Keep the prevalence at each observed stroke and the same original/edited split.
    rng=np.random.default_rng(34)
    for step in np.unique(t):
        ix=np.flatnonzero((t==step)&(rows%9!=0))
        shuffled[ix]=rng.permutation(extra[ix])
    assert shuffled.sum()==extra.sum()
    states={};meta=dict(n=len(i),boost=int(extra.sum()),to_image=float(y.mean()),on_boost=float(y[extra].mean()))
    print('train',meta,flush=True)
    for key,mask in [('plain',np.zeros_like(extra)),('shuffle',shuffled),('paired',extra)]:
        w=1.+3.*torch.tensor(mask,dtype=torch.float32);w/=w.mean()
        states[key]=[]
        for seed in (42,73,91):
            torch.manual_seed(seed);m=net(x.size(1))
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for epoch in range(18):
                for ix in torch.randperm(len(x)).split(1024):
                    loss=nn.functional.binary_cross_entropy_with_logits(m(x[ix]).flatten(),y[ix],weight=w[ix])
                    opt.zero_grad();loss.backward();opt.step()
            states[key].append(m.state_dict())
    return states,meta
@torch.inference_mode()
def decide(d,states):
    r,x,j=replay(d)
    y=d[2];out={'ids':d[0],'n':d[1],'y':y}
    for method,idx in j.items():
        tt=idx-r.start+1;assert np.all((tt>=1)&(tt<=r.n))
        c,p=d[3][idx],d[4][idx].astype('f')
        a,b=c[:,0,0],c[:,1,0]
        out[method+'_t']=tt.astype('int16')
        answers={'point':a,'image':b,'confpick':np.where(p[:,1,0]>p[:,0,0],b,a)}
        # Equal and validation-weighted pools, all top-five candidates including non-winners.
        base=np.arange(len(idx))[:,None]
        for q in (25,50,75):
            z=np.zeros((len(y),345),dtype='f')
            z[base,c[:,0]]=p[:,0]*(100-q)
            z[base,c[:,1]]+=p[:,1]*q
            answers['avg'+str(q)]=z.argmax(1)
        for key,group in states.items():
            logits=0.
            for st in group:
                m=net(x.size(1));m.load_state_dict(st)
                logits=logits+m.eval()(x[idx]).flatten().sigmoid().numpy()
            answers[key]=np.where(logits>len(group)*.5,b,a)
        for key,v in answers.items():out[method+'_'+key]=v.astype('int16')
    return out
def measure(out,repeat):
    y=out['y'];n=len(y)
    rows={}
    for method in ('risk','wait','fixed','full','confidence'):
        t=out[method+'_t'].reshape(-1,repeat)
        base=(out[method+'_point']==y).reshape(-1,repeat)
        image=(out[method+'_image']==y).reshape(-1,repeat)
        result=dict(t=float(t[:,0].mean()),both=float((base[:,0]&image[:,0]).mean()),
            available=float((~base[:,0]&image[:,0]).mean()),danger=float((base[:,0]&~image[:,0]).mean()))
        for key in ('point','image','confpick','avg25','avg50','avg75','plain','shuffle','paired'):
            h=(out[method+'_'+key]==y).reshape(-1,repeat)
            v=dict(clean=float(h[:,0].mean()))
            if repeat>1:
                e=(~h[:,1:]&(t[:,1:]<t[:,:1])).any(1)[base[:,0]]
                v.update(edited=float(h[:,1:].mean()),all9=float(h.all(1).mean()),early=float(e.mean()))
                v['utility']=v['clean']+v['edited']+v['all9']-v['early']
            result[key]=v
        rows[method]=result
    return rows
def go():
    global models,nets,prior,qs
    start=time.time()
    torch.set_num_threads(2);models,nets,prior=frozen()
    if not (D/'frozen.json').exists():
        tr,tune,val_ids=setup()
        states,meta=train(tr)
        torch.save(states,D/'model.pt')
        v=decide(tune,states)
        np.savez_compressed(D/'validation.npz',**v)
        val=measure(v,9);m=val['risk']
        pool=max(('avg25','avg50','avg75'),key=lambda k:m[k]['utility'])
        sel=max(('point','image','confpick',pool,'plain','shuffle','paired'),key=lambda k:m[k]['utility'])
        write(dict(q=qs,meta=meta,sha256=sha(D/'model.pt'),risksha=sha(R/'model.pt'),val=val,selected=sel,pool=pool,
           primary='paired minus shuffled, all9 and premature wrong under unchanged risk stop on third group. Also compare the selected against the selected pool.',elapsed=time.time()-start),D/'frozen.json')
        print('locked',sel,pool,m['available'],m['danger'],m[sel],flush=True)
        del tr,tune
    else:val_ids=views('val')[0]
    conf=read(D/'frozen.json');qs=conf['q']
    assert sha(D/'model.pt')==conf['sha256'] and sha(R/'model.pt')==conf['risksha']
    states=torch.load(D/'model.pt',weights_only=True,map_location='cpu')
    if '--val' in sys.argv:return
    seen=[];metrics={}
    for name,folder in [('clean',None),('third','recover32/new'),('second','check31/8')]:
        if folder:
            with np.load('runs/'+folder+'/replay.npz') as z:d=tuple(z[k] for k in ('ids','n','y','top','prob'))
            assert not np.intersect1d(seen,d[0]).size
            assert np.array_equal(d[0].reshape(-1,9),np.repeat(d[0][::9,None],9,axis=1))
            assert np.isin(d[0],testids).all();seen.extend(d[0][::9])
        else:
            d=views('test');testids=d[0];assert len(np.unique(testids))==103500
        assert not np.intersect1d(val_ids,d[0]).size
        row=decide(d,states);metrics[name]=measure(row,9 if folder else 1)
        tmp=D/(name+'.tmp.npz')
        np.savez_compressed(tmp,**row);tmp.replace(D/(name+'.npz'))
        print(name,metrics[name]['risk'][conf['selected']],flush=True)
    write(dict(metrics=metrics,seconds=time.time()-start),D/'results.json')
    print('done',time.time()-start,flush=True)
if __name__=='__main__':go()
