"""Predict premature wrong commitments, not just current errors. CPU-only paired replay."""
import json,hashlib,time
import numpy as np
import torch
from torch import nn
from study.matched29 import read_models,read
from study.wait29 import views,subset,policy,scores,calibrate,stop,write,Path
from study.aug29 import save
D=Path('runs/risk31')
seeds=(42,73,91)
K=(2,3,5)
def unpack(key):
    with np.load('runs/stroke29/'+key+'/replay.npz') as z:
        data=tuple(z[v] for v in ('ids','n','y','top','prob'))
    assert all((a.reshape(-1,9)==a[::9,None]).all() for a in data[:3])
    return data
def prepare(d,model):
    r,s=scores(d,model)
    _,(x,k)=policy(d)
    return r,s,torch.from_numpy(x)
def fit(d,models,k,q,seed):
    r,s,x=prepare(d,models)
    rows=np.arange(len(r.y));clean=rows[::9]
    assert len(clean)==6900
    j=stop(r,s['two'],q)[clean]
    correct=r.top[j,0]==r.y[clean];t=j-r.start[clean]+1
    # Training label at a perturbed prefix: clean policy still waiting AND would have been right.
    row=np.repeat(rows,r.n)
    idx=np.flatnonzero((row%9!=0)&(r.idx!=np.repeat(r.end,r.n)))
    step=idx-r.start[row[idx]]+1
    wrong=r.top[idx,0]!=r.y[row[idx]]
    harm=wrong & correct[row[idx]//9] & (step<t[row[idx]//9])
    assert harm.sum()>0 and (harm<=wrong).all()
    target=torch.from_numpy(np.column_stack([wrong,harm]).astype('float32'))
    x=x[idx]
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for e in range(10):
        for b in torch.randperm(len(x)).split(2048):
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[b]),target[b])
            opt.zero_grad();loss.backward();opt.step()
    return net.eval(),[len(idx),int(wrong.sum()),int(harm.sum())]
@torch.inference_mode()
def estimate(data,nets):
    r,s,x=data
    prob=sum(net(x).sigmoid().numpy() for net in nets)/len(nets)
    return r,{**s,'error':prob[:,0],'risk':prob[:,1]}
def score(s,rule,w):
    if rule in ('confidence','two'):return s[rule]
    return (s['two']-w*s[rule])/(1+w)
def outcomes(r,s,rule,w,q):
    j=stop(r,score(s,rule,w),q)
    assert ((j>=r.start)&(j<=r.end)).all()
    return r.top[j,0]==r.y,j-r.start+1
def record(pair,base):
    h,t=pair;h0,t0=base
    event=h0&~h&(t<t0)
    return dict(accuracy=float(h.mean()),mean=float(t.mean()),early=int(event.sum()),correct=int(h0.sum()),rate=float(event.sum()/h0.sum()))
def pairdiff(a,b):
    def rates(v):
        h,t=v['targeted'];old,t0=v['clean'];e=old&~h&(t<t0)
        p=e.sum()/old.sum()
        return e,old,p,(e-old*p)/old.mean()
    e,c,p,x=rates(a);f,d,q,y=rates(b)
    se=(y-x).std(ddof=1)/np.sqrt(len(x))
    common=c&d
    return dict(delta_pp=float(100*(q-p)),lo=float(100*(q-p-1.96*se)),hi=float(100*(q-p+1.96*se)),
       both=int(common.sum()),prevented=int((common&e&~f).sum()),introduced=int((common&f&~e).sum()))
def main():
    torch.set_num_threads(2)
    models=read_models()
    val=views('val')
    a=unpack('stress_val')
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    fit_ids=val[0][order[:,:200].ravel()]
    assert not np.intersect1d(a[0],fit_ids).size
    hold=np.flatnonzero(~np.isin(val[0],np.r_[a[0],fit_ids]))
    assert np.all(np.bincount(val[2][hold])==70)
    cal=prepare(subset(val,hold),models)
    def part(lo,hi):return np.arange(10350).reshape(345,30)[:,lo:hi].ravel()
    tr=subset(a,(9*part(0,20)[:,None]+np.arange(9)).ravel())
    tune={z:prepare(subset(d,part(20,30)),models) for z,d in read('stress_val').items()}
    assert not np.intersect1d(tr[0],a[0][9*part(20,30)]).size
    frozen={};networks={}
    for k in K:
        q=calibrate(cal[0],cal[1]['two'],k)
        nets=[]
        for seed in seeds:
            model,counts=fit(tr,models,k,q,seed)
            nets.append(model)
        networks[k]=nets
        c,sc=estimate(cal,nets)
        v={z:estimate(d,nets) for z,d in tune.items()}
        cfg={}
        for rule in ['confidence','two','error','risk']:
            trials=[]
            for w in ([0] if rule in ['confidence','two'] else [.1,.3,1.,3.]):
                q0=calibrate(c,score(sc,rule,w),k)
                clean=outcomes(c,sc,rule,w,q0)
                thresholds={z:calibrate(r,score(s,rule,w),k) for z,(r,s) in v.items()}
                on={z:outcomes(r,s,rule,w,q0) for z,(r,s) in v.items()}
                row=record(on['targeted'],on['clean'])
                # Select using only validation drawings. Penalize extra waiting under shift.
                u=clean[0].mean()+row['accuracy']-row['rate']-.12*max(0,row['mean']-clean[1].mean())
                trials.append(dict(w=w,clean_q=q0,shift_q=thresholds,utility=float(u),val_clean=float(clean[0].mean()),val_target=row))
            cfg[rule]=dict(trials=trials,best=max(trials,key=lambda v:v['utility']))
        frozen[k]=dict(counts=counts,settings=cfg)
        print('frozen',k,counts,[x['best']['w'] for x in cfg.values()],flush=True)
    save({str(k):[n.state_dict() for n in group] for k,group in networks.items()},D/'model.pt')
    write(dict(seed=seeds,sha256=hashlib.sha256((D/'model.pt').read_bytes()).hexdigest(),runs=frozen),D/'frozen.json')
    test=read('stress')
    ids=test['clean'][0];assert not np.intersect1d(ids,val[0]).size
    data={z:prepare(d,models) for z,d in test.items()}
    report={};cache={'ids':ids,'n':test['clean'][1],'y':test['clean'][2]}
    for k in K:
        v={z:estimate(d,networks[k]) for z,d in data.items()}
        for mode in ['fixed','matched']:
            groups={};rows={}
            for rule,spec in frozen[k]['settings'].items():
                par=spec['best']
                g={z:outcomes(r,s,rule,par['w'],par['clean_q'] if mode=='fixed' else par['shift_q'][z]) for z,(r,s) in v.items()}
                groups[rule]=g
                rows[rule]={z:record(pair,g['clean']) for z,pair in g.items()}
                for z,(h,t) in g.items():
                    pre=f'{k}_{mode}_{rule}_{z}'
                    cache[pre+'_hit']=h;cache[pre+'_t']=t.astype('int32')
                print(k,mode,rule,[round(rows[rule][z]['accuracy'],5) for z in g],round(rows[rule]['targeted']['rate'],5),flush=True)
            for rule in rows:rows[rule]['vs_wait']=pairdiff(groups['two'],groups[rule])
            report[f'{k}_{mode}']=rows
    np.savez_compressed(D/'decisions.npz',**cache)
    write(report,D/'results.json')
    print('verified',len(ids),flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    if not (D/'results.json').exists():main()