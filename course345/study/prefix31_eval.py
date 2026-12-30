"""Recalibrate clean cost on validation only, then replay all candidate edits shared across arms."""
import torch,numpy as np, json,time
from pathlib import Path
from study import aug29_report as replay,check31
from study.risk31 import prepare,estimate,record,score,outcomes,read_models,calibrate,subset,write,views
from study.aug29 import checksum
from torch import nn
P=Path('runs/prefix31')
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.11)
    torch.set_float32_matmul_precision('high')
    models=read_models()
    base=Path('runs/risk31')
    w=json.loads((base/'frozen.json').read_text())
    assert checksum(base/'model.pt')==w['sha256']
    group=torch.load(base/'model.pt',map_location='cpu',weights_only=True)
    nets={}
    for k,states in group.items():
        nets[k]=[]
        for s in states:
            m=nn.Sequential(nn.Linear(s['0.weight'].shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
            m.load_state_dict(s);nets[k].append(m.eval())
    v=list(views('val'))
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    with np.load('runs/stroke29/stress_val/replay.npz') as z:
        hold=np.setdiff1d(order[:,200:].ravel(),np.flatnonzero(np.isin(v[0],z['ids'])))
    assert len(hold)==345*70
    arms={a:P/a for a in ('repeat','pair','rescue')}
    arms={'geometry':Path('runs/aug29/geometry'),**arms}
    for _ in range(720):
        if all((p/'results.json').exists() for p in arms.values()):break
        time.sleep(15)
    else:raise TimeoutError
    meta=[[r['signature'] for r in json.loads((arms[k]/'history.json').read_text())] for k in ('repeat','pair','rescue')]
    assert meta[0]==meta[1]==meta[2] and len(meta[0])==4
    pars={}
    for arm,p in arms.items():
        assert checksum(p/'model.pt')==json.loads((p/'frozen.json').read_text())['sha256']
        with np.load(p/'val.npz') as z:
            assert all(np.array_equal(z[u],v[i]) for i,u in enumerate(('ids','n','y')))
            v[3][:,0]=z['top'];v[4][:,0]=z['prob']
        ready=prepare(subset(v,hold),models)
        pars[arm]={}
        for k,net in nets.items():
            r,s=estimate(ready,net)
            pars[arm][k]={}
            for a in ['confidence','two','risk']:
                weight=w['runs'][k]['settings'][a]['best']['w']
                pars[arm][k][a]=[weight,calibrate(r,score(s,a,weight),int(k))]
    write(pars,P/'thresholds.json')
    replay.samples=lambda split:check31.samples(split,8)
    d=replay.examples()
    with np.load('runs/check31/8/replay.npz') as z:
        ids,n,y,c,probs=(z[a] for a in ['ids','n','y','top','prob'])
    assert all(np.array_equal(i,j) for i,j in zip((ids,y,n),d[:3]))
    with np.load('runs/check31/8/decisions.npz') as z:
        hard=z['hard'];assert np.array_equal(ids[::9],z['ids'])
    saved=dict(ids=ids[::9],n=n[::9],y=y[::9],hard=hard);rows={}
    for arm,p in arms.items():
        c[:,0],probs[:,0]=replay.run(d,p,True)
        cases={key:prepare(subset((ids,n,y,c,probs),np.arange(len(hard))*9+i),models) for key,i in [('clean',0),('random',1),('targeted',hard)]}
        rows[arm]={}
        for k,group in pars[arm].items():
            rows[arm][k]={}
            vals={key:estimate(case,nets[k]) for key,case in cases.items()}
            for a,(weight,q) in group.items():
                g={key:outcomes(r,s,a,weight,q) for key,(r,s) in vals.items()}
                rows[arm][k][a]={key:record(pair,g['clean']) for key,pair in g.items()}
                for key,(h,t) in g.items():
                    prefix=f'{arm}_{k}_{a}_{key}'
                    saved[prefix+'_hit']=h;saved[prefix+'_t']=t.astype('int32')
        print(arm,rows[arm]['3']['risk']['targeted'],flush=True)
    np.savez_compressed(P/'decisions.npz',**saved);write(rows,P/'comparison.json')
if __name__=='__main__':main()