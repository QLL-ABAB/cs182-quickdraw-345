"""Assess a frozen decision on every existing edit, not just the upstream model's choice."""
import numpy as np,torch,json,time
from torch import nn
from pathlib import Path
from study import aug29_report as replay,check31,unseen32
from study.risk31 import prepare,estimate,outcomes,read_models,write
from study.aug29 import checksum
R=Path('runs');D=R/'weight33/coverage'
dirs={arm:R/'weight33'/arm for arm in ['shuffle','alltime']}
def get(k):
    return json.loads(k.read_text())
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.074)
    torch.set_float32_matmul_precision('high')
    D.mkdir(exist_ok=True,parents=True)
    params={arm:(p.parent if arm=='repeat' else p)/'thresholds.json' for arm,p in dirs.items()}
    for _ in range(360):
        if all(p.exists() for p in params.values()):break
        time.sleep(10)
    q={a:get(p)[a] for a,p in params.items()}
    base=R/'risk31';assert checksum(base/'model.pt')==get(base/'frozen.json')['sha256']
    nets={}
    for k,states in torch.load(base/'model.pt',map_location='cpu',weights_only=True).items():
        nets[k]=[]
        for st in states:
            m=nn.Sequential(nn.Linear(st['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
            m.load_state_dict(st);nets[k].append(m.eval())
    models=read_models()
    write(dict(q=q,primary='third group, 3 reference, frozen risk policy, focus vs shuffled early weights and focus vs alltime (exploratory same drawing pool); average over 8 and all 8 plus original correct',cost='post-edit mean pen lifts',sources={k:checksum(p/'model.pt') for k,p in dirs.items()}),D/'plan.json')
    old=None
    for tag,generator,folder in [('second',check31,R/'check31/8'),('third',unseen32,R/'recover32/new')]:
        replay.samples=lambda split:generator.samples(split,8)
        d=replay.examples()
        with np.load(folder/'replay.npz') as z:
            ids,n,y,c,p=(z[k] for k in ['ids','n','y','top','prob'])
        assert all(np.array_equal(i,j) for i,j in zip((ids,y,n),d[:3]))
        assert len(np.unique(ids))==10350
        if old is not None:assert not np.intersect1d(ids,old).size
        old=ids
        idx=n.cumsum()-n+np.minimum(n,3)-1
        def choice():
            x=np.where(c[idx,0,0]!=y,p[idx,0,0],-p[idx,0,0]).reshape(-1,9)
            return 1+x[:,1:].argmax(1)
        common=choice()
        comp=R/('check31/8/decisions.npz' if tag=='second' else 'recover32/new.npz')
        with np.load(comp) as z:assert np.array_equal(common,z['hard']) and np.array_equal(z['ids'],ids[::9])
        for arm,path in dirs.items():
            out=D/(tag+'_'+arm+'.npz')
            if out.exists():continue
            assert checksum(path/'model.pt')==get(path/'frozen.json')['sha256']
            c[:,0],p[:,0]=replay.run(d,path,True)
            save=dict(ids=ids[::9],y=y[::9],n=n[::9],common=common,own=choice())
            block=prepare((ids,n,y,c,p),models)
            for k in ['3','2','5']:
                r,s=estimate(block,nets[k])
                for rule in ['risk','two','confidence','fixed']:
                    if rule=='fixed':
                        j=r.fixed(int(k));h=r.top[j,0]==r.y;t=j-r.start+1
                    else:
                        w,threshold=q[arm][k][rule]
                        h,t=outcomes(r,s,rule,w,threshold)
                    save[k+'_'+rule+'_h']=h.reshape(-1,9)
                    save[k+'_'+rule+'_t']=t.reshape(-1,9).astype('int16')
            if tag=='second':
                with np.load((path.parent if arm=='repeat' else path)/'decisions.npz') as z:
                    assert np.array_equal(z['ids'],save['ids'])
                    for k in ['3','2','5']:
                        for rule in ['risk','two','confidence']:
                            for condition,j in [('clean',0),('random',1),('targeted',common)]:
                                for suffix,label in [('h','hit'),('t','t')]:
                                    value=save[k+'_'+rule+'_'+suffix][np.arange(len(common)),j]
                                    assert np.array_equal(value,z[f'{arm}_{k}_{rule}_{condition}_{label}']), (arm,k,rule,condition,label)
            tmp=out.with_suffix('.part.npz')
            np.savez_compressed(tmp,**save);tmp.replace(out)
            h=save['3_risk_h'];print(time.ctime(),tag,arm,'avg8',h[:,1:].mean(),'all9',h.all(1).mean(),flush=True)
        del d
    write({p.name:checksum(p) for p in D.glob('*.npz')},D/'verified.json')
if __name__=='__main__':main()