"""Paired policy comparison on common and policy-specific candidate edits."""
import numpy as np,json,csv,sys
from study.robust import bootstrap,summarize,choose
from study.prepare import root

def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(folder='paired'):
    out=root/'bonus'/folder
    r=np.load(root/'robust_clean.npz')
    y=r['y'];n=len(y)
    base={k:v[:,0] for k,v in np.load(out/'clean_0.npz').items()}
    cache=np.load(root/'decisions_gray.npz')
    index={str(k):i for i,k in enumerate(cache['ids'])}
    ix=[index[str(k)] for k in r['ids']]
    assert np.array_equal(cache['y'][ix],y)
    audit={}
    for m,v in base.items():
        t0,p0=cache[m+'3'][:,ix]
        audit[m]=dict(t=int((t0!=v[:,0]).sum()),pred=int((p0!=v[:,1]).sum()))
    print('clean changes vs main',audit)
    audit['unseen']={}
    joint=(base['confidence'][:,1]==y)&(base['value'][:,1]==y)
    tied=joint&(base['confidence'][:,0]==base['value'][:,0])&(base['value'][:,0]>1)
    rows=[];comp=[]
    for eps in [8,4]:
        for pos in ['first','critical','last']:
            path=out/f'{pos}_{eps}.npz'
            if not path.exists():continue
            a=dict(np.load(path))
            # The final replay uses cached probabilities for every unchanged prefix.
            for m,v in a.items():
                unseen=base[m][:,0]<=r[pos]
                assert not np.any(v[~unseen,:,0]<=r[pos][~unseen,None])
                if unseen.any():
                    diff=np.abs(v[unseen]-base[m][unseen,None,:])
                    audit['unseen'][f'{pos}_{eps}_{m}']=dict(n=int(unseen.sum()),
                        different_stop_or_class=int(np.any(diff[:,:,:2]!=0,axis=2).sum()),
                        max_prob_diff=float(diff[:,:,2:].max()))
                    assert not diff.any()
            sel={k:choose(v,y,base[k]) for k,v in a.items()}
            assert all(v.shape==(n,12,4) for v in a.values())
            for name in ['clean','random','self','confidence','value','fixed']:
                pair={}
                for m,v in a.items():
                    z=base[m] if name=='clean' else v[:,0] if name=='random' else v[np.arange(n),sel[m if name=='self' else name]]
                    if name=='self':assert np.all((z[:,1]!=y)>=(v[:,0,1]!=y))
                    if pos=='last':assert np.array_equal(z[:,0],base[m][:,0])
                    stats=summarize(z,base[m],y,r[pos])
                    hit=z[:,1]==y
                    fail=(~hit)&(z[:,0]<base[m][:,0])
                    pair[m]=[hit,z[:,0],fail[joint],fail[tied]]
                    row=dict(eps=eps,position=pos,edit=name,policy=m,joint_n=int(joint.sum()),joint_early_n=int(fail[joint].sum()),joint_early=fail[joint].mean())
                    row.update(tied_n=int(tied.sum()),tied_early_n=int(fail[tied].sum()),tied_early=fail[tied].mean())
                    row.update({k:v for k,v in stats.items() if not k.endswith('_ci')})
                    rows.append(row)
                row=dict(eps=eps,position=pos,edit=name)
                for j,key in enumerate(['accuracy','cost','joint_early','tied_early']):
                    delta=pair['value'][j].astype(float)-pair['confidence'][j]
                    lo,hi=bootstrap(delta)
                    row.update({key:delta.mean(),key+'_lo':lo,key+'_hi':hi})
                comp.append(row)
            print(eps,pos,'joint_n',joint.sum(),flush=True)
    if folder=='paired':assert len(comp)==36, 'missing one or more position/strength cells'
    (out/'audit.json').write_text(json.dumps(audit,indent=1))
    dump(out/'paired_c.csv',comp)
    dump(out/'robust_c.csv',rows)
    print('complete' if len(comp)==36 else 'partial',len(rows))
if __name__=='__main__':run(*sys.argv[1:])

