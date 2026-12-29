"""Independent checks on additions. Requires follow-up tables and paired predictions."""
import csv, json
import numpy as np
from study.prepare import root
from study.bonus_page import rows

out=root/'bonus'
def audit():
    bins=json.loads((out/'value_bins.json').read_text())
    assert sum(b['n'] for b in bins)==408102
    assert np.all(np.diff([b['gain'] for b in bins])>0)
    for b in bins:assert abs(b['gain']-(b['fix']-b['harm']))<1e-7
    a=rows('pair_scores');effects=rows('pair_effects')
    assert len(a)==90 and len(effects)==100
    for r in effects:
        for metric in ('accuracy','cost'):
            def avg(name):
                return np.mean([float(z[metric]) for z in a if z['model']==name and r['k']==z['k'] and r['seed'] in ('mean',z['seed'])])
            assert abs(avg('all')-avg(r['all_minus'])-float(r[metric+'_delta']))<1e-10
    cap=rows('cap3')
    assert len(cap)==6 and all(int(z['max'])<=3 for z in cap)
    assert len(rows('paired/paired_c'))==36
    c=rows('paired/robust_c')
    assert len(c)==108
    ref=np.load(root/'robust_clean.npz');y=ref['y'];n=len(y)
    clean={m:q[:,0] for m,q in np.load(out/'paired/clean_0.npz').items()}
    joint=(clean['value'][:,1]==y)&(clean['confidence'][:,1]==y)
    tied=joint&(clean['value'][:,0]==clean['confidence'][:,0])&(clean['value'][:,0]>1)
    assert joint.sum()==5669 and tied.sum()==3226
    for pos in ['first','last','critical']:
        for eps in [4,8]:
            mat=dict(np.load(out/f'paired/{pos}_{eps}.npz'))
            chosen={}
            for m,v in mat.items():
                assert v.shape==(10350,12,4) and np.isfinite(v).all()
                assert np.all(v[:,:,0]<=ref['n'][:,None]) and v[:,:,0].min()>=1
                assert np.all(v[clean[m][:,0]<=ref[pos]]==clean[m][clean[m][:,0]<=ref[pos],None,:])
                bad=v[:,:,1]!=y[:,None];early=bad&(v[:,:,0]<clean[m][:,0,None])
                rank=2*early+bad
                chosen[m]=np.argmin(np.where(rank==rank.max(1,keepdims=True),v[:,:,3],np.inf),axis=1)
            for z in c:
                if z['position']!=pos or int(z['eps'])!=eps:continue
                m=z['policy'];b=clean[m];v=mat[m];key=z['edit']
                if key=='clean':u=b
                elif key=='random':u=v[:,0]
                else:u=v[np.arange(n),chosen[m if key=='self' else key]]
                wrong=(u[:,1]!=y)&(u[:,0]<b[:,0])
                assert int(z['joint_early_n'])==wrong[joint].sum()
                assert int(z['tied_early_n'])==wrong[tied].sum()
                assert abs(float(z['avg'])-np.mean(u[:,0],dtype=float))<1e-10
                assert abs(float(z['acc'])-(u[:,1]==y).mean())<1e-10
                if pos=='last':assert np.array_equal(u[:,0],b[:,0])
    print('OK: 90 seed rows, 100 paired effects, 6 hard-cap rows, 108 perturbation rows and all unchanged prefix decisions.')
if __name__=='__main__':audit()
