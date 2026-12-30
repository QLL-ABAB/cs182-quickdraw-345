"""Post hoc reporting only, never used by training or validation. Run after results freeze."""
import numpy as np
import json
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'outputs'
dest=base/'qd55'
with np.load(base/'af52_audit_1231/Base_combined_replay_test.npz') as q, np.load(dest/'fusion_base/trace.npz') as z, np.load(base/'fixed_confidence/primary_traces.npz') as r:
    for k in ['ids','y']:
        assert np.array_equal(q[k],z[k]) and np.array_equal(r[k],z[k])
    truth=z['y'];assert len(truth)==103500
    def gap(hit,ref):
        w,l=int((hit&~ref).sum()),int((ref&~hit).sum())
        d=100*(hit.astype(float)-ref)
        half=1.96*d.std(ddof=1)/np.sqrt(len(d))
        return dict(n=len(d),correct=int(hit.sum()),ref=int(ref.sum()),won=w,lost=l,delta_pp=d.mean(),ci=[d.mean()-half,d.mean()+half])
    cur=z['score_mlp'][:,0]==truth;ref=q['combined_1400_4901'][:,0]==truth
    assert cur.sum()==88519 and ref.sum()==91199
    results={'external':gap(cur,ref),'base':gap(cur,z['base'][:,0]==truth),'previous':gap(cur,z['previous'][:,0]==truth)}
    n=r['n']
    for a,b in [(1,1),(2,3),(4,6),(7,9999)]:
        m=(n>=a)&(n<=b)
        results[str(a)+'-'+str(b)]=gap(cur[m],ref[m])
    results['external_wins_in_our_top5']=int((ref&~cur&(z['score_mlp']==truth[:,None]).any(1)).sum())
    results['external_wins_in_our_top2']=int((ref&~cur&(z['score_mlp'][:,:2]==truth[:,None]).any(1)).sum())
    print(results)
    (dest/'external_comparison.json').write_text(json.dumps(results,indent=2))
