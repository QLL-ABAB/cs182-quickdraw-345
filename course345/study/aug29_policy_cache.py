"""Replay the same eight candidate edits and save decisions, not raw drawings."""
import json, hashlib
import numpy as np
import torch
from study.aug29_report import examples, run, ROOT, ARMS
from study.matched29 import read_models
from study.wait29 import scores, stop, STRESS, K

OUT = ROOT/'policy'

def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.09)
    models = {'two':read_models()['two']}
    qs = json.loads((ROOT/'wait_thresholds.json').read_text())
    old = json.loads((ROOT/'stress.json').read_text())['models']
    d = examples()
    ids,y,n = d[:3]
    assert len(ids)==93150 and len(np.unique(ids))==10350
    assert all((x.reshape(-1,9)==x[::9,None]).all() for x in (ids,y,n))
    with np.load(STRESS) as z:
        assert all(np.array_equal(a,z[k]) for a,k in zip((ids,y,n),('ids','y','n')))
        c,p = z['top'],z['prob']
    idx = n.cumsum()-n+np.minimum(n,3)-1
    def hard(h,prob):
        return 1+np.where(h[idx]!=y,prob[idx],-prob[idx]).reshape(-1,9)[:,1:].argmax(1)
    common = hard(c[:,0,0],p[:,0,0])
    for arm in ('geometry','ink','base'):
        assert arm in ARMS
        path = ROOT/arm
        assert hashlib.sha256((path/'model.pt').read_bytes()).hexdigest()==json.loads((path/'frozen.json').read_text())['sha256']
        c[:,0],p[:,0] = run(d,path,return_top5=True)
        r,s = scores((ids,n,y,c,p),models)
        own = hard(r.top[:,0],r.confidence)
        policies = json.loads((path/'results.json').read_text())['policies']
        saved = dict(ids=ids[::9],y=y[::9],n=n[::9],common=common,own=own)
        for k in K:
            conf = next(x['q'] for x in policies if x['rule']=='confidence' and x['k']==k)
            for key,q in [('confidence',conf),('two',qs[arm][str(k)])]:
                j = stop(r,s[key],q)
                assert np.all((j>=r.start)&(j<=r.end))
                hit = (r.top[j,0]==y).reshape(-1,9)
                t = (j-r.start+1).reshape(-1,9)
                saved[f'{key}{k}_hit'] = hit
                saved[f'{key}{k}_t'] = t.astype('int32')
                saved[f'{key}{k}_pred'] = r.top[j,0].reshape(-1,9)
                saved[f'{key}{k}_q'] = q
                if k==3 and key=='confidence':
                    for kind,a in [('clean',0),('random',1),('own',own),('shared',common)]:
                        m = np.arange(len(hit)),a
                        ref = old[arm][kind]['confidence3']
                        harm = hit[:,0]&~hit[m]&(t[m]<t[:,0])
                        assert hit[m].sum()==ref['correct'] and harm.sum()==ref['wrong_earlier']
                        assert t[m].mean()==ref['mean']
        np.savez_compressed(OUT/(arm+'.npz'),**saved)
        print(arm, 'verified',len(idx),n.sum(),flush=True)

if __name__=='__main__':
    main()
