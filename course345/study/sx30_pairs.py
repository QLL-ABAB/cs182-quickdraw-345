"""Prospective per-drawing comparisons on cached decisions, no model selection."""
import argparse,json,time
from pathlib import Path
import numpy as np
from study.fast_eval import Replay,write
from study.long_compare import paired

ROOT=Path('runs/sx30')
REFS={'scratch_tiny':Path('runs/stroke29/mixed'),
      'coordinate50':Path('long50/runs/transformer'),
      'trv50':Path('long50/runs/fuse29_full/trv'),
      'trv66':Path('runs/aug29_fusion/geometry')}

def replay(root):
    with np.load(root/'test.npz') as f:
        ids=f['ids']
        r=Replay(f['n'],f['y'],f['top'],f['prob'])
    assert len(ids)==103500 and len(np.unique(ids))==103500
    out={}
    for k in (1,2,3,4,5,7,'full'):
        j=r.fixed(k)
        out[str(k)]=r.top[j,0]==r.y
    return ids,r.n,r.y,out

def verify(root):
    ids,n,y,out=replay(root)
    results={}
    for key,p in REFS.items():
        if not (p/'test.npz').exists():continue
        ids0,n0,y0,ref=replay(p)
        assert np.array_equal(ids0,ids) and np.array_equal(n0,n) and np.array_equal(y0,y)
        results[key]={k:paired(ref[k],out[k]) for k in ref}
    assert 'scratch_tiny' in results
    if root.name=='base' and (ROOT/'tiny/results.json').exists():
        ids0,n0,y0,ref=replay(ROOT/'tiny')
        assert np.array_equal(ids0,ids) and np.array_equal(n0,n) and np.array_equal(y0,y)
        results['tiny']={k:paired(ref[k],out[k]) for k in ref}
    v=np.load(root/'val.npz')
    assert not np.intersect1d(v['ids'],ids).size
    r=Replay(v['n'],v['y'],v['top'],v['prob'])
    for q in json.loads((root/'frozen.json').read_text())['thresholds']:
        assert q['q']==r.fit(q['rule'],q['k'])
    write(results,root/'audit.json')
    print(root.name,results['scratch_tiny']['full'],results['scratch_tiny']['3'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',type=int,default=0)
    args=parser.parse_args()
    until=time.monotonic()+args.watch
    while True:
        for arm in ('tiny','base'):
            work=ROOT/arm
            if (work/'results.json').exists() and not (work/'audit.json').exists():verify(work)
        if all((ROOT/a/'audit.json').exists() for a in ('tiny','base')):break
        if time.monotonic()>=until:break
        time.sleep(12)
