"""Independent NumPy verification of cached hybrid29 predictions and stop rules."""
import json
from pathlib import Path
import time
import argparse
import hashlib
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'outputs'/'hybrid29'


def references(split):
    ids,counts=[],[]
    for i in range(345):
        with np.load(ROOT.parent/split/f'{i:03d}.npz') as data:
            ids.append(data['ids'])
            counts.append(data['n'])
    return np.concatenate(ids),np.concatenate(counts)


def check(row, stops, starts, labels, top):
    result=top[stops] == labels[:,None]
    assert row['total']==len(labels)==103500
    assert row['correct']==int(result[:,0].sum())
    assert abs(row['acc']-result[:,0].mean())<1e-9
    assert abs(row['top5']-result.any(1).mean())<1e-9
    assert abs(row['mean']-(stops-starts+1).mean())<1e-9
    return result[:,0]


def main():
    for line in (ROOT/'sha256.txt').read_text().splitlines():
        sha,name=line.split()
        assert sha==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    frozen=json.loads((ROOT/'frozen.json').read_text())
    report=json.loads((ROOT/'results.json').read_text())
    seen=set()
    nrows={}
    for split in ('val','test'):
        with np.load(ROOT/(split+'.npz')) as z:
            ids,n,y,top,p=[z[k] for k in ('ids','n','y','top','prob')]
        assert len(set(ids))==len(ids)==103500 and not seen.intersection(ids)
        seen.update(ids)
        expected,counts=references(split)
        np.testing.assert_array_equal(ids,expected)
        np.testing.assert_array_equal(n,counts)
        np.testing.assert_array_equal(y,np.repeat(np.arange(345),300))
        assert p.shape==top.shape==(n.sum(),5)
        assert top.min()>=0 and top.max()<345 and (np.diff(np.sort(top,axis=1),axis=1)>0).all()
        assert np.isfinite(p).all() and (np.diff(p,axis=1)<=0).all() and p.min()>=0
        nrows[split]=len(top)
    assert len(report['curves'])==16 and len(report['policies'])==len(frozen['thresholds'])==10
    end=n.cumsum()-1
    start=end+1-n
    fixed={}
    for row in report['curves']:
        k=row['k']
        idx=end if k=='full' else np.minimum(start+k-1,end)
        fixed[k]=check(row,idx,start,y,top)
    pairs=[]
    for row,q in zip(report['policies'],frozen['thresholds']):
        assert all(row[k]==q[k] for k in ('rule','q','k'))
        score=p[:,0] if q['rule']=='confidence' else p[:,0]-p[:,1]
        idx=end.copy()
        for j in range(int(n.max())-1,-1,-1):
            eligible=np.flatnonzero(n>j)
            take=eligible[score[start[eligible]+j]>=q['q']]
            idx[take]=start[take]+j
        new=check(row,idx,start,y,top)
        old=fixed[q['k']]
        diff=new.astype(float)-old
        half_width=1.96*diff.std(ddof=1)/len(diff)**.5
        pairs.append(dict(k=q['k'],rule=q['rule'],gained=int((~old & new).sum()),
                          lost=int((old & ~new).sum()),delta_pp=float(diff.mean()*100),
                          lo_pp=float((diff.mean()-half_width)*100),hi_pp=float((diff.mean()+half_width)*100)))
    result=dict(verified=True,prefixes=nrows,policies_vs_fixed=pairs)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',type=int,default=0)
    args=parser.parse_args()
    deadline=time.monotonic()+args.watch
    while time.monotonic()<deadline and not all((ROOT/name).exists() for name in ('sha256.txt','test.npz','val.npz')):
        time.sleep(20)
    main()
