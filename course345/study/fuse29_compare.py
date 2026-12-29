"""Compare fixed-weight, full 345-way score mixtures against the sparse control."""
import argparse
from pathlib import Path
import json
import numpy as np

from study.fuse29 import Data, paired


def compare(data, tag, work, sparse):
    selected=json.loads((work/tag/'frozen.json').read_text())
    measured=json.loads((work/tag/'results.json').read_text())
    assert selected['weights']==sparse['weights'][tag]
    with np.load(work/tag/'test.npz') as z:
        for key in ('ids','n','y'):
            assert np.array_equal(z[key],getattr(data,key))
        pred=z['top'][:,0]
        conf=z['prob'][:,0]
    old,oldconf,cert=data.predict(selected['weights'],True)
    base,baseconf,_=data.predict([1.,0.,0.])
    out={}
    for r in measured['curves']+measured['policies']:
        k=str(r['k'])
        fixed=data.fixed(r['k'])
        if 'q' in r:
            ix=data.stop(conf,r['q'])
            sparse_ix=data.stop(oldconf,sparse['thresholds'][tag][k])
            base_ix=data.stop(baseconf,sparse['thresholds']['transformer'][k])
            key='confidence'+k
        else:
            ix=sparse_ix=base_ix=fixed
            key=k
        hit=pred[ix]==data.y
        sparse_hit=old[sparse_ix]==data.y
        base_hit=base[base_ix]==data.y
        assert r['correct']==int(hit.sum())
        out[key]=dict(**r,vs_transformer=paired(hit,base_hit),
                      vs_truncated=paired(hit,sparse_hit),
                      vs_own_fixed=paired(hit,pred[fixed]==data.y),
                      n_different_class=int((pred[ix]!=old[sparse_ix]).sum()),
                      n_different_stop=int((ix!=sparse_ix).sum()),
                      sparse_mean=float((sparse_ix-data.start+1).mean()),
                      sparse_acc=float(sparse_hit.mean()))
    return dict(values=out,n_prefixes=len(pred),n_changed=int((pred!=old).sum()),
                n_changed_on_certified_prefix=int(((pred!=old)&cert).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('long50/runs'))
    p.add_argument('--sparse',type=Path,default=Path('fuse29'))
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args()
    work=args.out or args.source/'fuse29_full'
    sparse=json.loads((args.sparse/'frozen.json').read_text())
    control=json.loads((args.sparse/'results.json').read_text())
    data=Data(args.source,'test')
    result={}
    for tag in ('tr','trv'):
        result[tag]=compare(data,tag,work,sparse)
        for key,v in result[tag]['values'].items():
            assert v['sparse_acc']==control[tag][key]['acc']
        for key in ('3','full','confidence3'):
            print(tag,key,result[tag]['values'][key])
    (work/'compare.json').write_text(json.dumps(result,indent=2,allow_nan=False))
