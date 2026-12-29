"""Check local copy of raw caches and compare independent CPU online run."""
from study.policy import Stream,root
import numpy as np
from study.freeze import verify,sha
import json

def check():
    frozen=verify()
    for path,key in json.loads((root/'matched_frozen.json').read_text()).items():
        if sha(root/'match'/path)!=key:raise ValueError(path)
    v=Stream('test','gray')
    with np.load(root/'robust_clean.npz') as z:
        lookup={str(id):i for i,id in enumerate(v.ids)}
        rows=np.array([lookup[k] for k in z['ids']])
    independent=json.loads((root/'online.json').read_text())
    if sha(root/'pilot.gz')!=independent['cohort']:raise ValueError('cohort')
    checks={}
    for mode,ref in independent['scores'].items():
        if mode in ['stable','confidence']:
            ix=v.stop(mode,3,frozen['thresholds']['gray']['3'][mode])[rows]
        else:
            ix=v.fixed('full' if mode=='full' else int(mode))[rows]
        y=v.y[rows]
        cached=dict(acc=int((v.pred[ix]==y).sum()),mean=int(v.t[ix].sum()),
                    top5=int((v.top[ix]==y[:,None]).any(1).sum()))
        online={k:round(r*len(y)) for k,r in ref.items()}
        diff={k:online[k]-cached[k] for k in cached}
        checks[mode]=dict(n=len(y),cached=cached,online=online,difference=diff)
        print(mode,diff)
    (root/'online_check.json').write_text(json.dumps(checks,indent=1))

if __name__=='__main__':check()

