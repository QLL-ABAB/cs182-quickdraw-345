"""Do the distilled scores help the frozen two-view waiting policy? CPU replay."""
import json,time
import numpy as np
import torch
from study.kd30 import OUT,REF,write,log,paired
from study.aug29_wait import combined
from study.wait29 import scores,calibrate,subset,stop,K
from study.matched29 import read_models

def main():
    torch.set_num_threads(2)
    order=np.random.default_rng(42).random((345,300)).argsort(1)+np.arange(345)[:,None]*300
    rows=order[:,200:].ravel()
    models={'two':read_models()['two']}
    paths={'base':REF,'kd':OUT}
    q={}
    for name,p in paths.items():
        d=subset(combined(p,'val'),rows)
        if name=='base':ids=d[0]
        assert np.array_equal(d[0],ids) and len(ids)==34500
        r,s=scores(d,models)
        q[name]={k:calibrate(r,s['two'],k) for k in K}
    assert q['base'][3]==json.loads((REF.parent/'wait_thresholds.json').read_text())['base']['3']
    write(q,OUT/'wait_thresholds.json')
    report={};target={}
    for name,p in paths.items():
        d=combined(p,'test')
        if name=='base':test_ids=d[0]
        assert np.array_equal(d[0],test_ids) and not np.intersect1d(ids,d[0]).size
        r,s=scores(d,models)
        for k in K:
            j=stop(r,s['two'],q[name][k])
            hit=r.top[j,0]==r.y
            if name=='base':
                report[k]={'base':r.measure(j)}
                old=json.loads((REF.parent/'wait.json').read_text())['base'][str(k)]
                assert report[k]['base']['correct']==old['correct'] and report[k]['base']['mean']==old['mean']
                target[k]=hit
            else:
                report[k].update(kd=r.measure(j),paired=paired(target[k],hit))
    write(report,OUT/'wait.json')
    log(wait3=report[3])

if __name__=='__main__':
    for _ in range(1440):
        if (OUT/'manifest.json').exists():break
        time.sleep(10)
    main()
