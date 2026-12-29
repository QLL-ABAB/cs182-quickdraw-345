"""Post-hoc ablation on frozen sketch predictions. Run from course345."""
import json, csv, joblib, sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from study.policy import Stream,BUDGETS
from study.results import interval
from study.prepare import root
from study.freeze import sha
import numpy as np

out=root/'bonus'
def targets(o):
    c=(o.pred==np.repeat(o.y,o.n)).astype('f')
    ok=np.ones(len(c),bool)
    ok[o.last]=False
    return ok,(np.roll(c,-1)-c)[ok],1-c[ok]

def ablations():
    out.mkdir(exist_ok=True)
    v=Stream('val','gray')
    t=Stream('test','gray')
    r=Stream('train','oof')
    mask,gain,wrong=targets(r)
    X=r.features()[mask]
    del r
    frozen=json.loads((root/'frozen.json').read_text())
    assert sha(root/'value.joblib')==frozen['weights']['value.joblib']
    ref=joblib.load(root/'value.joblib')
    models=[('original',list(range(9))),('time_conf',[0,1]),('current',list(range(4))),
            ('error',list(range(9))),('confidence',[1]),('all',list(range(9)))]
    vf,tf=v.features(),t.features()
    keep,y,_=targets(t)
    rows=[];diag=[];bases={};cache=np.load(root/'decisions_gray.npz')
    assert np.array_equal(cache['ids'],t.ids)
    for name,cols in models:
        if name=='original':reg=ref
        else:
            reg=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=24,learning_rate=.09,
                l2_regularization=10,min_samples_leaf=200,random_state=42,early_stopping=False)
            reg.fit(X[:,cols],wrong if name=='error' else gain)
            joblib.dump(reg,out/(name+'.joblib'))
        v.value=reg.predict(vf[:,cols])
        t.value=reg.predict(tf[:,cols])
        if name=='original':
            z=t.value[keep]
            for a,b in zip([float('-inf'),0,.05,.1,.15,.2,.3],[0,.05,.1,.15,.2,.3,float('inf')]):
                ix=(z>=a)&(z<b)
                if ix.any():
                    diag.append(dict(low=str(a),high=str(b),n=int(ix.sum()),score=z[ix].mean(),gain=float(y[ix].mean()),fix=float((y[ix]==1).mean()),harm=float((y[ix]==-1).mean())))
            (out/'value_bins.json').write_text(json.dumps(diag,indent=2))
        for k in BUDGETS:
            q=frozen['thresholds']['gray'][str(k)]['value'] if name=='original' else v.match('value',k)
            idx=t.stop('value',k,q)
            hit=(t.pred[idx]==t.y).astype(float)
            cost=t.t[idx].astype(float)
            if name=='original':
                a,b=cache['value'+str(k)]
                assert np.array_equal(a,cost) and np.array_equal(b,t.pred[idx])
                bases[k]=(hit,cost)
            elif name=='all':bases['new'+str(k)]=(hit,cost)
            row=dict(model=name,k=k,threshold=q,val_cost=float(v.t[v.stop('value',k,q)].mean()),acc=hit.mean(),cost=cost.mean())
            for lab,d in [('acc',bases[k][0]-hit),('cost',bases[k][1]-cost)]:
                row.update({'original_minus_'+lab+'_'+p:w for p,w in interval(d).items()})
            rows.append(row)
            if k==3:print(name,k,row,flush=True)
        with (out/'ablation.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('done',sklearn.__version__)
if __name__=='__main__':ablations()
