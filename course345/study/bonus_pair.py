"""Paired ablation of nine vs smaller models, and a two-step target sensitivity test."""
import csv,json,joblib,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from study.bonus_a import targets,out
from study.policy import Stream,BUDGETS
from study.results import interval

def two_step(r):
    mask,_,_=targets(r)
    i=np.flatnonzero(mask)
    end=np.repeat(r.last,r.n)
    j=np.minimum(i+2,end[i])
    assert np.all((j-i>=1)&(j-i<=2))
    c=(r.pred==np.repeat(r.y,r.n)).astype('f')
    return (c[j]-c[i])/(j-i)

def main():
    r=Stream('train','oof')
    mask=targets(r)[0]
    reg=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=24,learning_rate=.09,
        l2_regularization=10,min_samples_leaf=200,random_state=42,early_stopping=False)
    reg.fit(r.features()[mask],two_step(r))
    joblib.dump(reg,out/'two.joblib')
    del r
    rows=list(csv.DictReader((out/'ablation.csv').open()))
    qs={(r['model'],int(r['k'])):float(r['threshold']) for r in rows}
    v=Stream('val','gray',reg)
    for k in BUDGETS:qs['two',k]=v.match('value',k)
    scores=[];comp=[];all_diff={}
    for seed,tag in [(42,'gray'),(73,'repeat'),(91,'gray91')]:
        t=Stream('test',tag);x=t.features()
        ref={}
        for name,cols in [('all',range(9)),('time_conf',[0,1]),('current',range(4)),('error',range(9)),('confidence',[1]),('two',range(9))]:
            t.value=joblib.load(out/(name+'.joblib')).predict(x[:,cols])
            for k in BUDGETS:
                at=t.stop('value',k,qs[name,k])
                hit=(t.pred[at]==t.y).astype(float);cost=t.t[at].astype(float)
                if name=='all':ref[k]=(hit,cost)
                scores.append(dict(seed=seed,model=name,k=k,threshold=qs[name,k],accuracy=hit.mean(),cost=cost.mean()))
                if name=='all':continue
                delta=np.stack([ref[k][0]-hit,ref[k][1]-cost])
                all_diff.setdefault((name,k),[]).append(delta)
                comp.append(pack(seed,name,k,delta))
        print('done',seed,flush=True)
    for (name,k),a in all_diff.items():comp.append(pack('mean',name,k,np.mean(a,axis=0)))
    for name,items in [('pair_scores',scores),('pair_effects',comp)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def pack(seed,name,k,d):
    row=dict(seed=seed,all_minus=name,k=k)
    for key,z in zip(('accuracy','cost'),d):
        row.update({key+'_'+p:v for p,v in interval(z).items()})
    return row
if __name__=='__main__':main()
