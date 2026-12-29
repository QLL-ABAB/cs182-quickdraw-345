"""Supplement to frozen-clean thresholds: recalibrate costs under *known* shift.
Use only separate validation drawings to fit thresholds for each condition.
"""
from study.wait29 import torch,nn,json,np,subset,scores,stop,calibrate,paired,write,Path
import hashlib,time
base=Path('runs/stroke29')
work=base/'wait'
def read(key):
    with np.load(base/key/'replay.npz') as z:
        d=tuple(z[k] for k in ('ids','n','y','top','prob'))
    ids,n,y,c,p=d
    assert len(ids)==10350*9 and (ids.reshape(-1,9)==ids[::9,None]).all()
    j=n.cumsum()-n+np.minimum(3,n)-1
    margin=np.where(c[j,0,0]!=y,p[j,0,0],-p[j,0,0]).reshape(-1,9)
    hardest=1+margin[:,1:].argmax(1)
    return {k:subset(d,np.arange(10350)*9+i) for k,i in [('clean',0),('random',1),('targeted',hardest)]}

def read_models():
    h=json.loads((work/'frozen.json').read_text())['sha256']
    models={}
    for key in ('one','two'):
        path=work/(key+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h[key]
        w=torch.load(path,map_location='cpu',weights_only=True)
        net=nn.Sequential(nn.Linear(w['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))
        net.load_state_dict(w)
        models[key]=net.eval()
    return models

def main():
    torch.set_num_threads(2)
    models=read_models()
    val=read('stress_val')
    q={}
    for cond,d in val.items():
        r,s=scores(d,models)
        q[cond]={k:{key:calibrate(r,v,k) for key,v in s.items()} for k in (3,5)}
    write(q,work/'shift_frozen.json')
    test=read('stress')
    assert not np.intersect1d(val['clean'][0],test['clean'][0]).size
    summary={}
    for k in (3,5):
        summary[k]={}
        for cond,d in test.items():
            assert np.array_equal(d[0],test['clean'][0])
            r,s=scores(d,models)
            g={key:stop(r,v,q[cond][k][key]) for key,v in s.items()}
            hits={key:r.top[i,0]==r.y for key,i in g.items()}
            stats={key:r.measure(i) for key,i in g.items()}
            delta=paired(hits['one'],hits['two'])
            stats['two_minus_one']=delta
            stats['extra_strokes']=float(np.mean(g['two']-g['one']))
            summary[k][cond]=stats
            print(k,cond,delta['delta'],stats['extra_strokes'],flush=True)
    write(summary,work/'matched.json')

if __name__=='__main__':
    for _ in range(600):
        if (base/'stress_val/replay.json').exists():break
        time.sleep(3)
    main()
