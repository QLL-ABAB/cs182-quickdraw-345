"""Regression check for observation boundaries; changing labels and truncating
the unseen suffix must leave prefix predictions and stopping scores intact."""
from study.align34 import np,torch,views,subset,build,load,score,inputs,ARMS,Path,write,D
torch.set_num_threads(2)
v=views('val')
rng=np.random.default_rng(3434)
i=rng.choice(len(v[1]),2048,replace=False)
d=subset(v,i);n=d[1]
cut=1+(rng.random(len(n))*n).astype(int)
idx=np.arange(cut.sum())+np.repeat(n.cumsum()-n-(cut.cumsum()-cut),cut)
partial=(d[0],cut,(d[2]+17)%345,d[3][idx],d[4][idx])
r,x,y,_=build(d);r2,x2,y2,_=build(partial)
assert torch.equal(x[idx],x2) and np.array_equal(y[idx],y2)
result={'drawings':len(n),'truncated':int((cut<n).sum()),'prefixes':len(idx),'max_error':{}}
for off in (0,1000,2000):
    for arm in ARMS:
        m,nets,_=load((Path('runs/stability34')/(arm+str(off)+'.pt')) if off else D/(arm+'.pt'))
        def both(z):return np.array(score(inputs(z,arm),m,nets))
        a=both(x)[:,idx];b=both(x2)
        delta=float(np.abs(a-b).max())
        assert delta<1e-5
        result['max_error'][arm+str(off)]=delta
write(result,D/'causality.json')
print(result)
