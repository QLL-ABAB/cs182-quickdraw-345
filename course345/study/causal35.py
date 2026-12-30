"""Verify that hidden labels and removing future observations cannot change any available input."""
from study import vote35 as v,amp35 as a
import torch,numpy as np
from study.fast_eval import write
torch.set_num_threads(2)
def sample(raw):
    rng=np.random.default_rng(35009);q=rng.choice(len(raw[0]),2200,replace=False)
    d=v.s.subset(raw,q);n=d[1]
    new_n=1+(rng.random(len(n))*n).astype(int)
    idx=np.arange(new_n.sum())+np.repeat(n.cumsum()-n-(new_n.cumsum()-new_n),new_n)
    alt=(d[0],new_n,(d[2]+13)%345,d[3][idx],d[4][idx])
    return d,alt,idx
def mv():
    cfg=v.read(v.BASE/'frozen.json')
    net=v.s.Rank(25)
    net.load_state_dict(torch.load(v.BASE/'model.pt',map_location='cpu',weights_only=True)['net'])
    net.eval()
    d,alt,i=sample(v.s.load('val',list(map(v.Path,cfg['models']))))
    x=v.pack(d,net);z=v.pack(alt,net)
    diffs={}
    for key in v.ARMS:
        delta=float((v.design(x,key)[i]-v.design(z,key)).abs().max())
        assert delta<2e-5
        diffs[key]=delta
    assert np.array_equal(x[1].top[i],z[1].top)
    return dict(n=len(i),truncated=int((alt[1]<d[1]).sum()),max_input_error=diffs)
def two():
    d,alt,i=sample(a.clean('val'));x=a.make(d);z=a.make(alt)
    assert torch.equal(x[1][i],z[1])
    for k in a.ARMS:assert np.array_equal(x[2][k][i],z[2][k])
    return dict(n=len(i),truncated=int((alt[1]<d[1]).sum()),max_input_error=0.)
for fn,folder in [(two,a.D),(mv,v.D)]:
    record=fn();print(fn.__name__,record,flush=True);write(record,folder/'causal.json')
