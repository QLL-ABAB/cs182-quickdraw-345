"""Prefix-only regression test: remove unseen strokes, relabel examples, and compare."""
from study.switch36 import *
torch.set_num_threads(2)
v=m.clean('val');rng=np.random.default_rng(3609)
w=subset(v,rng.choice(len(v[0]),3072,replace=False))
n=w[1];cut=1+(rng.random(len(n))*n).astype(int)
idx=np.arange(cut.sum())+np.repeat(n.cumsum()-n-(cut.cumsum()-cut),cut)
partial=(w[0],cut,(w[2]+10)%345,w[3][idx],w[4][idx])
r,x,l,ids,z=build(w);r2,x2,l2,ids2,z2=build(partial)
assert torch.equal(x[idx],x2) and torch.equal(z[idx],z2)
for k in l:assert np.array_equal(l[k][idx],l2[k])
result=dict(n=len(n),truncated=int((cut<n).sum()),prefixes=len(idx),errors={})
states=torch.load(D/'model.pt',weights_only=True,map_location='cpu')
with torch.inference_mode():
    for key,group in states.items():
        err=0.
        for st in group:
            net=model(x.size(1));net.load_state_dict(st);net.eval()
            err=max(err,float((net(x)[idx]-net(x2)).abs().max()))
        assert err<1e-5
        result['errors'][key]=err
write(result,D/'causal.json')
print(result)
