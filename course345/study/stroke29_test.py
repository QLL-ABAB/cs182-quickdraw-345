"""Structural tests for packed strokes, prefix isolation, ablations and policy."""
import numpy as np
import torch
from study.stroke29 import Drawings,StrokeTiny
from study.wait29 import features
from study.fast_eval import Replay

def main():
    torch.set_num_threads(1)
    torch.manual_seed(81)
    a=np.array([[1,2],[2,3],[5,4],[7,2]],np.uint8)
    b=np.array([[2,0],[4,8]],np.uint8)
    c=np.array([[7,7],[1,3],[0,2]],np.uint8)
    def drawing(items):
        return Drawings(None,'cpu',dict(ids=np.arange(len(items)),y=np.arange(len(items)),
            n=np.array(list(map(len,items))),xy=np.concatenate([s for item in items for s in item]),
            sizes=np.array([len(s) for item in items for s in item])))
    d=drawing([[a,b,c],[b,a],[a,b],[a,b,c+100],[c,a,b],[a,b,c]])
    r=np.arange(6)
    batch=d.make(r,np.array([2,2,2,2,3,3]))
    pt,counts,stroke,xy,owner,rank,_,_=batch
    assert len(pt)==counts.sum() and len(xy)==14
    for i in range(len(xy)):
        pts=pt[stroke==i]
        assert pts[0,:2].abs().sum()==0 and pts[-1,3]==1 and pts[:,3].sum()==1
    assert torch.allclose(pt[stroke==0,:2],torch.tensor([[0.,0.],[.25,.25],[.75,.25],[.5,-.5]]))
    print('passed packed relative steps and pen-up')
    for drop in ('none','location','shape','order'):
        net=StrokeTiny(drop).eval()
        y=net(*batch)
        one=net(*d.make(r[:1],np.array([2])))
        assert torch.allclose(y[0],one[0],atol=1e-5)
        assert torch.allclose(y[0],y[2],atol=1e-5) and torch.allclose(y[0],y[3],atol=1e-5)
        if drop=='order':
            assert torch.allclose(y[0],y[1],atol=1e-5)
            assert torch.allclose(y[4],y[5],atol=1e-5)
        ix={'shape':0,'location':3,'order':None}.get(drop)
        if ix is not None:
            changed=list(batch);changed[ix]=torch.randn_like(batch[ix])
            assert torch.equal(y,net(*changed))
        y.square().mean().backward()
        for name,part in [('location',net.where),('order',net.when),('shape',net.rnn)]:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in part.parameters())==(name!=drop)
        print('passed batch, prefix, gradients',drop)
    rng=np.random.default_rng(42)
    c=rng.integers(345,size=(9,2,5));p=rng.random((9,2,5))
    f,_=features(np.array([5,4]),c,p)
    z,_=features(np.array([2]),c[5:7],p[5:7])
    assert np.array_equal(f[5:7],z)
    print('passed wait features isolated from future and other drawings')
if __name__=='__main__':main()
