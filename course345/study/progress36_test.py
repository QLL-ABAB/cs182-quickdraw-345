"""CPU tests for loss masking and detached reference, with no use of the accelerator."""
from study.progress36 import torch,pair_penalty,e,checksum,BASE,read,np
y=torch.tensor([0,0,0,0])
a=torch.tensor([[3.,0.],[0.,2.],[4.,0.],[3.,0.]],requires_grad=True)
b=torch.tensor([[0.,1.],[0.,4.],[2.,0.],[0.,5.]],requires_grad=True)
valid=torch.tensor([True,True,True,False])
for key,expected in [('ce',0.),('monotone',.24),('capped',.06)]:
    loss,flips=pair_penalty(a,b,y,valid,key)
    assert abs(loss.item()-expected)<1e-6 and int(flips)==1
    b.grad=None;loss.backward()
    assert a.grad is None and not b.grad[-1].any()
    if key=='capped':assert b.grad[0,0]<0 and not b.grad[1:].any()
assert checksum(e.SRC)==e.SHA and checksum(BASE/'model.pt')==read(BASE/'frozen.json')['sha256']
net=e.Raster();net.load_state_dict(torch.load(BASE/'model.pt',weights_only=True,map_location='cpu'))
net.eval()
tr=e.Data('train',False,128)
assert len(tr.ids)==483000
rows=np.arange(5);t=tr.n[rows]
ix=tr.first[rows]+t-1
x=torch.from_numpy(tr.data[np.column_stack([ix-(t>1),ix])][...,0]).float()/255.
x=torch.cat((x[:,:1],x[:,1:]),0)
with torch.inference_mode():
    out=net(x);assert out.shape==(10,345)
    assert torch.allclose(out,net.net(((1-x-net.mean)/net.sd).contiguous(memory_format=torch.channels_last)),atol=1e-5)
print('passed three losses, mask, frozen image source, visible pairs, evaluation parity')
