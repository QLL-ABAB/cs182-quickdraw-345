"""CPU checks for ViT transfer and isolation of unobserved strokes."""
import numpy as np
import torch
import torch.nn.functional as F
from study.sx30 import source,model,transfer,ROOT,Drawings,write

@torch.no_grad()
def check(arm):
    torch.manual_seed(31)
    model0=model(arm).eval()
    info=transfer(model0,arm)
    sd=source(arm)
    if arm=='tiny':sd=sd['model']
    w=model0.cls.shape[-1]
    tokens=torch.randn(2,12,w)
    h=torch.cat((model0.cls.expand(2,-1,-1),tokens),1)
    # Independently run the encoder in PyTorch's stock pre-norm layers,
    # without using the custom scaled-dot-product attention implementation.
    x=h.clone()
    mask=torch.ones((2,1,1,13),dtype=torch.bool)
    for i,b in enumerate(model0.layers):
        standard=torch.nn.TransformerEncoderLayer(w,w//64,4*w,dropout=0.,activation='gelu',
                                                   batch_first=True,norm_first=True,layer_norm_eps=1e-6).eval()
        prefix=f'blocks.{i}.' if arm=='tiny' else f'encoder.layers.encoder_layer_{i}.'
        mapping={'norm1.':('norm1.','ln_1.'),'norm2.':('norm2.','ln_2.'),
                 'self_attn.in_proj_':('attn.qkv.','self_attention.in_proj_'),
                 'self_attn.out_proj.':('attn.proj.','self_attention.out_proj.'),
                 'linear1.':('mlp.fc1.','mlp.linear_1.'),'linear2.':('mlp.fc2.','mlp.linear_2.')}
        standard.load_state_dict({k+s:sd[prefix+v[int(arm=='base')]+s]
                                  for k,v in mapping.items() for s in ('weight','bias')})
        h=b(h,mask)
        x=standard(x)
    key='norm.' if arm=='tiny' else 'encoder.ln.'
    expected=F.layer_norm(x[:,0],(w,),sd[key+'weight'],sd[key+'bias'],eps=1e-6)
    actual=model0.norm(h[:,0])
    gap=(expected-actual).abs().max().item()
    torch.testing.assert_close(expected,actual,atol=5e-4,rtol=1e-3)
    # Same visible points, but change both the size and coordinates of
    # completely hidden strokes. The logits at each visible prefix must match.
    def data(suffix):
        xy=np.array([[7,8],[11,12],[9,25],[33,4],[29,19]]+suffix,np.uint8)
        return Drawings(None,device='cpu',arrays=dict(ids=np.array([1]),y=np.array([0]),xy=xy,
            sizes=np.array([3,2,len(suffix)]),n=np.array([3])))
    d0=data([[1,2],[1,5]]); d1=data([[245,1],[11,12],[99,12],[0,254]])
    rows=np.array([0,0]);t=np.array([1,2])
    y0=model0(*d0.make(rows,t))
    y1=model0(*d1.make(rows,t))
    assert torch.equal(y0,y1)
    single=model0(*d0.make(rows[:1],t[:1]))
    torch.testing.assert_close(single,y0[:1],atol=1e-4,rtol=1e-3)
    return dict(loaded=info['loaded'],reference_max_abs=gap,suffix_max_abs=(y0-y1).abs().max().item(),
                padding_max_abs=(single-y0[:1]).abs().max().item())

if __name__=='__main__':
    torch.set_num_threads(2)
    results={a:check(a) for a in ['tiny','base']}
    write(results,ROOT/'checks.json')
    print(results)
