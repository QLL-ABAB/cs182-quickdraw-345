"""128 x 128 visible-prefix raster DeiT-Tiny. Paired with image ResNet using its schedule and renderer."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from study import transfer30 as engine, sx30
from study.fast_eval import write

D=Path('runs/imagevit30')
class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        m=sx30.model('tiny')
        meta=sx30.transfer(m,'tiny')
        w=sx30.source('tiny')['model']
        self.cls,self.layers,self.norm=m.cls,m.layers,m.norm
        self.patch=nn.Conv2d(3,192,16,16)
        self.patch.load_state_dict({k:w['patch_embed.proj.'+k] for k in ['weight','bias']})
        p=w['pos_embed'][:,1:].transpose(1,2).reshape(1,192,14,14)
        self.pos=nn.Parameter(F.interpolate(p,(8,8),mode='bicubic',align_corners=False).flatten(2).transpose(1,2).contiguous())
        self.fc=nn.Linear(192,345)
        assert len(self.layers)==12 and self.pos.shape==(1,64,192)
        write(dict(source=meta['source'],sha256=meta['sha256'],retained='12 blocks, cls+position, norm, patch embedding, interpolated patch positions 14x14 to 8x8',new='345-class output',parameters=sum(p.numel() for p in self.parameters())),D/'init.json')
    def forward(self,x):
        t=self.patch(x).flatten(2).transpose(1,2)
        z=torch.cat((self.cls.expand(len(x),-1,-1),t+self.pos),1)
        for layer in self.layers:z=layer(z,None)
        return self.fc(self.norm(z[:,0]))
class Image(engine.Raster):
    def __init__(self):
        nn.Module.__init__(self)
        self.net=PatchModel()
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('sd',torch.tensor([.229,.224,.225]).view(1,3,1,1))

if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    if not (D/'results.json').exists():
        engine.D,engine.SHA,engine.Raster=D,sx30.SHA['tiny'],Image
        engine.main(batch=448)