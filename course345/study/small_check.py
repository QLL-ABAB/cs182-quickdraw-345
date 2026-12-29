"""Same hardware, same inputs, paired 32px validation comparison to seed 42."""
import argparse
import torch
import numpy as np
from study.small_long import build,weights,Raster,TAGS,folder
from study.long_compare import paired,write

@torch.inference_mode()
def compare(tag,epoch):
    nets=[]
    for ep in (16,epoch):
        net=build(32)
        net.load_state_dict(torch.load(weights(tag,32,ep),map_location='cpu',weights_only=True))
        nets.append(net.eval())
    d=Raster('val',32,[tag])
    out={}
    for name,t in [('k3',np.minimum(d.n,3)),('full',d.n)]:
        idx=d.first+t-1
        hits=[]
        for j in range(0,len(t),768):
            x=d.make(idx[j:j+768],tag)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                hits.append(torch.stack([net(x).float().argmax(1) for net in nets]))
        p=torch.cat(hits,dim=1).cpu().numpy()==d.y[None,:]
        out[name]=paired(p[0],p[1])
    print(tag,epoch,out,flush=True)
    write(out,folder(tag,32)/f'pairs{epoch}.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('epoch',type=int)
    a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    for t in TAGS:
        if weights(t,32,a.epoch).exists():compare(t,a.epoch)

