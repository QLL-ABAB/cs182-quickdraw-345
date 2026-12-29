"""Repeat 16-epoch inference on the same device as the extended small CNN runs."""
import sys
import json
import numpy as np
import torch
from study.small_long import build, folder, weights, Raster, TAGS
from study.long_compare import paired, write


@torch.inference_mode()
def compare(epoch):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.08)
    data = Raster('test', 32, TAGS)
    assert len(data.y) == 103500
    tags = [*TAGS, 'ensemble']
    old = {t: np.empty(data.n.sum(), np.int16) for t in tags}
    nets = {}
    for t in TAGS:
        net = build(32)
        net.load_state_dict(torch.load(weights(t,32,16),map_location='cpu',weights_only=True))
        nets[t] = net.eval()
    for i in range(0, int(data.n.sum()), 384):
        ix = np.arange(i, min(i+384, data.n.sum()))
        x = data.make(ix, 'order')
        gray = x[:,0:1].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = {t: nets[t](x if t=='order' else gray).float().softmax(1) for t in TAGS}
        pred['ensemble'] = torch.stack(list(pred.values())).mean(0)
        for t in tags:
            old[t][ix] = pred[t].topk(5).indices[:,0].cpu().numpy()
    for t in tags:
        path = folder(t, 32)
        with np.load(path/f'test{epoch}.npz') as z:
            assert all(np.array_equal(z[k],getattr(data,k)) for k in ('ids','n','y'))
            new = z['top'][:,0]
        res = json.loads((path/f'results{epoch}.json').read_text())
        out = {}
        for k, steps, j in (('full',data.n,-1), ('k3',np.minimum(3,data.n),2)):
            idx = data.first+steps-1
            a, b = old[t][idx]==data.y, new[idx]==data.y
            assert b.sum() == res['curves'][j]['correct']
            out[k] = paired(a,b)
        write(out, path/f'results_paired{epoch}.json')
        print(t, out, flush=True)


if __name__ == '__main__':
    compare(int(sys.argv[1]))
