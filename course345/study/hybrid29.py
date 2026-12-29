"""Independent 345-class hybrid inspired by Sketch-R2CNN (arxiv:1811.08170).

This is a lightweight alternative, not the published architecture or weights.
One unidirectional GRU predicts ink intensity; an explicit two-plane raster
retains both geometry and learned salience. Only visible points enter the model.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study.fast_train import Data, log, validate
from study.fast_eval import BUDGETS, RULES, predict, write
from study.seq_fast import point_features


def paint(f, keep, scores):
    """Draw each valid within-pen segment, including isolated pen taps.

    Linear splatting onto four neighbors allows the classification gradient to
    reach both endpoints' GRU scores even with non-integer point coordinates.
    """
    b, p = keep.shape
    xy = 15.5 + 13.5 * f[..., :2]
    delta = 13.5 * f[..., 2:4]  # already zeroed at each pen-down
    length = delta.abs().amax(-1).ceil().clamp_min(1)
    j = torch.arange(28, device=f.device)
    active = (j < length[..., None]) & keep[..., None]
    u = (j / length[..., None]).clamp_max(1)
    q = xy.unsqueeze(2) - u.unsqueeze(-1) * delta.unsqueeze(2)
    base = q.floor()
    dx, dy = (q - base).unbind(-1)
    near = (base[..., 1] * 32 + base[..., 0]).long()
    ix = torch.stack((near, near+1, near+32, near+33), -1).reshape(b, -1)
    ink = torch.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), -1)
    ink = ink * active[..., None]
    old = F.pad(scores[:, :-1], (1, 0))
    a = scores[..., None] + (old-scores)[..., None] * u
    buf = torch.zeros(b, 1024, device=f.device)
    mass = buf.scatter_add(1, ix, ink.reshape(b, -1))
    marked = buf.scatter_add(1, ix, (ink * a[..., None]).reshape(b, -1))
    # Keep salience bounded when several strokes cross.
    coverage = 1 - torch.exp(-2*mass)
    planes = torch.stack((coverage, coverage * marked / mass.clamp_min(1e-5)), 1)
    return planes.view(b, 2, 32, 32)


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(12, 96, batch_first=True)
        self.att = nn.Linear(96, 1)
        layers = []
        cin = 2
        for width in (32, 64, 128, 224):
            for _ in range(2):
                layers += [nn.Conv2d(cin, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU()]
                cin = width
            layers.append(nn.MaxPool2d(2))
        self.cnn = nn.Sequential(*layers, nn.Flatten(), nn.Linear(896,345))
        self.cnn.to(memory_format=torch.channels_last)
        self.uniform = False

    def forward(self, x, lengths):
        with torch.autocast('cuda', enabled=False):
            f, keep = point_features(x.float(), lengths)
            states, _ = self.gru(f)
            gate = self.att(states).squeeze(-1).sigmoid()
            if self.uniform:
                gate = ((gate * keep).sum(1) / lengths)[:,None].expand_as(gate)
            image = paint(f, keep, gate)
        return self.cnn(image.contiguous(memory_format=torch.channels_last))


def sanity(net):
    x = torch.tensor([[[0,0,1],[80,0,1],[31,88,0]],
                      [[0,1,0],[40,50,0],[80,1,1]]], device='cuda', dtype=torch.float32)
    n = torch.tensor([2,3], device=x.device)
    f, keep = point_features(x, n)
    image = paint(f, keep, keep.float())
    assert image[0,0,:,10:22].count_nonzero() == 0  # no bridge between taps
    assert image[0,0].sum() > 0 and image[1,0].sum() > 0
    net.eval()
    net.gru.train()  # cuDNN requires this for the gradient connectivity test.
    logits = net(x,n)
    x2=x.clone()
    x2[0,2] = 999
    torch.testing.assert_close(logits, net(x2,n), atol=1e-5, rtol=1e-5)
    F.cross_entropy(logits, torch.tensor([0,1], device=x.device)).backward()
    grad = net.gru.weight_ih_l0.grad.norm().item()
    assert 0 < grad < math.inf
    net.zero_grad(set_to_none=True)
    log(sanity='pass', gru_grad=grad, parameters=sum(p.numel() for p in net.parameters()))


def train(net, out, args):
    path = out / 'state.pt'
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.025, fused=True)
    start = 0
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['epochs']==args.epochs
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        start=state['epoch']
        del state
    if start >= args.epochs:
        return
    tr, val = Data('train',True), Data('val', True)
    assert len(tr.y)==483000 and len(val.y)==103500
    log(train=len(tr.y), val=len(val.y), epochs=args.epochs, batch=args.batch, seed=42)
    for ep in range(start+1,args.epochs+1):
        t0=time.time()
        net.train()
        torch.manual_seed(42+ep)
        rng=np.random.default_rng(42+ep)
        rows=rng.permutation(len(tr.n))
        n=tr.n[rows]
        t=np.where(rng.random(len(n)) < .4,n,1+(rng.random(len(n))*n).astype(np.int64))
        batches=list(tr.batches(rows,t,args.batch,rng))
        total,losses=0,0.
        for i,j in enumerate(batches):
            frac=(ep-1+i/len(batches))/args.epochs
            mult=.12+.88*frac/.08 if frac<.08 else .015+.985*(1+math.cos(math.pi*(frac-.08)/.92))*.5
            opt.param_groups[0]['lr']=.002*mult
            x=tr.make(rows[j],t[j],True)
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(net(*x),y,label_smoothing=.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            losses+=loss.detach()*len(j)
            total+=len(j)
            if i in (0,49) or (i+1)%300==0 or i+1==len(batches):
                avg=float(losses)/total
                assert np.isfinite(avg)
                log(epoch=ep,step=i+1,steps=len(batches),seen=total,loss=avg,
                    elapsed=round(time.time()-t0,2),MB=torch.cuda.max_memory_allocated()//2**20)
        scores=validate(net,val,args.batch)
        rec=dict(epoch=ep,train_n=total,loss=avg,seconds=time.time()-t0,val_n=10350,**scores)
        log(**rec)
        torch.save(dict(epoch=ep,epochs=args.epochs,net=net.state_dict(),opt=opt.state_dict()),out/'state.tmp')
        os.replace(out/'state.tmp',path)
        with (out/'history.jsonl').open('a') as f:
            f.write(json.dumps(rec)+'\n')


def evaluate(net,out,args):
    net.eval()
    torch.save(net.state_dict(),out/'model.tmp')
    os.replace(out/'model.tmp',out/'model.pt')
    val=predict(net,'val',True,False,32,out,args.batch)
    frozen=[dict(rule=r,k=k,q=val.fit(r,k)) for k in BUDGETS for r in RULES]
    sha=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()
    write(dict(sha256=sha,thresholds=frozen,seed=42,batch=args.batch,epochs=args.epochs),out/'frozen.json')
    # Paired perturbation of the learned intensity map on validation only.
    # No refitting. This is not a comparison to a separately trained model.
    vd=Data('val',True)
    normal=validate(net,vd,args.batch,300)
    net.uniform=True
    alt=validate(net,vd,args.batch,300)
    net.uniform=False
    write(dict(validation_n=len(val.n),normal=normal,constant_gate=alt),out/'intervention.json')
    test=predict(net,'test',True,False,32,out,args.batch)
    curves=[dict(k=k,**test.measure(test.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**s,**test.measure(test.stop(s['rule'],s['q']))) for s in frozen]
    write(dict(name='hybrid29',curves=curves,policies=policies),out/'results.json')
    log(full=curves[-1],k3=curves[2])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=384)
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--work',default='runs/hybrid29')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.manual_seed(42)
    out=Path(args.work)
    out.mkdir(parents=True,exist_ok=True)
    net=Hybrid().cuda()
    sanity(net)
    if not args.check and not (out/'results.json').exists():
        train(net,out,args)
        evaluate(net,out,args)
