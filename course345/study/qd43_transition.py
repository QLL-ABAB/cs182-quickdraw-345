"""Modeling the change of evidence between the last strokes. Two initialization regimes."""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = Path(os.getenv("QD43_OUT", "runs/top1_qd43"))
Q = Path("runs/top1_qd42")
EXTRA = ["sx30/base","sx30/tiny","sx30/matched","imagevit30","transfer30",
         "ink32/previous","ink32/latest","ink32/gray","progress36/ce",
         "progress36/capped","progress36/monotone","protect41/correct",
         "protect41/wrong","protect41/rivals"]
REGIMES = ("course", "transfer")
SEEDS = (431, 432, 433)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def parts():
    order = np.random.default_rng(3042).random((345, 300)).argsort(1)
    order += np.arange(345)[:, None] * 300
    return torch.from_numpy(order[:, :200].ravel()), torch.from_numpy(order[:, 200:].ravel())


def read(split):
    with np.load(Q / (split+".npz")) as z:
        data = {k: torch.from_numpy(z[k]) for k in z.files}
    assert set(map(int, data["ids"].numpy())) == set(map(int,json.loads(
        Path("data/processed/split_ids.json").read_text())[split]))
    assert data["evidence"].shape == (103500, 10, 3, 35)
    return data


def extend(d, split):
    n = d["n"].numpy()
    end = n.cumsum()-1
    ix = np.stack([end-np.minimum(n-1, k) for k in range(3)], 1)
    cats = d["cats"].numpy()
    scores = np.empty((len(n), 10, 3, len(EXTRA)), np.float16)
    conf = np.empty((len(n), 3, len(EXTRA)), np.float32)
    margin = np.empty_like(conf)
    paths = {}
    for m, key in enumerate(EXTRA):
        path = Path("runs")/key/(split+".npz")
        with np.load(path) as z:
            for field in ("ids","n","y"):
                assert np.array_equal(z[field],d[field].numpy())
            top, p = z["top"][ix], z["prob"][ix].astype("f")
            assert np.isfinite(p).all()
            conf[:,:,m] = p[:,:,0]
            margin[:,:,m] = p[:,:,0]-p[:,:,1]
            for i in range(0,len(n),4096):
                j = slice(i,i+4096)
                scores[j,:,:,m] = ((top[j,None] == cats[j,:,None,None])*p[j,None]).sum(-1)
        paths[key] = sha(path)
    for k, v in (("evidence",scores),("conf",conf),("margin",margin)):
        d[k] = torch.cat([d[k],torch.from_numpy(v)],-1)
    (D / ("extra_"+split+".json")).write_text(json.dumps(paths,indent=2))


def inputs(d):
    e = d["evidence"].float()
    a,b,c = e.unbind(2)
    conf, margin = d["conf"], d["margin"]
    # Absolute confidence and change in support relative to each model's winner.
    log = torch.log1p(160*e)/5
    u,v,w = log.unbind(2)
    lead = e - conf[:,None]
    # Unsupported candidates are censored by top-5 truncation, not known zeros.
    hit = (e > 0).float()
    win = ((lead >= -.00025) & (e > 0)).float()
    new = win[:,:,0]-win[:,:,1]
    persistence = win[:,:,0]*win[:,:,1]
    has_prev = (d["n"]>1).float()[:,None,None]
    rows = [a,u,b,v,(a-b)*has_prev,(u-v)*has_prev,new,persistence,
            hit[:,:,0],hit[:,:,1],w,v-w,d["history"].sqrt()]
    # Count and dispersion by view family instead of letting repeated runs dominate.
    groups = [[0,4,7,8,12,13,14,18,19,20,26,27,28,29,30,31,32],
              [1,2,3,5,9,10,21,22,23,24,25], [6,11,15,16,17,33,34]]
    if e.size(-1) > 35:
        groups += [[35,36,37], list(range(38,e.size(-1)))]
    for g in groups:
        block = e[:,:,:,g]
        rows += [block.mean(3),block.amax(3),win[:,:,:,g].mean(3)]
    ctx = torch.cat([conf.flatten(1),margin.flatten(1),d["n"].float().log1p()[:,None]],1)
    return torch.cat(rows,2),ctx


class Transition(nn.Module):
    """Separate absolute and relative candidate paths, gated by global certainty."""
    def __init__(self,n,c):
        super().__init__()
        self.project = nn.Linear(n,64)
        self.condition = nn.Linear(c,128)
        self.pool = nn.Sequential(nn.Linear(128,48), nn.SiLU(), nn.Dropout(.14),nn.Linear(48,1))
        self.linear = nn.Linear(64,1,bias=False)
        self.bias = nn.Embedding(345,1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, x, ctx, cats, valid):
        shift, gate = self.condition(ctx).chunk(2,dim=1)
        h = F.silu(self.project(x)+shift[:,None])
        max_h = h.masked_fill(~valid[:,:,None],-1000).amax(1, keepdim=True)
        relative = (h-max_h)*gate[:,None].sigmoid()
        s = self.linear(h) + self.pool(torch.cat((h,relative),2)) + .45*self.bias(cats)
        return s.squeeze(2).masked_fill(~valid,-1000)


def compute(split):
    fit = split=="val"
    if not fit:
        lock = json.loads((D/"lock.json").read_text())
        assert sha(Path(__file__)) == lock["transition_sha"]
        assert all(sha(D/k)==v for k,v in lock["weights"].items())
    d = read(split)
    fit_ids, hold = parts()
    if not fit:
        hold = torch.arange(len(d["ids"]))
    labels = (d["cats"] == d["y"][:,None]) & d["valid"]
    if fit:
        fit_ids = fit_ids[labels[fit_ids].any(1)]
        target = labels.long().argmax(1)
    def correct(s):
        return int((d["cats"][hold,s.argmax(1)] == d["y"][hold]).sum())
    result = {}
    for regime in REGIMES:
        if regime=="transfer":
            extend(d,split)
        x,ctx = inputs(d)
        preds = []
        for seed in SEEDS:
            t = time.monotonic()
            torch.manual_seed(seed)
            model = Transition(x.size(-1),ctx.size(-1))
            file = D / f"{regime}_{seed}.pt"
            def forward(j):
                return model(x[j],ctx[j],d["cats"][j],d["valid"][j])
            if fit:
                opt = torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.035)
                for ep in range(15):
                    if ep in (9,12):
                        opt.param_groups[0]["lr"] *= .3
                    for j in fit_ids[torch.randperm(len(fit_ids))].split(768):
                        loss = F.cross_entropy(forward(j),target[j])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                torch.save(model.state_dict(),file)
            else:
                model.load_state_dict(torch.load(file,weights_only=True))
            model.eval()
            with torch.no_grad():
                s = torch.cat([forward(j).softmax(1) for j in hold.split(1024)])
            print(regime,seed,correct(s),round(time.monotonic()-t,2),flush=True)
            preds.append(s)
        result[regime] = torch.stack(preds).mean(0)
        print(regime,"mean",correct(result[regime]),flush=True)
        del x,ctx
    np.savez(D/("transition_"+split+".npz"),ids=d["ids"][hold],cats=d["cats"][hold],
             **{k:v.numpy() for k,v in result.items()})


if __name__=="__main__":
    torch.set_num_threads(4)
    assert sys.argv[1] in ("val","test")
    compute(sys.argv[1])
