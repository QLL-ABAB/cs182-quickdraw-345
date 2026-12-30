"""Matched full-drawing adaptation. Preserve crossings by applying one smooth field per drawing."""
from pathlib import Path
import hashlib, json, math, os, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study.fast_train import Data
from study.seq_fast import PointClassifier, point_features

D = Path(os.getenv("QD43_OUT", "runs/top1_qd43"))
SRC = Path("runs/drift32/tr50_scratch/tr_static3x")
BATCH = 384
ARMS = ("rotation", "field")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def warp(x, length, gen):
    # Same coordinate => same displacement across pen lifts. No class-dependent changes.
    u = (x[:, :, :2] - 128) / 128
    r = torch.rand(len(x), 13, device=x.device, generator=gen) * 2 - 1
    a = r[:, None]
    xx, yy = u.split(1, -1)
    dx = 9*a[:,:,0:1]*xx + 6*a[:,:,1:2]*yy + 4*a[:,:,2:3]*torch.sin(3*yy+a[:,:,3:4])
    dy = 9*a[:,:,4:5]*yy + 6*a[:,:,5:6]*xx + 4*a[:,:,6:7]*torch.sin(3*xx+a[:,:,7:8])
    delta = torch.cat((dx, dy), 2)
    delta += 2.5 * a[:,:,8:10] * torch.sin(2.5*(xx+yy) + a[:,:,10:12])
    use = (r[:, 12] < .5)[:, None] & (torch.arange(x.size(1), device=x.device) < length[:, None])
    return torch.cat([x[:, :, :2]+delta.clamp(-14, 14)*use[:, :, None], x[:, :, 2:]], 2)


class Ending(PointClassifier):
    def __init__(self):
        super().__init__("transformer")
        self.end_read = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 345, bias=False))
        nn.init.zeros_(self.end_read[-1].weight)

    def forward(self, x, length):
        f, valid = point_features(x, length)
        h = self.embed(f)
        phase = torch.arange(h.size(1), device=h.device)[:, None] * self.inv
        h = h + torch.cat((phase.sin(), phase.cos()), 1).to(h.dtype)
        for block in self.blocks:
            h = block(h, valid)
        h = self.norm(h)
        mean = h.masked_fill(~valid[..., None], 0).sum(1, dtype=torch.float32) / length[:, None]
        peak = h.masked_fill(~valid[..., None], -torch.inf).amax(1)
        last = h[torch.arange(len(x), device=h.device), length-1]
        base = self.head(torch.cat([last, mean.to(h.dtype), peak], 1))
        recent = valid & (f[:, :, -1] == 1)
        end = h.masked_fill(~recent[..., None], 0).sum(1, dtype=torch.float32) / recent.sum(1, keepdim=True)
        return base + self.end_read(torch.cat([end, end - mean], 1))


def pause(i, delay=.045):
    torch.cuda.synchronize()
    if i % 60 == 0:
        while torch.cuda.mem_get_info()[0] < 8*1024**3:
            time.sleep(15)
    time.sleep(delay)


@torch.no_grad()
def predict(net, data, path):
    net.eval()
    rows = np.arange(len(data.n))
    out = np.empty((len(rows), 345), dtype=np.float32)
    for i, j in enumerate(data.batches(rows, data.n, BATCH)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(*data.make(rows[j], data.n[j]))
        out[j] = z.float().softmax(1).cpu().numpy()
        pause(i, .017)
    assert np.isfinite(out).all()
    np.savez(path, ids=data.ids, n=data.n, y=data.y, prob=out.astype("f2"))
    return int((out.argmax(1) == data.y).sum())


def model():
    net = Ending()
    src = SRC/"model.pt"
    assert sha(src) == json.loads((SRC/"frozen.json").read_text())["sha256"]
    missing, extra = net.load_state_dict(torch.load(src, map_location="cpu", weights_only=True), strict=False)
    assert not extra and all(k.startswith("end_read.") for k in missing)
    return net.cuda()


def train(arm, tr, va):
    torch.manual_seed(430)
    net = model()
    opt = torch.optim.AdamW([{"params":[p for k,p in net.named_parameters() if not k.startswith("end_read.")]},
                             {"params":net.end_read.parameters()}], weight_decay=.02, fused=True)
    start = time.monotonic()
    records = []
    for ep in range(2):
        net.train()
        rng = np.random.default_rng(4300+ep)
        torch.manual_seed(4300+ep)
        gen = torch.Generator(device="cuda").manual_seed(34300+ep)
        rows = rng.permutation(len(tr.n))
        batches = list(tr.batches(rows, tr.n[rows], BATCH, rng))
        for i,j in enumerate(batches):
            ids = rows[j]
            x, length = tr.make(ids, tr.n[ids], True)
            if arm == "field":
                x = warp(x, length, gen)
            q = (ep + (i+1)/len(batches))/2
            lr = 8e-6 + 5e-5*(1+math.cos(math.pi*q))/2
            for group, scale in zip(opt.param_groups, (1, 7)):
                group["lr"] = scale*lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x, length)
                loss = F.cross_entropy(pred, torch.as_tensor(tr.y[ids], device="cuda"), label_smoothing=.015)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            pause(i)
            if i % 250 == 0:
                print(arm, ep+1, i, len(batches), round(float(loss), 4), round(time.monotonic()-start, 1),
                      "MiB", torch.cuda.max_memory_reserved()//2**20, flush=True)
        records.append(dict(epoch=ep+1, n=len(rows), order=hashlib.sha256(rows.tobytes()).hexdigest()))
    torch.save(net.state_dict(), D/(arm+".pt"))
    count = predict(net, va, D/(arm+"_val.npz"))
    result = dict(val=count, records=records, source=sha(SRC/"model.pt"), weights=sha(D/(arm+".pt")),
                  seconds=time.monotonic()-start, max_mib=torch.cuda.max_memory_reserved()//2**20)
    (D/(arm+".json")).write_text(json.dumps(result, indent=2))
    print(arm, result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.055)
    if torch.cuda.mem_get_info()[0] < 12*1024**3:
        raise RuntimeError("Reserve 12 GiB before starting")
    if sys.argv[1] == "fit":
        tr, va = Data("train", True), Data("val", True)
        assert len(tr.n) == 483000 and len(va.n) == 103500 and not np.intersect1d(tr.ids, va.ids).size
        for arm in ARMS:
            if not (D/(arm+".json")).exists():
                train(arm, tr, va)
    elif sys.argv[1] == "test":
        assert (D/"lock.json").exists()
        te = Data("test", True)
        for arm in ARMS:
            net = model()
            file = D/(arm+".pt")
            assert sha(file) == json.loads((D/(arm+".json")).read_text())["weights"]
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            print(arm, predict(net, te, D/(arm+"_test.npz")), flush=True)
