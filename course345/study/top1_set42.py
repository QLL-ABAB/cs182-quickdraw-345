"""A second full-sketch ranker: pooled candidate context and class-conditioned geometry.

Use top1_qd42.py fit first. Run this file with fit before either test command.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import top1_qd42 as q

OUT = q.OUT
ARMS = ("set", "geometry")
SEEDS = (120, 231, 342)


def describe(split):
    features, ids = [], []
    for c in range(345):
        with np.load(Path("fastdata") / split / f"{c:03}.npz") as z:
            n, size, xy = z["n"].astype(int), z["sizes"].astype(int), z["xy"].astype("f")
            ids.append(z["ids"])
        last = n.cumsum() - 1
        first = last + 1 - n
        end = size.cumsum() - 1
        start = end + 1 - size
        delta = xy - np.roll(xy, 1, 0)
        delta[start] = 0
        length = np.add.reduceat(np.linalg.norm(delta, axis=1), start)
        length_sum = np.add.reduceat(length, first)
        span = np.linalg.norm(xy[end] - xy[start], axis=1)
        extent = np.maximum.reduceat(xy, start[first]) - np.minimum.reduceat(xy, start[first])
        total = np.add.reduceat(size, first)
        ratio = span / (length + 1)
        features.append(np.column_stack([
            n, total, total / n, size[first], size[last], size[last] / total,
            (extent[:, 0] + 3) / (extent[:, 1] + 3), length_sum,
            length[last], length[last] / (length_sum + 1), ratio[first], ratio[last],
            np.add.reduceat((length < 6).astype(int), first),
            np.add.reduceat((ratio > .9).astype(int), first),
            np.add.reduceat(((ratio < .15) & (length > 6)).astype(int), first),
            np.maximum.reduceat(length, first) / (length_sum + 1),
            xy[start[first]] / 255, xy[end[last]] / 255,
        ]))
    return np.concatenate(ids), np.vstack(features)


def geometry(split, d):
    """20 univariate log likelihood ratios. Quantiles and frequencies from train only."""
    if split == "val":
        ids, tr = describe("train")
        expected = json.loads(Path("data/processed/split_ids.json").read_text())["train"]
        assert set(map(int, ids)) == set(map(int, expected)) and len(ids) == 483000
        assert np.isfinite(tr).all()
        edges = np.quantile(tr, np.arange(1, 16) / 16., axis=0).T
        tables = []
        for f, bins in enumerate(edges):
            index = np.searchsorted(bins, tr[:, f])
            hist = np.bincount(index + 16 * (np.arange(len(tr)) // 1400),
                               minlength=345*16).reshape(345, 16)
            tables.append(np.log((hist + 3) / (hist.mean(0) + 3)).clip(-3, 3))
        np.savez(OUT / "geometry.npz", edges=edges, tables=tables)
    ids, x = describe(split)
    assert np.array_equal(ids, d["ids"].numpy()) and np.isfinite(x).all()
    with np.load(OUT / "geometry.npz") as z:
        cats = d["cats"].numpy()
        likelihood = [tab[cats, np.searchsorted(edge, x[:, f])[:, None]]
                      for f, (edge, tab) in enumerate(zip(z["edges"], z["tables"]))]
    return torch.tensor(np.stack(likelihood, 2), dtype=torch.float32)


class SetRank(nn.Module):
    """Candidate representation, then symmetric pooling and relative comparison."""
    def __init__(self, width, context):
        super().__init__()
        self.local = nn.Linear(width, 64)
        self.ctx = nn.Linear(context, 64, bias=False)
        self.score = nn.Sequential(nn.Linear(128, 40), nn.SiLU(), nn.Dropout(.1),
                                   nn.Linear(40, 1))
        self.bias = nn.Embedding(345, 1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, x, ctx, valid, cats):
        h = F.silu(self.local(x) + self.ctx(ctx)[:, None])
        center = h.masked_fill(~valid[:, :, None], -100).amax(1, keepdim=True)
        a = self.score(torch.cat((h, h - center), 2)) + self.bias(cats) * .35
        return a.squeeze(-1).masked_fill(~valid, -100.)


def inputs(d, g):
    p = d["evidence"].float()
    a, b, c = p.unbind(2)
    support = ((p > 0) & (p >= d["conf"][:, None] - .00025)).float()
    blocks = [a, b, torch.log1p(p * 100).flatten(2) / 4.6, support.flatten(2),
              a - b, b - c, d["history"], d["history"].sqrt()]
    if g is not None:
        blocks.append(g)
    ctx = torch.cat((d["conf"].flatten(1), d["margin"].flatten(1),
                     torch.log1p(d["n"].float())[:, None]), 1)
    return torch.cat(blocks, 2), ctx


@torch.no_grad()
def original(d, rows):
    preds = []
    for arm in ("pair", "history"):
        x, ctx = q.features(d, arm)
        model = q.Ranker(x.size(-1), ctx.size(-1)).eval()
        for seed in q.SEEDS:
            model.load_state_dict(torch.load(OUT / f"{arm}_{seed}.pt", weights_only=True))
            preds.append(torch.cat([model(x[j], ctx[j], d["valid"][j]).softmax(1)
                                    for j in rows.split(1024)]))
        del x, ctx
    return torch.stack(preds).mean(0)


def run(fit):
    q.verify()
    split = "val" if fit else "test"
    cfg_path = OUT / "set_frozen.json"
    if not fit:
        cfg = json.loads(cfg_path.read_text())
        assert cfg["script"] == q.sha(Path(__file__))
        assert all(q.sha(OUT / k) == v for k, v in cfg["sha"].items())
    d = q.tensors(split)
    if fit:
        tr, rows = map(torch.from_numpy, q.part())
        match = (d["cats"] == d["y"][:, None]) & d["valid"]
        tr = tr[match[tr].any(1)]
        target = match.long().argmax(1)
    else:
        rows = torch.arange(len(d["y"]))
    scores = {"temporal": original(d, rows)}
    geom = geometry(split, d)
    for arm in ARMS:
        x, ctx = inputs(d, geom if arm == "geometry" else None)
        preds = []
        for seed in SEEDS:
            tick = time.time()
            torch.manual_seed(seed)
            net = SetRank(x.size(-1), ctx.size(-1))
            path = OUT / f"set42_{arm}_{seed}.pt"
            def logits(j):
                return net(x[j], ctx[j], d["valid"][j], d["cats"][j])
            if fit:
                opt = torch.optim.AdamW(net.parameters(), lr=.0035, weight_decay=.025)
                for epoch in range(13):
                    if epoch in (8, 11):
                        opt.param_groups[0]["lr"] *= .3
                    for j in tr[torch.randperm(len(tr))].split(768):
                        loss = F.cross_entropy(logits(j), target[j])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                torch.save(net.state_dict(), path)
            else:
                net.load_state_dict(torch.load(path, weights_only=True))
            net.eval()
            with torch.no_grad():
                preds.append(torch.cat([logits(j).softmax(1) for j in rows.split(1024)]))
            print(arm, seed, q.accuracy(d, preds[-1], rows), round(time.time()-tick, 2), flush=True)
        scores[arm] = torch.stack(preds).mean(0)
        del x, ctx
    scores["set_avg"] = (scores["set"] + scores["geometry"]) / 2
    scores["all_avg"] = (scores["set_avg"] + scores["temporal"]) / 2
    scores["with_geometry"] = (scores["geometry"] + scores["temporal"]) / 2
    counts = {k: q.accuracy(d, v, rows) for k, v in scores.items()}
    if fit:
        choice = max(counts, key=counts.get)
        tracked = [*OUT.glob("set42*.pt"), OUT / "geometry.npz", OUT / "frozen.json"]
        q.dump("set_frozen.json", dict(selected=choice, hold_counts=counts, hold=len(rows),
                                      script=q.sha(Path(__file__)), seeds=SEEDS,
                                      sha={p.name: q.sha(p) for p in tracked}))
        print("locked", choice, counts)
        return
    choice = cfg["selected"]
    s = scores[choice]
    top = d["cats"].gather(1, s.argsort(dim=1, descending=True, stable=True)[:, :5]).numpy()
    y, ids = d["y"].numpy(), d["ids"].numpy()
    hit = top[:, 0] == y
    out = dict(selected=choice, n=len(rows), counts=counts, correct=int(hit.sum()),
               top5=int((top == y[:, None]).any(1).sum()), paired={})
    for path, field in ((q.PURE / "decisions.npz", "baseline"),
                        (Path("runs/mean30/test.npz"), "top")):
        with np.load(path) as z:
            assert np.array_equal(ids, z["ids"]) and np.array_equal(y, z["y"])
            ref = z[field] if field == "baseline" else z["top"][z["n"].cumsum()-1, 0]
            diff = hit.astype(int) - (ref == y)
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(y))
            out["paired"][path.parent.name] = dict(old=int((ref == y).sum()),
                gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                delta_pp=100*diff.mean(), ci95_pp=[100*(diff.mean()-half), 100*(diff.mean()+half)])
    out["by_strokes"] = {}
    for lo, hi in [(1, 1), (2, 3), (4, 6), (7, 1000)]:
        mask = ((d["n"] >= lo) & (d["n"] <= hi)).numpy()
        out["by_strokes"][str(lo)] = dict(n=int(mask.sum()), correct=int(hit[mask].sum()),
                                           mean30=int((ref[mask] == y[mask]).sum()))
    np.savez(OUT / "set_predictions.npz", ids=ids, y=y, top=top, cats=d["cats"].numpy(),
             scores=s.numpy(), valid=d["valid"].numpy())
    q.dump("set_results.json", out)
    print(out)


if __name__ == "__main__":
    assert sys.argv[1] in ("fit", "test")
    torch.set_num_threads(4)
    run(sys.argv[1] == "fit")
