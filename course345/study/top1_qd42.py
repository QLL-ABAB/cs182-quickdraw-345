"""Full drawing recognition using cached, course-trained prefix predictions.

Run from the server project root. Separate cache, fit and locked evaluation.
All features are per drawing. No test batch priors, IDs or class names as inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


OUT = Path(os.environ.get("QD42_OUT", "runs/top1_qd42"))
PURE = Path("runs/expert31/purejoint30")
MODELS = json.loads((PURE / "frozen.json").read_text())["paths"]
assert len(MODELS) == 18 and all("sx30" not in x and "transfer30" not in x for x in MODELS)
MODELS += ["runs/drift32/" + name for name in (
    "tr50_scratch/tr_base", "tr50_scratch/tr_static3x", "tr50_scratch/tr_online_combo",
    "vision/r18_base", "vision/r18_smooth", "vision/r18_combo",
    "vit/vit_base", "vit/vit_combo", "gru_scratch/gru_base",
    "gru_scratch/gru_smooth", "gru_scratch/gru_combo", "smooth_geo", "combo",
)]
MODELS += ["runs/aug29/base", "runs/aug29/ink", "runs/hybrid29", "runs/stroke29/tiny"]
K = 10
SEEDS = (42, 73, 91)
ARMS = ("final", "pair", "history")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, obj):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def part():
    order = np.random.default_rng(3042).random((345, 300)).argsort(1)
    order += 300 * np.arange(345)[:, None]
    return order[:, :200].ravel(), order[:, 200:].ravel()


def prepare(split):
    """Compare IDs and labels for every input. Pool model evidence per prefix."""
    if split == "test":
        verify()
    indices = json.loads(Path("data/processed/split_ids.json").read_text())
    expected = set(map(int, indices[split]))
    assert len(expected) == 103500 and not expected.intersection(map(int, indices["train"]))
    assert not set(map(int, indices["val"])).intersection(map(int, indices["test"]))
    sources = {}
    for m, name in enumerate(MODELS):
        path = Path(name) / (split + ".npz")
        with np.load(path) as z:
            if m == 0:
                ids, y, n = z["ids"], z["y"].astype("int64"), z["n"].astype("int64")
                assert set(map(int, ids)) == expected and len(ids) == len(expected)
                assert np.array_equal(y, np.repeat(np.arange(345), 300))
                end = n.cumsum() - 1
                rows = np.stack([end - np.minimum(i, n - 1) for i in range(3)], 1)
                # Truncated evidence for each candidate. Earlier aggregate excludes the last two.
                shape = (len(ids), 3, len(MODELS), 5)
                c = np.empty(shape, np.int16)
                p = np.empty(shape, np.float32)
                pooled = np.zeros((n.sum(), 345), dtype=np.float32)
                r = np.arange(len(pooled))[:, None]
            for key, ref in (("ids", ids), ("y", y), ("n", n)):
                assert np.array_equal(z[key], ref), (path, key)
            a, b = z["top"], z["prob"].astype("f")
            assert a.shape == b.shape == (n.sum(), 5) and np.isfinite(b).all()
            assert a.min() >= 0 and a.max() < 345 and b.min() >= 0 and b.max() <= 1.001
            c[:, :, m], p[:, :, m] = a[rows], b[rows]
            pooled[r, a] += b / len(MODELS)
            print(name, round((a[end, 0] == y).mean(), 5), flush=True)
        sources[name] = sha(path)
    # Candidates always come from the final drawing, independent of the ablation.
    final = pooled[end]
    candidates = (-final).argsort(axis=1, kind="stable")[:, :K]
    a = np.arange(len(y))[:, None]
    valid = final[a, candidates] > 0
    assert valid[:, 0].all()
    repeated = np.repeat(candidates, n, axis=0)
    values = pooled[r, repeated]
    first = end - n + 1
    offset = np.repeat(end, n) - np.arange(len(values))
    past = values * (offset[:, None] >= 2)
    history = np.stack([np.maximum.reduceat(past, first, axis=0),
                        np.add.reduceat(past, first, axis=0) / np.maximum(n[:, None] - 2, 1),
                        values[first], values[rows[:, 2]], values[rows[:, 1]]], 2).astype("f")
    del pooled, past, repeated
    # Avoid a dense [drawings, members, 345] cube.
    evidence = np.empty((len(y), K, 3, len(MODELS)), np.float32)
    for i in range(0, len(y), 1024):
        sl = slice(i, i + 1024)
        match = c[sl, None] == candidates[sl, :, None, None, None]
        evidence[sl] = (match * p[sl, None]).sum(-1)
    np.savez(OUT / (split + ".npz"), ids=ids, y=y, n=n, cats=candidates, valid=valid,
             evidence=evidence.astype("float16"), history=history, conf=p[:, :, :, 0],
             margin=p[:, :, :, 0]-p[:, :, :, 1])
    dump(split + "_sources.json", sources)
    print("prepared", split, len(ids), flush=True)


def tensors(split):
    with np.load(OUT / (split + ".npz")) as z:
        return {k: torch.from_numpy(z[k]) for k in z.files}


def features(d, arm):
    depth = dict(final=1, pair=2, history=3)[arm]
    e = d["evidence"][:, :, :depth].float()
    top = d["conf"][:, :depth]
    margin = d["margin"][:, :depth]
    # Soft scores, support, top votes and confidence of each contributor.
    votes = ((e > 0) & (e >= top[:, None] - .00025)).float()
    x = [e, torch.log1p(100 * e) / 4.6, votes]
    blocks = [v.flatten(2) for v in x]
    ctx = [torch.log1p(d["n"].float())[:, None], top.flatten(1), margin.flatten(1)]
    if depth >= 2:
        delta = e[:, :, 0] - e[:, :, 1]
        blocks.extend([delta, delta.abs()])
    if depth == 3:
        h = d["history"]
        blocks.extend([h, torch.log1p(h * 100) / 4.6, h - e[:, :, 0].mean(2, keepdim=True)])
    return torch.cat(blocks, 2), torch.cat(ctx, 1)


class Ranker(nn.Module):
    """Context modulates shared candidate scores without using class identity."""
    def __init__(self, width, context):
        super().__init__()
        self.local = nn.Linear(width, 80)
        self.context = nn.Linear(context, 80, bias=False)
        self.score = nn.Sequential(nn.SiLU(), nn.Dropout(.12), nn.Linear(80, 32),
                                   nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, ctx, valid):
        h = self.local(x) + self.context(ctx)[:, None]
        return self.score(h).squeeze(2).masked_fill(~valid, -100.)


def accuracy(d, scores, rows):
    win = scores.argmax(1)
    return int((d["cats"][rows, win] == d["y"][rows]).sum())


def train():
    d = tensors("val")
    fit, hold = map(torch.from_numpy, part())
    hits = (d["cats"] == d["y"][:, None]) & d["valid"]
    train_rows = fit[hits[fit].any(1)]
    target = hits.long().argmax(1)
    metrics = {"fit": len(fit), "fit_covered": len(train_rows), "hold": len(hold),
               "mean": int((d["cats"][hold, 0] == d["y"][hold]).sum())}
    predictions = {}
    for arm in ARMS:
        x, ctx = features(d, arm)
        per_seed = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = Ranker(x.size(-1), ctx.size(-1))
            opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02)
            start = time.time()
            for epoch in range(14):
                if epoch in (9, 12):
                    opt.param_groups[0]["lr"] *= .25
                model.train()
                for j in train_rows[torch.randperm(len(train_rows))].split(768):
                    logits = model(x[j], ctx[j], d["valid"][j])
                    loss = F.cross_entropy(logits, target[j])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                s = torch.cat([model(x[j], ctx[j], d["valid"][j]).softmax(1)
                               for j in hold.split(1024)])
            print(arm, seed, accuracy(d, s, hold), round(time.time()-start, 1), flush=True)
            torch.save(model.state_dict(), OUT / f"{arm}_{seed}.pt")
            per_seed.append(s)
        predictions[arm] = torch.stack(per_seed).mean(0)
        metrics[arm] = accuracy(d, predictions[arm], hold)
        del x, ctx
    predictions["blend"] = (predictions["history"] + predictions["pair"]) / 2
    metrics["blend"] = accuracy(d, predictions["blend"], hold)
    choice = max(predictions, key=metrics.get)
    dump("frozen.json", dict(selected=choice, val_counts=metrics, models=MODELS, seeds=SEEDS,
                             script=sha(Path(__file__)), split_seed=3042,
                             weights={f.name: sha(f) for f in OUT.glob("*.pt")}))
    print("locked", choice, metrics, flush=True)


def verify():
    config = json.loads((OUT / "frozen.json").read_text())
    assert config["models"] == MODELS and config["script"] == sha(Path(__file__))
    assert all(sha(OUT / k) == v for k, v in config["weights"].items())
    return config


@torch.no_grad()
def evaluate():
    cfg = verify()
    d = tensors("test")
    scores = {"mean": d["evidence"][:, :, 0].float().mean(2)}
    for arm in ARMS:
        x, ctx = features(d, arm)
        model = Ranker(x.size(-1), ctx.size(-1)).eval()
        votes = []
        for seed in SEEDS:
            model.load_state_dict(torch.load(OUT / f"{arm}_{seed}.pt", weights_only=True))
            votes.append(torch.cat([model(x[j], ctx[j], d["valid"][j]).softmax(1)
                                    for j in torch.arange(len(x)).split(1024)]))
        scores[arm] = torch.stack(votes).mean(0)
        del x, ctx
    scores["blend"] = (scores["pair"] + scores["history"]) / 2
    y = d["y"].numpy()
    out = {"selected": cfg["selected"], "n": len(y), "metrics": {}, "paired": {}}
    chosen = scores[cfg["selected"]]
    for key, s in scores.items():
        top = d["cats"].gather(1, s.argsort(dim=1, descending=True, stable=True)[:, :5]).numpy()
        out["metrics"][key] = dict(correct=int((top[:, 0] == y).sum()),
                                   top5=int((top == y[:, None]).any(1).sum()))
    pred = d["cats"].gather(1, chosen.argmax(1, keepdim=True)).numpy()[:, 0]
    for name, path, field in (("mean30", "runs/mean30/test.npz", "top"),
                              ("purejoint30", PURE / "decisions.npz", "baseline")):
        with np.load(path) as z:
            assert np.array_equal(z["ids"], d["ids"].numpy()) and np.array_equal(z["y"], y)
            ref = z[field] if field == "baseline" else z["top"][z["n"].cumsum()-1, 0]
            diff = (pred == y).astype(int) - (ref == y)
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(y))
            out["paired"][name] = dict(old=int((ref == y).sum()), gained=int((diff > 0).sum()),
                                       lost=int((diff < 0).sum()), delta_pp=100*diff.mean(),
                                       ci95_pp=[100*(diff.mean()-half), 100*(diff.mean()+half)])
    np.savez(OUT / "predictions.npz", ids=d["ids"].numpy(), y=y, pred=pred,
             cats=d["cats"].numpy(), scores=chosen.numpy())
    dump("results.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "test", "cache", "train"])
    action = parser.parse_args().action
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    if action in ("fit", "cache"):
        prepare("val")
    if action in ("fit", "train"):
        train()
    if action == "test":
        prepare("test")
        evaluate()
