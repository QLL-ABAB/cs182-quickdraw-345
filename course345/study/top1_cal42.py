"""Validation-only calibration and shrinkage LDA from frozen visual/point embeddings."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import top1_qd42 as q
import top1_set42 as rank

ROOT = Path("runs/joint30")
OUT = q.OUT


def vectors(split, ids):
    z = np.load(ROOT / (split + ".meta.npz"))
    assert np.array_equal(z["ids"], ids)
    assert np.array_equal(z["y"], np.repeat(np.arange(345), len(ids)//345))
    j = np.arange(len(ids)) if split == "train" else z["n"].cumsum() - 1
    assert np.array_equal(z["rows"][j], np.arange(len(ids)))
    assert np.array_equal(z["t"][j], z["n"])
    a = np.load(ROOT / (split + ".npy"), mmap_mode="r")
    return torch.from_numpy(a[j].astype("f"))


def norm(v):
    return torch.cat([F.normalize(g) for g in v.split([384, 512], 1)], 1)


def lda():
    ids = np.load(ROOT / "train.meta.npz")["ids"]
    ref = json.loads(Path("data/processed/split_ids.json").read_text())
    assert len(ids) == 483000 and set(map(int, ids)) == set(map(int, ref["train"]))
    x = vectors("train", ids)
    center = x.mean(0)
    x = norm(x - center)
    mu = x.view(345, 1400, -1).mean(1)
    cov = x.T @ x / len(x) - mu.T @ mu / 345
    cov.diagonal().add_(.1 * cov.diagonal().mean())
    w = torch.linalg.solve(cov, mu.T)
    return center, w, -.5 * (mu.T * w).sum(0)


@torch.no_grad()
def infer(d, fit):
    if not fit:
        scores = np.load(OUT / "set_predictions.npz")
        assert np.array_equal(scores["ids"], d["ids"]) and np.array_equal(scores["cats"], d["cats"])
        return torch.from_numpy(scores["scores"])
    rows = torch.arange(len(d["ids"]))
    s = .5 * rank.original(d, rows)
    geometry = rank.geometry("val", d)
    for arm in rank.ARMS:
        x, ctx = rank.inputs(d, geometry if arm == "geometry" else None)
        m = rank.SetRank(x.size(-1), ctx.size(-1)).eval()
        vals = []
        for seed in rank.SEEDS:
            m.load_state_dict(torch.load(OUT / f"set42_{arm}_{seed}.pt", weights_only=True))
            vals.append(torch.cat([m(x[j], ctx[j], d["valid"][j], d["cats"][j]).softmax(1)
                                   for j in rows.split(1024)]))
        s += .25 * torch.stack(vals).mean(0)
        del x, ctx
    return s


def main(fit):
    q.verify()
    cfg = json.loads((OUT / "set_frozen.json").read_text())
    assert cfg["selected"] == "all_avg"
    assert all(q.sha(OUT / k) == v for k, v in cfg["sha"].items())
    split = "val" if fit else "test"
    d = q.tensors(split)
    cats, y = d["cats"], d["y"]
    path = OUT / "cal.pt"
    if fit:
        center, weight, intercept = lda()
        train, rows = map(torch.from_numpy, q.part())
    else:
        lock = json.loads((OUT / "cal_frozen.json").read_text())
        assert q.sha(path) == lock["sha"] and q.sha(Path(__file__)) == lock["script"]
        center, weight, intercept, bias, scale = torch.load(path, weights_only=True)
        rows = torch.arange(len(y))
    logits = infer(d, fit).clamp_min(1e-12).log().masked_fill(~d["valid"], -1000)
    x = norm(vectors(split, d["ids"].numpy()) - center)
    z = (x @ weight + intercept).gather(1, cats)
    if fit:
        # Derive fixed class offsets only on the 69,000 meta-fit examples.
        bias = torch.zeros(345)
        for _ in range(12):
            pred = (logits[train] + bias[cats[train]]).softmax(1)
            mass = torch.zeros(345).scatter_add_(0, cats[train].flatten(), pred.flatten())
            bias += (200 / mass.clamp_min(1)).log()
        scale = (z[train, 0] - z[train, 1]).std()
        torch.save((center, weight, intercept, bias, scale), path)
    def count(a, b):
        s = logits[rows] + a * bias[cats[rows]] + b * (z[rows] / scale)
        pred = cats[rows, s.argmax(1)]
        return int((pred == y[rows]).sum())
    if fit:
        grid = [[a, b, count(a, b)] for a in (0., .25, .5, .75, 1.)
                for b in (0., .025, .05, .1, .2, .4)]
        assert grid[0][2] == cfg["hold_counts"]["all_avg"]
        best = max(grid, key=lambda r: r[2])
        # Require 20 extra correct on validation before adding a new dependency.
        selected = best if best[2] >= grid[0][2] + 20 else grid[0]
        q.dump("cal_frozen.json", dict(grid=grid, selected=selected, required_gain=20,
                                      sha=q.sha(path), script=q.sha(Path(__file__))))
        print("val", grid, "locked", selected)
    else:
        a, b, _ = lock["selected"]
        assert count(0., 0.) == json.loads((OUT / "set_results.json").read_text())["correct"]
        scores = logits + a * bias[cats] + b * z / scale
        top = cats.gather(1, scores.argsort(dim=1, descending=True, stable=True)[:, :5])
        out = dict(a=a, b=b, n=len(rows), correct=count(a, b),
                   top5=int((top == y[:, None]).any(1).sum()))
        q.dump("cal_results.json", out)
        print("test", out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    assert sys.argv[1] in ("fit", "test")
    main(sys.argv[1] == "fit")
