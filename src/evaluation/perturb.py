"""Finite, label-aware search on raw coordinates. No training or threshold updates."""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from src.data.render import raster, sketch
from src.evaluation.clean import streams

POSITIONS = ["first", "last", "critical"]
TRIALS = 12


def positions(s, z):
    prev = np.roll(s.p, 1, axis=0)
    prev[s.start] = 1 / s.p.shape[1]
    change = np.abs(s.p - prev).sum(1)
    critical = np.array([change[a : b + 1].argmax() for a, b in zip(s.start, s.end)])
    pos = np.column_stack([np.zeros_like(s.n), s.n - 1, critical])
    counts = np.diff(z["p"])[z["b"][s.ids, None] + pos]
    return pos, np.minimum(8, counts.min(1))


def edit(d, i, j, m, eps, k):
    # Common random numbers across positions, amplitudes and models.
    rng = np.random.default_rng([2026, int(i), int(k)])
    start = int(rng.random() * (len(d[j]) - m + 1))
    altered = list(d)
    altered[j] = d[j].copy()
    altered[j][start : start + m] += eps * rng.choice([-1, 1], size=(m, 2))
    return altered


def init_worker(path):
    global data
    data = dict(np.load(path))


def render_batch(job):
    ids, pos, m, eps = job
    images = []
    for i, j, budget in zip(ids, pos, m):
        d = sketch(data, i)
        for k in range(TRIALS):
            adv = edit(d, i, j, budget, eps, k)
            for t in range(j, len(d)):
                images.append(raster(adv[: t + 1])[0])
    return np.stack(images)


def replay(p, method, q):
    pred = p.argmax(-1)
    conf = p.max(-1)
    hit = conf >= q
    if method == "stable":
        hit[:, 1:] &= pred[:, 1:] == pred[:, :-1]
        hit[:, 0] = False
    hit[:, -1] = True
    t = hit.argmax(1)
    a = np.arange(len(t))
    return t + 1, pred[a, t], conf[a, t], p[a, t]


def choose(t, pred, truth_prob, y, clean_t):
    # Prioritize a premature error, then any error, then lower true-class probability.
    wrong = pred != y
    return np.lexsort((truth_prob, ~wrong, ~(wrong & (t < clean_t))))[0]


def run(root, eps, location, limit, workers):
    import torch

    from src.models.train import net

    z = dict(np.load(root / "data.npz"))
    tags = [mode + str(seed) for seed in (42, 43, 44) for mode in ("gray", "aug")]
    models = {}
    policies = {}
    for tag in tags:
        model = net(1)
        model.load_state_dict(
            torch.load(root / f"{tag}.pt", weights_only=True, map_location="cpu")
        )
        models[tag] = model.cuda().eval().to(memory_format=torch.channels_last)
        v, s = streams(root, z, tag)
        if tag == "gray42":
            loc, m = positions(s, z)
        for method in ("confidence", "stable"):
            q = v.match(method, v.t[v.stop("fixed", 3)].mean())
            clean = s.stop(method, q)
            policies[tag, method] = (s, q, s.t[clean], s.pred[clean])
    pos = loc[:, POSITIONS.index(location)]
    n = limit or len(s.ids)
    # No candidate can affect decisions that precede the edited stroke.
    exposed = np.maximum.reduce([x[2] for x in policies.values()]) > pos
    use = np.flatnonzero(exposed[:n])
    chunks = [use[a : a + 32] for a in range(0, len(use), 32)]
    result = {}
    for (tag, method), (stream, q, t, pred) in policies.items():
        r = np.zeros((n, TRIALS, 4), np.float32)
        r[:, :, 0] = t[:n, None]
        r[:, :, 1] = pred[:n, None]
        clean = stream.start + t - 1
        r[:, :, 2] = stream.conf[clean[:n], None]
        r[:, :, 3] = stream.p[clean[:n], s.y[:n], None]
        result[tag + "_" + method] = r
    jobs = [(s.ids[c], pos[c], m[c], eps) for c in chunks]
    start = time.time()
    print(eps, location, n, len(use), flush=True)
    with (
        mp.get_context("spawn").Pool(
            workers, init_worker, (root / "data.npz",)
        ) as pool,
        torch.inference_mode(),
    ):
        for count, (c, images) in enumerate(zip(chunks, pool.imap(render_batch, jobs))):
            x = torch.from_numpy(images[:, None]).cuda().float() / 255
            for tag, model in models.items():
                prob = (
                    torch.cat([model(a).softmax(1) for a in x.split(512)]).cpu().numpy()
                )
                offset = 0
                for i in c:
                    j = pos[i]
                    end = offset + TRIALS * (s.n[i] - j)
                    suffix = prob[offset:end].reshape(TRIALS, -1, 15)
                    offset = end
                    for method in ("confidence", "stable"):
                        stream, q, t0, pred0 = policies[tag, method]
                        if t0[i] <= j:
                            continue
                        prefix = stream.p[stream.start[i] : stream.start[i] + j]
                        p = np.concatenate(
                            [np.broadcast_to(prefix, (TRIALS, j, 15)), suffix], axis=1
                        )
                        t, pred, conf, last = replay(p, method, q)
                        assert (t > j).all()
                        result[tag + "_" + method][i] = np.column_stack(
                            [t, pred, conf, last[:, s.y[i]]]
                        )
                assert offset == len(prob)
            if count % 25 == 0:
                print(count + 1, len(chunks), round(time.time() - start, 1), flush=True)
    dst = root / f"{'pilot_' if limit else ''}attack_{eps}_{location}.npz"
    np.savez_compressed(dst, pos=pos[:n], m=m[:n], ids=s.ids[:n], **result)
    print("DONE", dst, time.time() - start, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("eps", type=int)
    a.add_argument("location", choices=POSITIONS)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--workers", type=int, default=5)
    run(**vars(a.parse_args()))
