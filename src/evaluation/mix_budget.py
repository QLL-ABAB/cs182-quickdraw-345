"""Sensitivity to discrete threshold jumps. Expected metrics for per-drawing mixtures."""

import pickle
import sys
from pathlib import Path

import numpy as np

from src.evaluation.clean import save
from src.evaluation.confirm_policy import BUDGETS, METHODS, SEEDS, assign
from src.policies.replay import Stream


def bracket(s, key, target):
    scores = np.unique(s.score(key).astype(float))
    assert np.isfinite(scores).all()
    # The rightmost choice forces the last stroke, even for saturated float32 scores.
    candidates = np.r_[scores, scores[-1] + 1.0]

    def cost(i):
        return s.t[s.stop(key, float(candidates[i]))].mean()

    low, high = 0, len(scores)
    while high - low > 1:
        mid = (low + high) // 2
        if cost(mid) < target:
            low = mid
        else:
            high = mid
    a, b = cost(low), cost(high)
    assert a <= target <= b
    w = (target - a) / (b - a) if b > a else 0.0
    assert np.isclose((1 - w) * a + w * b, target, atol=1e-10, rtol=0)
    return candidates[low], candidates[high], a, b, w


def run(root, out):
    z = dict(np.load(root / "data.npz"))
    test = dict(np.load(out / "data.npz"))
    rows = []
    for seed in SEEDS:
        name = f"order{seed}_probs.npy"
        v = Stream(z, np.load(root / name), 1)
        s = Stream(test, np.load(out / name), 2)
        models = pickle.loads((out / f"stops{seed}.pkl").read_bytes())
        for method in METHODS:
            if method == "fixed":
                continue
            key = assign(v, method, models)
            assert assign(s, method, models) == key
            for k in BUDGETS:
                target = v.t[v.stop("fixed", k)].mean()
                lq, hq, a, b, w = bracket(v, key, target)
                ia, ib = [s.stop(key, float(q)) for q in (lq, hq)]
                assert (ia <= ib).all()
                acc = (1 - w) * s.ok[ia] + w * s.ok[ib]
                t = (1 - w) * s.t[ia] + w * s.t[ib]
                rows.append(
                    dict(
                        seed=seed,
                        k=k,
                        method=method,
                        val_target=target,
                        val_low=a,
                        val_high=b,
                        threshold_low=lq,
                        threshold_high=hq,
                        weight_high=w,
                        accuracy=acc.mean(),
                        tau=t.mean(),
                    )
                )
    save(out / "mixtures.csv", rows)
    for k in BUDGETS:
        for m in ["confidence", "value", "time_conf"]:
            print(
                k,
                m,
                np.mean(
                    [
                        [r["accuracy"], r["tau"]]
                        for r in rows
                        if r["k"] == k and r["method"] == m
                    ],
                    axis=0,
                ),
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
