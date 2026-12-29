"""Independent replay of first hits and a post-hoc hard deadline stress test."""

import pickle
import sys
from pathlib import Path

import numpy as np

from src.evaluation.clean import save
from src.evaluation.confirmation import paired, records


def first_hits(z, p, models):
    # Reconstruct visible-only features without Stream or the policy helper.
    start = z["b"][:-1]
    n = np.diff(z["b"])
    t = np.arange(len(p)) - np.repeat(start, n) + 1
    prev = np.vstack((p[:1], p[:-1]))
    prev[start] = 1 / p.shape[1]
    label = p.argmax(1)
    high = p.max(1)
    gap = high - np.partition(p, -2, axis=1)[:, -2]
    entropy = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
    x = np.column_stack(
        [
            t,
            high,
            gap,
            entropy,
            (label == prev.argmax(1)) & (t > 1),
            high - prev.max(1),
            abs(p - prev).sum(1),
            p,
        ]
    )
    # Margin and entropy use the float64 feature matrix in the original replay.
    scores = {
        "confidence": high,
        "margin": gap.astype(float),
        "entropy": -entropy.astype(float),
    }
    for name, model in models.items():
        cols = {"time_conf": [0, 1], "no_history": [0, 1, 2, 3, *range(7, 22)]}.get(
            name, slice(None)
        )
        scores[name] = -model.predict(x[:, cols])

    def replay(method, k, threshold):
        if method == "fixed":
            return np.minimum(k, n)
        choose = scores[method] >= threshold
        choose[z["b"][1:] - 1] = True
        return np.array([np.argmax(choose[i : i + m]) + 1 for i, m in zip(start, n)])

    return replay


def run(root, out):
    z = dict(np.load(out / "data.npz"))
    val = dict(np.load(root / "data.npz"))
    decisions = dict(np.load(out / "decisions.npz"))
    rows = records(out / "thresholds.csv")
    assert len(rows) == 81
    y = z["y"]
    start = z["b"][:-1]
    n = np.diff(z["b"])
    results = []
    report = []
    for seed in (42, 43, 44):
        models = pickle.loads((out / f"stops{seed}.pkl").read_bytes())
        probfile = f"order{seed}_probs.npy"
        p = np.load(out / probfile)
        pred = p.argmax(1)
        val_idx = np.flatnonzero(val["split"] == 1)
        lengths = np.diff(val["b"])[val_idx]
        vp = np.load(root / probfile)[np.repeat(val["split"] == 1, np.diff(val["b"]))]
        v = {"b": np.r_[0, np.cumsum(lengths)]}
        val_stop = first_hits(v, vp, models)
        stop = first_hits(z, p, models)
        for row in rows:
            if int(row["seed"]) != seed:
                continue
            k = int(row["k"])
            method = row["method"]
            q = float(row["threshold"])
            tv = val_stop(method, k, q)
            assert tv.mean() == float(row["val_mean"]), (row, tv.mean())
            assert np.minimum(lengths, k).mean() == float(row["val_target"])
            assert (
                vp[v["b"][:-1] + tv - 1].argmax(1) == val["y"][val_idx]
            ).mean() == float(row["val_accuracy"])
            t = stop(method, k, q)
            np.testing.assert_array_equal(t, decisions[f"{seed}_{k}_{method}"][1])
            if method not in ("fixed", "value", "confidence"):
                continue
            for rule, tau in [("average", t), ("hard", np.minimum(k, t))]:
                ok = pred[start + tau - 1] == y
                results.append((seed, k, method, rule, ok, tau))
    for k in [3, 4, 5]:
        for rule in ("average", "hard"):
            data = {
                m: np.stack(
                    [
                        (a, t)
                        for _, b, name, r, a, t in results
                        if (b, name, r) == (k, m, rule)
                    ]
                )
                for m in ("fixed", "confidence", "value")
            }
            for m, obs in data.items():
                ok, t = obs.mean(0)
                d = (obs[:, 0] - data["confidence"][:, 0]).mean(0)
                lo, hi = paired(d, y)
                report.append(
                    dict(
                        k=k,
                        rule=rule,
                        method=m,
                        accuracy=ok.mean(),
                        tau=t.mean(),
                        past_k=(obs[:, 1] > k).mean(),
                        delta_conf=d.mean(),
                        lo=lo,
                        hi=hi,
                        at_least_five=(n >= 5).sum(),
                        long_accuracy=ok[n >= 5].mean(),
                        long_tau=t[n >= 5].mean(),
                    )
                )
    save(out / "budget_audit.csv", report)
    print(
        "81 validation costs and accuracies reproduced. 729000 first-stop decisions identical."
    )
    for r in report:
        print(
            r["k"],
            r["rule"],
            r["method"],
            *(
                round(float(r[key]), 6)
                for key in ("accuracy", "tau", "delta_conf", "lo", "hi")
            ),
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
