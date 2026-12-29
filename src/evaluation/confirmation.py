"""Out-of-sample diagnostics, equal class weights and paired bootstrap by drawing."""

import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.evaluation.clean import save
from src.evaluation.confirm_policy import BUDGETS, METHODS, SEEDS, assign, log_probs
from src.policies.replay import Stream


def records(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def paired(x, y):
    # Sample integer counts of each observed delta independently within each class.
    rng = np.random.default_rng(2525)
    samples = np.zeros(4000)
    for label in np.unique(y):
        vals, counts = np.unique(x[y == label], return_counts=True)
        samples += (
            rng.multinomial(counts.sum(), counts / counts.sum(), size=len(samples))
            * vals
        ).sum(1)
    return np.quantile(samples / len(y), [0.025, 0.975])


def calibration(logp, y):
    p = np.exp(logp)
    pred = p.argmax(1)
    conf = p.max(1)
    ok = pred == y
    target = np.eye(p.shape[1])[y]
    nll = -logp[np.arange(len(y)), y].mean()
    brier = ((p - target) ** 2).sum(1).mean()
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = np.abs(np.bincount(bins, weights=conf - ok)).sum() / len(y)
    return dict(
        nll=nll, brier=brier, ece=ece, accuracy=ok.mean(), confidence=conf.mean()
    )


def check_data(root, out):
    old, extra = [records(f / "manifest.csv") for f in (root, out)]
    z = dict(np.load(out / "data.npz"))
    for field in ("id", "sha256"):
        assert len({r[field] for r in old + extra}) == 39000
    assert [r["id"] for r in extra] == z["ids"].tolist()
    assert (np.bincount(z["y"]) == 600).all() and (z["split"] == 2).all()
    assert np.array_equal(np.load(root / "data.npz")["names"], z["names"])
    return z


def evaluate(root, out):
    z = check_data(root, out)
    y = z["y"]
    params = {
        (int(a["seed"]), int(a["k"]), a["method"]): float(a["threshold"])
        for a in records(out / "thresholds.csv")
    }
    temps = {
        (int(a["seed"]), int(a["k"])): float(a["temperature"])
        for a in records(out / "temperatures.csv")
    }
    per_seed = []
    cal = []
    trajectories = {}
    class_rows = []
    fixed = defaultdict(list)
    for seed in SEEDS:
        for mode in ("gray", "shuffle", "duplicate", "order"):
            s = Stream(z, np.load(out / f"{mode}{seed}_probs.npy"), 2)
            for k in [1, 2, 3, 4, 5, 15, "full"]:
                j = s.end if k == "full" else s.stop("fixed", k)
                fixed[mode, k].append(s.ok[j].astype(float))
                if mode == "order" and k != "full":
                    for t, scale in [("raw", 1.0), ("scaled", temps[seed, k])]:
                        lp = log_probs(s.p[j], scale)
                        metrics = calibration(lp, y)
                        assert metrics["accuracy"] == s.ok[j].mean()
                        cal.append(dict(seed=seed, k=k, kind=t, T=scale, **metrics))
        models = pickle.loads((out / f"stops{seed}.pkl").read_bytes())
        for method in METHODS:
            key = assign(s, method, models)
            for k in BUDGETS:
                j = s.stop(key, params[seed, k, method])
                assert (s.t[j] >= 1).all() and (s.t[j] <= s.n).all()
                trajectories[seed, k, method] = np.stack(
                    [s.ok[j].astype(int), s.t[j], s.pred[j]]
                )
                per_seed.append(
                    dict(
                        seed=seed,
                        k=k,
                        method=method,
                        accuracy=s.ok[j].mean(),
                        tau=s.t[j].mean(),
                        terminal=(j == s.end).mean(),
                        past_k=(s.t[j] > k).mean(),
                    )
                )
    summary = []
    comparison = []
    switches = []
    for k in BUDGETS:
        for method in METHODS:
            obs = np.stack([trajectories[seed, k, method] for seed in SEEDS])
            acc, tau, _ = obs.mean(0)
            summary.append(
                dict(
                    k=k,
                    method=method,
                    accuracy=acc.mean(),
                    sd=obs[:, 0].mean(1).std(ddof=1),
                    tau=tau.mean(),
                    past_k=(obs[:, 1] > k).mean(),
                    terminal=(obs[:, 1] == s.n).mean(),
                )
            )
            for ref in ("confidence", "fixed", "value"):
                if method == ref or (ref != "value" and method != "value"):
                    continue
                base = np.stack([trajectories[seed, k, ref] for seed in SEEDS])
                delta = obs - base
                da, dt, _ = delta.mean(0)
                lo, hi = paired(da, y)
                lower, upper = paired(dt, y)
                comparison.append(
                    dict(
                        k=k,
                        method=method,
                        reference=ref,
                        delta_acc=da.mean(),
                        lo=lo,
                        hi=hi,
                        delta_tau=dt.mean(),
                        tau_lo=lower,
                        tau_hi=upper,
                    )
                )
                if method == "value" and ref == "confidence":
                    for group, mask in [
                        ("earlier", delta[:, 1] < 0),
                        ("same", delta[:, 1] == 0),
                        ("later", delta[:, 1] > 0),
                    ]:
                        switches.append(
                            dict(
                                k=k,
                                group=group,
                                share=mask.mean(),
                                rescued_per_seed=((delta[:, 0] > 0) & mask).sum() / 3,
                                lost_per_seed=((delta[:, 0] < 0) & mask).sum() / 3,
                                net_accuracy=(delta[:, 0] * mask).mean(),
                            )
                        )
                    for c, label in enumerate(z["names"]):
                        m = y == c
                        class_rows.append(
                            dict(
                                k=k,
                                label=label,
                                confidence=base[:, 0, m].mean(),
                                value=acc[m].mean(),
                                delta_acc=da[m].mean(),
                                delta_tau=dt[m].mean(),
                                value_tau=tau[m].mean(),
                            )
                        )
    channel = []
    for (mode, k), a in fixed.items():
        da = np.mean(a, axis=0) - np.mean(fixed["order", k], axis=0)
        lo, hi = paired(da, y)
        channel.append(
            dict(
                k=k,
                mode=mode,
                accuracy=np.mean(a),
                delta_vs_order=da.mean(),
                lo=lo,
                hi=hi,
            )
        )
    means = []
    for k in [1, 2, 3, 4, 5, 15]:
        for kind in ("raw", "scaled"):
            rows = [r for r in cal if r["k"] == k and r["kind"] == kind]
            means.append(
                dict(
                    k=k,
                    kind=kind,
                    **{
                        f: np.mean([r[f] for r in rows])
                        for f in ["T", "nll", "brier", "ece", "accuracy", "confidence"]
                    },
                )
            )
    for key, rows in dict(
        policies=summary,
        seeds=per_seed,
        paired=comparison,
        classes=class_rows,
        allocation=switches,
        channels=channel,
        calibration=means,
        calibration_seeds=cal,
    ).items():
        save(out / f"{key}.csv", rows)
    np.savez_compressed(
        out / "decisions.npz",
        ids=z["ids"],
        y=y,
        **{"_".join(map(str, k)): v for k, v in trajectories.items()},
    )
    print("Test draws", len(y), "mean strokes", s.n.mean())
    for row in comparison:
        if row["method"] == "value":
            print(row)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
