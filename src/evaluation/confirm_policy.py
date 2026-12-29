"""Fit stop-score ablations from OOF trajectories. Freeze costs without reading new outcomes."""

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.clean import save
from src.policies.replay import Stream

SEEDS = (42, 43, 44)
BUDGETS = (3, 4, 5)
FEATURES = {
    "ridge": slice(None),
    "time_conf": [0, 1],
    "no_history": [0, 1, 2, 3, *range(7, 22)],
    "two_step": slice(None),
}
METHODS = ["fixed", "confidence", "margin", "entropy", *FEATURES, "value"]


def targets(s, horizon):
    idx = np.flatnonzero(s.t < s.n[s.owner])
    future = np.minimum(idx + horizon, s.end[s.owner[idx]])
    return idx, (s.ok[future].astype(float) - s.ok[idx]) / (future - idx)


def log_probs(p, temp):
    return log_softmax(np.log(p.astype(float).clip(1e-35)) / temp, axis=1)


def temperature(p, y):
    def nll(logt):
        return -log_probs(p, np.exp(logt))[np.arange(len(y)), y].mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def assign(s, method, models):
    if method in ("confidence", "fixed"):
        return method
    x = s.features()
    if method == "entropy":
        s.value = x[:, 3]
    elif method == "margin":
        s.value = -x[:, 2]
    else:
        s.value = models[method].predict(x[:, FEATURES.get(method, slice(None))])
    return "value"


def fit(root, out):
    z = dict(np.load(root / "data.npz"))
    with (root / "matched.csv").open() as f:
        old = {
            (a["model"], int(a["k"]), a["policy"]): float(a["param"])
            for a in csv.DictReader(f)
        }
    params = []
    temps = []
    for seed in SEEDS:
        tag = "order" + str(seed)
        valid = Stream(z, np.load(root / f"{tag}_probs.npy"), 1)
        oof = np.zeros((z["b"][-1], 15), dtype="f")
        fold = np.repeat(z["fold"], np.diff(z["b"]))
        for k in range(3):
            p = np.load(root / f"{tag}_fold{k}_probs.npy")
            assert np.allclose(p.sum(1), fold == k)
            oof += p
        train = Stream(z, oof, 0)
        x = train.features()
        models = {"value": pickle.loads((root / f"{tag}_value.pkl").read_bytes())}
        for method, cols in FEATURES.items():
            idx, g = targets(train, 2 if method == "two_step" else 1)
            model = (
                make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                if method == "ridge"
                else HistGradientBoostingRegressor(
                    max_iter=120,
                    max_leaf_nodes=15,
                    min_samples_leaf=150,
                    learning_rate=0.07,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=42,
                )
            )
            models[method] = model.fit(x[idx][:, cols], g)
            print(seed, method, "fit", len(idx), flush=True)
        (out / f"stops{seed}.pkl").write_bytes(pickle.dumps(models))
        for k in (1, 2, 3, 4, 5, 15):
            j = valid.stop("fixed", k)
            temps.append(
                dict(seed=seed, k=k, temperature=temperature(valid.p[j], valid.y))
            )
        for method in METHODS:
            key = assign(valid, method, models)
            for k in BUDGETS:
                target = valid.t[valid.stop("fixed", k)].mean()
                if (tag, k, method) in old:
                    q = old[tag, k, method]
                else:
                    q = valid.match(key, target)
                j = valid.stop(key, q)
                params.append(
                    dict(
                        seed=seed,
                        k=k,
                        method=method,
                        threshold=q,
                        val_target=target,
                        val_mean=valid.t[j].mean(),
                        val_accuracy=valid.ok[j].mean(),
                    )
                )
    save(out / "thresholds.csv", params)
    save(out / "temperatures.csv", temps)
    print("FROZEN")


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
