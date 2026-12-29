"""Geometric prefix baseline. No raster dependencies."""

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def features(d):
    a = np.concatenate(d)
    lo = a.min(0)
    span = np.ptp(a, axis=0)
    scale = max(span.max(), 1.0)
    delta = np.concatenate([np.diff(s, axis=0) for s in d]) / scale
    length = np.linalg.norm(delta, axis=1)
    ang = np.arctan2(delta[:, 1], delta[:, 0])
    hist = np.histogram(ang, 12, (-np.pi, np.pi), weights=length)[0]
    x = (a - lo) / scale
    ends = np.stack([s[-1] - s[0] for s in d]) / scale
    return np.r_[
        np.log(len(d)),
        span / scale,
        x.mean(0),
        x.std(0),
        x[0],
        x[-1],
        ends[-1],
        np.linalg.norm(ends, axis=1).mean(),
        length.sum(),
        hist,
    ]


def main(root):
    z = dict(np.load(root / "data.npz"))
    idx = np.repeat(np.arange(len(z["y"])), np.diff(z["b"]))
    train = z["split"][idx] == 0
    path = root / "geometry.npy"
    if not path.exists():
        rows = []
        for lower, upper in zip(z["b"], z["b"][1:]):
            d = []
            for j in range(lower, upper):
                d.append(z["xy"][slice(*z["p"][j : j + 2])])
                rows.append(features(d))
        np.save(path, rows)
    x = np.load(path)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    with threadpool_limits(limits=3):
        model.fit(x[train], z["y"][idx[train]])
        p = model.predict_proba(x).astype("f")
    (root / "geometry.pkl").write_bytes(pickle.dumps(model))
    np.save(root / "geometry_probs.npy", p)
    for k in (1, 2, 3, 5, 15, None):
        rows = z["b"][1:] - 1
        if k:
            rows = np.minimum(rows, z["b"][:-1] + k - 1)
        val = z["split"] == 1
        print(k, (p[rows[val]].argmax(1) == z["y"][val]).mean())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
