"""k=3 feature × kernel controls. Tune strictly by original validation accuracy."""

import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data.render import raster, sketch
from src.evaluation.clean import save
from src.models.geometry import features


def extract(z):
    hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
    geom = []
    hist = []
    for i in range(len(z["y"])):
        d = sketch(z, i)[:3]
        geom.append(features(d))
        hist.append(hog.compute(raster(d)[0]).ravel())
    return dict(geometry=np.array(geom, dtype="d"), hog=np.array(hist, dtype="d"))


def encode(z, dst):
    if dst.exists():
        cache = dict(np.load(dst))
        assert np.array_equal(z["ids"], cache["ids"])
        return cache
    result = extract(z)
    np.savez(dst, ids=z["ids"], **result)
    return result


def subset(z, n):
    # prepare.py permutes each class before assigning rows.
    return np.concatenate(
        [np.flatnonzero((z["split"] == 0) & (z["y"] == i))[:n] for i in range(15)]
    )


def controls(root, out):
    z = dict(np.load(root / "data.npz"))
    extra = dict(np.load(out / "data.npz"))
    val = np.flatnonzero(z["split"] == 1)
    cv2.setNumThreads(1)
    source = encode(z, out / "features_source.npz")
    test = encode(extra, out / "features_new.npz")
    print(
        "Feature dimensions", source["geometry"].shape, source["hog"].shape, flush=True
    )
    grid = []
    selected = []
    predictions = {}
    for n in [140, 420, 1400]:
        tr = subset(z, n)
        assert len(tr) == 15 * n and not np.intersect1d(tr, val).size
        for kind in ["geometry", "hog"]:
            scaler = StandardScaler().fit(source[kind][tr])
            a = scaler.transform(source[kind][tr])
            b = scaler.transform(source[kind][val])
            for kernel in ["linear", "rbf"]:
                best = None
                for bandwidth in [0] if kernel == "linear" else [0.125, 0.5, 2.0]:
                    proj = None
                    train, valid = a, b
                    if bandwidth:
                        proj = Nystroem(
                            gamma=bandwidth / a.shape[1],
                            n_components=512,
                            random_state=42,
                        )
                        train, valid = proj.fit_transform(a), proj.transform(b)
                    for alpha in (
                        [1.0, 100.0, 1000.0] if kernel == "linear" else [0.01, 0.1, 1.0]
                    ):
                        clf = RidgeClassifier(alpha=alpha, solver="cholesky").fit(
                            train, z["y"][tr]
                        )
                        row = dict(
                            n_per_class=n,
                            feature=kind,
                            kernel=kernel,
                            alpha=alpha,
                            gamma=bandwidth / a.shape[1],
                            train_acc=clf.score(train, z["y"][tr]),
                            val_acc=clf.score(valid, z["y"][val]),
                        )
                        grid.append(row)
                        if best is None or row["val_acc"] > best[0]["val_acc"]:
                            best = (row, proj, clf)
                chosen, transform, clf = best
                xx = scaler.transform(test[kind])
                pred = clf.predict(xx if transform is None else transform.transform(xx))
                predictions[f"{kind}_{kernel}_{n}"] = pred
                selected.append(dict(**chosen, accuracy=(pred == extra["y"]).mean()))
                print(selected[-1], flush=True)
    save(out / "classical_grid.csv", grid)
    save(out / "classical.csv", selected)
    np.savez(out / "classical_pred.npz", ids=extra["ids"], **predictions)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        controls(*map(Path, sys.argv[1:]))
