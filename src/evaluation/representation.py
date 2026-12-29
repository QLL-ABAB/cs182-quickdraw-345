"""Exploratory three-class representation probe. Fit all transforms on training only."""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from src.data.render import raster, sketch
from src.evaluation.clean import save
from src.evaluation.confirm_plots import BLUE, RED, TEAL, finish, plt
from src.models.train import net

ANIMALS = ("cat", "dog", "fish")


@torch.inference_mode()
def extract(folder, part, model):
    z = dict(np.load(folder / "data.npz"))
    y = z["names"][z["y"]]
    ix = np.flatnonzero((z["split"] == part) & np.isin(y, ANIMALS))
    view = torch.from_numpy(np.stack([raster(sketch(z, i)[:3]) for i in ix]))
    h = torch.cat(
        [
            model[:-1](
                batch.to(dtype=torch.float32, memory_format=torch.channels_last) / 255
            )
            for batch in view.split(128)
        ]
    )
    if part == 2:
        ref = np.load(folder / "order42_probs.npy")
        rows = np.minimum(z["b"][ix] + 2, z["b"][ix + 1] - 1)
        np.testing.assert_allclose(
            model[-1](h).softmax(-1).numpy(), ref[rows], atol=1e-5
        )
    return ix, y[ix], h.numpy()


def probe(root, out):
    torch.set_num_threads(2)
    model = net(2)
    model.load_state_dict(
        torch.load(root / "order42.pt", map_location="cpu", weights_only=True)
    )
    model.to(memory_format=torch.channels_last).eval()
    tr, y, a = extract(root, 0, model)
    te, v, b = extract(out, 2, model)
    assert len(y) == 4200 and len(v) == 1800
    t = np.load(out / "features_source.npz")
    e = np.load(out / "features_new.npz")
    np.testing.assert_array_equal(t["ids"], np.load(root / "data.npz")["ids"])
    np.testing.assert_array_equal(e["ids"], np.load(out / "data.npz")["ids"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1))
    rows = []
    coords = []
    for ax, (name, X, U) in zip(
        axes,
        [
            ("Geometry", t["geometry"][tr], e["geometry"][te]),
            ("HOG", t["hog"][tr], e["hog"][te]),
            ("Order CNN", a, b),
        ],
    ):
        scaler = StandardScaler().fit(X)
        x = normalize(scaler.transform(X))
        u = normalize(scaler.transform(U))
        centers = normalize(np.stack([x[y == c].mean(0) for c in ANIMALS]))
        pred = np.array(ANIMALS)[(u @ centers.T).argmax(1)]
        pca = PCA(2, svd_solver="randomized", random_state=42).fit(x)
        pts = pca.transform(u)
        c2 = pca.transform(centers)
        # Draw all samples in a reproducible mixed order.
        colors = np.array([BLUE, RED, TEAL])
        order = np.random.default_rng(42).permutation(len(v))
        ax.scatter(
            *pts[order].T,
            c=colors[np.searchsorted(ANIMALS, v[order])],
            s=8,
            alpha=0.33,
            linewidths=0,
        )
        for k, c in enumerate(ANIMALS):
            ax.scatter(
                *c2[k],
                c=colors[k],
                label=c,
                s=68,
                marker="D",
                edgecolors="white",
                linewidths=1,
            )
        for i, p in enumerate(pts):
            coords.append(
                dict(
                    view=name,
                    id=e["ids"][te[i]],
                    truth=v[i],
                    pred=pred[i],
                    pc1=p[0],
                    pc2=p[1],
                )
            )
        r = pca.explained_variance_ratio_
        rows.append(
            dict(
                view=name,
                dim=X.shape[1],
                accuracy=(pred == v).mean(),
                pc1=r[0],
                pc2=r[1],
                **{c: (pred[v == c] == c).mean() for c in ANIMALS},
            )
        )
        ax.set(
            title=f"{name}   /   {(pred == v).mean():.1%}",
            xlabel=f"PC 1   ({r[0]:.1%})",
            ylabel=f"PC 2   ({r[1]:.1%})",
        )
        ax.set_aspect("equal", adjustable="datalim")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False
    )
    finish(
        fig,
        out,
        "representation",
        "Three animals at k = 3  /  A common nearest-centroid rule",
        "1,800 new drawings  ·  Diamonds are normalized training prototypes  ·  Accuracy uses full features, plots use training PCA  ·  CNN seed 42",
    )
    save(out / "representation.csv", rows)
    save(out / "projection.csv", coords)
    print(rows)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        probe(*map(Path, sys.argv[1:]))
