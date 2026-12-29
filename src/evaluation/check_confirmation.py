"""Verify the additional CSVs and traces independently of summary generation."""

import hashlib
import sys
from pathlib import Path

import numpy as np

from src.evaluation.confirm_policy import BUDGETS, METHODS, SEEDS
from src.evaluation.confirmation import check_data, records


def check(root, out):
    z = check_data(root, out)
    m = records(out / "manifest.csv")
    for i, a in enumerate(m):
        h = hashlib.sha256()
        for j in range(*z["b"][i : i + 2]):
            stroke = z["xy"][slice(*z["p"][j : j + 2])]
            h.update(len(stroke).to_bytes(4, "little"))
            h.update(stroke.tobytes())
        assert h.hexdigest() == a["sha256"]
        assert a["label"] == z["names"][z["y"][i]]
    print("39,000 unique IDs and stored coordinate hashes, 9,000 recomputed")
    old = {
        (r["model"], r["policy"], int(r["k"])): float(r["param"])
        for r in records(root / "matched.csv")
    }
    params = records(out / "thresholds.csv")
    assert len(params) == len(SEEDS) * len(BUDGETS) * len(METHODS)
    for r in params:
        if r["method"] in ("fixed", "value", "confidence"):
            assert old["order" + r["seed"], r["method"], int(r["k"])] == float(
                r["threshold"]
            )
    print(
        "Original thresholds identical. Maximum validation mismatch",
        max(abs(float(r["val_target"]) - float(r["val_mean"])) for r in params),
    )
    pred = dict(np.load(out / "decisions.npz"))
    np.testing.assert_array_equal(pred["ids"], z["ids"])
    for seed in SEEDS:
        probs = np.load(out / f"order{seed}_probs.npy")
        for mode in ("duplicate", "shuffle"):
            p = np.load(out / f"{mode}{seed}_probs.npy")
            ind = z["b"][:-1]
            np.testing.assert_allclose(probs[ind], p[ind], atol=1e-5)
        for k in BUDGETS:
            for method in METHODS:
                right, t, labels = pred[f"{seed}_{k}_{method}"]
                assert (t >= 1).all() and (t <= np.diff(z["b"])).all()
                np.testing.assert_array_equal(
                    probs[z["b"][:-1] + t - 1].argmax(1), labels
                )
                np.testing.assert_array_equal(labels == z["y"], right)
                if method == "fixed":
                    np.testing.assert_array_equal(t, np.minimum(k, np.diff(z["b"])))
    print(
        "81 sets of 9,000 stop indices and labels verified; one-stroke intervention identical"
    )
    for row in records(out / "policies.csv"):
        d = np.stack([pred[f"{s}_{row['k']}_{row['method']}"] for s in SEEDS])
        np.testing.assert_allclose(
            [d[:, 0].mean(), d[:, 1].mean()],
            [float(row["accuracy"]), float(row["tau"])],
        )
    for k in BUDGETS:
        r = [
            a
            for a in records(out / "paired.csv")
            if int(a["k"]) == k
            and a["method"] == "value"
            and a["reference"] == "confidence"
        ][0]
        np.testing.assert_allclose(
            float(r["delta_acc"]),
            sum(
                float(a["net_accuracy"])
                for a in records(out / "allocation.csv")
                if int(a["k"]) == k
            ),
            atol=1e-12,
        )
    base = records(root / "robust.csv")
    grid = records(out / "search_sweep.csv")
    assert len(grid) == 180
    for row in grid:
        if row["candidates"] not in ("1", "12"):
            continue
        hit = [
            a
            for a in base
            if a["model"] == row["mode"] + row["seed"]
            and a["policy"] == "confidence"
            and a["eps"] == row["eps"]
            and a["position"] == row["location"]
            and a["condition"] == ("random" if row["candidates"] == "1" else "search")
        ]
        assert len(hit) == 1
        np.testing.assert_allclose(
            float(row["search_rate"]), float(hit[0]["early_rate"])
        )
    print("Stop-time decomposition and 72 perturbation endpoints reproduced")
    c = records(out / "classical_grid.csv")
    assert len(c) == 72
    classical = dict(np.load(out / "classical_pred.npz"))
    np.testing.assert_array_equal(classical["ids"], z["ids"])
    for r in records(out / "classical.csv"):
        group = [
            a
            for a in c
            if all(a[k] == r[k] for k in ("n_per_class", "feature", "kernel"))
        ]
        assert float(r["val_acc"]) == max(float(a["val_acc"]) for a in group)
        key = f"{r['feature']}_{r['kernel']}_{r['n_per_class']}"
        assert float(r["accuracy"]) == (classical[key] == z["y"]).mean()
    print("12 classical winners selected by validation accuracy; predictions verified")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
