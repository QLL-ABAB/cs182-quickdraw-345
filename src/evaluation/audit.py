"""Independent integrity checks on synchronized output files."""

import csv
import sys
from pathlib import Path

import numpy as np

from src.evaluation.clean import streams
from src.evaluation.perturb import POSITIONS, positions


def audit(root):
    z = dict(np.load(root / "data.npz"))
    with (root / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(set(x["sha256"] for x in rows)) == len(set(z["ids"])) == 30000
    np.testing.assert_array_equal(z["ids"], [x["id"] for x in rows])
    for c in range(15):
        np.testing.assert_array_equal(
            np.bincount(z["split"][z["y"] == c]), [1400, 300, 300]
        )
    is_train = z["split"] == 0
    np.testing.assert_equal(z["fold"] >= 0, is_train)
    assert z["p"][-1] == len(z["xy"]) and (np.diff(z["p"]) > 0).all()
    assert z["b"][-1] == len(z["p"]) - 1 and (np.diff(z["b"]) > 0).all()
    idx = np.repeat(np.arange(len(rows)), np.diff(z["b"]))
    print("IDs, splits, trajectories and offsets verified")
    for fold in [-1, 0, 1, 2]:
        tags = (
            [
                f"{m}{seed}_fold{fold}"
                for m in ("gray", "order")
                for seed in (42, 43, 44)
            ]
            if fold >= 0
            else [
                m + str(seed) for seed in (42, 43, 44) for m in ("gray", "order", "aug")
            ]
        )
        for tag in tags:
            p = np.load(root / f"{tag}_probs.npy")
            assert p.shape == (len(idx), 15) and np.isfinite(p).all() and p.min() >= 0
            np.testing.assert_allclose(
                p.sum(1), (z["fold"][idx] == fold).astype(float), atol=1e-6
            )
            assert "DONE " + tag in (root / f"{tag}.log").read_text()
    print("27 training logs and prediction masks verified")
    _, s = streams(root, z, "gray42")
    loc, m = positions(s, z)
    for eps in (4, 8):
        for k, name in enumerate(POSITIONS):
            with np.load(root / f"attack_{eps}_{name}.npz") as a:
                np.testing.assert_equal(a["pos"], loc[:, k])
                np.testing.assert_equal(a["m"], m)
                np.testing.assert_equal(a["ids"], s.ids)
                assert len(a.files) == 15
                if eps == 8 and k == 0:
                    with np.load(root / "pilot_attack_8_first.npz") as pilot:
                        for key in a.files:
                            np.testing.assert_allclose(
                                pilot[key], a[key][:64], atol=1e-5
                            )
    print("6 perturbation grids and 64 pilot repetitions verified")
    print("mean changed points", m.mean(), "full length", s.n.mean())
    print(
        "positions equal first-critical/last-critical/first-last",
        [(loc[:, a] == loc[:, b]).sum() for a, b in [(0, 2), (1, 2), (0, 1)]],
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
