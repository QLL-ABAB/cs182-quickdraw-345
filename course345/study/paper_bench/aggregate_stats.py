"""Compute exact paired 95% CIs, dual-stream metrics, and full 32-run summary JSON (no matplotlib needed)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

RES_ROOT = Path("runs/paper_bench/results")
OUT_PATH = Path("runs/paper_bench/summary_full.json")

MODELS = [
    "ours_convnext",
    "ours_r50",
    "sketch_r2cnn",
    "vanilla_r50",
    "ours_coord",
    "sketchanet",
    "sketchxai_tiny",
    "sketchxai_base",
]
BUDGETS = [100, 350, 700, 1400]


def paired_diff(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict:
    a_ok = (pred_a == y)
    b_ok = (pred_b == y)
    d = a_ok.astype(np.float64) - b_ok.astype(np.float64)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n))
    gained = int((a_ok & ~b_ok).sum())
    lost = int((~a_ok & b_ok).sum())
    # Continuity-corrected McNemar chi2
    chi2 = ((abs(gained - lost) - 1.0) ** 2) / max(1, gained + lost) if (gained + lost) > 0 else 0.0
    return dict(
        n=n,
        acc_a=round(float(a_ok.mean()) * 100.0, 4),
        acc_b=round(float(b_ok.mean()) * 100.0, 4),
        delta_pp=round(mean * 100.0, 4),
        ci95_pp=[round((mean - 1.96 * se) * 100.0, 4), round((mean + 1.96 * se) * 100.0, 4)],
        gained=gained,
        lost=lost,
        net=gained - lost,
        mcnemar_chi2=round(float(chi2), 2),
    )


def eval_dual(vis_npz: Path, coord_npz: Path, w_vis: float = 0.65) -> tuple[dict, np.ndarray, np.ndarray]:
    with np.load(vis_npz) as z1, np.load(coord_npz) as z2:
        ids1, y1, top1, prob1 = z1["ids"], z1["y"], z1["top"], z1["prob"].astype(np.float32)
        ids2, y2, top2, prob2 = z2["ids"], z2["y"], z2["top"], z2["prob"].astype(np.float32)
    assert np.array_equal(ids1, ids2) and np.array_equal(y1, y2)
    n = len(y1)
    scores = np.zeros((n, 345), dtype=np.float32)
    ar = np.arange(n)[:, None]
    scores[ar, top1] += w_vis * prob1
    scores[ar, top2] += (1.0 - w_vis) * prob2
    pred1 = scores.argmax(axis=1)
    top5 = np.argpartition(-scores, 5, axis=1)[:, :5]
    c1 = int((pred1 == y1).sum())
    c5 = int((top5 == y1[:, None]).any(axis=1).sum())
    return dict(n=n, top1_correct=c1, top5_correct=c5, top1=c1 / n, top5=c5 / n), pred1, y1


def main():
    runs = {}
    top1_preds = {}
    y_ref = None
    ids_ref = None

    for m in MODELS:
        runs[m] = {}
        for b in BUDGETS:
            rp = RES_ROOT / m / f"n{b}" / "result.json"
            if not rp.exists():
                continue
            r = json.loads(rp.read_text(encoding="utf-8"))
            runs[m][str(b)] = {
                "n_per_class": r["n_per_class"],
                "train_samples": r["train_samples"],
                "params": r["params"],
                "pretrained": r["pretrained"],
                "epochs": r["epochs"],
                "best_epoch": r["best_epoch"],
                "best_val_top1": round(r["best_val_top1"] * 100.0, 4),
                "last_val_top1": round(r["history"][-1]["val_top1"] * 100.0, 4),
                "test_top1": round(r["test"]["top1"] * 100.0, 4),
                "test_top5": round(r["test"]["top5"] * 100.0, 4),
                "test_top1_correct": r["test"]["top1_correct"],
                "test_top5_correct": r["test"]["top5_correct"],
                "total_sec": r["total_sec"],
            }
            npz = RES_ROOT / m / f"n{b}" / "test_top5.npz"
            with np.load(npz) as z:
                if y_ref is None:
                    y_ref, ids_ref = z["y"].copy(), z["ids"].copy()
                else:
                    assert np.array_equal(z["ids"], ids_ref) and np.array_equal(z["y"], y_ref)
                top1_preds[(m, b)] = z["top"][:, 0].copy()

    # Optional dual-stream (purely same-budget visual + 0.80M coord, fixed 0.65:0.35 weight, zero val fitting)
    dual = {"ours_dual_r50": {}, "ours_dual_cnx": {}}
    for dname, vis_m in [("ours_dual_r50", "ours_r50"), ("ours_dual_cnx", "ours_convnext")]:
        for b in BUDGETS:
            p1 = RES_ROOT / vis_m / f"n{b}" / "test_top5.npz"
            p2 = RES_ROOT / "ours_coord" / f"n{b}" / "test_top5.npz"
            if p1.exists() and p2.exists():
                m_dict, pred1, _ = eval_dual(p1, p2, w_vis=0.65)
                dual[dname][str(b)] = {
                    "test_top1": round(m_dict["top1"] * 100.0, 4),
                    "test_top5": round(m_dict["top5"] * 100.0, 4),
                    "test_top1_correct": m_dict["top1_correct"],
                }
                top1_preds[(dname, b)] = pred1

    # Key paired comparisons at every budget
    pair_specs = [
        ("ours_r50", "vanilla_r50"),
        ("ours_r50", "sketch_r2cnn"),
        ("ours_r50", "sketchxai_base"),
        ("ours_r50", "sketchxai_tiny"),
        ("ours_convnext", "vanilla_r50"),
        ("ours_convnext", "sketch_r2cnn"),
        ("ours_convnext", "sketchxai_base"),
        ("ours_convnext", "sketchxai_tiny"),
        ("ours_convnext", "ours_r50"),
        ("ours_coord", "sketchanet"),
        ("ours_coord", "sketchxai_base"),
        ("ours_dual_r50", "sketch_r2cnn"),
        ("ours_dual_cnx", "sketch_r2cnn"),
    ]
    paired = {}
    for a, b_mod in pair_specs:
        k = f"{a}_vs_{b_mod}"
        paired[k] = {}
        for bud in BUDGETS:
            if (a, bud) in top1_preds and (b_mod, bud) in top1_preds:
                paired[k][str(bud)] = paired_diff(top1_preds[(a, bud)], top1_preds[(b_mod, bud)], y_ref)

    # Cross-budget data-efficiency highlights (same test set, paired!)
    cross_budget = {}
    cross_specs = [
        ("ours_convnext", 350, "sketchxai_base", 1400),
        ("ours_convnext", 350, "sketchxai_tiny", 1400),
        ("ours_convnext", 700, "vanilla_r50", 1400),
        ("ours_convnext", 700, "sketch_r2cnn", 1400),
        ("ours_r50", 350, "sketchxai_base", 1400),
        ("ours_r50", 350, "sketchxai_tiny", 1400),
        ("ours_dual_cnx", 700, "sketch_r2cnn", 1400),
        ("ours_dual_r50", 700, "sketch_r2cnn", 1400),
    ]
    for ma, ba, mb, bb in cross_specs:
        if (ma, ba) in top1_preds and (mb, bb) in top1_preds:
            cross_budget[f"{ma}@n{ba}_vs_{mb}@n{bb}"] = paired_diff(
                top1_preds[(ma, ba)], top1_preds[(mb, bb)], y_ref
            )

    summary = dict(
        test_n=int(len(y_ref)),
        budgets=BUDGETS,
        models=runs,
        dual=dual,
        paired_same_budget=paired,
        paired_cross_budget=cross_budget,
    )
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes), completed runs:",
          sum(len(v) for v in runs.values()), "/ 32")


if __name__ == "__main__":
    main()
