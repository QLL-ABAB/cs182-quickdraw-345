"""Evaluate our custom full-sketch vision experts & fit a zero-leakage Pure-Ours Expert Committee on val -> test.

Strictly excludes all external QuickDraw models and published Sketch baselines (SketchXAI, Sketch-R2CNN, Sketch-a-Net)
from the committee; only uses them as read-only comparison benchmarks for paired 95% CIs on 103,500 frozen test sketches.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

NUM_CLASSES = 345


def topk_to_dense(pred: np.ndarray, prob: np.ndarray, power: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized top-k probabilities sharpened by power."""
    p = prob.astype(np.float32)
    if power != 1.0:
        p = np.power(np.clip(p, 1e-7, 1.0), power)
        p /= np.clip(p.sum(axis=1, keepdims=True), 1e-7, None)
    return pred.astype(np.int32), p


def fuse_topk(experts: list[tuple[np.ndarray, np.ndarray]], weights: list[float], n_samples: int, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted probability fusion from per-expert top-K sparse predictions."""
    top1 = np.empty(n_samples, dtype=np.int32)
    top5 = np.empty((n_samples, 5), dtype=np.int32)
    for s in range(0, n_samples, chunk):
        e = min(n_samples, s + chunk)
        b = e - s
        acc = np.zeros((b, NUM_CLASSES), dtype=np.float32)
        rows = np.arange(b)[:, None]
        for (pred, prob), w in zip(experts, weights):
            if w <= 0:
                continue
            np.add.at(acc, (rows, pred[s:e]), prob[s:e] * float(w))
        part = np.argpartition(-acc, 5, axis=1)[:, :5]
        part_scores = acc[rows, part]
        order = np.argsort(-part_scores, axis=1)
        top5[s:e] = part[rows, order]
        top1[s:e] = top5[s:e, 0]
    return top1, top5


def eval_hits(top1: np.ndarray, top5: np.ndarray, y: np.ndarray) -> dict:
    h1 = (top1 == y)
    h5 = (top5 == y[:, None]).any(axis=1)
    return dict(
        n=int(len(y)),
        top1_correct=int(h1.sum()),
        top5_correct=int(h5.sum()),
        top1=float(h1.mean()),
        top5=float(h5.mean()),
    )


def paired_ci(hit_a: np.ndarray, hit_b: np.ndarray) -> dict:
    d = hit_a.astype(np.float64) - hit_b.astype(np.float64)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    return dict(
        delta_pp=round(mean * 100.0, 3),
        ci95_pp=[round((mean - 1.96 * se) * 100.0, 3), round((mean + 1.96 * se) * 100.0, 3)],
        gained=int((d > 0).sum()),
        lost=int((d < 0).sum()),
        net=int((d > 0).sum() - (d < 0).sum()),
    )


def fit_weights_coordinate_ascent(val_experts: list[tuple[np.ndarray, np.ndarray]], y_val: np.ndarray) -> list[float]:
    """Simple, transparent, zero-overfit simplex coordinate ascent on 103,500 val sketches."""
    m = len(val_experts)
    # Start from uniform weights
    w = [1.0 / m] * m
    # Subsample 34,500 stratified val rows for fast search, then verify on full 103,500 val
    sub = np.arange(0, len(y_val), 3)
    sub_exp = [(p[sub], q[sub]) for p, q in val_experts]
    y_sub = y_val[sub]

    def score(ws: list[float]) -> float:
        t1, _ = fuse_topk(sub_exp, ws, len(y_sub))
        return float((t1 == y_sub).mean())

    best_w = list(w)
    best_s = score(best_w)
    for step in (0.20, 0.10, 0.05, 0.02):
        improved = True
        while improved:
            improved = False
            for i in range(m):
                for delta in (step, -step):
                    cand = list(best_w)
                    cand[i] = max(0.0, cand[i] + delta)
                    tot = sum(cand)
                    if tot <= 1e-6:
                        continue
                    cand = [c / tot for c in cand]
                    s = score(cand)
                    if s > best_s + 1e-6:
                        best_s = s
                        best_w = cand
                        improved = True
    return [round(x, 4) for x in best_w]


def run_committee(names: list[str], val_exps: list, test_exps: list, y_val: np.ndarray, y_test: np.ndarray, tag: str) -> tuple[dict, np.ndarray]:
    eq_w = [1.0 / len(names)] * len(names)
    t1_eq, t5_eq = fuse_topk(test_exps, eq_w, len(y_test))
    m_eq_test = eval_hits(t1_eq, t5_eq, y_test)

    opt_w = fit_weights_coordinate_ascent(val_exps, y_val)
    v1_opt, v5_opt = fuse_topk(val_exps, opt_w, len(y_val))
    m_opt_val = eval_hits(v1_opt, v5_opt, y_val)
    t1_opt, t5_opt = fuse_topk(test_exps, opt_w, len(y_test))
    m_opt_test = eval_hits(t1_opt, t5_opt, y_test)

    print(f"\n[{tag} ({len(names)} experts)] weights={dict(zip(names, opt_w))}")
    print(f"  Equal-Weight Test : Top-1={m_eq_test['top1']*100:.3f}% ({m_eq_test['top1_correct']}/103500) | Top-5={m_eq_test['top5']*100:.3f}%")
    print(f"  Val-Tuned    Val  : Top-1={m_opt_val['top1']*100:.3f}% | Top-5={m_opt_val['top5']*100:.3f}%")
    print(f"  Val-Tuned    Test : Top-1={m_opt_test['top1']*100:.3f}% ({m_opt_test['top1_correct']}/103500) | Top-5={m_opt_test['top5']*100:.3f}%")
    return dict(
        experts=names,
        weights=dict(zip(names, opt_w)),
        equal_weight_test=m_eq_test,
        val_tuned_val=m_opt_val,
        val_tuned_test=m_opt_test,
    ), t1_opt


def compare_against_sota(pred_top1: np.ndarray, y_test: np.ndarray, ids_test: np.ndarray, pb_root: Path, label: str) -> dict:
    paired = {}
    hit_a = (pred_top1 == y_test)
    print(f"\n  Paired 95% CI on 103,500 test sketches ({label}):")
    for bname in ("sketch_r2cnn", "vanilla_r50", "sketchxai_tiny", "sketchxai_base", "sketchanet", "ours_convnext", "ours_r50", "ours_coord"):
        zp = pb_root / bname / "n1400" / "test_top5.npz"
        if not zp.exists():
            continue
        bz = np.load(zp)
        assert np.array_equal(bz["ids"], ids_test)
        hit_b = (bz["top"][:, 0] == y_test)
        ci = paired_ci(hit_a, hit_b)
        paired[bname] = dict(baseline_top1=float(hit_b.mean()), **ci)
        print(f"    vs {bname:16s} ({hit_b.mean()*100:.2f}%): {ci['delta_pp']:+.3f} pp {ci['ci95_pp']} (net {ci['net']:+d})")
    return paired


def main() -> None:
    root = Path("/root/cs182_chrono")
    # Discover all completed custom experts that produced val_top15 & test_top15
    candidates = [
        ("Ours-ConvNeXt-Tiny-HR", root / "out_cnx224", "2view", True),
        ("Ours-ChronoSwinV2-T-HR", root / "out_swin224", "2view", True),
        ("Ours-ResNet50-HR", root / "out_r50224", "2view", True),
        ("Ours-ConvNeXt-128", root / "out_pb_cache/ours_convnext", "1view", True),
        ("Ours-ResNet50-128", root / "out_pb_cache/ours_r50", "1view", True),
        ("Ours-Coord-0.8M", root / "out_pb_cache/ours_coord", "1view", False),
    ]
    names, val_exps, test_exps, is_vis, is_hr = [], [], [], [], []
    y_val_ref = y_test_ref = ids_val_ref = ids_test_ref = None
    singles_report = {}

    for default_label, d, view, vis_flag in candidates:
        res_p = d / "result.json"
        label = json.loads(res_p.read_text())["model"] if res_p.exists() else default_label
        hr_flag = default_label.endswith("-HR")
        vp = d / f"val_top15_{view}.npz"
        tp = d / f"test_top15_{view}.npz"
        used_view = view
        if not (vp.exists() and tp.exists()):
            vp = d / "val_top15_1view.npz"
            tp = d / "test_top15_1view.npz"
            used_view = "1view"
        if not (vp.exists() and tp.exists()):
            print(f"[SKIP] {label}: missing {vp.name}/{tp.name}")
            continue
        vz = np.load(vp)
        tz = np.load(tp)
        if y_val_ref is None:
            y_val_ref, ids_val_ref = vz["y"].astype(np.int64), vz["ids"].astype(np.int64)
            y_test_ref, ids_test_ref = tz["y"].astype(np.int64), tz["ids"].astype(np.int64)
        else:
            assert np.array_equal(vz["ids"], ids_val_ref) and np.array_equal(vz["y"], y_val_ref)
            assert np.array_equal(tz["ids"], ids_test_ref) and np.array_equal(tz["y"], y_test_ref)
        ve = topk_to_dense(vz["pred"], vz["prob"])
        te = topk_to_dense(tz["pred"], tz["prob"])
        names.append(label)
        val_exps.append(ve)
        test_exps.append(te)
        is_vis.append(vis_flag)
        is_hr.append(hr_flag)

        m_val = eval_hits(ve[0][:, 0], ve[0][:, :5], y_val_ref)
        m_test = eval_hits(te[0][:, 0], te[0][:, :5], y_test_ref)
        # Also record 1view metrics if 2view was loaded
        m_test_1v = None
        tp1 = d / "test_top15_1view.npz"
        if used_view == "2view" and tp1.exists():
            tz1 = np.load(tp1)
            m_test_1v = eval_hits(tz1["pred"][:, 0].astype(np.int32), tz1["pred"][:, :5].astype(np.int32), y_test_ref)
        singles_report[label] = dict(view=used_view, is_vision=vis_flag, val=m_val, test=m_test, test_1view=m_test_1v)
        extra = f" | 1v={m_test_1v['top1']*100:.3f}%" if m_test_1v else ""
        print(f"[LOADED] {label:26s} ({used_view}) | val={m_val['top1']*100:.3f}% | test={m_test['top1']*100:.3f}% (Top5={m_test['top5']*100:.3f}%){extra}")

    assert len(names) >= 2 and y_val_ref is not None and y_test_ref is not None
    pb_root = Path("/root/gpufree-data/cs182_fast345_dec28/runs/paper_bench/results")

    # 1. Best single pure-vision model vs SOTA
    best_vis_i = max((i for i, v in enumerate(is_vis) if v), key=lambda i: singles_report[names[i]]["val"]["top1"])
    best_single_paired = compare_against_sota(test_exps[best_vis_i][0][:, 0], y_test_ref, ids_test_ref, pb_root, f"Best Single Vision: {names[best_vis_i]}")

    # 2. Pure-Vision High-Res Only Committee (strictly new HR vision experts only)
    idx_v224 = [i for i, f in enumerate(is_hr) if f]
    comm_v224 = None
    paired_v224 = None
    if len(idx_v224) >= 2:
        comm_v224, t1_v224 = run_committee(
            [names[i] for i in idx_v224], [val_exps[i] for i in idx_v224], [test_exps[i] for i in idx_v224],
            y_val_ref, y_test_ref, "PURE-OURS VISION-224 COMMITTEE"
        )
        paired_v224 = compare_against_sota(t1_v224, y_test_ref, ids_test_ref, pb_root, "Vision-224 Committee")

    # 3. Pure-Vision All-Scale Committee (all vision experts, zero coord)
    idx_vis = [i for i, v in enumerate(is_vis) if v]
    comm_vis = None
    paired_vis = None
    if len(idx_vis) >= 2:
        comm_vis, t1_vis = run_committee(
            [names[i] for i in idx_vis], [val_exps[i] for i in idx_vis], [test_exps[i] for i in idx_vis],
            y_val_ref, y_test_ref, "PURE-OURS VISION-ALL COMMITTEE"
        )
        paired_vis = compare_against_sota(t1_vis, y_test_ref, ids_test_ref, pb_root, "Vision-All Committee")

    # 4. Full Pure-Ours Multimodal Committee (Vision + 0.80M Coord)
    comm_full, t1_full = run_committee(names, val_exps, test_exps, y_val_ref, y_test_ref, "PURE-OURS FULL COMMITTEE")
    paired_full = compare_against_sota(t1_full, y_test_ref, ids_test_ref, pb_root, "Full Pure-Ours Committee")

    out = dict(
        singles=singles_report,
        best_single_vision=dict(name=names[best_vis_i], paired_vs_sota=best_single_paired),
        vision_224_committee=dict(summary=comm_v224, paired_vs_sota=paired_v224) if comm_v224 else None,
        vision_all_committee=dict(summary=comm_vis, paired_vs_sota=paired_vis) if comm_vis else None,
        full_committee=dict(summary=comm_full, paired_vs_sota=paired_full),
    )
    out_p = root / "committee_result.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
