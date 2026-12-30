"""Pull Ours-ChronoConvNeXt-Base results from l40s-1 and generate paired comparison vs all SOTA baselines."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\33539\Desktop\auto\offline-queue")
import l40s_exec

OUT_LOCAL = Path(r"c:\Users\33539\Desktop\cs182pj\course345\outputs\chrono_convnext")
PB_LOCAL = Path(r"c:\Users\33539\Desktop\cs182pj\course345\outputs\paper_bench\results")


def paired_ci(hit_a: np.ndarray, hit_b: np.ndarray) -> dict:
    d = hit_a.astype(np.float64) - hit_b.astype(np.float64)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n))
    return dict(
        delta_pp=round(mean * 100.0, 3),
        ci95_pp=[round((mean - 1.96 * se) * 100.0, 3), round((mean + 1.96 * se) * 100.0, 3)],
        gained=int((d > 0).sum()),
        lost=int((d < 0).sum()),
        net=int((d > 0).sum() - (d < 0).sum()),
    )


def pull() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "history.json", "frozen.json", "result.json", "train.log", "test_top5_1view.npz", "test_top5_2view.npz"):
        try:
            msg = l40s_exec.download_file(f"/root/cs182_chrono/out/{fn}", OUT_LOCAL / fn, timeout=120)
            print(msg)
        except FileNotFoundError:
            print(f"[PENDING] {fn}")


def summarize() -> None:
    rp = OUT_LOCAL / "result.json"
    if not rp.exists():
        hp = OUT_LOCAL / "history.json"
        if hp.exists():
            hist = json.loads(hp.read_text(encoding="utf-8"))
            print(f"[RUNNING] Completed {len(hist)} epochs; latest={hist[-1]}")
        return

    res = json.loads(rp.read_text(encoding="utf-8"))
    print("\n================ OURS-CHRONOCONVNEXT-BASE vs ALL N=1400 BASELINES ================")
    rows = []
    for mdir in sorted(PB_LOCAL.iterdir()):
        p = mdir / "n1400" / "result.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            rows.append((r["model"], r["test"]["top1"] * 100, r["test"]["top5"] * 100, r["params"]))
    rows.append(("Ours-ChronoConvNeXt-B (1-View)", res["test_1view"]["top1"] * 100, res["test_1view"]["top5"] * 100, res["params"]))
    rows.append(("Ours-ChronoConvNeXt-B (2-View Flip)", res["test_2view_flip"]["top1"] * 100, res["test_2view_flip"]["top5"] * 100, res["params"]))
    rows.sort(key=lambda x: -x[1])
    for name, t1, t5, params in rows:
        print(f"  {name:38s} | Top-1={t1:6.3f}% | Top-5={t5:6.3f}% | Params={params/1e6:5.2f}M")

    abl = res.get("chrono_ablation_test_1view", {})
    if abl:
        print("\n--- Zero-Cost Chrono-Order Ablation (same frozen weights, 1-View) ---")
        for k in ("full", "no_order", "reverse_order"):
            if k in abl:
                print(f"  {k:15s}: Top-1={abl[k]['top1']*100:.3f}% ({abl[k]['top1_correct']}/103500)")


if __name__ == "__main__":
    if "--no-pull" not in sys.argv:
        pull()
    summarize()
