"""Unified 4-axis perturbation & paired clean evaluation across all 66-epoch Coord Transformer arms:
  original (50ep), aug29/{base, geometry, ink}, drift32/{smooth_only, smooth_geo, combo}.

Evaluates on the exact 10,350-sketch stratified test pool (30/class, identical drawing IDs to stress29):
  Axis A: Whole-Sketch Smooth Hand-Tremor (all strokes smoothly drifted, L_inf <= 8, 8 candidates)
  Axis B: Single-Position Stroke-1 Local Slip (exact stress29 +/-8, 8 candidates)
  Axis C: Unseen Amplitude Local Slip (+/-4 and +/-12, 8 candidates each)
  Axis D: Multi-Stroke Random-Position Local Slip (random stroke within first 3 strokes, +/-8, 8 candidates)

Also evaluates paired clean full-test (103,500 sketches) comparisons and exports compact decision caches
for Bonus 2 early-mistake analysis.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from study.aug29 import BASE, save
from study.aug29_report import readone, run as run_transformer
from study.drift32 import local_slip_numpy, smooth_whole_sketch_numpy
from study.fast_eval import Replay, write
from study.long_compare import paired
from study.stress29 import samples as stress29_samples

ROOT = Path("runs/drift32")
EVAL_DIR = ROOT / "eval_matrix"

ARMS = {
    "original50": BASE,
    "base": Path("runs/aug29/base"),
    "geometry": Path("runs/aug29/geometry"),
    "ink": Path("runs/aug29/ink"),
    "smooth_only": ROOT / "smooth_only",
    "smooth_geo": ROOT / "smooth_geo",
    "combo": ROOT / "combo",
}


def build_clean_paired() -> dict:
    """Exact 103,500-sketch paired comparisons across all 7 models."""
    runs = {}
    summary = {}
    ids0 = n0 = y0 = None
    for name, folder in ARMS.items():
        if not (folder / "results.json").exists():
            continue
        ids, r = readone(folder, "test")
        if ids0 is None:
            ids0, n0, y0 = ids, r.n, r.y
        assert np.array_equal(ids, ids0) and np.array_equal(r.n, n0) and np.array_equal(r.y, y0)
        data = json.loads((folder / "results.json").read_text())
        hits = {}
        curves = {str(c["k"]): c for c in data["curves"]}
        conf3 = next(p for p in data["policies"] if p["rule"] == "confidence" and p["k"] == 3)
        for item in data["curves"] + data["policies"]:
            k = item["k"]
            rule = item.get("rule", "fixed")
            j = r.fixed(k) if rule == "fixed" else r.stop(rule, item["q"])
            hits[f"{rule}{k}"] = r.top[j, 0] == r.y
        runs[name] = hits
        summary[name] = dict(
            full=curves["full"]["acc"],
            k1=curves["1"]["acc"],
            k2=curves["2"]["acc"],
            k3=curves["3"]["acc"],
            k5=curves["5"]["acc"],
            conf3_acc=conf3["acc"],
            conf3_mean=conf3["mean"],
        )

    comparisons = {}
    pairs_to_check = [
        ("base", "smooth_only"),
        ("geometry", "smooth_geo"),
        ("ink", "smooth_geo"),
        ("geometry", "combo"),
        ("ink", "combo"),
        ("smooth_geo", "combo"),
        ("base", "combo"),
    ]
    for a, b in pairs_to_check:
        if a in runs and b in runs:
            comparisons[f"{b}_vs_{a}"] = {
                key: paired(runs[a][key], runs[b][key]) for key in ("fixedfull", "fixed3", "fixed1", "confidence3")
            }
    out = dict(n=103500, models=summary, paired=comparisons)
    write(out, EVAL_DIR / "clean_paired.json")
    return out


def pack_samples(sample_iter):
    """Pack yielded (id, y, xy, sizes) records into contiguous CUDA prefix tensor."""
    ids, y, size, n, points = [], [], [], [], []
    for id_, label, x, s in sample_iter:
        ids.append(id_)
        y.append(label)
        size.extend(s)
        n.append(len(s))
        points.append(x)
    end = np.cumsum(size)
    xy = np.concatenate(points)
    p = np.zeros((len(xy) + 1, 3), np.float32)
    p[:-1, :2] = xy
    p[end - 1, 2] = 1.0
    starts = np.r_[0, end[:-1]]
    begin = np.repeat(starts[np.cumsum(n) - n], n)
    lengths = end - begin
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(y, dtype=np.int64),
        np.asarray(n, dtype=np.int64),
        torch.as_tensor(p, device="cuda"),
        begin,
        lengths,
    )


def load_base_10350():
    """Load the exact same 10,350 test sketches selected by stress29.py (seed 2901, 30/class)."""
    rng = np.random.default_rng(2901)
    sketches = []
    for y in range(345):
        with np.load(f"fastdata/test/{y:03}.npz") as d:
            n = d["n"]
            size = d["sizes"]
            xy = d["xy"].astype(np.float32)
            ids = d["ids"]
        a = np.r_[0, n.cumsum()]
        b = np.r_[0, size.cumsum()]
        for i in rng.choice(len(n), 30, replace=False):
            k = a[i]
            stop = a[i + 1]
            sketches.append((int(ids[i]), int(y), xy[b[k] : b[stop]].copy(), size[k:stop].copy()))
    assert len(sketches) == 10350
    return sketches


def gen_axis_samples(base_sketches, axis: str):
    if axis == "slip_s1_amp8":
        for id_, y, x, s, _m in stress29_samples("test"):
            yield int(id_), int(y), x, s
        return

    for kid, y, orig, sizes in base_sketches:
        for j in range(9):
            if j == 0:
                yield kid, y, orig, sizes
                continue
            if axis == "smooth_whole":
                rng = np.random.default_rng([321, kid, j])
                x = smooth_whole_sketch_numpy(orig, sizes, rng, wave_amp=6.5, stroke_shift=3.0, max_clip=8.0, passes=3)
            elif axis == "smooth_mild":
                rng = np.random.default_rng([322, kid, j])
                x = smooth_whole_sketch_numpy(orig, sizes, rng, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3)
            elif axis == "slip_s1_amp4":
                rng = np.random.default_rng([324, kid, j])
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=4.0, max_len=8)
            elif axis == "slip_s1_amp12":
                rng = np.random.default_rng([325, kid, j])
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=12.0, max_len=8)
            elif axis == "slip_multi_amp8":
                rng = np.random.default_rng([326, kid, j])
                s_idx = int(rng.integers(0, min(3, len(sizes))))
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=s_idx, amplitude=8.0, max_len=8)
            else:
                raise ValueError(axis)
            yield kid, y, x, sizes


def eval_axis(base_sketches, axis: str, save_top5_arms: tuple[str, ...] = ()):
    out_file = EVAL_DIR / f"axis_{axis}.json"
    if out_file.exists():
        print(f"Skip already evaluated axis {axis}", flush=True)
        return json.loads(out_file.read_text())

    tick = time.monotonic()
    d = pack_samples(gen_axis_samples(base_sketches, axis))
    ids, y, n = d[:3]
    assert len(ids) == 10350 * 9 and (ids.reshape(-1, 9) == ids[::9, None]).all()
    ref = np.arange(len(n) // 9) * 9

    report = {}
    collect = {}
    common = None

    for name, folder in ARMS.items():
        if not (folder / "model.pt").exists() or not (folder / "results.json").exists():
            continue
        top, prob = run_transformer(d, folder, return_top5=True)
        r = Replay(n, y, top, prob)
        if name in save_top5_arms:
            np.savez_compressed(
                EVAL_DIR / f"cache_{axis}_{name}.npz",
                ids=ids,
                y=y,
                n=n,
                top=top,
                prob=prob,
            )

        q3 = next(
            x["q"]
            for x in json.loads((folder / "results.json").read_text())["policies"]
            if x["rule"] == "confidence" and x["k"] == 3
        )
        fix3 = r.fixed(3)
        wrong = r.top[fix3, 0] != y
        score = np.where(wrong, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
        own = 1 + score[:, 1:].argmax(1)
        if common is None:
            # Shared hardest candidate picked by original50
            common = own

        report[name] = {}
        collect[name] = {}
        stop_conf3 = r.stop("confidence", q3)
        for key, which in [("clean", ref), ("random", ref + 1), ("shared", ref + common), ("own", ref + own)]:
            report[name][key] = {}
            collect[name][key] = {}
            for pol_name, j_idx in [("k3", fix3), ("full", r.end), ("confidence3", stop_conf3)]:
                hit = r.top[j_idx, 0] == y
                t_used = j_idx - r.start + 1
                harm = hit[ref] & ~hit[which] & (t_used[which] < t_used[ref])
                collect[name][key][pol_name] = hit[which]
                report[name][key][pol_name] = dict(
                    n=len(ref),
                    correct=int(hit[which].sum()),
                    acc=float(hit[which].mean()),
                    mean=float(t_used[which].mean()),
                    wrong_earlier=int(harm.sum()),
                    clean_correct=int(hit[ref].sum()),
                    wrong_earlier_rate=float(harm.sum() / max(1, int(hit[ref].sum()))),
                )

    pair_out = {}
    for a, b in [
        ("base", "smooth_only"),
        ("geometry", "smooth_geo"),
        ("ink", "smooth_geo"),
        ("geometry", "combo"),
        ("ink", "combo"),
        ("smooth_geo", "combo"),
    ]:
        if a in collect and b in collect:
            pair_out[f"{b}_vs_{a}"] = {
                key: {pol: paired(collect[a][key][pol], collect[b][key][pol]) for pol in collect[a][key]}
                for key in collect[a]
            }

    res = dict(axis=axis, elapsed_s=round(time.monotonic() - tick, 1), models=report, pairs=pair_out)
    write(res, out_file)
    print(f"Done axis={axis} in {res['elapsed_s']}s", flush=True)
    for mname, mres in report.items():
        print(
            f"  {mname:12s} | clean k3={mres['clean']['k3']['acc']*100:5.2f} "
            f"| rand k3={mres['random']['k3']['acc']*100:5.2f} "
            f"| own k3={mres['own']['k3']['acc']*100:5.2f} "
            f"| conf3 early_err(own)={mres['own']['confidence3']['wrong_earlier_rate']*100:5.2f}%",
            flush=True,
        )
    return res


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.14)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Building 103,500 paired clean comparison...", flush=True)
    build_clean_paired()

    print("2. Loading 10,350 base sketches...", flush=True)
    base_sketches = load_base_10350()

    axes = (
        sys.argv[1:]
        if len(sys.argv) > 1
        else ["smooth_whole", "smooth_mild", "slip_s1_amp8", "slip_multi_amp8", "slip_s1_amp4", "slip_s1_amp12"]
    )
    # Save compact top-5 caches on key axes for Bonus 2 joint cross-view + risk31 policy evaluation
    save_arms = ("geometry", "ink", "smooth_geo", "combo")
    for ax in axes:
        eval_axis(base_sketches, ax, save_top5_arms=save_arms if ax in ("smooth_whole", "slip_s1_amp8", "slip_multi_amp8") else ())


if __name__ == "__main__":
    main()
