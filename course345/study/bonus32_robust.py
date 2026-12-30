"""Bonus 2 panoramic defense audit:
Combines Training-Side Defenses (geometry vs ink vs smooth_geo vs combo) x
Inference-Side Defenses (Confidence vs TTA-Confidence vs Wait-Self vs Wait-Self+TTA-Stab vs
Wait-CrossView vs Wait-CrossView+TTA-Stab vs Wait-CrossView+TTA-Stab+RiskPenalty)
across 3 distinct perturbation axes on the frozen 10,350-sketch test pool:
  1. smooth_whole    : Whole-Sketch Smooth Hand-Tremor (all strokes, L_inf <= 8)
  2. slip_s1_amp8    : Single-Position Stroke-1 Local Slip (+/-8, exact stress29)
  3. slip_multi_amp8 : Multi-Position Local Slip (random stroke in first 3 strokes, +/-8)

Strict anti-inflation audit:
  - All thresholds strictly calibrated on clean validation sketches ONLY (never refit on test shift).
  - Reports BOTH full accuracy & premature-mistake rate AND decomposes:
    * genuinely rescued (wrong -> right) vs merely delayed error (early-wrong -> later/same-wrong)
    * common clean-correct subset paired comparison + 95% influence-function CI.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study.drift32 import smooth_whole_sketch_torch
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.drift32_vision import rasterize_128
from study.fast_eval import Replay, write
from study.fast_train import model
from study.tta32_wait import (
    K_LIST,
    base_history_feats,
    crossview_feats,
    prior_feats,
    score_wait,
    stop_with_urgency,
)

ROOT = Path("runs/drift32/bonus2_panoramic")
TTA_DIR = Path("runs/drift32/tta_wait")

ARM_CKPTS = {
    "geometry": Path("runs/aug29/geometry/model.pt"),
    "ink": Path("runs/aug29/ink/model.pt"),
    "smooth_only": Path("runs/drift32/smooth_only/model.pt"),
    "smooth_geo": Path("runs/drift32/smooth_geo/model.pt"),
    "combo": Path("runs/drift32/combo/model.pt"),
}


@torch.inference_mode()
def infer_r18_on_axis(base_sketches, axis: str, r18_ckpt: Path, cache_path: Path):
    """Run frozen 128px ResNet-18 on every prefix of every perturbed candidate for cross-view wait."""
    if cache_path.exists():
        z = np.load(cache_path)
        return z["ids"], z["n"], z["y"], z["top"], z["prob"]

    tick = time.monotonic()
    net = model("resnet18", 128)
    net.load_state_dict(torch.load(r18_ckpt, map_location="cpu", weights_only=True))
    net.eval()

    ids_l, y_l, n_l = [], [], []
    buf_imgs = []
    tops, probs = [], []

    def flush():
        if not buf_imgs:
            return
        arr = np.stack(buf_imgs, axis=0)
        x = torch.as_tensor(arr, device="cuda").float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        v, c = logits.float().softmax(1).topk(5)
        tops.append(c.cpu().numpy().astype(np.int16))
        probs.append(v.cpu().numpy())
        buf_imgs.clear()

    cv2.setNumThreads(1)
    for kid, y, xy, sizes in gen_axis_samples(base_sketches, axis):
        ids_l.append(kid)
        y_l.append(y)
        n_l.append(len(sizes))
        ends = np.cumsum(sizes)
        for s_end_i in range(len(sizes)):
            h = int(ends[s_end_i])
            buf_imgs.append(rasterize_128(xy[:h], sizes[: s_end_i + 1]))
            if len(buf_imgs) == 256:
                flush()
    flush()
    ids = np.asarray(ids_l, dtype=np.int64)
    y = np.asarray(y_l, dtype=np.int64)
    n = np.asarray(n_l, dtype=np.int64)
    top = np.concatenate(tops, axis=0)
    prob = np.concatenate(probs, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, ids=ids, n=n, y=y, top=top, prob=prob)
    print(f"Cached R18 on axis={axis} ({len(top)} prefixes) in {time.monotonic()-tick:.1f}s", flush=True)
    return ids, n, y, top, prob


@torch.inference_mode()
def infer_transformer_tta_on_packed(net: nn.Module, packed, k_copies: int = 4):
    """Run orig + K=4 gentle smooth jitter copies on packed perturbed axis to get TTA & 8-dim stability."""
    ids, y, n, points, start, length = packed
    total = len(length)
    orig_top = np.empty((total, 5), dtype=np.int16)
    orig_prob = np.empty((total, 5), dtype=np.float32)
    tta_top = np.empty((total, 5), dtype=np.int16)
    tta_prob = np.empty((total, 5), dtype=np.float32)
    stab = np.empty((total, 8), dtype=np.float16)

    groups = np.searchsorted([16, 32, 48, 64, 96, 128, 192, 256, 384, 512], length)
    gen = torch.Generator(device="cuda").manual_seed(32999)
    for g in np.unique(groups):
        take = np.flatnonzero(groups == g)
        max_len = int(length[take].max())
        bsize = min(256, max(1, 8192 // max(1, max_len)))
        for i in range(0, len(take), bsize):
            ix = take[i : i + bsize]
            count = torch.as_tensor(length[ix], device="cuda")
            b = len(ix)
            l = int(length[ix].max())
            j = torch.arange(l, device="cuda")[None, :]
            offset = torch.as_tensor(start[ix], device="cuda")[:, None]
            x_orig = points[torch.where(j < count[:, None], offset + j, len(points) - 1)]
            visible = j < count[:, None]
            end = x_orig[..., 2].bool() & visible
            st_mask = F.pad(end[:, :-1], (1, 0), value=True) & visible

            copies = [x_orig]
            for _ in range(k_copies):
                xy_j = smooth_whole_sketch_torch(
                    x_orig[..., :2], visible, st_mask, end, gen,
                    prob=1.0, wave_amp=3.0, stroke_shift=1.2, max_clip=4.5, passes=3, min_scale=0.60,
                )
                copies.append(torch.cat([xy_j, x_orig[..., 2:3]], dim=-1))
            big_x = torch.cat(copies, dim=0)
            big_len = count.repeat(1 + k_copies)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(big_x, big_len)
            probs = logits.float().softmax(-1).view(1 + k_copies, b, 345)
            p0 = probs[0]
            pj = probs[1:]
            p_tta = 0.40 * p0 + (0.60 / k_copies) * pj.sum(0)
            v0, c0 = p0.topk(5, dim=-1)
            vt, ct = p_tta.topk(5, dim=-1)

            pred0 = c0[:, 0]
            predj = pj.argmax(-1)
            agree_rate = (predj == pred0[None, :]).float().mean(0)
            all_preds = torch.cat([pred0[None, :], predj], dim=0)
            consensus = (all_preds[:, None, :] == all_preds[None, :, :]).float().sum(0).max(0).values / float(1 + k_copies)
            p_on_orig = pj.gather(2, pred0[None, :, None].expand(k_copies, b, 1)).squeeze(-1)
            l1 = (pj - p0[None, :, :]).abs().sum(-1)
            tta_on_orig = p_tta.gather(1, pred0[:, None]).squeeze(-1)
            feat8 = torch.stack(
                [agree_rate, consensus, p_on_orig.mean(0), p_on_orig.min(0).values, p_on_orig.std(0, unbiased=False),
                 l1.mean(0), l1.max(0).values, v0[:, 0] - tta_on_orig],
                dim=-1,
            )
            orig_top[ix] = c0.cpu().numpy().astype(np.int16)
            orig_prob[ix] = v0.cpu().numpy()
            tta_top[ix] = ct.cpu().numpy().astype(np.int16)
            tta_prob[ix] = vt.cpu().numpy()
            stab[ix] = feat8.cpu().numpy().astype(np.float16)

    return orig_top, orig_prob, tta_top, tta_prob, stab


def metrics_for_stop(r: Replay, j_stop: np.ndarray, ref: np.ndarray, which: np.ndarray) -> dict:
    hit = r.top[j_stop, 0] == r.y
    t_used = j_stop - r.start + 1
    clean_ok = hit[ref]
    pert_ok = hit[which]
    t_clean = t_used[ref]
    t_pert = t_used[which]

    early_wrong = clean_ok & (~pert_ok) & (t_pert < t_clean)
    same_wrong = clean_ok & (~pert_ok) & (t_pert == t_clean)
    later_wrong = clean_ok & (~pert_ok) & (t_pert > t_clean)
    return dict(
        clean_acc=float(clean_ok.mean()),
        clean_mean=float(t_clean.mean()),
        clean_correct=int(clean_ok.sum()),
        acc=float(pert_ok.mean()),
        mean=float(t_pert.mean()),
        early_wrong=int(early_wrong.sum()),
        same_wrong=int(same_wrong.sum()),
        later_wrong=int(later_wrong.sum()),
        early_wrong_rate=float(early_wrong.sum() / max(1, int(clean_ok.sum()))),
        _clean_ok=clean_ok,
        _early_wrong=early_wrong,
        _pert_ok=pert_ok,
    )


def pair_rate_diff(a: dict, b: dict) -> dict:
    c1, e1 = a["_clean_ok"], a["_early_wrong"]
    c2, e2 = b["_clean_ok"], b["_early_wrong"]
    r1 = e1.sum() / max(1, c1.sum())
    r2 = e2.sum() / max(1, c2.sum())
    inf = (e2 - c2 * r2) / max(1e-6, c2.mean()) - (e1 - c1 * r1) / max(1e-6, c1.mean())
    se = float(inf.std(ddof=1) / np.sqrt(len(c1)))
    both = c1 & c2
    rescued = int((both & e1 & b["_pert_ok"]).sum())
    delayed_only = int((both & e1 & (~b["_pert_ok"]) & (~e2)).sum())
    return dict(
        delta_pp=float(100 * (r2 - r1)),
        lo_pp=float(100 * (r2 - r1 - 1.96 * se)),
        hi_pp=float(100 * (r2 - r1 + 1.96 * se)),
        both_clean_ok=int(both.sum()),
        before_both=float(e1[both].mean()),
        after_both=float(e2[both].mean()),
        prevented=int((both & e1 & (~e2)).sum()),
        genuinely_rescued=rescued,
        delayed_still_wrong=delayed_only,
        introduced=int((both & (~e1) & e2).sum()),
    )


def clean_dict(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_axis(base_sketches, axis: str, arms: list[str], r18_ckpt: Path, r18_tag: str = "r18_orig"):
    out_file = ROOT / f"panoramic_{axis}_{r18_tag}.json"
    if out_file.exists():
        print(f"Already done {out_file}", flush=True)
        return json.loads(out_file.read_text())

    r_ids, r_n, r_y, r_top, r_prob = infer_r18_on_axis(
        base_sketches, axis, r18_ckpt, ROOT / f"r18_cache_{axis}_{r18_tag}.npz"
    )
    packed = pack_samples(gen_axis_samples(base_sketches, axis))
    ids, y, n = packed[:3]
    assert np.array_equal(ids, r_ids) and np.array_equal(n, r_n) and np.array_equal(y, r_y)
    ref = np.arange(len(n) // 9) * 9

    masks = {
        "self": np.r_[np.ones(11), np.zeros(8), np.zeros(6), np.zeros(10)],
        "self_tta": np.r_[np.ones(11), np.ones(8), np.zeros(6), np.zeros(10)],
        "self_prior_tta": np.r_[np.ones(11), np.ones(8), np.ones(6), np.zeros(10)],
        "crossview": np.r_[np.ones(11), np.zeros(8), np.zeros(6), np.ones(10)],
        "crossview_tta": np.r_[np.ones(11), np.ones(8), np.zeros(6), np.ones(10)],
        "crossview_prior_tta": np.r_[np.ones(11), np.ones(8), np.ones(6), np.ones(10)],
    }

    report = {}
    raw_store = {}
    common_own = None

    for arm in arms:
        tta_res_path = TTA_DIR / arm / "results.json"
        tta_mod_path = TTA_DIR / arm / "wait_models.pt"
        if not tta_res_path.exists() or not tta_mod_path.exists():
            print(f"Skip arm {arm} (missing TTA wait artifacts)", flush=True)
            continue

        net = model("transformer", 64)
        net.load_state_dict(torch.load(ARM_CKPTS[arm], map_location="cpu", weights_only=True))
        net.eval()
        ot, op, tt, tp, stab = infer_transformer_tta_on_packed(net, packed, k_copies=4)
        del net
        torch.cuda.empty_cache()

        r_orig = Replay(n, y, ot, op)
        r_tta = Replay(n, y, tt, tp)
        fix3 = r_orig.fixed(3)
        wrong3 = r_orig.top[fix3, 0] != y
        sc3 = np.where(wrong3, r_orig.confidence[fix3], -r_orig.confidence[fix3]).reshape(-1, 9)
        own = 1 + sc3[:, 1:].argmax(1)
        if common_own is None:
            common_own = own

        bundle = torch.load(tta_mod_path, map_location="cpu", weights_only=False)
        mu, sd, prior_tbl = bundle["mu"], bundle["sd"], bundle["prior_tbl"]
        tta_cfg = json.loads(tta_res_path.read_text())["policies"]

        f_self = base_history_feats(n, ot, op)
        f_stab = stab.astype(np.float32)
        f_prior = prior_feats(n, ot, op, prior_tbl)
        f_cv = crossview_feats(ot, op, r_top, r_prob)
        x_norm = (np.hstack([f_self, f_stab, f_prior, f_cv]).astype(np.float32) - mu) / sd

        report[arm] = {}
        raw_store[arm] = {}

        for k in (2, 3, 5):
            k_str = str(k)
            report[arm][k_str] = {}
            raw_store[arm][k_str] = {}

            # 1. Confidence & TTA-Confidence (frozen clean threshold)
            qc = tta_cfg["confidence"][k_str]["q"]
            qt = tta_cfg["tta_confidence"][k_str]["q"]
            j_conf = stop_with_urgency(r_orig, r_orig.confidence, qc)
            j_tta_c = stop_with_urgency(r_tta, r_tta.confidence, qt)

            for pname, rep_obj, j_vec in [("confidence", r_orig, j_conf), ("tta_confidence", r_tta, j_tta_c)]:
                report[arm][k_str][pname] = {}
                raw_store[arm][k_str][pname] = {}
                for c_name, which in [("random", ref + 1), ("shared", ref + common_own), ("own", ref + own)]:
                    m = metrics_for_stop(rep_obj, j_vec, ref, which)
                    raw_store[arm][k_str][pname][c_name] = m
                    report[arm][k_str][pname][c_name] = clean_dict(m)

            # 2. Wait-MLP modes (ensemble average of 3 seeds' urgency, using median seed threshold or mean across 3 seeds)
            for mode, mvec in masks.items():
                mvec = mvec.astype(np.float32)
                x_m = x_norm * mvec
                seed_states = bundle["models"][mode]
                seed_cfgs = tta_cfg[mode][k_str]["seeds"]

                # Evaluate each of the 3 seeds and average metrics; store seed 0 raw for paired breakdown
                agg = {c_name: [] for c_name in ("random", "shared", "own")}
                seed0_raw = {}
                for s_i, (sd_state, scfg) in enumerate(zip(seed_states, seed_cfgs)):
                    w_net = nn.Sequential(
                        nn.Linear(x_norm.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)
                    ).cuda()
                    w_net.load_state_dict(sd_state)
                    w_net.eval()
                    urg = score_wait(w_net, x_m)
                    j_w = stop_with_urgency(r_orig, urg, scfg["q"])
                    for c_name, which in [("random", ref + 1), ("shared", ref + common_own), ("own", ref + own)]:
                        m = metrics_for_stop(r_orig, j_w, ref, which)
                        agg[c_name].append(m)
                        if s_i == 0:
                            seed0_raw[c_name] = m

                report[arm][k_str][mode] = {}
                raw_store[arm][k_str][mode] = seed0_raw
                for c_name in ("random", "shared", "own"):
                    ms = agg[c_name]
                    report[arm][k_str][mode][c_name] = {
                        key: float(np.mean([x[key] for x in ms]))
                        for key in ("clean_acc", "clean_mean", "acc", "mean", "early_wrong_rate", "early_wrong", "same_wrong", "later_wrong")
                    }

    # Build paired comparisons (own & shared targeted at k=3)
    paired_out = {}
    for arm in report:
        if "3" not in raw_store[arm]:
            continue
        paired_out[arm] = {}
        for a, b in [
            ("confidence", "tta_confidence"),
            ("confidence", "self_tta"),
            ("self", "self_tta"),
            ("crossview", "crossview_tta"),
            ("confidence", "crossview_tta"),
            ("confidence", "crossview_prior_tta"),
        ]:
            if a in raw_store[arm]["3"] and b in raw_store[arm]["3"]:
                paired_out[arm][f"{b}_vs_{a}"] = {
                    c_name: pair_rate_diff(raw_store[arm]["3"][a][c_name], raw_store[arm]["3"][b][c_name])
                    for c_name in ("random", "own")
                }

    # Cross-arm comparison: geometry+confidence vs combo+crossview_tta (full stack defense)
    cross_arm = {}
    if "geometry" in raw_store and "combo" in raw_store:
        for c_name in ("random", "shared", "own"):
            cross_arm[f"combo_cv_tta_vs_geo_conf_{c_name}"] = pair_rate_diff(
                raw_store["geometry"]["3"]["confidence"][c_name],
                raw_store["combo"]["3"]["crossview_tta"][c_name],
            )
            cross_arm[f"combo_self_tta_vs_geo_conf_{c_name}"] = pair_rate_diff(
                raw_store["geometry"]["3"]["confidence"][c_name],
                raw_store["combo"]["3"]["self_tta"][c_name],
            )

    res = dict(axis=axis, r18_tag=r18_tag, models=report, paired_within_arm=paired_out, paired_cross_arm=cross_arm)
    write(res, out_file)
    print(f"=== Bonus 2 Panoramic DONE ({axis}, {r18_tag}) ===", flush=True)
    for arm in report:
        r3 = report[arm]["3"]
        print(
            f"  {arm:10s} | own k=3 early_err: conf={r3['confidence']['own']['early_wrong_rate']*100:5.2f}% "
            f"tta_c={r3['tta_confidence']['own']['early_wrong_rate']*100:5.2f}% "
            f"self={r3['self']['own']['early_wrong_rate']*100:5.2f}% "
            f"self+TTA={r3['self_tta']['own']['early_wrong_rate']*100:5.2f}% "
            f"CV={r3['crossview']['own']['early_wrong_rate']*100:5.2f}% "
            f"CV+TTA={r3['crossview_tta']['own']['early_wrong_rate']*100:5.2f}% "
            f"| acc(CV+TTA)={r3['crossview_tta']['own']['acc']*100:5.2f}%",
            flush=True,
        )
    return res


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.16)
    ROOT.mkdir(parents=True, exist_ok=True)
    base_sk = load_base_10350()
    arms = [a for a in ("geometry", "ink", "smooth_only", "smooth_geo", "combo") if (TTA_DIR / a / "results.json").exists()]
    axes = sys.argv[1:] if len(sys.argv) > 1 else ["smooth_whole", "slip_s1_amp8", "slip_multi_amp8"]
    for ax in axes:
        run_axis(base_sk, ax, arms, Path("long50/runs/resnet18/model.pt"), r18_tag="r18_orig")
    # If trajectory-preprocessed ResNet-18 (r18_combo or r18_smooth) is ready, also test upgraded dual-view!
    for vtag in ("r18_smooth", "r18_combo"):
        vckpt = Path(f"runs/drift32/vision/{vtag}/model.pt")
        if vckpt.exists():
            for ax in ("smooth_whole", "slip_s1_amp8"):
                run_axis(base_sk, ax, [a for a in ("geometry", "combo") if a in arms], vckpt, r18_tag=vtag)


if __name__ == "__main__":
    main()
