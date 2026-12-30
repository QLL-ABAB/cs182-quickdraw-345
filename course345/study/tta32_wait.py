"""Bonus 1 & Bonus 2 unified upgrade: Test-Time Smooth-Tremor Stability (TTA-Stability) for
adaptive early stopping (single-model & cross-view) and premature-mistake defense.

Core idea:
At observed prefix S(1:t), run the lightweight 0.80M Coord Transformer on:
  - original prefix (1 view)
  - K=4 gentle whole-sketch smooth-drifted copies (wave_amp=3.0, shift=1.2, clip=4.5)
Extract BOTH:
  1. TTA-averaged classification probability (0.40 * orig + 0.15 * sum_4 jitter)
  2. 8-dim trajectory local-stability features (agree_rate, consensus, orig_prob mean/min/std,
     exact 345-class mean/max L1 sensitivity, confidence drop)

Controlled equal-width 3-seed Wait-MLP ablations (all unused feature slots zero-masked so
network width & parameter count are 100% matched across arms):
  - self                 : single Coord Transformer history only (NO vision model)
  - self_tta             : single Coord Transformer + 8-dim TTA-Stability (NO vision model)
  - self_prior           : single Coord Transformer + train-only class stroke-count prior
  - self_prior_tta       : single Coord Transformer + class prior + TTA-Stability
  - crossview            : Coord Transformer + ResNet-18 dual-view scores & agreement
  - crossview_tta        : Coord Transformer + ResNet-18 dual-view + TTA-Stability
  - crossview_prior_tta  : Coord Transformer + ResNet-18 dual-view + class prior + TTA-Stability
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study.drift32 import smooth_whole_sketch_torch
from study.fast_eval import Replay, write
from study.fast_train import Data, model
from study.long_compare import paired

ROOT = Path("runs/drift32/tta_wait")
SEEDS = (42, 73, 91)
K_LIST = (2, 3, 5, 7)


@torch.inference_mode()
def extract_split_tta(
    net: nn.Module,
    split: str,
    out_npz: Path,
    k_copies: int = 4,
    wave_amp: float = 3.0,
    stroke_shift: float = 1.2,
    max_clip: float = 4.5,
) -> Path:
    """Run original + K smooth-drifted forward passes on every prefix of split (511k prefixes)."""
    if out_npz.exists():
        print(f"Reuse existing TTA cache: {out_npz}", flush=True)
        return out_npz

    tick = time.monotonic()
    data = Data(split, True)
    total_pref = int(data.end[-1])
    rows = np.repeat(np.arange(len(data.n)), data.n)
    t_arr = np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in data.n])
    assert len(rows) == total_pref

    orig_top = np.empty((total_pref, 5), dtype=np.int16)
    orig_prob = np.empty((total_pref, 5), dtype=np.float32)
    tta_top = np.empty((total_pref, 5), dtype=np.int16)
    tta_prob = np.empty((total_pref, 5), dtype=np.float32)
    stab = np.empty((total_pref, 8), dtype=np.float16)

    # Group by prefix point length for minimal padding
    ix_all = data.first[rows] + t_arr - 1
    pt_lens = data.b[ix_all + 1] - data.start[rows]
    groups = np.searchsorted([16, 32, 48, 64, 96, 128, 192, 256, 384, 512], pt_lens)

    gen = torch.Generator(device="cuda").manual_seed(32777 if split == "val" else 32888)
    done = 0
    for g in np.unique(groups):
        pool = np.flatnonzero(groups == g)
        max_len = int(pt_lens[pool].max())
        # Account for (1 + k_copies) multiplier in effective batch size
        bsize = min(256, max(1, 8192 // max(1, max_len)))
        for s_i in range(0, len(pool), bsize):
            idx = pool[s_i : s_i + bsize]
            x_orig, lengths = data.make(rows[idx], t_arr[idx], aug=False)
            b, l = x_orig.shape[:2]
            j_idx = torch.arange(l, device="cuda")[None, :]
            visible = j_idx < lengths[:, None]
            end = x_orig[..., 2].bool() & visible
            start = F.pad(end[:, :-1], (1, 0), value=True) & visible

            # Build (1 + K) copies in one fused batch: [orig, jitter_1, ..., jitter_K]
            copies = [x_orig]
            for _ in range(k_copies):
                xy_j = smooth_whole_sketch_torch(
                    x_orig[..., :2],
                    visible,
                    start,
                    end,
                    gen,
                    prob=1.0,
                    wave_amp=wave_amp,
                    stroke_shift=stroke_shift,
                    max_clip=max_clip,
                    passes=3,
                    min_scale=0.60,
                )
                copies.append(torch.cat([xy_j, x_orig[..., 2:3]], dim=-1))

            big_x = torch.cat(copies, dim=0)
            big_len = lengths.repeat(1 + k_copies)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(big_x, big_len)
            probs = logits.float().softmax(dim=-1).view(1 + k_copies, b, 345)

            p0 = probs[0]          # (B, 345)
            pj = probs[1:]         # (K, B, 345)
            p_tta = 0.40 * p0 + (0.60 / k_copies) * pj.sum(dim=0)

            v0, c0 = p0.topk(5, dim=-1)
            vt, ct = p_tta.topk(5, dim=-1)

            # 8 stability features
            pred0 = c0[:, 0]                      # (B,)
            predj = pj.argmax(dim=-1)             # (K, B)
            agree_rate = (predj == pred0[None, :]).float().mean(dim=0)

            # Consensus vote fraction among all (1+K) views
            all_preds = torch.cat([pred0[None, :], predj], dim=0)  # (1+K, B)
            eq_mat = (all_preds[:, None, :] == all_preds[None, :, :]).float().sum(dim=0)  # (1+K, B)
            consensus = eq_mat.max(dim=0).values / float(1 + k_copies)

            # Probability assigned to original top-1 class across K jitter views
            p_on_orig = pj.gather(2, pred0[None, :, None].expand(k_copies, b, 1)).squeeze(-1)  # (K, B)
            p_orig_mean = p_on_orig.mean(dim=0)
            p_orig_min = p_on_orig.min(dim=0).values
            p_orig_std = p_on_orig.std(dim=0, unbiased=False)

            # Exact 345-class L1 distribution sensitivity
            l1 = (pj - p0[None, :, :]).abs().sum(dim=-1)  # (K, B) in [0, 2]
            mean_l1 = l1.mean(dim=0)
            max_l1 = l1.max(dim=0).values

            # Confidence drop from orig to TTA on orig top-1 class
            tta_on_orig = p_tta.gather(1, pred0[:, None]).squeeze(-1)
            conf_drop = v0[:, 0] - tta_on_orig

            feat8 = torch.stack(
                [agree_rate, consensus, p_orig_mean, p_orig_min, p_orig_std, mean_l1, max_l1, conf_drop],
                dim=-1,
            )

            orig_top[idx] = c0.cpu().numpy().astype(np.int16)
            orig_prob[idx] = v0.cpu().numpy()
            tta_top[idx] = ct.cpu().numpy().astype(np.int16)
            tta_prob[idx] = vt.cpu().numpy()
            stab[idx] = feat8.cpu().numpy().astype(np.float16)

            done += b
            if done % 100000 < b:
                print(f"  TTA extract {split}: {done}/{total_pref} ({time.monotonic()-tick:.1f}s)", flush=True)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=data.ids,
        n=data.n,
        y=data.y,
        orig_top=orig_top,
        orig_prob=orig_prob,
        tta_top=tta_top,
        tta_prob=tta_prob,
        stab=stab,
    )
    tmp.replace(out_npz)
    print(f"Saved TTA cache {out_npz} in {time.monotonic()-tick:.1f}s", flush=True)
    return out_npz


def compute_train_stroke_prior() -> np.ndarray:
    """Train-only survival table P(T >= t+1 | T >= t, class=c) for t=1..20 (zero val/test leakage)."""
    counts = np.zeros((345, 25), dtype=np.float64)
    for y in range(345):
        with np.load(f"fastdata/train/{y:03}.npz") as z:
            ns = z["n"]
        for t in range(1, 25):
            counts[y, t] = float((ns >= t).sum())
    # P(has at least one more stroke | reached stroke t, class=y)
    # Smooth slightly with Laplace prior (+1 / +2)
    surv1 = np.zeros((345, 22), dtype=np.float32)
    surv2 = np.zeros((345, 22), dtype=np.float32)
    mean_rem = np.zeros((345, 22), dtype=np.float32)
    for y in range(345):
        with np.load(f"fastdata/train/{y:03}.npz") as z:
            ns = z["n"]
        for t in range(1, 22):
            mask = ns >= t
            denom = float(mask.sum()) + 2.0
            surv1[y, t] = float((ns >= t + 1).sum() + 1.0) / denom
            surv2[y, t] = float((ns >= t + 2).sum() + 1.0) / denom
            rem = np.maximum(0, ns[mask] - t).mean() if mask.any() else 0.0
            mean_rem[y, t] = float(rem) / 10.0
    return np.stack([surv1, surv2, mean_rem], axis=-1)  # (345, 22, 3)


def base_history_feats(n: np.ndarray, top: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Build standard 11-dim single-model causal history features."""
    r = Replay(n, np.zeros(len(n), dtype=np.int64), top, prob)
    step = (r.idx - np.repeat(r.start, n) + 1).astype(np.float32)
    c1 = prob[:, 0]
    c2 = prob[:, 1]
    margin = c1 - c2
    rem = np.clip(1.0 - prob.sum(1), 0.0, 1.0)
    ent = -(prob * np.log(np.clip(prob, 1e-7, 1.0))).sum(1) - rem * np.log(np.clip(rem / 340.0, 1e-7, 1.0))

    prev = np.maximum(r.idx - 1, np.repeat(r.start, n))
    is_first = (step == 1.0)
    same_prev = np.where(is_first, 0.0, (top[:, 0] == top[prev, 0]).astype(np.float32))
    d_c1 = np.where(is_first, 0.0, c1 - c1[prev])
    d_margin = np.where(is_first, 0.0, margin - margin[prev])
    d_ent = np.where(is_first, 0.0, ent - ent[prev])

    # Consecutive agreement run length
    run = np.ones(len(step), dtype=np.float32)
    for i in range(1, len(step)):
        if step[i] > 1.0 and top[i, 0] == top[i - 1, 0]:
            run[i] = run[i - 1] + 1.0

    return np.column_stack(
        [
            step / 10.0,
            np.log1p(step),
            c1,
            c2,
            margin,
            ent / 6.0,
            same_prev,
            np.minimum(run, 10.0) / 10.0,
            d_c1,
            d_margin,
            d_ent / 6.0,
        ]
    ).astype(np.float32)


def prior_feats(n: np.ndarray, top: np.ndarray, prob: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Lookup expected continuation probability weighted by current top-5 class probabilities."""
    r_start = np.repeat(np.r_[0, n.cumsum()[:-1]], n)
    step = np.clip(np.arange(int(n.sum())) - r_start + 1, 1, 21)
    # table: (345, 22, 3)
    top1_vals = table[top[:, 0], step]  # (M, 3)
    # Probability-weighted expectation over top-5
    w = prob / np.clip(prob.sum(1, keepdims=True), 1e-6, None)
    weighted = np.zeros((len(step), 3), dtype=np.float32)
    for j in range(5):
        weighted += w[:, j : j + 1] * table[top[:, j], step]
    return np.hstack([top1_vals, weighted]).astype(np.float32)  # (M, 6)


def crossview_feats(top_a, prob_a, top_b, prob_b) -> np.ndarray:
    """Cross-view score + agreement features between Coord Transformer (a) and ResNet-18 (b)."""
    b1 = prob_b[:, 0]
    b2 = prob_b[:, 1]
    bm = b1 - b2
    rem_b = np.clip(1.0 - prob_b.sum(1), 0.0, 1.0)
    ent_b = -(prob_b * np.log(np.clip(prob_b, 1e-7, 1.0))).sum(1) - rem_b * np.log(np.clip(rem_b / 340.0, 1e-7, 1.0))

    same_top1 = (top_a[:, 0] == top_b[:, 0]).astype(np.float32)
    a_in_b5 = (top_b == top_a[:, 0:1]).any(1).astype(np.float32)
    b_in_a5 = (top_a == top_b[:, 0:1]).any(1).astype(np.float32)
    p_b_on_a1 = np.where(top_b == top_a[:, 0:1], prob_b, 0.0).sum(1)
    p_a_on_b1 = np.where(top_a == top_b[:, 0:1], prob_a, 0.0).sum(1)
    overlap = (top_a[:, :, None] == top_b[:, None, :]).any(2).sum(1).astype(np.float32) / 5.0
    return np.column_stack(
        [b1, b2, bm, ent_b / 6.0, same_top1, a_in_b5, b_in_a5, p_b_on_a1, p_a_on_b1, overlap]
    ).astype(np.float32)  # (M, 10)


def fit_wait_mlp(x_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> nn.Module:
    """Standard 2-Layer Wait-MLP (D -> 64 -> 32 -> 3) predicting next-stroke delta in {-1, 0, +1}."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x_tr.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    xt = torch.from_numpy(x_tr).cuda()
    yt = torch.from_numpy(y_tr).cuda()
    for _ep in range(12):
        perm = torch.randperm(len(xt), device="cuda")
        for b in perm.split(2048):
            loss = F.cross_entropy(net(xt[b]), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def score_wait(net: nn.Module, x: np.ndarray) -> np.ndarray:
    """Urgency = -(P(gain=+1) - P(loss=-1)) so higher urgency -> stop earlier."""
    out = np.empty(len(x), dtype=np.float32)
    for i in range(0, len(x), 32768):
        p = net(torch.from_numpy(x[i : i + 32768]).cuda()).softmax(-1).cpu().numpy()
        # class 0: -1 (turns wrong), class 1: 0 (same), class 2: +1 (corrected)
        out[i : i + 32768] = -(p[:, 2] - p[:, 0])
    return out


def calibrate_threshold(r: Replay, urgency: np.ndarray, k_target: int) -> float:
    target_mean = float(r.measure(r.fixed(k_target))["mean"])
    lo, hi = float(urgency.min()) - 1e-4, float(urgency.max()) + 1e-4
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        # Higher threshold q => harder to stop => larger mean strokes
        j = stop_with_urgency(r, urgency, mid)
        if float((j - r.start + 1).mean()) < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def stop_with_urgency(r: Replay, urgency: np.ndarray, q: float) -> np.ndarray:
    # Force stop at final stroke of each sketch
    flag = urgency >= q
    flag[r.end] = True
    # Vectorized first-True index per sketch
    idx_all = np.where(flag, r.idx, r.idx[-1] + 1)
    # Reduce minimum per sketch segment via np.minimum.reduceat
    return np.minimum.reduceat(idx_all, r.start)


def run_ablation(arm_name: str, ckpt_path: Path, r18_dir: Path) -> dict:
    """Run full equal-width 3-seed Bonus 1 ablation for a given Coord Transformer checkpoint."""
    out_dir = ROOT / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "results.json").exists():
        print(f"Already completed TTA wait ablation for {arm_name}", flush=True)
        return json.loads((out_dir / "results.json").read_text())

    net = model("transformer", 64)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    net.eval()

    val_cache = extract_split_tta(net, "val", out_dir / "val_tta.npz")
    test_cache = extract_split_tta(net, "test", out_dir / "test_tta.npz")
    del net
    torch.cuda.empty_cache()

    prior_tbl = compute_train_stroke_prior()

    def build_block(cache_path: Path, split: str):
        z = np.load(cache_path)
        n = z["n"]
        y = z["y"]
        ids = z["ids"]
        ot, op = z["orig_top"], z["orig_prob"]
        tt, tp = z["tta_top"], z["tta_prob"]
        st = z["stab"].astype(np.float32)

        rz = np.load(r18_dir / f"{split}.npz")
        assert np.array_equal(rz["ids"], ids) and np.array_equal(rz["n"], n)
        rt, rp = rz["top"], rz["prob"]

        f_self = base_history_feats(n, ot, op)      # 0..11  (11)
        f_stab = st                                 # 11..19 (8)
        f_prior = prior_feats(n, ot, op, prior_tbl) # 19..25 (6)
        f_cv = crossview_feats(ot, op, rt, rp)      # 25..35 (10)
        x_full = np.hstack([f_self, f_stab, f_prior, f_cv]).astype(np.float32)  # 35 dims total
        return ids, n, y, Replay(n, y, ot, op), Replay(n, y, tt, tp), (ot, op, tt, tp), x_full

    v_ids, v_n, v_y, v_orig, v_tta, (v_ot, v_op, v_tt, v_tp), v_x = build_block(val_cache, "val")
    t_ids, t_n, t_y, t_orig, t_tta, (_t_ot, _t_op, _t_tt, _t_tp), t_x = build_block(test_cache, "test")

    # Standardize using val-fit split only (200/class = 69,000 drawings; last 100/class = 34,500 calibration)
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()
    row_of_pref = np.repeat(np.arange(len(v_n)), v_n)
    is_fit_row = np.isin(row_of_pref, fit_rows)
    is_nonfinal = np.ones(len(v_x), dtype=bool)
    is_nonfinal[v_orig.end] = False
    tr_mask = is_fit_row & is_nonfinal

    # Standardize continuous features on train-wait split only
    mu = v_x[tr_mask].mean(0)
    sd = np.maximum(v_x[tr_mask].std(0), 1e-4)
    v_x = (v_x - mu) / sd
    t_x = (t_x - mu) / sd

    # Target: next-stroke accuracy delta in {-1, 0, +1} -> class {0, 1, 2}
    hit_now = (v_orig.top[:, 0] == np.repeat(v_y, v_n)).astype(np.int64)
    hit_next = np.empty_like(hit_now)
    hit_next[:-1] = hit_now[1:]
    hit_next[-1] = hit_now[-1]
    y_delta = (hit_next - hit_now + 1)[tr_mask]  # 0, 1, 2

    # Calibration subset replay
    cal_mask_rows = np.zeros(len(v_n), dtype=bool)
    cal_mask_rows[cal_rows] = True
    cal_pref_mask = cal_mask_rows[row_of_pref]
    cal_n = v_n[cal_mask_rows]
    cal_y = v_y[cal_mask_rows]
    cal_r = Replay(cal_n, cal_y, v_ot[cal_pref_mask], v_op[cal_pref_mask])
    cal_x = v_x[cal_pref_mask]

    # Feature masks (equal input width = 35 for EVERY mode!)
    masks = {
        "self": np.r_[np.ones(11), np.zeros(8), np.zeros(6), np.zeros(10)],
        "self_tta": np.r_[np.ones(11), np.ones(8), np.zeros(6), np.zeros(10)],
        "self_prior": np.r_[np.ones(11), np.zeros(8), np.ones(6), np.zeros(10)],
        "self_prior_tta": np.r_[np.ones(11), np.ones(8), np.ones(6), np.zeros(10)],
        "crossview": np.r_[np.ones(11), np.zeros(8), np.zeros(6), np.ones(10)],
        "crossview_tta": np.r_[np.ones(11), np.ones(8), np.zeros(6), np.ones(10)],
        "crossview_prior_tta": np.r_[np.ones(11), np.ones(8), np.ones(6), np.ones(10)],
    }

    # First report pure classification TTA gain (zero training, fixed budgets)
    cls_summary = {}
    for k in (1, 2, 3, 5, "full"):
        jo = t_orig.fixed(k)
        jt = t_tta.fixed(k)
        ho = t_orig.top[jo, 0] == t_y
        ht = t_tta.top[jt, 0] == t_y
        cls_summary[str(k)] = dict(
            orig=float(ho.mean()),
            tta=float(ht.mean()),
            paired=paired(ho, ht),
        )

    # Confidence baselines (orig & tta)
    pol_results = {"fixed": {}, "confidence": {}, "tta_confidence": {}}
    cal_tta_r = Replay(cal_n, cal_y, v_tt[cal_pref_mask], v_tp[cal_pref_mask])
    for k in K_LIST:
        pol_results["fixed"][str(k)] = t_orig.measure(t_orig.fixed(k))
        qc = calibrate_threshold(cal_r, cal_r.confidence, k)
        pol_results["confidence"][str(k)] = dict(q=qc, **t_orig.measure(stop_with_urgency(t_orig, t_orig.confidence, qc)))
        qt = calibrate_threshold(cal_tta_r, cal_tta_r.confidence, k)
        pol_results["tta_confidence"][str(k)] = dict(q=qt, **t_tta.measure(stop_with_urgency(t_tta, t_tta.confidence, qt)))

    # Equal-width 3-seed Wait-MLP modes (all report answers from the exact same frozen t_orig classifier!)
    hit_means = {m: {k: np.zeros(len(t_y), dtype=np.float64) for k in K_LIST} for m in masks}
    saved_models = {}
    for mode, mvec in masks.items():
        mvec = mvec.astype(np.float32)
        pol_results[mode] = {str(k): {"seeds": []} for k in K_LIST}
        saved_models[mode] = []
        for seed in SEEDS:
            net_w = fit_wait_mlp(v_x[tr_mask] * mvec, y_delta, seed)
            u_cal = score_wait(net_w, cal_x * mvec)
            u_test = score_wait(net_w, t_x * mvec)
            saved_models[mode].append({k_: v_.cpu() for k_, v_ in net_w.state_dict().items()})
            for k in K_LIST:
                q = calibrate_threshold(cal_r, u_cal, k)
                j_st = stop_with_urgency(t_orig, u_test, q)
                h_st = (t_orig.top[j_st, 0] == t_y)
                hit_means[mode][k] += h_st / len(SEEDS)
                pol_results[mode][str(k)]["seeds"].append(dict(seed=seed, q=q, **t_orig.measure(j_st)))
        for k in K_LIST:
            s_list = pol_results[mode][str(k)]["seeds"]
            pol_results[mode][str(k)]["acc"] = float(np.mean([s["acc"] for s in s_list]))
            pol_results[mode][str(k)]["mean"] = float(np.mean([s["mean"] for s in s_list]))

    # Paired comparisons (drawing-level mean over 3 seeds)
    def paired_continuous(a: np.ndarray, b: np.ndarray) -> dict:
        d = b - a
        mean_d = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        return dict(
            old=float(a.mean()),
            new=float(b.mean()),
            delta_pp=100.0 * mean_d,
            lo_pp=100.0 * (mean_d - 1.96 * se),
            hi_pp=100.0 * (mean_d + 1.96 * se),
        )

    pair_cmp = {}
    for a, b in [
        ("self", "self_tta"),
        ("self_prior", "self_prior_tta"),
        ("self", "self_prior_tta"),
        ("crossview", "crossview_tta"),
        ("crossview", "crossview_prior_tta"),
        ("self_tta", "crossview"),
    ]:
        pair_cmp[f"{b}_vs_{a}"] = {str(k): paired_continuous(hit_means[a][k], hit_means[b][k]) for k in K_LIST}

    torch.save(dict(mu=mu, sd=sd, prior_tbl=prior_tbl, models=saved_models), out_dir / "wait_models.pt")
    res = dict(arm=arm_name, ckpt=str(ckpt_path), classification_tta=cls_summary, policies=pol_results, paired=pair_cmp)
    write(res, out_dir / "results.json")
    print(f"=== Completed Bonus 1 TTA-Wait ({arm_name}) ===", flush=True)
    for k in (2, 3, 5):
        print(
            f"  k={k} | fixed={pol_results['fixed'][str(k)]['acc']*100:.2f}% "
            f"| self={pol_results['self'][str(k)]['acc']*100:.2f}% "
            f"| self+TTA={pol_results['self_tta'][str(k)]['acc']*100:.2f}% "
            f"| self+Prior+TTA={pol_results['self_prior_tta'][str(k)]['acc']*100:.2f}% "
            f"| CV={pol_results['crossview'][str(k)]['acc']*100:.2f}% "
            f"| CV+TTA={pol_results['crossview_tta'][str(k)]['acc']*100:.2f}% "
            f"| CV+Prior+TTA={pol_results['crossview_prior_tta'][str(k)]['acc']*100:.2f}%",
            flush=True,
        )
    return res


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.14)
    arm = sys.argv[1] if len(sys.argv) > 1 else "combo"
    ckpt_map = {
        "original50": Path("long50/runs/transformer/model.pt"),
        "geometry": Path("runs/aug29/geometry/model.pt"),
        "ink": Path("runs/aug29/ink/model.pt"),
        "smooth_only": Path("runs/drift32/smooth_only/model.pt"),
        "smooth_geo": Path("runs/drift32/smooth_geo/model.pt"),
        "combo": Path("runs/drift32/combo/model.pt"),
    }
    run_ablation(arm, ckpt_map[arm], Path("long50/runs/resnet18"))
