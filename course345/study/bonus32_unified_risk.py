"""Wave-6B Blind Held-Out Disjoint Evaluation of Multi-Shift Risk-Aware Early Stopping.

Strictly zero overlap with the 10,350 sketches used in stress29 / drift32_eval / bonus32_robust!
Samples a brand-new 10,350-sketch disjoint test pool (30/class from remaining 270/class, seed 32901)
and evaluates across 5 shift regimes:
  1. smooth_whole    : Whole-Sketch Smooth Hand-Tremor (all strokes, L_inf <= 8)
  2. slip_s1_amp4    : Unseen weak local slip (+/-4)
  3. slip_s1_amp8    : Matched local slip (+/-8)
  4. slip_s1_amp12   : Unseen strong local slip (+/-12)
  5. slip_multi_amp8 : Multi-position random-stroke local slip (+/-8, first 3 strokes)

Trains a 3-seed MultiShift-RiskHead (64->32->2) ONLY on held-out validation drawings perturbed by
all 3 shift types (smooth_whole + slip_s1_amp8 + slip_multi_amp8), selects risk weight w on separate
validation sketches, locks clean stopping thresholds q ONLY on clean validation calibration data,
and tests ONCE on the disjoint blind test set!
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

from study.bonus32_robust import (
    clean_dict,
    infer_transformer_tta_on_packed,
    metrics_for_stop,
    pair_rate_diff,
)
from study.drift32 import local_slip_numpy, smooth_whole_sketch_numpy
from study.drift32_eval import load_base_10350, pack_samples
from study.drift32_vision import rasterize_128
from study.fast_eval import Replay, write
from study.fast_train import model
from study.tta32_wait import (
    SEEDS,
    base_history_feats,
    calibrate_threshold,
    crossview_feats,
    prior_feats,
    score_wait,
    stop_with_urgency,
)

ROOT = Path("runs/drift32/blind_risk")
TTA_DIR = Path("runs/drift32/tta_wait")
K_EVAL = (2, 3, 5)


def load_disjoint_sketches(split: str, exclude_ids: set[int], per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    sketches = []
    for y in range(345):
        with np.load(f"fastdata/{split}/{y:03}.npz") as d:
            n, size, xy, ids = d["n"], d["sizes"], d["xy"].astype(np.float32), d["ids"]
        a = np.r_[0, n.cumsum()]
        b = np.r_[0, size.cumsum()]
        pool = np.flatnonzero(~np.isin(ids, list(exclude_ids))) if exclude_ids else np.arange(len(n))
        assert len(pool) >= per_class, f"Not enough disjoint sketches in class {y}: {len(pool)}"
        for i in rng.choice(pool, per_class, replace=False):
            k, stop = a[i], a[i + 1]
            sketches.append((int(ids[i]), int(y), xy[b[k] : b[stop]].copy(), size[k:stop].copy()))
    return sketches


def gen_shift_pool(sketches, mode: str, n_cand: int = 8, seed_tag: int = 330):
    """Yield (kid, y, xy, sizes) for clean (j=0) + n_cand perturbed copies (j=1..n_cand)."""
    for kid, y, orig, sizes in sketches:
        for j in range(n_cand + 1):
            if j == 0:
                yield kid, y, orig, sizes
                continue
            rng = np.random.default_rng([seed_tag, kid, j])
            if mode == "smooth_whole":
                x = smooth_whole_sketch_numpy(orig, sizes, rng, wave_amp=6.5, stroke_shift=3.0, max_clip=8.0, passes=3)
            elif mode == "slip_s1_amp4":
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=4.0, max_len=8)
            elif mode == "slip_s1_amp8":
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=8.0, max_len=8)
            elif mode == "slip_s1_amp12":
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=12.0, max_len=8)
            elif mode == "slip_multi_amp8":
                s_idx = int(rng.integers(0, min(3, len(sizes))))
                x = local_slip_numpy(orig, sizes, rng, stroke_idx=s_idx, amplitude=8.0, max_len=8)
            elif mode == "val_multishift":
                # Balanced mixture of all 3 perturbation mechanisms for training MultiShift-RiskHead
                rem = (j - 1) % 3
                if rem == 0:
                    x = smooth_whole_sketch_numpy(orig, sizes, rng, wave_amp=6.5, stroke_shift=3.0, max_clip=8.0, passes=3)
                elif rem == 1:
                    x = local_slip_numpy(orig, sizes, rng, stroke_idx=0, amplitude=8.0, max_len=8)
                else:
                    s_idx = int(rng.integers(0, min(3, len(sizes))))
                    x = local_slip_numpy(orig, sizes, rng, stroke_idx=s_idx, amplitude=8.0, max_len=8)
            else:
                raise ValueError(mode)
            yield kid, y, x, sizes


@torch.inference_mode()
def infer_r18_stream(net: nn.Module, sample_iter):
    cv2.setNumThreads(1)
    buf, tops, probs = [], [], []
    def flush():
        if not buf:
            return
        x = torch.as_tensor(np.stack(buf, 0), device="cuda").float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, c = net(x).float().softmax(1).topk(5)
        tops.append(c.cpu().numpy().astype(np.int16))
        probs.append(v.cpu().numpy())
        buf.clear()

    for _kid, _y, xy, sizes in sample_iter:
        ends = np.cumsum(sizes)
        for s_i in range(len(sizes)):
            buf.append(rasterize_128(xy[: int(ends[s_i])], sizes[: s_i + 1]))
            if len(buf) == 256:
                flush()
    flush()
    return np.concatenate(tops, 0), np.concatenate(probs, 0)


def build_feature_matrix(n, ot, op, stab, rt, rp, bundle):
    mu, sd, prior_tbl = bundle["mu"], bundle["sd"], bundle["prior_tbl"]
    f_self = base_history_feats(n, ot, op)
    f_stab = stab.astype(np.float32)
    f_prior = prior_feats(n, ot, op, prior_tbl)
    f_cv = crossview_feats(ot, op, rt, rp)
    return (np.hstack([f_self, f_stab, f_prior, f_cv]).astype(np.float32) - mu) / sd


def eval_wait_ensemble(bundle, mode: str, x_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    xm = x_norm * mask.astype(np.float32)
    u_sum = np.zeros(len(xm), dtype=np.float32)
    for sd_state in bundle["models"][mode]:
        wn = nn.Sequential(nn.Linear(xm.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)).cuda()
        wn.load_state_dict(sd_state)
        wn.eval()
        u_sum += score_wait(wn, xm)
    return u_sum / len(bundle["models"][mode])


def fit_risk_head(x_tr: np.ndarray, y_err: np.ndarray, y_harm: np.ndarray, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x_tr.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    xt = torch.from_numpy(x_tr).cuda()
    yt = torch.from_numpy(np.column_stack([y_err, y_harm]).astype(np.float32)).cuda()
    for _ in range(12):
        perm = torch.randperm(len(xt), device="cuda")
        for b in perm.split(2048):
            loss = F.binary_cross_entropy_with_logits(net(xt[b]), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def predict_risk_ensemble(nets: list[nn.Module], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_err = np.zeros(len(x), dtype=np.float32)
    p_harm = np.zeros(len(x), dtype=np.float32)
    for net in nets:
        for i in range(0, len(x), 32768):
            pr = net(torch.from_numpy(x[i : i + 32768]).cuda()).sigmoid().cpu().numpy()
            p_err[i : i + 32768] += pr[:, 0] / len(nets)
            p_harm[i : i + 32768] += pr[:, 1] / len(nets)
    return p_err, p_harm


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.18)
    ROOT.mkdir(parents=True, exist_ok=True)
    out_file = ROOT / "blind_risk_results.json"
    if out_file.exists():
        print("Already done blind_risk_results.json")
        return

    tick0 = time.monotonic()

    # 1. Determine strictly disjoint validation & test pools
    # Wait-MLP was fit on order[:, :200] of val; use order[:, 200:] (100/class) split as:
    #   cal_clean: 70/class (clean calibration), risk_tr: 20/class (6,900), risk_tune: 10/class (3,450)
    val_ids_all = []
    for y in range(345):
        with np.load(f"fastdata/val/{y:03}.npz") as d:
            val_ids_all.append(d["ids"])
    val_ids_all = np.concatenate(val_ids_all)
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_ids = set(val_ids_all[order[:, :200].ravel()].tolist())
    cal_ids = set(val_ids_all[order[:, 200:270].ravel()].tolist())
    risk_tr_ids = set(val_ids_all[order[:, 270:290].ravel()].tolist())
    risk_tune_ids = set(val_ids_all[order[:, 290:300].ravel()].tolist())
    assert len(fit_ids & cal_ids) == 0 and len(fit_ids & risk_tr_ids) == 0 and len(cal_ids & risk_tr_ids) == 0

    def load_val_by_idset(idset):
        out = []
        for y in range(345):
            with np.load(f"fastdata/val/{y:03}.npz") as d:
                n, size, xy, ids = d["n"], d["sizes"], d["xy"].astype(np.float32), d["ids"]
            a = np.r_[0, n.cumsum()]
            b = np.r_[0, size.cumsum()]
            for i in range(len(n)):
                if int(ids[i]) in idset:
                    k, stop = a[i], a[i + 1]
                    out.append((int(ids[i]), int(y), xy[b[k] : b[stop]].copy(), size[k:stop].copy()))
        return out

    val_tr_sk = load_val_by_idset(risk_tr_ids)
    val_tune_sk = load_val_by_idset(risk_tune_ids)
    print(f"Loaded val risk_tr={len(val_tr_sk)}, risk_tune={len(val_tune_sk)}", flush=True)

    # Disjoint blind test pool (strictly excludes all 10,350 sketches from stress29 / drift32_eval!)
    old_test_ids = {kid for kid, _, _, _ in load_base_10350()}
    blind_test_sk = load_disjoint_sketches("test", old_test_ids, per_class=30, seed=32901)
    blind_ids = {kid for kid, _, _, _ in blind_test_sk}
    assert len(blind_ids) == 10350 and len(blind_ids & old_test_ids) == 0
    print(f"Verified 10,350 strictly disjoint blind test sketches (0 overlap with stress29)", flush=True)

    # Load models: baseline pair (geometry + r18_orig) and upgraded pair (combo + r18_combo)
    seq_geo = model("transformer", 64)
    seq_geo.load_state_dict(torch.load("runs/aug29/geometry/model.pt", map_location="cpu", weights_only=True))
    seq_geo.eval()

    seq_combo = model("transformer", 64)
    seq_combo.load_state_dict(torch.load("runs/drift32/combo/model.pt", map_location="cpu", weights_only=True))
    seq_combo.eval()

    r18_orig = model("resnet18", 128)
    r18_orig.load_state_dict(torch.load("long50/runs/resnet18/model.pt", map_location="cpu", weights_only=True))
    r18_orig.eval()

    r18_combo = model("resnet18", 128)
    r18_combo.load_state_dict(torch.load("runs/drift32/vision/r18_combo/model.pt", map_location="cpu", weights_only=True))
    r18_combo.eval()

    bundle_geo = torch.load(TTA_DIR / "geometry/wait_models.pt", map_location="cpu", weights_only=False)
    bundle_combo = torch.load(TTA_DIR / "combo/wait_models.pt", map_location="cpu", weights_only=False)

    mask_self_pr = np.r_[np.ones(11), np.zeros(8), np.ones(6), np.zeros(10)]
    mask_cv_pr = np.r_[np.ones(11), np.zeros(8), np.ones(6), np.ones(10)]
    mask_all = np.ones(35, dtype=np.float32)

    # Build clean calibration Replay & feature matrices (70/class = 24,150 val drawings) from already saved val_tta.npz
    def load_clean_cal(arm_name: str, r18_dir: Path, bundle):
        z = np.load(TTA_DIR / arm_name / "val_tta.npz")
        rz = np.load(r18_dir / "val.npz")
        row_mask = np.isin(z["ids"], list(cal_ids))
        row_of_pref = np.repeat(np.arange(len(z["n"])), z["n"])
        pref_mask = row_mask[row_of_pref]
        cn, cy = z["n"][row_mask], z["y"][row_mask]
        ot, op = z["orig_top"][pref_mask], z["orig_prob"][pref_mask]
        st = z["stab"][pref_mask]
        rt, rp = rz["top"][pref_mask], rz["prob"][pref_mask]
        x_cal = build_feature_matrix(cn, ot, op, st, rt, rp, bundle)
        r_cal = Replay(cn, cy, ot, op)
        return r_cal, x_cal

    cal_r_geo, cal_x_geo = load_clean_cal("geometry", Path("long50/runs/resnet18"), bundle_geo)
    cal_r_combo, cal_x_combo = load_clean_cal("combo", Path("runs/drift32/vision/r18_combo"), bundle_combo)

    # Helper: extract features on a shift pool for (seq_net, r18_net, bundle)
    def extract_pool(sketches, mode, n_cand, seed_tag, seq_net, r18_net, bundle):
        packed = pack_samples(gen_shift_pool(sketches, mode, n_cand=n_cand, seed_tag=seed_tag))
        ids, y, n = packed[:3]
        ot, op, _tt, _tp, stab = infer_transformer_tta_on_packed(seq_net, packed, k_copies=4)
        rt, rp = infer_r18_stream(r18_net, gen_shift_pool(sketches, mode, n_cand=n_cand, seed_tag=seed_tag))
        x_norm = build_feature_matrix(n, ot, op, stab, rt, rp, bundle)
        r_obj = Replay(n, y, ot, op)
        return r_obj, x_norm

    # 2. Train 3-seed MultiShift-RiskHead on val_tr (6,900 sketches x 6 mixed shifts) for combo+r18_combo
    print("Training 3-seed MultiShift-RiskHead on disjoint validation shift pool...", flush=True)
    r_vtr, x_vtr = extract_pool(val_tr_sk, "val_multishift", n_cand=6, seed_tag=331, seq_net=seq_combo, r18_net=r18_combo, bundle=bundle_combo)
    r_vtune, x_vtune = extract_pool(val_tune_sk, "val_multishift", n_cand=6, seed_tag=332, seq_net=seq_combo, r18_net=r18_combo, bundle=bundle_combo)

    u_cal_combo_cv = eval_wait_ensemble(bundle_combo, "crossview_prior_tta", cal_x_combo, mask_all)
    u_vtr_cv = eval_wait_ensemble(bundle_combo, "crossview_prior_tta", x_vtr, mask_all)
    u_vtune_cv = eval_wait_ensemble(bundle_combo, "crossview_prior_tta", x_vtune, mask_all)

    u_cal_geo_cv = eval_wait_ensemble(bundle_geo, "crossview_prior_tta", cal_x_geo, mask_all)
    u_cal_combo_self = eval_wait_ensemble(bundle_combo, "self_prior", cal_x_combo, mask_self_pr)

    # Fit RiskHead per budget k in {2, 3, 5} & tune risk weight w on val_tune
    risk_heads = {}
    chosen_cfg = {}
    stride_v = 7  # 1 clean + 6 shifts
    rows_tr = np.arange(len(r_vtr.y))
    clean_tr_idx = rows_tr[::stride_v]
    row_of_vtr = np.repeat(rows_tr, r_vtr.n)
    nonfinal_vtr = np.ones(len(x_vtr), dtype=bool)
    nonfinal_vtr[r_vtr.end] = False
    pert_mask_vtr = (row_of_vtr % stride_v != 0) & nonfinal_vtr
    pert_pref_idx = np.flatnonzero(pert_mask_vtr)
    step_vtr = pert_pref_idx - r_vtr.start[row_of_vtr[pert_pref_idx]] + 1
    wrong_vtr = (r_vtr.top[pert_pref_idx, 0] != r_vtr.y[row_of_vtr[pert_pref_idx]])

    ref_tune = np.arange(len(r_vtune.y) // stride_v) * stride_v
    # Pick worst-of-6 on val_tune for tuning risk weight w
    fix3_tune = r_vtune.fixed(3)
    sc_tune = np.where(r_vtune.top[fix3_tune, 0] != r_vtune.y, r_vtune.confidence[fix3_tune], -r_vtune.confidence[fix3_tune]).reshape(-1, stride_v)
    worst_tune = ref_tune + (1 + sc_tune[:, 1:].argmax(1))

    for k in K_EVAL:
        q_base = calibrate_threshold(cal_r_combo, u_cal_combo_cv, k)
        j_clean = stop_with_urgency(r_vtr, u_vtr_cv, q_base)[clean_tr_idx]
        c_ok = (r_vtr.top[j_clean, 0] == r_vtr.y[clean_tr_idx])
        t_clean = j_clean - r_vtr.start[clean_tr_idx] + 1
        harm_vtr = wrong_vtr & c_ok[row_of_vtr[pert_pref_idx] // stride_v] & (step_vtr < t_clean[row_of_vtr[pert_pref_idx] // stride_v])

        nets = [fit_risk_head(x_vtr[pert_pref_idx], wrong_vtr.astype(np.float32), harm_vtr.astype(np.float32), sd) for sd in SEEDS]
        risk_heads[k] = nets

        _, cal_harm_p = predict_risk_ensemble(nets, cal_x_combo)
        _, tune_harm_p = predict_risk_ensemble(nets, x_vtune)

        # Tune risk penalty weight w ONLY on val_tune
        best_w, best_u, best_q = 0.0, -1e9, q_base
        for w in (0.15, 0.4, 0.8, 1.5, 3.0):
            u_cal_w = (u_cal_combo_cv - w * cal_harm_p) / (1.0 + w)
            q_w = calibrate_threshold(cal_r_combo, u_cal_w, k)
            u_tune_w = (u_vtune_cv - w * tune_harm_p) / (1.0 + w)
            j_t = stop_with_urgency(r_vtune, u_tune_w, q_w)
            m_t = metrics_for_stop(r_vtune, j_t, ref_tune, worst_tune)
            # Clean acc + shift acc - shift early_wrong_rate - extra stroke cost penalty
            util = m_t["clean_acc"] + m_t["acc"] - 1.2 * m_t["early_wrong_rate"] - 0.10 * max(0.0, m_t["mean"] - m_t["clean_mean"])
            if util > best_u:
                best_u, best_w, best_q = util, w, q_w
        chosen_cfg[k] = dict(
            w=best_w,
            q_risk=best_q,
            q_geo_conf=calibrate_threshold(cal_r_geo, cal_r_geo.confidence, k),
            q_geo_cv=calibrate_threshold(cal_r_geo, u_cal_geo_cv, k),
            q_combo_conf=calibrate_threshold(cal_r_combo, cal_r_combo.confidence, k),
            q_combo_self=calibrate_threshold(cal_r_combo, u_cal_combo_self, k),
            q_combo_cv=q_base,
        )
        print(f"  Tuned k={k}: w={best_w}, q_risk={best_q:.4f}, val_harm_pos={int(harm_vtr.sum())}/{len(harm_vtr)}", flush=True)

    # 3. Single locked blind evaluation on 10,350 disjoint test sketches across 5 shift axes!
    axes = ("smooth_whole", "slip_s1_amp4", "slip_s1_amp8", "slip_s1_amp12", "slip_multi_amp8")
    all_out = {}
    stride_t = 9  # 1 clean + 8 candidates

    for ax in axes:
        t_ax = time.monotonic()
        r_g, x_g = extract_pool(blind_test_sk, ax, n_cand=8, seed_tag=340, seq_net=seq_geo, r18_net=r18_orig, bundle=bundle_geo)
        r_c, x_c = extract_pool(blind_test_sk, ax, n_cand=8, seed_tag=340, seq_net=seq_combo, r18_net=r18_combo, bundle=bundle_combo)
        ref = np.arange(len(r_c.y) // stride_t) * stride_t

        def pick_own(r_obj):
            f3 = r_obj.fixed(3)
            sc = np.where(r_obj.top[f3, 0] != r_obj.y, r_obj.confidence[f3], -r_obj.confidence[f3]).reshape(-1, stride_t)
            return ref + (1 + sc[:, 1:].argmax(1))

        own_g = pick_own(r_g)
        own_c = pick_own(r_c)

        ug_cv = eval_wait_ensemble(bundle_geo, "crossview_prior_tta", x_g, mask_all)
        uc_self = eval_wait_ensemble(bundle_combo, "self_prior", x_c, mask_self_pr)
        uc_cv = eval_wait_ensemble(bundle_combo, "crossview_prior_tta", x_c, mask_all)

        ax_res = {}
        for k in K_EVAL:
            cfg = chosen_cfg[k]
            _, harm_c = predict_risk_ensemble(risk_heads[k], x_c)
            uc_risk = (uc_cv - cfg["w"] * harm_c) / (1.0 + cfg["w"])

            ladder = {
                "L0_geo_conf": (r_g, stop_with_urgency(r_g, r_g.confidence, cfg["q_geo_conf"]), own_g),
                "L1_geo_cv_prior": (r_g, stop_with_urgency(r_g, ug_cv, cfg["q_geo_cv"]), own_g),
                "L2_combo_conf": (r_c, stop_with_urgency(r_c, r_c.confidence, cfg["q_combo_conf"]), own_c),
                "L3_combo_self_prior": (r_c, stop_with_urgency(r_c, uc_self, cfg["q_combo_self"]), own_c),
                "L4_combo_r18c_cv_prior": (r_c, stop_with_urgency(r_c, uc_cv, cfg["q_combo_cv"]), own_c),
                "L5_combo_r18c_cv_prior_risk": (r_c, stop_with_urgency(r_c, uc_risk, cfg["q_risk"]), own_c),
            }
            raw_m = {}
            ax_res[str(k)] = {"levels": {}, "paired": {}}
            for lname, (robj, jvec, own_idx) in ladder.items():
                raw_m[lname] = {
                    "random": metrics_for_stop(robj, jvec, ref, ref + 1),
                    "own": metrics_for_stop(robj, jvec, ref, own_idx),
                }
                ax_res[str(k)]["levels"][lname] = {
                    c: clean_dict(raw_m[lname][c]) for c in ("random", "own")
                }
            for a, b in [
                ("L0_geo_conf", "L4_combo_r18c_cv_prior"),
                ("L0_geo_conf", "L5_combo_r18c_cv_prior_risk"),
                ("L4_combo_r18c_cv_prior", "L5_combo_r18c_cv_prior_risk"),
                ("L0_geo_conf", "L3_combo_self_prior"),
            ]:
                ax_res[str(k)]["paired"][f"{b}_vs_{a}"] = {
                    c: pair_rate_diff(raw_m[a][c], raw_m[b][c]) for c in ("random", "own")
                }

        all_out[ax] = ax_res
        l3 = ax_res["3"]["levels"]
        p3 = ax_res["3"]["paired"]["L5_combo_r18c_cv_prior_risk_vs_L0_geo_conf"]["own"]
        print(
            f"[BLIND {ax:15s} ({time.monotonic()-t_ax:.0f}s)] k=3 own early_err: "
            f"L0={l3['L0_geo_conf']['own']['early_wrong_rate']*100:5.2f}% -> "
            f"L3(Single)={l3['L3_combo_self_prior']['own']['early_wrong_rate']*100:5.2f}% -> "
            f"L4(CV+Pr)={l3['L4_combo_r18c_cv_prior']['own']['early_wrong_rate']*100:5.2f}% -> "
            f"L5(+Risk)={l3['L5_combo_r18c_cv_prior_risk']['own']['early_wrong_rate']*100:5.2f}% "
            f"| acc: {l3['L0_geo_conf']['own']['acc']*100:5.2f}% -> {l3['L5_combo_r18c_cv_prior_risk']['own']['acc']*100:5.2f}% "
            f"| rescued={p3['genuinely_rescued']}/{p3['prevented']}",
            flush=True,
        )

    write(dict(disjoint_n=10350, seed=32901, cfg=chosen_cfg, elapsed_s=round(time.monotonic() - tick0, 1), results=all_out), out_file)
    print("ALL BLIND DISJOINT RISK EVALUATION DONE!", flush=True)


if __name__ == "__main__":
    main()
