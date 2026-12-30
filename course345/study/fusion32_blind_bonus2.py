"""Wave-7B Capstone: Full 3-Model Flagship Fusion (tr50_online_combo + r18_combo + vit_combo)
vs Original 3-Model Baseline (original50 + r18_orig50 + vit_orig50) on the STRICTLY DISJOINT
10,350-sketch Blind Test Pool (seed=32901, 0 overlap with stress29) under Bonus 2 Early Stopping!

Evaluates 4 shift axes: smooth_whole, slip_s1_amp8, slip_s1_amp12, slip_multi_amp8.
Compares:
  - Orig 3M + Confidence
  - Orig 3M + Wait(3-view + ClassPrior)
  - Flagship Combo 3M + Confidence
  - Flagship Combo 3M + Wait(3-view + ClassPrior)
  - Flagship Combo 3M + Wait(3-view + ClassPrior) + MultiShift-RiskHead
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from study.bonus32_robust import clean_dict, metrics_for_stop, pair_rate_diff
from study.bonus32_unified_risk import (
    fit_risk_head,
    gen_shift_pool,
    load_disjoint_sketches,
    predict_risk_ensemble,
)
from study.drift32_eval import load_base_10350, pack_samples
from study.drift32_vision import rasterize_128
from study.fast_eval import Replay, write
from study.fast_train import model
from study.flagship32_final import fuse_top5
from study.tta32_wait import (
    SEEDS,
    base_history_feats,
    calibrate_threshold,
    compute_train_stroke_prior,
    crossview_feats,
    fit_wait_mlp,
    prior_feats,
    score_wait,
    stop_with_urgency,
)
from study.vision32_asymmetry import load_replay

OUT = Path("runs/drift32/flagship_bonus2_blind")
K_EVAL = (2, 3, 5)


@torch.inference_mode()
def infer_seq_tp(net: nn.Module, packed):
    _ids, _y, _n, points, start, length = packed
    top = np.empty((len(length), 5), dtype=np.int16)
    prob = np.empty((len(length), 5), dtype=np.float32)
    groups = np.searchsorted([16, 32, 48, 64, 96, 128, 192, 256, 384, 512], length)
    for g in np.unique(groups):
        take = np.flatnonzero(groups == g)
        bs = min(384, max(1, 24576 // int(length[take].max())))
        for i in range(0, len(take), bs):
            ix = take[i : i + bs]
            cnt = torch.as_tensor(length[ix], device="cuda")
            j = torch.arange(int(length[ix].max()), device="cuda")[None, :]
            off = torch.as_tensor(start[ix], device="cuda")[:, None]
            x = points[torch.where(j < cnt[:, None], off + j, len(points) - 1)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = net(x, cnt)
            v, c = a.float().softmax(1).topk(5)
            top[ix] = c.cpu().numpy().astype(np.int16)
            prob[ix] = v.cpu().numpy()
    return top, prob


@torch.inference_mode()
def infer_vision_pair(nets: dict[str, nn.Module], sample_iter):
    cv2.setNumThreads(1)
    tops = {k: [] for k in nets}
    probs = {k: [] for k in nets}
    buf = []
    def flush():
        if not buf:
            return
        x = torch.as_tensor(np.stack(buf, 0), device="cuda").float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k, net in nets.items():
                v, c = net(x).float().softmax(1).topk(5)
                tops[k].append(c.cpu().numpy().astype(np.int16))
                probs[k].append(v.cpu().numpy())
        buf.clear()

    for _kid, _y, xy, sizes in sample_iter:
        ends = np.cumsum(sizes)
        for s_i in range(len(sizes)):
            buf.append(rasterize_128(xy[: int(ends[s_i])], sizes[: s_i + 1]))
            if len(buf) == 256:
                flush()
    flush()
    return {k: (np.concatenate(tops[k], 0), np.concatenate(probs[k], 0)) for k in nets}


def build_3m_feats(n, ft, fp, sa_t, sa_p, sb_t, sb_p, sc_t, sc_p, prior_tbl):
    return np.hstack([
        base_history_feats(n, ft, fp),
        prior_feats(n, ft, fp, prior_tbl),
        crossview_feats(sa_t, sa_p, sb_t, sb_p),
        crossview_feats(sa_t, sa_p, sc_t, sc_p),
    ]).astype(np.float32)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.20)
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / "flagship_3m_blind_bonus2.json"
    if out_file.exists():
        print("Already done flagship_3m_blind_bonus2.json")
        return

    tick0 = time.monotonic()
    prior_tbl = compute_train_stroke_prior()

    # Splits matching bonus32_unified_risk (0 leakage between wait-fit, clean-cal, risk-tr, risk-tune, blind-test)
    val_ids_all = np.concatenate([np.load(f"fastdata/val/{y:03}.npz")["ids"] for y in range(345)])
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:270].ravel()
    risk_tr_ids = set(val_ids_all[order[:, 270:290].ravel()].tolist())
    risk_tune_ids = set(val_ids_all[order[:, 290:300].ravel()].tolist())

    def load_val_by_idset(idset):
        out = []
        for y in range(345):
            with np.load(f"fastdata/val/{y:03}.npz") as d:
                n, size, xy, ids = d["n"], d["sizes"], d["xy"].astype(np.float32), d["ids"]
            a = np.r_[0, n.cumsum()]
            b = np.r_[0, size.cumsum()]
            for i in range(len(n)):
                if int(ids[i]) in idset:
                    out.append((int(ids[i]), int(y), xy[b[a[i]] : b[a[i + 1]]].copy(), size[a[i] : a[i + 1]].copy()))
        return out

    val_tr_sk = load_val_by_idset(risk_tr_ids)
    val_tune_sk = load_val_by_idset(risk_tune_ids)
    old_test_ids = {kid for kid, _, _, _ in load_base_10350()}
    blind_test_sk = load_disjoint_sketches("test", old_test_ids, per_class=30, seed=32901)

    specs = {
        "orig_3m": (Path("long50/runs/transformer"), Path("long50/runs/resnet18"), Path("long50/runs/vit")),
        "flagship_combo_3m": (
            Path("runs/drift32/tr50_scratch/tr_online_combo"),
            Path("runs/drift32/vision/r18_combo"),
            Path("runs/drift32/vit/vit_combo"),
        ),
    }

    # 1. Fit 3-seed Wait-MLP (3-view + ClassPrior) on val fit_rows (69k) & calibrate on cal_rows (24.15k)
    wait_bundles = {}
    for name, (seq_p, r18_p, vit_p) in specs.items():
        _, sa_v, sa_vt, sa_vp = load_replay(seq_p, "val")
        _, sb_v, sb_vt, sb_vp = load_replay(r18_p, "val")
        _, sc_v, sc_vt, sc_vp = load_replay(vit_p, "val")
        fv_top, fv_prob = fuse_top5(sa_vt, sa_vp, sb_vt, sb_vp, sc_vt, sc_vp)
        rf_v = Replay(sa_v.n, sa_v.y, fv_top, fv_prob)
        vx = build_3m_feats(sa_v.n, fv_top, fv_prob, sa_vt, sa_vp, sb_vt, sb_vp, sc_vt, sc_vp, prior_tbl)

        row_of_pref = np.repeat(np.arange(len(sa_v.n)), sa_v.n)
        is_fit = np.isin(row_of_pref, fit_rows)
        nonfinal = np.ones(len(vx), dtype=bool)
        nonfinal[rf_v.end] = False
        tr_mask = is_fit & nonfinal
        mu, sd = vx[tr_mask].mean(0), np.maximum(vx[tr_mask].std(0), 1e-4)
        vx_n = (vx - mu) / sd

        hit_now = (fv_top[:, 0] == np.repeat(sa_v.y, sa_v.n)).astype(np.int64)
        hit_next = np.r_[hit_now[1:], hit_now[-1]]
        y_delta = (hit_next - hit_now + 1)[tr_mask]
        wnets = [fit_wait_mlp(vx_n[tr_mask], y_delta, s) for s in SEEDS]

        cal_row_mask = np.zeros(len(sa_v.n), dtype=bool)
        cal_row_mask[cal_rows] = True
        cal_pref_mask = cal_row_mask[row_of_pref]
        cal_r = Replay(sa_v.n[cal_row_mask], sa_v.y[cal_row_mask], fv_top[cal_pref_mask], fv_prob[cal_pref_mask])
        cal_x = vx_n[cal_pref_mask]
        u_cal = sum(score_wait(w, cal_x) for w in wnets) / len(wnets)

        wait_bundles[name] = dict(
            mu=mu,
            sd=sd,
            wnets=wnets,
            cal_r=cal_r,
            cal_x=cal_x,
            u_cal=u_cal,
            q_conf={k: calibrate_threshold(cal_r, cal_r.confidence, k) for k in K_EVAL},
            q_wait={k: calibrate_threshold(cal_r, u_cal, k) for k in K_EVAL},
        )
        print(f"Prepared 3-seed Wait-MLP for {name}", flush=True)

    # Load all 6 neural backbones for fast streaming inference
    seq_nets = {}
    vis_nets = {}
    for name, (seq_p, r18_p, vit_p) in specs.items():
        sn = model("transformer", 64)
        sn.load_state_dict(torch.load(seq_p / "model.pt", map_location="cpu", weights_only=True))
        seq_nets[name] = sn.eval()
        rn = model("resnet18", 128)
        rn.load_state_dict(torch.load(r18_p / "model.pt", map_location="cpu", weights_only=True))
        vis_nets[f"{name}_r18"] = rn.eval()
        vn = model("vit", 128)
        vn.load_state_dict(torch.load(vit_p / "model.pt", map_location="cpu", weights_only=True))
        vis_nets[f"{name}_vit"] = vn.eval()

    def run_fusion_on_pool(sketches, mode, n_cand, seed_tag, only_name=None):
        packed = pack_samples(gen_shift_pool(sketches, mode, n_cand=n_cand, seed_tag=seed_tag))
        ids, y, n = packed[:3]
        target_vis = {k: v for k, v in vis_nets.items() if (only_name is None or k.startswith(only_name + "_"))}
        v_res = infer_vision_pair(target_vis, gen_shift_pool(sketches, mode, n_cand=n_cand, seed_tag=seed_tag))
        out = {}
        for name in (specs if only_name is None else [only_name]):
            st, sp = infer_seq_tp(seq_nets[name], packed)
            rt, rp = v_res[f"{name}_r18"]
            vt, vp = v_res[f"{name}_vit"]
            ft, fp = fuse_top5(st, sp, rt, rp, vt, vp)
            rf = Replay(n, y, ft, fp)
            b = wait_bundles[name]
            x_n = (build_3m_feats(n, ft, fp, st, sp, rt, rp, vt, vp, prior_tbl) - b["mu"]) / b["sd"]
            u = sum(score_wait(w, x_n) for w in b["wnets"]) / len(b["wnets"])
            out[name] = (rf, x_n, u)
        return out

    # 2. Train 3-seed MultiShift-RiskHead for flagship_combo_3m on disjoint val shift pool
    print("Training 3-seed MultiShift-RiskHead for flagship_combo_3m...", flush=True)
    r_vtr, x_vtr, u_vtr = run_fusion_on_pool(val_tr_sk, "val_multishift", 6, 351, "flagship_combo_3m")["flagship_combo_3m"]
    r_vtune, x_vtune, u_vtune = run_fusion_on_pool(val_tune_sk, "val_multishift", 6, 352, "flagship_combo_3m")["flagship_combo_3m"]

    stride_v = 7
    rows_tr = np.arange(len(r_vtr.y))
    clean_tr_idx = rows_tr[::stride_v]
    row_of_vtr = np.repeat(rows_tr, r_vtr.n)
    nonfinal_vtr = np.ones(len(x_vtr), dtype=bool)
    nonfinal_vtr[r_vtr.end] = False
    pert_idx = np.flatnonzero((row_of_vtr % stride_v != 0) & nonfinal_vtr)
    step_vtr = pert_idx - r_vtr.start[row_of_vtr[pert_idx]] + 1
    wrong_vtr = (r_vtr.top[pert_idx, 0] != r_vtr.y[row_of_vtr[pert_idx]])

    ref_tune = np.arange(len(r_vtune.y) // stride_v) * stride_v
    f3_tune = r_vtune.fixed(3)
    sc_tune = np.where(r_vtune.top[f3_tune, 0] != r_vtune.y, r_vtune.confidence[f3_tune], -r_vtune.confidence[f3_tune]).reshape(-1, stride_v)
    worst_tune = ref_tune + (1 + sc_tune[:, 1:].argmax(1))

    fb = wait_bundles["flagship_combo_3m"]
    risk_heads = {}
    risk_cfg = {}
    for k in K_EVAL:
        j_clean = stop_with_urgency(r_vtr, u_vtr, fb["q_wait"][k])[clean_tr_idx]
        c_ok = (r_vtr.top[j_clean, 0] == r_vtr.y[clean_tr_idx])
        t_clean = j_clean - r_vtr.start[clean_tr_idx] + 1
        harm_vtr = wrong_vtr & c_ok[row_of_vtr[pert_idx] // stride_v] & (step_vtr < t_clean[row_of_vtr[pert_idx] // stride_v])
        nets = [fit_risk_head(x_vtr[pert_idx], wrong_vtr.astype(np.float32), harm_vtr.astype(np.float32), s) for s in SEEDS]
        risk_heads[k] = nets
        _, cal_hp = predict_risk_ensemble(nets, fb["cal_x"])
        _, tune_hp = predict_risk_ensemble(nets, x_vtune)
        best_w, best_u, best_q = 0.0, -1e9, fb["q_wait"][k]
        for w in (0.15, 0.4, 0.8, 1.5, 3.0):
            u_cw = (fb["u_cal"] - w * cal_hp) / (1.0 + w)
            qw = calibrate_threshold(fb["cal_r"], u_cw, k)
            u_tw = (u_vtune - w * tune_hp) / (1.0 + w)
            mt = metrics_for_stop(r_vtune, stop_with_urgency(r_vtune, u_tw, qw), ref_tune, worst_tune)
            util = mt["clean_acc"] + mt["acc"] - 1.2 * mt["early_wrong_rate"] - 0.10 * max(0.0, mt["mean"] - mt["clean_mean"])
            if util > best_u:
                best_u, best_w, best_q = util, w, qw
        risk_cfg[k] = dict(w=best_w, q=best_q)
        print(f"  Flagship 3M RiskHead k={k}: w={best_w}, q={best_q:.4f}", flush=True)

    # 3. Blind evaluation on 10,350 disjoint test sketches across 4 axes
    results = {}
    stride_t = 9
    for ax in ("smooth_whole", "slip_s1_amp8", "slip_s1_amp12", "slip_multi_amp8"):
        t_ax = time.monotonic()
        pool_out = run_fusion_on_pool(blind_test_sk, ax, 8, 360)
        ro, _xo, uo = pool_out["orig_3m"]
        rf, xf, uf = pool_out["flagship_combo_3m"]
        ref = np.arange(len(rf.y) // stride_t) * stride_t

        def pick_own(r_obj):
            f3 = r_obj.fixed(3)
            sc = np.where(r_obj.top[f3, 0] != r_obj.y, r_obj.confidence[f3], -r_obj.confidence[f3]).reshape(-1, stride_t)
            return ref + (1 + sc[:, 1:].argmax(1))

        own_o, own_f = pick_own(ro), pick_own(rf)
        ob = wait_bundles["orig_3m"]

        ax_res = {}
        for k in K_EVAL:
            _, hp = predict_risk_ensemble(risk_heads[k], xf)
            w_r, q_r = risk_cfg[k]["w"], risk_cfg[k]["q"]
            uf_risk = (uf - w_r * hp) / (1.0 + w_r)

            ladder = {
                "orig3m_conf": (ro, stop_with_urgency(ro, ro.confidence, ob["q_conf"][k]), own_o),
                "orig3m_wait": (ro, stop_with_urgency(ro, uo, ob["q_wait"][k]), own_o),
                "flagship3m_conf": (rf, stop_with_urgency(rf, rf.confidence, fb["q_conf"][k]), own_f),
                "flagship3m_wait": (rf, stop_with_urgency(rf, uf, fb["q_wait"][k]), own_f),
                "flagship3m_wait_risk": (rf, stop_with_urgency(rf, uf_risk, q_r), own_f),
            }
            raw_m = {}
            ax_res[str(k)] = {"levels": {}, "paired": {}}
            for lname, (robj, jvec, own_idx) in ladder.items():
                raw_m[lname] = {
                    "random": metrics_for_stop(robj, jvec, ref, ref + 1),
                    "own": metrics_for_stop(robj, jvec, ref, own_idx),
                }
                ax_res[str(k)]["levels"][lname] = {c: clean_dict(raw_m[lname][c]) for c in ("random", "own")}
            for a, b in [
                ("orig3m_conf", "flagship3m_wait_risk"),
                ("orig3m_wait", "flagship3m_wait_risk"),
                ("flagship3m_wait", "flagship3m_wait_risk"),
            ]:
                ax_res[str(k)]["paired"][f"{b}_vs_{a}"] = {
                    c: pair_rate_diff(raw_m[a][c], raw_m[b][c]) for c in ("random", "own")
                }

        results[ax] = ax_res
        l3 = ax_res["3"]["levels"]
        p3 = ax_res["3"]["paired"]["flagship3m_wait_risk_vs_orig3m_conf"]["own"]
        print(
            f"[FLAGSHIP 3M BLIND {ax:15s} ({time.monotonic()-t_ax:.0f}s)] k=3 own early: "
            f"orig_conf={l3['orig3m_conf']['own']['early_wrong_rate']*100:5.2f}% -> "
            f"flag_wait={l3['flagship3m_wait']['own']['early_wrong_rate']*100:5.2f}% -> "
            f"flag_wait+risk={l3['flagship3m_wait_risk']['own']['early_wrong_rate']*100:5.2f}% "
            f"| acc: {l3['orig3m_conf']['own']['acc']*100:5.2f}% -> {l3['flagship3m_wait_risk']['own']['acc']*100:5.2f}% "
            f"| rescued={p3['genuinely_rescued']}/{p3['prevented']}",
            flush=True,
        )

    write(dict(disjoint_n=10350, seed=32901, risk_cfg=risk_cfg, elapsed_s=round(time.monotonic() - tick0, 1), results=results), out_file)
    print("ALL FLAGSHIP 3M BLIND BONUS 2 DONE!", flush=True)


if __name__ == "__main__":
    main()
