"""Wave-8 Quick Finale (~8 min):
1. Complete full 6-axis stress evaluation for the 50-epoch flagship Coord Transformer 3 arms
   (tr50_base, tr50_static3x, tr50_online_combo).
2. Pure-course upgraded 7-model fusion Pareto frontier (zero external pretrained weights!):
   Compares 1-model -> 3-model -> 7-model upgraded ensemble (replacing old seq/r18/vit/gru with
   our new drift32 models + original densenet, convnext, stroke29/mixed) on 103,500 frozen test
   with 3-seed Bonus 1 (Multi-View + Train Class Stroke-Count Prior) stopping!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from study.aug29_report import run as run_transformer
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.fast_eval import Replay, write
from study.long_compare import paired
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

OUT = Path("runs/drift32/pareto_finale")


def fuse_multi_top5(top_list, prob_list, weights):
    m = len(top_list[0])
    cand = np.concatenate(top_list, axis=1)
    wprob = np.concatenate([p * w for p, w in zip(prob_list, weights)], axis=1)
    out_top = np.empty((m, 5), dtype=np.int16)
    out_prob = np.empty((m, 5), dtype=np.float32)
    for i in range(0, m, 32768):
        sl = slice(i, min(i + 32768, m))
        c_t = torch.as_tensor(cand[sl], device="cuda", dtype=torch.long)
        p_t = torch.as_tensor(wprob[sl], device="cuda", dtype=torch.float32)
        buf = torch.zeros((len(c_t), 345), device="cuda", dtype=torch.float32)
        buf.scatter_add_(1, c_t, p_t)
        v, ci = buf.topk(5, dim=1)
        out_top[sl] = ci.cpu().numpy().astype(np.int16)
        out_prob[sl] = v.cpu().numpy()
    return out_top, out_prob


def run_tr50_6axis():
    out_file = OUT / "tr50_6axis.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    base_sk = load_base_10350()
    arms = {
        "tr50_base": Path("runs/drift32/tr50_scratch/tr_base"),
        "tr50_static3x": Path("runs/drift32/tr50_scratch/tr_static3x"),
        "tr50_online_combo": Path("runs/drift32/tr50_scratch/tr_online_combo"),
    }
    res = {}
    for ax in ("smooth_mild", "smooth_whole", "slip_s1_amp4", "slip_s1_amp8", "slip_s1_amp12", "slip_multi_amp8"):
        packed = pack_samples(gen_axis_samples(base_sk, ax))
        ids, y, n = packed[:3]
        ref = np.arange(len(n) // 9) * 9
        res[ax] = {}
        for name, folder in arms.items():
            top, prob = run_transformer(packed, folder, return_top5=True)
            r = Replay(n, y, top, prob)
            q3 = next(
                x["q"]
                for x in json.loads((folder / "results.json").read_text())["policies"]
                if x["rule"] == "confidence" and x["k"] == 3
            )
            fix3 = r.fixed(3)
            sc = np.where(r.top[fix3, 0] != y, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
            own = 1 + sc[:, 1:].argmax(1)
            c3 = r.stop("confidence", q3)
            res[ax][name] = {}
            for key, which in [("clean", ref), ("random", ref + 1), ("own", ref + own)]:
                h3 = r.top[fix3, 0] == y
                hc = r.top[c3, 0] == y
                tc = c3 - r.start + 1
                harm = hc[ref] & ~hc[which] & (tc[which] < tc[ref])
                res[ax][name][key] = dict(
                    k3_acc=float(h3[which].mean()),
                    full_acc=float((r.top[r.end, 0] == y)[which].mean()),
                    conf3_acc=float(hc[which].mean()),
                    early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
                )
        print(
            f"[TR50 {ax:15s}] own_k3: base={res[ax]['tr50_base']['own']['k3_acc']*100:.2f}% "
            f"static3x={res[ax]['tr50_static3x']['own']['k3_acc']*100:.2f}% "
            f"combo={res[ax]['tr50_online_combo']['own']['k3_acc']*100:.2f}% "
            f"| early_err: {res[ax]['tr50_base']['own']['early_wrong_rate']*100:.2f}% -> {res[ax]['tr50_online_combo']['own']['early_wrong_rate']*100:.2f}%",
            flush=True,
        )
    write(res, out_file)
    return res


def run_pareto_ensembles():
    out_file = OUT / "pareto_ensembles.json"
    if out_file.exists():
        return json.loads(out_file.read_text())

    # Available pure-course models (0 external pretraining)
    paths = {
        "tr50_combo": Path("runs/drift32/tr50_scratch/tr_online_combo"),
        "tr50_static3x": Path("runs/drift32/tr50_scratch/tr_static3x"),
        "r18_combo": Path("runs/drift32/vision/r18_combo"),
        "vit_combo": Path("runs/drift32/vit/vit_combo"),
        "gru_combo": Path("runs/drift32/gru_scratch/gru_combo"),
        "densenet": Path("long50/runs/densenet"),
        "convnext": Path("long50/runs/convnext"),
        "stroke_mixed": Path("runs/stroke29/mixed"),
    }
    cache_v, cache_t = {}, {}
    for k, p in paths.items():
        if (p / "val.npz").exists() and (p / "test.npz").exists():
            cache_v[k] = load_replay(p, "val")
            cache_t[k] = load_replay(p, "test")

    prior_tbl = compute_train_stroke_prior()
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()

    configs = [
        ("1M_tr50_combo", [("tr50_combo", 1.0)]),
        ("3M_combo_r18c_vitc", [("tr50_combo", 0.40), ("r18_combo", 0.40), ("vit_combo", 0.20)]),
        ("4M_add_static3x", [("tr50_combo", 0.25), ("tr50_static3x", 0.25), ("r18_combo", 0.32), ("vit_combo", 0.18)]),
        (
            "7M_pure_course_upgraded",
            [
                ("tr50_combo", 0.22),
                ("tr50_static3x", 0.18),
                ("r18_combo", 0.20),
                ("vit_combo", 0.12),
                ("gru_combo", 0.08),
                ("densenet", 0.10),
                ("convnext", 0.05),
                ("stroke_mixed", 0.05),
            ],
        ),
    ]

    summary = {}
    hits = {}
    for cname, spec in configs:
        spec = [(k, w) for k, w in spec if k in cache_v]
        wsum = sum(w for _, w in spec)
        ws = [w / wsum for _, w in spec]
        names = [k for k, _ in spec]

        n_v, y_v = cache_v[names[0]][1].n, cache_v[names[0]][1].y
        n_t, y_t = cache_t[names[0]][1].n, cache_t[names[0]][1].y

        if len(names) == 1:
            fv_top, fv_prob = cache_v[names[0]][2], cache_v[names[0]][3]
            ft_top, ft_prob = cache_t[names[0]][2], cache_t[names[0]][3]
        else:
            fv_top, fv_prob = fuse_multi_top5([cache_v[k][2] for k in names], [cache_v[k][3] for k in names], ws)
            ft_top, ft_prob = fuse_multi_top5([cache_t[k][2] for k in names], [cache_t[k][3] for k in names], ws)

        rf_v = Replay(n_v, y_v, fv_top, fv_prob)
        rf_t = Replay(n_t, y_t, ft_top, ft_prob)

        # Wait features: fusion history + train class prior + cross-view (seq vs r18 & vit when multi-model)
        v_parts = [base_history_feats(n_v, fv_top, fv_prob), prior_feats(n_v, fv_top, fv_prob, prior_tbl)]
        t_parts = [base_history_feats(n_t, ft_top, ft_prob), prior_feats(n_t, ft_top, ft_prob, prior_tbl)]
        if len(names) >= 3:
            v_parts.append(crossview_feats(cache_v["tr50_combo"][2], cache_v["tr50_combo"][3], cache_v["r18_combo"][2], cache_v["r18_combo"][3]))
            v_parts.append(crossview_feats(cache_v["tr50_combo"][2], cache_v["tr50_combo"][3], cache_v["vit_combo"][2], cache_v["vit_combo"][3]))
            t_parts.append(crossview_feats(cache_t["tr50_combo"][2], cache_t["tr50_combo"][3], cache_t["r18_combo"][2], cache_t["r18_combo"][3]))
            t_parts.append(crossview_feats(cache_t["tr50_combo"][2], cache_t["tr50_combo"][3], cache_t["vit_combo"][2], cache_t["vit_combo"][3]))

        vx = np.hstack(v_parts).astype(np.float32)
        tx = np.hstack(t_parts).astype(np.float32)

        row_of_pref = np.repeat(np.arange(len(n_v)), n_v)
        tr_mask = np.isin(row_of_pref, fit_rows)
        tr_mask[rf_v.end] = False
        mu, sd = vx[tr_mask].mean(0), np.maximum(vx[tr_mask].std(0), 1e-4)
        vx = (vx - mu) / sd
        tx = (tx - mu) / sd

        hit_now = (fv_top[:, 0] == np.repeat(y_v, n_v)).astype(np.int64)
        hit_next = np.r_[hit_now[1:], hit_now[-1]]
        y_delta = (hit_next - hit_now + 1)[tr_mask]

        cal_row_mask = np.zeros(len(n_v), dtype=bool)
        cal_row_mask[cal_rows] = True
        cal_pref_mask = cal_row_mask[row_of_pref]
        cal_r = Replay(n_v[cal_row_mask], y_v[cal_row_mask], fv_top[cal_pref_mask], fv_prob[cal_pref_mask])
        cal_x = vx[cal_pref_mask]

        w_accs = {k: [] for k in (2, 3, 5)}
        w_means = {k: [] for k in (2, 3, 5)}
        for seed in SEEDS:
            wn = fit_wait_mlp(vx[tr_mask], y_delta, seed)
            uc = score_wait(wn, cal_x)
            ut = score_wait(wn, tx)
            for k in (2, 3, 5):
                qk = calibrate_threshold(cal_r, uc, k)
                jk = stop_with_urgency(rf_t, ut, qk)
                mk = rf_t.measure(jk)
                w_accs[k].append(mk["acc"])
                w_means[k].append(mk["mean"])

        summary[cname] = dict(
            members=spec,
            full=rf_t.measure(rf_t.end)["acc"],
            top5_full=rf_t.measure(rf_t.end)["top5"],
            k1=rf_t.measure(rf_t.fixed(1))["acc"],
            k2=rf_t.measure(rf_t.fixed(2))["acc"],
            k3=rf_t.measure(rf_t.fixed(3))["acc"],
            k5=rf_t.measure(rf_t.fixed(5))["acc"],
            wait_k2=float(np.mean(w_accs[2])),
            wait_k3=float(np.mean(w_accs[3])),
            wait_k3_mean=float(np.mean(w_means[3])),
            wait_k5=float(np.mean(w_accs[5])),
        )
        hits[cname] = dict(full=ft_top[rf_t.end, 0] == y_t, k3=ft_top[rf_t.fixed(3), 0] == y_t)
        print(
            f"[PARETO {cname:24s}] full={summary[cname]['full']*100:.2f}% (top5={summary[cname]['top5_full']*100:.2f}%) "
            f"k3={summary[cname]['k3']*100:.2f}% | Bonus1 k2={summary[cname]['wait_k2']*100:.2f}% "
            f"k3={summary[cname]['wait_k3']*100:.2f}% ({summary[cname]['wait_k3_mean']:.3f}) k5={summary[cname]['wait_k5']*100:.2f}%",
            flush=True,
        )

    pairs = {}
    for a, b in [("1M_tr50_combo", "3M_combo_r18c_vitc"), ("3M_combo_r18c_vitc", "7M_pure_course_upgraded")]:
        pairs[f"{b}_vs_{a}"] = {m: paired(hits[a][m], hits[b][m]) for m in ("full", "k3")}
    write(dict(ensembles=summary, paired=pairs), out_file)
    return summary


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.18)
    OUT.mkdir(parents=True, exist_ok=True)
    run_tr50_6axis()
    run_pareto_ensembles()
    print("ALL PARETO FINALE DONE!", flush=True)


if __name__ == "__main__":
    main()
