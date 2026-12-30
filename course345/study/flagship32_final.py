"""Wave-7 Final Flagship Synthesis:
1. Paired 103,500 clean & multi-axis stress comparisons for 50-epoch from-scratch Coord Transformer
   (tr50_base vs tr50_static3x vs tr50_online_combo).
2. Paired 103,500 clean comparison for ViT-128px (vit_orig50 vs vit_base vs vit_combo).
3. Upgraded Pure-Course 3-Model Fusion (4:4:2) across:
   - orig_3m         : original50 + r18_orig50 + vit_orig50
   - new_base_3m     : tr50_base + r18_base + vit_base  (matched new-schedule control!)
   - new_smooth_3m   : tr50_static3x + r18_smooth + vit_combo
   - new_combo_3m    : tr50_online_combo + r18_combo + vit_combo
   Evaluating BOTH 103,500 clean (full, k1, k2, k3, k5 + 3-seed Bonus 1 Self/CV/CV+Prior)
   AND 3-Model Fusion robustness on smooth_whole & slip_s1_amp8 (10,350 sketches)!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.drift32_gru_scratch import infer_packed
from study.drift32_vision import rasterize_128
from study.fast_eval import Replay, write
from study.fast_train import model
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

OUT = Path("runs/drift32/flagship_final")


def fuse_top5(ta, pa, tb, pb, tc, pc, w=(0.4, 0.4, 0.2)):
    m = len(ta)
    cand = np.concatenate([ta, tb, tc], axis=1)
    wprob = np.concatenate([pa * w[0], pb * w[1], pc * w[2]], axis=1)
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


@torch.inference_mode()
def eval_3m_fusion_stress(base_sketches, axis: str, pair_specs: dict) -> dict:
    """Evaluate 3-model fusion robustness directly on smooth_whole and slip_s1_amp8."""
    out_file = OUT / f"fusion3m_stress_{axis}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())

    tick = time.monotonic()
    packed = pack_samples(gen_axis_samples(base_sketches, axis))
    ids, y, n = packed[:3]
    ref = np.arange(len(n) // 9) * 9

    # Cache unique models needed across pair_specs
    seq_cache = {}
    img_nets = {}
    for pname, (seq_p, r18_p, vit_p) in pair_specs.items():
        if str(seq_p) not in seq_cache:
            net = model("transformer", 64)
            net.load_state_dict(torch.load(seq_p / "model.pt", map_location="cpu", weights_only=True))
            net.eval()
            r_s = infer_packed(net, packed)
            # Re-run to grab prob matrix cleanly
            top_s = r_s.top
            # Wait: infer_packed returns Replay(n,y,top,prob) -> grab top & prob directly via helper
            seq_cache[str(seq_p)] = None
            del net
        for tag, mp, mtype in [(f"r18:{r18_p}", r18_p, "resnet18"), (f"vit:{vit_p}", vit_p, "vit")]:
            if tag not in img_nets:
                net = model(mtype, 128)
                net.load_state_dict(torch.load(mp / "model.pt", map_location="cpu", weights_only=True))
                img_nets[tag] = net.eval()

    # Infer sequence models cleanly returning (top, prob)
    def infer_seq_tp(ckpt: Path):
        net = model("transformer", 64)
        net.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True))
        net.eval()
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
        del net
        torch.cuda.empty_cache()
        return top, prob

    for pname, (seq_p, _r18_p, _vit_p) in pair_specs.items():
        if seq_cache[str(seq_p)] is None:
            seq_cache[str(seq_p)] = infer_seq_tp(seq_p)

    # Stream rasterize once and infer all unique vision nets simultaneously
    img_tops = {k: [] for k in img_nets}
    img_probs = {k: [] for k in img_nets}
    buf = []
    def flush():
        if not buf:
            return
        x = torch.as_tensor(np.stack(buf, 0), device="cuda").float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for tag, net in img_nets.items():
                v, c = net(x).float().softmax(1).topk(5)
                img_tops[tag].append(c.cpu().numpy().astype(np.int16))
                img_probs[tag].append(v.cpu().numpy())
        buf.clear()

    cv2.setNumThreads(1)
    for _kid, _y, xy, sizes in gen_axis_samples(base_sketches, axis):
        ends = np.cumsum(sizes)
        for s_i in range(len(sizes)):
            buf.append(rasterize_128(xy[: int(ends[s_i])], sizes[: s_i + 1]))
            if len(buf) == 256:
                flush()
    flush()
    img_cache = {k: (np.concatenate(img_tops[k], 0), np.concatenate(img_probs[k], 0)) for k in img_nets}
    del img_nets
    torch.cuda.empty_cache()

    res_models = {}
    hit_store = {}
    for pname, (seq_p, r18_p, vit_p) in pair_specs.items():
        ts, ps = seq_cache[str(seq_p)]
        tr, pr = img_cache[f"r18:{r18_p}"]
        tv, pv = img_cache[f"vit:{vit_p}"]
        ft, fp = fuse_top5(ts, ps, tr, pr, tv, pv)
        rf = Replay(n, y, ft, fp)
        fix3 = rf.fixed(3)
        wrong3 = rf.top[fix3, 0] != y
        sc3 = np.where(wrong3, rf.confidence[fix3], -rf.confidence[fix3]).reshape(-1, 9)
        own = 1 + sc3[:, 1:].argmax(1)
        res_models[pname] = {}
        hit_store[pname] = {}
        for key, which in [("clean", ref), ("random", ref + 1), ("own", ref + own)]:
            h3 = (rf.top[fix3, 0] == y)[which]
            hf = (rf.top[rf.end, 0] == y)[which]
            hit_store[pname][key] = dict(k3=h3, full=hf)
            res_models[pname][key] = dict(k3_acc=float(h3.mean()), full_acc=float(hf.mean()))

    pairs = {}
    if "new_base_3m" in hit_store and "new_combo_3m" in hit_store:
        pairs["new_combo_3m_vs_new_base_3m"] = {
            key: {m: paired(hit_store["new_base_3m"][key][m], hit_store["new_combo_3m"][key][m]) for m in ("k3", "full")}
            for key in ("clean", "random", "own")
        }
    if "orig_3m" in hit_store and "new_combo_3m" in hit_store:
        pairs["new_combo_3m_vs_orig_3m"] = {
            key: {m: paired(hit_store["orig_3m"][key][m], hit_store["new_combo_3m"][key][m]) for m in ("k3", "full")}
            for key in ("clean", "random", "own")
        }
    out = dict(axis=axis, elapsed_s=round(time.monotonic() - tick, 1), models=res_models, pairs=pairs)
    write(out, out_file)
    print(f"=== 3-Model Fusion Stress ({axis}) in {out['elapsed_s']}s ===", flush=True)
    for pname, m in res_models.items():
        print(
            f"  {pname:16s} | clean k3={m['clean']['k3_acc']*100:.2f}% full={m['clean']['full_acc']*100:.2f}% "
            f"| rand k3={m['random']['k3_acc']*100:.2f}% full={m['random']['full_acc']*100:.2f}% "
            f"| own k3={m['own']['k3_acc']*100:.2f}%",
            flush=True,
        )
    return out


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.20)
    OUT.mkdir(parents=True, exist_ok=True)

    # Wait politely until all 3 50ep flagships + vit_combo finish
    needed = [
        Path("runs/drift32/tr50_scratch/tr_base/results.json"),
        Path("runs/drift32/tr50_scratch/tr_static3x/results.json"),
        Path("runs/drift32/tr50_scratch/tr_online_combo/results.json"),
        Path("runs/drift32/vit/vit_base/results.json"),
        Path("runs/drift32/vit/vit_combo/results.json"),
    ]
    waited = 0
    while not all(p.exists() for p in needed):
        missing = [str(p.parent.name) for p in needed if not p.exists()]
        if waited % 60 == 0:
            print(f"Waiting for {missing} ({waited}s)...", flush=True)
        time.sleep(15)
        waited += 15
        if waited > 3600:
            raise TimeoutError(f"Timed out waiting for {missing}")

    # 1. Paired 103,500 clean comparison for 50ep flagship CoordTrans & ViT-128px
    tr50_dirs = {
        "tr50_base": Path("runs/drift32/tr50_scratch/tr_base"),
        "tr50_static3x": Path("runs/drift32/tr50_scratch/tr_static3x"),
        "tr50_online_combo": Path("runs/drift32/tr50_scratch/tr_online_combo"),
    }
    tr50_hits = {}
    tr50_sum = {}
    for k, dpath in tr50_dirs.items():
        _, r, _, _ = load_replay(dpath, "test")
        tr50_hits[k] = dict(full=r.top[r.end, 0] == r.y, k3=r.top[r.fixed(3), 0] == r.y, k1=r.top[r.fixed(1), 0] == r.y)
        res = json.loads((dpath / "results.json").read_text())
        c = {str(x["k"]): x["acc"] for x in res["curves"]}
        tr50_sum[k] = dict(full=c["full"], k3=c["3"], k1=c["1"], stress=res.get("stress", {}))
    tr50_pairs = {
        f"{b}_vs_{a}": {m: paired(tr50_hits[a][m], tr50_hits[b][m]) for m in ("full", "k3", "k1")}
        for a, b in [("tr50_base", "tr50_static3x"), ("tr50_base", "tr50_online_combo"), ("tr50_static3x", "tr50_online_combo")]
    }
    write(dict(models=tr50_sum, paired=tr50_pairs), OUT / "tr50_summary.json")

    vit_dirs = {
        "vit_orig50": Path("long50/runs/vit"),
        "vit_base": Path("runs/drift32/vit/vit_base"),
        "vit_combo": Path("runs/drift32/vit/vit_combo"),
    }
    vit_hits, vit_sum = {}, {}
    for k, dpath in vit_dirs.items():
        _, r, _, _ = load_replay(dpath, "test")
        vit_hits[k] = dict(full=r.top[r.end, 0] == r.y, k3=r.top[r.fixed(3), 0] == r.y)
        res = json.loads((dpath / "results.json").read_text())
        c = {str(x["k"]): x["acc"] for x in res["curves"]}
        vit_sum[k] = dict(full=c["full"], k3=c["3"], k1=c["1"], stress=res.get("stress", {}))
    vit_pairs = {
        f"{b}_vs_{a}": {m: paired(vit_hits[a][m], vit_hits[b][m]) for m in ("full", "k3")}
        for a, b in [("vit_orig50", "vit_base"), ("vit_base", "vit_combo")]
    }
    write(dict(models=vit_sum, paired=vit_pairs), OUT / "vit_summary.json")

    # 2. Upgraded 3-Model Fusion (4:4:2) + 3-seed Bonus 1 Wait-MLP (CV + Class Prior)
    pair_specs = {
        "orig_3m": (Path("long50/runs/transformer"), Path("long50/runs/resnet18"), Path("long50/runs/vit")),
        "new_base_3m": (tr50_dirs["tr50_base"], Path("runs/drift32/vision/r18_base"), vit_dirs["vit_base"]),
        "new_smooth_3m": (tr50_dirs["tr50_static3x"], Path("runs/drift32/vision/r18_smooth"), vit_dirs["vit_combo"]),
        "new_combo_3m": (tr50_dirs["tr50_online_combo"], Path("runs/drift32/vision/r18_combo"), vit_dirs["vit_combo"]),
    }

    prior_tbl = compute_train_stroke_prior()
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()

    f_out = {}
    f_hits = {}
    for pname, (seq_p, r18_p, vit_p) in pair_specs.items():
        _, sa_v, sa_vt, sa_vp = load_replay(seq_p, "val")
        _, sb_v, sb_vt, sb_vp = load_replay(r18_p, "val")
        _, sc_v, sc_vt, sc_vp = load_replay(vit_p, "val")
        _, sa_t, sa_tt, sa_tp = load_replay(seq_p, "test")
        _, sb_t, sb_tt, sb_tp = load_replay(r18_p, "test")
        _, sc_t, sc_tt, sc_tp = load_replay(vit_p, "test")

        fv_top, fv_prob = fuse_top5(sa_vt, sa_vp, sb_vt, sb_vp, sc_vt, sc_vp)
        ft_top, ft_prob = fuse_top5(sa_tt, sa_tp, sb_tt, sb_tp, sc_tt, sc_tp)
        rf_v = Replay(sa_v.n, sa_v.y, fv_top, fv_prob)
        rf_t = Replay(sa_t.n, sa_t.y, ft_top, ft_prob)

        vx = np.hstack([
            base_history_feats(sa_v.n, fv_top, fv_prob),
            prior_feats(sa_v.n, fv_top, fv_prob, prior_tbl),
            crossview_feats(sa_vt, sa_vp, sb_vt, sb_vp),
            crossview_feats(sa_vt, sa_vp, sc_vt, sc_vp),
        ]).astype(np.float32)
        tx = np.hstack([
            base_history_feats(sa_t.n, ft_top, ft_prob),
            prior_feats(sa_t.n, ft_top, ft_prob, prior_tbl),
            crossview_feats(sa_tt, sa_tp, sb_tt, sb_tp),
            crossview_feats(sa_tt, sa_tp, sc_tt, sc_tp),
        ]).astype(np.float32)

        row_of_pref = np.repeat(np.arange(len(sa_v.n)), sa_v.n)
        is_fit = np.isin(row_of_pref, fit_rows)
        nonfinal = np.ones(len(vx), dtype=bool)
        nonfinal[rf_v.end] = False
        tr_mask = is_fit & nonfinal
        mu, sd = vx[tr_mask].mean(0), np.maximum(vx[tr_mask].std(0), 1e-4)
        vx = (vx - mu) / sd
        tx = (tx - mu) / sd

        hit_now = (fv_top[:, 0] == np.repeat(sa_v.y, sa_v.n)).astype(np.int64)
        hit_next = np.r_[hit_now[1:], hit_now[-1]]
        y_delta = (hit_next - hit_now + 1)[tr_mask]

        cal_row_mask = np.zeros(len(sa_v.n), dtype=bool)
        cal_row_mask[cal_rows] = True
        cal_pref_mask = cal_row_mask[row_of_pref]
        cal_r = Replay(sa_v.n[cal_row_mask], sa_v.y[cal_row_mask], fv_top[cal_pref_mask], fv_prob[cal_pref_mask])
        cal_x = vx[cal_pref_mask]

        w_res = {k: [] for k in (2, 3, 5)}
        w_means = {k: [] for k in (2, 3, 5)}
        for seed in SEEDS:
            wn = fit_wait_mlp(vx[tr_mask], y_delta, seed)
            uc = score_wait(wn, cal_x)
            ut = score_wait(wn, tx)
            for k in (2, 3, 5):
                qk = calibrate_threshold(cal_r, uc, k)
                jk = stop_with_urgency(rf_t, ut, qk)
                mk = rf_t.measure(jk)
                w_res[k].append(mk["acc"])
                w_means[k].append(mk["mean"])

        qc3 = calibrate_threshold(cal_r, cal_r.confidence, 3)
        c3_m = rf_t.measure(stop_with_urgency(rf_t, rf_t.confidence, qc3))
        f_out[pname] = dict(
            full=rf_t.measure(rf_t.end)["acc"],
            top5_full=rf_t.measure(rf_t.end)["top5"],
            k3=rf_t.measure(rf_t.fixed(3))["acc"],
            k1=rf_t.measure(rf_t.fixed(1))["acc"],
            conf3_acc=c3_m["acc"],
            conf3_mean=c3_m["mean"],
            wait_k2=float(np.mean(w_res[2])),
            wait_k3=float(np.mean(w_res[3])),
            wait_k3_mean=float(np.mean(w_means[3])),
            wait_k5=float(np.mean(w_res[5])),
        )
        f_hits[pname] = dict(full=(ft_top[rf_t.end, 0] == sa_t.y), k3=(ft_top[rf_t.fixed(3), 0] == sa_t.y))
        print(
            f"FLAGSHIP FUSION {pname:15s} | full={f_out[pname]['full']*100:.2f}% (top5={f_out[pname]['top5_full']*100:.2f}%) "
            f"k3={f_out[pname]['k3']*100:.2f}% | Bonus1(3-view+Pr) k2={f_out[pname]['wait_k2']*100:.2f}% "
            f"k3={f_out[pname]['wait_k3']*100:.2f}% ({f_out[pname]['wait_k3_mean']:.3f}) k5={f_out[pname]['wait_k5']*100:.2f}%",
            flush=True,
        )

    f_pairs = {}
    for a, b in [("orig_3m", "new_base_3m"), ("orig_3m", "new_smooth_3m"), ("orig_3m", "new_combo_3m"), ("new_base_3m", "new_combo_3m")]:
        f_pairs[f"{b}_vs_{a}"] = {m: paired(f_hits[a][m], f_hits[b][m]) for m in ("full", "k3")}
    write(dict(fusions=f_out, paired=f_pairs), OUT / "flagship_fusion_clean.json")

    # 3. 3-Model Fusion Robustness on smooth_whole and slip_s1_amp8
    base_sk = load_base_10350()
    for ax in ("smooth_whole", "slip_s1_amp8"):
        eval_3m_fusion_stress(base_sk, ax, pair_specs)
    print("ALL FLAGSHIP FINAL SYNTHESIS DONE!", flush=True)


if __name__ == "__main__":
    main()
