"""Cross-Modal Vulnerability Asymmetry (Sequence vs. Raster Vision) & Upgraded 3-Model Fusion.

Waits cleanly until r18_combo finishes, then evaluates:
1. Paired 103,500 clean test comparisons across r18_orig50, r18_base(58ep), r18_smooth(58ep), r18_combo(58ep).
2. Cross-modal vulnerability asymmetry on identical 10,350-sketch stress axes:
   - smooth_whole (whole-sketch smooth hand-tremor, L_inf <= 8)
   - slip_s1_amp8 (single-position stroke-1 abrupt slip, +/-8)
   - slip_multi_amp8 (multi-position random-stroke abrupt slip, +/-8)
   Directly comparing pixel-space ResNet-18 arms vs. coordinate-sequence Coord Transformer arms!
3. Upgraded 3-Model Full-Probability Fusion (4:4:2) combining drift32 sequence + drift32 vision + ViT
   on 103,500 clean test sketches, plus Bonus 1 (Cross-View + Train Class Stroke-Count Prior) stopping!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from study.drift32_eval import gen_axis_samples, load_base_10350
from study.drift32_vision import Gray128Data, rasterize_128
from study.fast_eval import Replay, write
from study.fast_train import model
from study.long_compare import paired
from study.tta32_wait import (
    K_LIST,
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

VIS_ROOT = Path("runs/drift32/vision")
OUT_DIR = Path("runs/drift32/vision_asymmetry")

R18_ARMS = {
    "r18_orig50": Path("long50/runs/resnet18"),
    "r18_base": VIS_ROOT / "r18_base",
    "r18_smooth": VIS_ROOT / "r18_smooth",
    "r18_combo": VIS_ROOT / "r18_combo",
}


def load_replay(folder: Path, split: str):
    z = np.load(folder / f"{split}.npz")
    return z["ids"], Replay(z["n"], z["y"], z["top"], z["prob"]), z["top"], z["prob"]


def eval_vision_clean_paired() -> dict:
    runs = {}
    summary = {}
    for name, folder in R18_ARMS.items():
        ids, r, _, _ = load_replay(folder, "test")
        d = json.loads((folder / "results.json").read_text())
        curves = {str(c["k"]): c for c in d["curves"]}
        c3 = next(p for p in d["policies"] if p["rule"] == "confidence" and p["k"] == 3)
        runs[name] = {
            "full": r.top[r.end, 0] == r.y,
            "k3": r.top[r.fixed(3), 0] == r.y,
            "k1": r.top[r.fixed(1), 0] == r.y,
            "conf3": r.top[r.stop("confidence", c3["q"]), 0] == r.y,
        }
        summary[name] = dict(
            full=curves["full"]["acc"],
            k3=curves["3"]["acc"],
            k1=curves["1"]["acc"],
            conf3_acc=c3["acc"],
            conf3_mean=c3["mean"],
        )
    pair_out = {}
    for a, b in [
        ("r18_orig50", "r18_base"),
        ("r18_base", "r18_smooth"),
        ("r18_base", "r18_combo"),
        ("r18_smooth", "r18_combo"),
    ]:
        pair_out[f"{b}_vs_{a}"] = {k: paired(runs[a][k], runs[b][k]) for k in ("full", "k3", "k1", "conf3")}
    out = dict(n=103500, models=summary, paired=pair_out)
    write(out, OUT_DIR / "vision_clean_paired.json")
    return out


@torch.inference_mode()
def eval_r18_stress(base_sketches, axis: str) -> dict:
    out_file = OUT_DIR / f"r18_stress_{axis}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())

    tick = time.monotonic()
    # Pre-rasterize all prefixes of this axis once into compact uint8 array in RAM (93,150 sketches -> ~455k x 128x128 ~7.4GB? Too large!)
    # Stream in chunks of 460 drawings (= ~2250 prefixes) and infer all 4 R18 models simultaneously!
    nets = {}
    q3_map = {}
    for name, folder in R18_ARMS.items():
        net = model("resnet18", 128)
        net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        nets[name] = net.eval()
        d = json.loads((folder / "results.json").read_text())
        q3_map[name] = next(p["q"] for p in d["policies"] if p["rule"] == "confidence" and p["k"] == 3)

    ids_l, y_l, n_l = [], [], []
    buf_imgs = []
    tops = {name: [] for name in R18_ARMS}
    probs = {name: [] for name in R18_ARMS}

    def flush():
        if not buf_imgs:
            return
        arr = np.stack(buf_imgs, axis=0)
        x = torch.as_tensor(arr, device="cuda").float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, net in nets.items():
                v, c = net(x).float().softmax(1).topk(5)
                tops[name].append(c.cpu().numpy().astype(np.int16))
                probs[name].append(v.cpu().numpy())
        buf_imgs.clear()

    cv2.setNumThreads(1)
    for kid, y, xy, sizes in gen_axis_samples(base_sketches, axis):
        ids_l.append(kid)
        y_l.append(y)
        n_l.append(len(sizes))
        ends = np.cumsum(sizes)
        for s_i in range(len(sizes)):
            buf_imgs.append(rasterize_128(xy[: int(ends[s_i])], sizes[: s_i + 1]))
            if len(buf_imgs) == 256:
                flush()
    flush()

    ids = np.asarray(ids_l, dtype=np.int64)
    y = np.asarray(y_l, dtype=np.int64)
    n = np.asarray(n_l, dtype=np.int64)
    ref = np.arange(len(n) // 9) * 9

    report = {}
    collect = {}
    common = None
    for name in R18_ARMS:
        r = Replay(n, y, np.concatenate(tops[name], 0), np.concatenate(probs[name], 0))
        fix3 = r.fixed(3)
        wrong = r.top[fix3, 0] != y
        sc = np.where(wrong, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
        own = 1 + sc[:, 1:].argmax(1)
        if common is None:
            common = own
        stop_c3 = r.stop("confidence", q3_map[name])
        report[name] = {}
        collect[name] = {}
        for key, which in [("clean", ref), ("random", ref + 1), ("shared", ref + common), ("own", ref + own)]:
            report[name][key] = {}
            collect[name][key] = {}
            for pol, j_idx in [("k3", fix3), ("full", r.end), ("confidence3", stop_c3)]:
                hit = r.top[j_idx, 0] == y
                t_u = j_idx - r.start + 1
                harm = hit[ref] & ~hit[which] & (t_u[which] < t_u[ref])
                collect[name][key][pol] = hit[which]
                report[name][key][pol] = dict(
                    acc=float(hit[which].mean()),
                    mean=float(t_u[which].mean()),
                    wrong_earlier=int(harm.sum()),
                    clean_correct=int(hit[ref].sum()),
                    wrong_earlier_rate=float(harm.sum() / max(1, int(hit[ref].sum()))),
                )

    pair_out = {}
    for a, b in [("r18_base", "r18_smooth"), ("r18_base", "r18_combo"), ("r18_smooth", "r18_combo")]:
        pair_out[f"{b}_vs_{a}"] = {
            key: {pol: paired(collect[a][key][pol], collect[b][key][pol]) for pol in collect[a][key]}
            for key in collect[a]
        }

    res = dict(axis=axis, elapsed_s=round(time.monotonic() - tick, 1), models=report, pairs=pair_out)
    write(res, out_file)
    print(f"=== Vision R18 Stress DONE ({axis}) in {res['elapsed_s']}s ===", flush=True)
    for mname, mres in report.items():
        print(
            f"  {mname:11s} | clean_k3={mres['clean']['k3']['acc']*100:5.2f} "
            f"| rand_k3={mres['random']['k3']['acc']*100:5.2f} | own_k3={mres['own']['k3']['acc']*100:5.2f} "
            f"| rand_full={mres['random']['full']['acc']*100:5.2f} "
            f"| conf3_own_early={mres['own']['confidence3']['wrong_earlier_rate']*100:5.2f}%",
            flush=True,
        )
    return res


def eval_upgraded_fusion() -> dict:
    """Evaluate 4:4:2 Top-5 + exact-rank upgraded 3-model fusion (seq + vision + ViT) & Bonus 1 Wait."""
    out_file = OUT_DIR / "upgraded_fusion.json"
    if out_file.exists():
        return json.loads(out_file.read_text())

    # Fast exact top-5 probability fusion (4:4:2) across all 511k val & test prefixes,
    # comparing original (original50 + r18_orig50 + vit) vs upgraded pairs!
    vit_dir = Path("long50/runs/vit")
    combos = {
        "orig50_r18orig_vit": (Path("long50/runs/transformer"), Path("long50/runs/resnet18")),
        "smooth_geo_r18smooth_vit": (Path("runs/drift32/smooth_geo"), VIS_ROOT / "r18_smooth"),
        "smooth_only_r18smooth_vit": (Path("runs/drift32/smooth_only"), VIS_ROOT / "r18_smooth"),
        "combo_r18combo_vit": (Path("runs/drift32/combo"), VIS_ROOT / "r18_combo"),
    }

    def fuse_top5(ta, pa, tb, pb, tc, pc, w=(0.4, 0.4, 0.2)) -> tuple[np.ndarray, np.ndarray]:
        m = len(ta)
        cand = np.concatenate([ta, tb, tc], axis=1)  # (M, 15)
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

    _, vit_v, vit_vt, vit_vp = load_replay(vit_dir, "val")
    _, vit_t, vit_tt, vit_tp = load_replay(vit_dir, "test")
    prior_tbl = compute_train_stroke_prior()

    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()

    results = {}
    hit_store = {}
    for cname, (seq_dir, r18_dir) in combos.items():
        _, sa_v, sa_vt, sa_vp = load_replay(seq_dir, "val")
        _, sb_v, sb_vt, sb_vp = load_replay(r18_dir, "val")
        _, sa_t, sa_tt, sa_tp = load_replay(seq_dir, "test")
        _, sb_t, sb_tt, sb_tp = load_replay(r18_dir, "test")

        fv_top, fv_prob = fuse_top5(sa_vt, sa_vp, sb_vt, sb_vp, vit_vt, vit_vp)
        ft_top, ft_prob = fuse_top5(sa_tt, sa_tp, sb_tt, sb_tp, vit_tt, vit_tp)
        rf_v = Replay(sa_v.n, sa_v.y, fv_top, fv_prob)
        rf_t = Replay(sa_t.n, sa_t.y, ft_top, ft_prob)

        # Build Bonus 1 Wait-MLP (fusion history + crossview seq-vs-r18 + class stroke prior)
        vx = np.hstack([
            base_history_feats(sa_v.n, fv_top, fv_prob),
            prior_feats(sa_v.n, fv_top, fv_prob, prior_tbl),
            crossview_feats(sa_vt, sa_vp, sb_vt, sb_vp),
        ]).astype(np.float32)
        tx = np.hstack([
            base_history_feats(sa_t.n, ft_top, ft_prob),
            prior_feats(sa_t.n, ft_top, ft_prob, prior_tbl),
            crossview_feats(sa_tt, sa_tp, sb_tt, sb_tp),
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

        wait_k3_accs, wait_k3_means = [], []
        wait_k2_accs, wait_k5_accs = [], []
        hit_k3_avg = np.zeros(len(sa_t.y), dtype=np.float64)
        for seed in SEEDS:
            wn = fit_wait_mlp(vx[tr_mask], y_delta, seed)
            uc = score_wait(wn, cal_x)
            ut = score_wait(wn, tx)
            for k in (2, 3, 5):
                qk = calibrate_threshold(cal_r, uc, k)
                jk = stop_with_urgency(rf_t, ut, qk)
                mk = rf_t.measure(jk)
                if k == 3:
                    wait_k3_accs.append(mk["acc"])
                    wait_k3_means.append(mk["mean"])
                    hit_k3_avg += (ft_top[jk, 0] == sa_t.y) / len(SEEDS)
                elif k == 2:
                    wait_k2_accs.append(mk["acc"])
                elif k == 5:
                    wait_k5_accs.append(mk["acc"])

        qc3 = calibrate_threshold(cal_r, cal_r.confidence, 3)
        conf3_m = rf_t.measure(stop_with_urgency(rf_t, rf_t.confidence, qc3))
        results[cname] = dict(
            full=rf_t.measure(rf_t.end)["acc"],
            k3=rf_t.measure(rf_t.fixed(3))["acc"],
            k1=rf_t.measure(rf_t.fixed(1))["acc"],
            conf3_acc=conf3_m["acc"],
            conf3_mean=conf3_m["mean"],
            wait_cv_prior_k2=float(np.mean(wait_k2_accs)),
            wait_cv_prior_k3=float(np.mean(wait_k3_accs)),
            wait_cv_prior_k3_mean=float(np.mean(wait_k3_means)),
            wait_cv_prior_k5=float(np.mean(wait_k5_accs)),
        )
        hit_store[cname] = dict(
            full=(ft_top[rf_t.end, 0] == sa_t.y),
            k3=(ft_top[rf_t.fixed(3), 0] == sa_t.y),
            wait3=hit_k3_avg,
        )
        print(
            f"  FUSION {cname:26s} | full={results[cname]['full']*100:.2f}% k3={results[cname]['k3']*100:.2f}% "
            f"| Bonus1(CV+Prior) k2={results[cname]['wait_cv_prior_k2']*100:.2f}% "
            f"k3={results[cname]['wait_cv_prior_k3']*100:.2f}% ({results[cname]['wait_cv_prior_k3_mean']:.3f}) "
            f"k5={results[cname]['wait_cv_prior_k5']*100:.2f}%",
            flush=True,
        )

    pair_fusion = {}
    for target in ("smooth_geo_r18smooth_vit", "smooth_only_r18smooth_vit", "combo_r18combo_vit"):
        pair_fusion[f"{target}_vs_orig"] = {
            "full": paired(hit_store["orig50_r18orig_vit"]["full"], hit_store[target]["full"]),
            "k3": paired(hit_store["orig50_r18orig_vit"]["k3"], hit_store[target]["k3"]),
        }
    out = dict(n=103500, fusions=results, paired_vs_orig=pair_fusion)
    write(out, out_file)
    return out


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.18)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Wait politely for r18_combo to finish (up to 40 min)
    target = VIS_ROOT / "r18_combo" / "results.json"
    waited = 0
    while not target.exists():
        if waited % 60 == 0:
            print(f"Waiting for {target} ({waited}s)...", flush=True)
        time.sleep(15)
        waited += 15
        if waited > 2400:
            raise TimeoutError("Timed out waiting for r18_combo")

    print("1. Clean paired comparison for ResNet-18 3 arms...", flush=True)
    eval_vision_clean_paired()

    print("2. Upgraded 3-model fusion + Bonus 1 (CV+Prior)...", flush=True)
    eval_upgraded_fusion()

    print("3. Cross-modal vulnerability asymmetry stress tests on ResNet-18 arms...", flush=True)
    base_sk = load_base_10350()
    for axis in ("smooth_whole", "slip_s1_amp8", "slip_multi_amp8"):
        eval_r18_stress(base_sk, axis)
    print("ALL vision32_asymmetry DONE!", flush=True)


if __name__ == "__main__":
    main()
