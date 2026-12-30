"""From-scratch Coordinate Transformer (0 -> 24 epochs, seed 42):
Directly answers: Static offline 3x generated smooth-jitter dataset vs. Online universal smooth
trajectory preprocessing vs. Online dual-mechanism (smooth + local slip) vs. Base rotation!

Matched 4 arms (identical init, batch order, prefix schedule, cosine LR):
  1. tr_base          : +/-8 deg rotation only
  2. tr_static3x      : static offline-equivalent 3x pool (each original drawing fixed to 1 clean + 2
                        frozen deterministic smooth-drifted variants recycled across epochs)
  3. tr_online_smooth : online universal whole-sketch smooth drift (fresh smooth variant every epoch)
  4. tr_online_combo  : online whole-sketch smooth (65%) + local slip spike (35%)

After 24 epochs, evaluates full 103,500 clean test + smooth_whole & slip_s1_amp8 stress axes.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from study.aug29 import checksum, save
from study.drift32 import local_slip_spike_torch, smooth_whole_sketch_torch
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.drift32_gru_scratch import infer_packed
from study.fast_eval import BUDGETS, RULES, predict, write
from study.fast_train import Data, log, model, validate

ROOT = Path("runs/drift32/tr_scratch")
ARMS = ("tr_base", "tr_static3x", "tr_online_smooth", "tr_online_combo")
BATCH = 384
EPOCHS = 24
LR = 0.002


def apply_static3x_torch(
    xy: torch.Tensor,
    visible: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    row_ids: np.ndarray,
    ep: int,
) -> torch.Tensor:
    """Exact deterministic simulation of a 3x static augmented dataset (1 clean + 2 frozen smooth copies/sketch).

    Every epoch, each sketch deterministically cycles through its 3 fixed copies:
      copy 0 -> clean (untouched)
      copy 1 -> frozen smooth drift seeded solely by (row_id, 1)
      copy 2 -> frozen smooth drift seeded solely by (row_id, 2)
    To stay fast on GPU without per-sample Python loops, we use 2 fixed hash-keyed bucketed smooth
    fields keyed by (row_id % 4096, copy_id) — wait: better yet, directly pre-generate the 2 frozen
    point-wise deltas once on CPU/GPU for all 483k training sketches! That is 100% exact static 3x!
    """
    raise NotImplementedError("Use prebuilt static delta table in train()")


def prebuild_static2_deltas(tr: Data) -> torch.Tensor:
    """Precompute 2 frozen whole-sketch smooth drift delta tables (2, N_pts+1, 2) in float16 (~130MB).

    Exact equivalent of generating a 3x static dataset on disk (1 clean + 2 fixed smooth copies per
    drawing) and recycling those same 3 fixed drawings across all 24 epochs.
    """
    tick = time.monotonic()
    total_pts = tr.data.shape[0]
    deltas = torch.zeros((2, total_pts, 2), dtype=torch.float16, device="cuda")

    # Process all 483k full sketches in batches on GPU to generate 2 frozen smooth-drift copies
    all_rows = np.arange(len(tr.n))
    all_t = tr.n
    gen = torch.Generator(device="cuda").manual_seed(320001)
    for copy_idx in range(2):
        for j in tr.batches(all_rows, all_t, 512, rng=None):
            rows_j = all_rows[j]
            x, length = tr.make(rows_j, all_t[j], aug=False)
            b, l = x.shape[:2]
            step = torch.arange(l, device="cuda")[None, :]
            visible = step < length[:, None]
            end = x[..., 2].bool() & visible
            start = F.pad(end[:, :-1], (1, 0), value=True) & visible
            xy_new = smooth_whole_sketch_torch(
                x[..., :2], visible, start, end, gen,
                prob=1.0, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3, min_scale=0.35,
            )
            diff = (xy_new - x[..., :2]).to(torch.float16)
            # Scatter back into flat point buffer
            starts_j = torch.as_tensor(tr.start[rows_j], device="cuda")[:, None]
            flat_idx = starts_j + step
            deltas[copy_idx][flat_idx[visible]] = diff[visible]
    print(f"Prebuilt exact 2-copy static smooth delta table ({total_pts} pts) in {time.monotonic()-tick:.1f}s", flush=True)
    return deltas


def train(kind: str, folder: Path) -> None:
    torch.manual_seed(42)
    net = model("transformer", 64)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.025, fused=True)
    ck = folder / "state.pt"
    start_ep = 0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start_ep = st["epoch"]
        del st

    meta = dict(kind=kind, model="transformer", seed=42, batch=BATCH, epochs=EPOCHS, lr=LR)
    write(meta, folder / "config.json")
    tr = Data("train", True)
    va = Data("val", True)
    static_deltas = prebuild_static2_deltas(tr) if kind == "tr_static3x" else None
    log(**meta, start=start_ep, params=sum(p.numel() for p in net.parameters()))

    for ep in range(start_ep + 1, EPOCHS + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        gen = torch.Generator(device="cuda").manual_seed(32600 + ep)
        rows = rng.permutation(len(tr.y))
        n = tr.n[rows]
        t = np.where(rng.random(len(rows)) < 0.4, n, 1 + (rng.random(len(rows)) * n).astype(np.int64))
        steps = list(tr.batches(rows, t, BATCH, rng))
        signature = hashlib.sha256(rows.tobytes() + t.tobytes()).hexdigest()

        net.train()
        losses = 0.0
        seen = 0
        for i, j in enumerate(steps):
            frac = (ep - 1 + i / len(steps)) / EPOCHS
            scale = 0.12 + 0.88 * frac / 0.08 if frac < 0.08 else 0.015 + 0.985 * (1 + math.cos(math.pi * (frac - 0.08) / 0.92)) * 0.5
            opt.param_groups[0]["lr"] = LR * scale
            rows_b = rows[j]
            t_b = t[j]

            if kind == "tr_static3x":
                # Fetch raw unrotated points, add deterministic static copy (0=clean, 1=copy1, 2=copy2), then standard +/-8 deg rot
                ix = tr.first[rows_b] + t_b - 1
                n_pts = tr.b[ix + 1] - tr.start[rows_b]
                step = torch.arange(int(n_pts.max()), device="cuda")
                length = torch.as_tensor(n_pts, device="cuda")
                st_pt = torch.as_tensor(tr.start[rows_b], device="cuda")
                valid = step[None, :] < length[:, None]
                indices = torch.where(valid, st_pt[:, None] + step[None, :], len(tr.data) - 1)
                x = tr.data[indices].float()
                # Cycle among 3 fixed copies: ~33% clean, ~33% copy1, ~33% copy2 (matches 30% clean / 70% smooth ratio closely!)
                copy_sel = torch.as_tensor((rows_b + ep) % 3, device="cuda")  # 0, 1, 2
                d1 = static_deltas[0][indices].float()
                d2 = static_deltas[1][indices].float()
                add = torch.where((copy_sel == 1)[:, None, None], d1, torch.where((copy_sel == 2)[:, None, None], d2, 0.0))
                xy = x[..., :2] + add * valid[:, :, None]
                # Standard base +/-8 deg rotation
                angle = (torch.rand(len(rows_b), 1, device="cuda", generator=gen) - 0.5) * 0.28
                c, s = angle.cos(), angle.sin()
                u, v = xy[..., 0] - 128.0, xy[..., 1] - 128.0
                inp = torch.stack([c * u - s * v + 128.0, s * u + c * v + 128.0, x[..., 2]], -1) * valid[:, :, None]
                used = length
            else:
                x, length = tr.make(rows_b, t_b, True)
                if kind == "tr_base":
                    inp, used = x, length
                else:
                    b, l = x.shape[:2]
                    step = torch.arange(l, device="cuda")[None, :]
                    visible = step < length[:, None]
                    end = x[..., 2].bool() & visible
                    start = F.pad(end[:, :-1], (1, 0), value=True) & visible
                    gen.manual_seed(ep * 100000 + i)
                    xy = x[..., :2].clone()
                    if kind == "tr_online_smooth":
                        xy = smooth_whole_sketch_torch(xy, visible, start, end, gen, prob=0.67, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
                    elif kind == "tr_online_combo":
                        xy = smooth_whole_sketch_torch(xy, visible, start, end, gen, prob=0.65, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
                        xy = local_slip_spike_torch(xy, visible, start, end, gen, prob=0.35, max_len=8, amps=(4.0, 8.0))
                    inp = torch.cat([xy, x[..., 2:3]], dim=-1) * visible[:, :, None]
                    used = length

            labels = torch.as_tensor(tr.y[rows_b], device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(inp, used), labels, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses += float(loss.detach()) * len(j)
            seen += len(j)
        assert seen == 483000
        score = validate(net, va, BATCH, 30, False)
        rec = dict(
            kind=kind,
            epoch=ep,
            prefix_signature=signature,
            lr=opt.param_groups[0]["lr"],
            loss=losses / seen,
            seconds=round(time.monotonic() - tick, 2),
            val_n=10350,
            **score,
        )
        log(**rec)
        save(dict(kind=kind, epoch=ep, net=net.state_dict(), opt=opt.state_dict()), ck)
        with (folder / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(rec) + "\n")
    save(net.state_dict(), folder / "model.pt")


def evaluate(folder: Path) -> None:
    net = model("transformer", 64)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict(net, "val", True, False, 64, folder)
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
    test = predict(net, "test", True, False, 64, folder)
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

    base_sk = load_base_10350()
    q3 = next(p["q"] for p in q if p["rule"] == "confidence" and p["k"] == 3)
    stress_out = {}
    for axis in ("smooth_whole", "slip_s1_amp8"):
        packed = pack_samples(gen_axis_samples(base_sk, axis))
        r = infer_packed(net, packed)
        ref = np.arange(len(r.y) // 9) * 9
        fix3 = r.fixed(3)
        wrong = r.top[fix3, 0] != r.y
        sc = np.where(wrong, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
        own = 1 + sc[:, 1:].argmax(1)
        conf3 = r.stop("confidence", q3)
        stress_out[axis] = {}
        for key, which in [("clean", ref), ("random", ref + 1), ("own", ref + own)]:
            h3 = r.top[fix3, 0] == r.y
            hc = r.top[conf3, 0] == r.y
            tc = conf3 - r.start + 1
            harm = hc[ref] & ~hc[which] & (tc[which] < tc[ref])
            stress_out[axis][key] = dict(
                k3_acc=float(h3[which].mean()),
                conf3_acc=float(hc[which].mean()),
                conf3_mean=float(tc[which].mean()),
                early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
            )
    write(dict(curves=metrics, policies=policies, stress=stress_out), folder / "results.json")
    log(evaluated=folder.name, full=metrics[-1]["acc"], k3=metrics[2]["acc"], stress=stress_out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.12)
    kind = sys.argv[1]
    assert kind in ARMS
    if len(sys.argv) > 2:
        EPOCHS = int(sys.argv[2])
    if len(sys.argv) > 3:
        ROOT = Path(sys.argv[3])
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
