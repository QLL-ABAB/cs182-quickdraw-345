"""Amplitude & Static-Multiplier Ablation for Whole-Sketch Smooth Hand-Tremor Preprocessing
(24-epoch from-scratch Coord Transformer, identical seed=42 & LR schedule to tr_scratch).

Completes two clean scientific curves alongside existing tr_base (1x, amp=0), tr_static3x (3x, amp=4.5),
and tr_online_smooth (inf-x, amp=4.5):
  1. Amplitude curve    : amp2.5 (mild), amp4.5 (existing), amp7.5 (strong)
  2. Static-copy curve  : 1x (tr_base), static2x (1 clean + 1 fixed), static3x (existing), static5x (1 clean + 4 fixed), online (inf)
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
from study.drift32 import smooth_whole_sketch_torch
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.drift32_gru_scratch import infer_packed
from study.fast_eval import BUDGETS, RULES, predict, write
from study.fast_train import Data, log, model, validate

ROOT = Path("runs/drift32/ablation_curves")
ARMS = ("amp25", "amp75", "static2x", "static5x")
BATCH = 384
EPOCHS = 24
LR = 0.002


def prebuild_static_k_deltas(tr: Data, n_copies: int) -> torch.Tensor:
    """Prebuild n_copies frozen whole-sketch smooth drift delta tables in float16."""
    tick = time.monotonic()
    total_pts = tr.data.shape[0]
    deltas = torch.zeros((n_copies, total_pts, 2), dtype=torch.float16, device="cuda")
    all_rows = np.arange(len(tr.n))
    all_t = tr.n
    gen = torch.Generator(device="cuda").manual_seed(320099 + n_copies)
    for copy_idx in range(n_copies):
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
            starts_j = torch.as_tensor(tr.start[rows_j], device="cuda")[:, None]
            flat_idx = starts_j + step
            deltas[copy_idx][flat_idx[visible]] = diff[visible]
    print(f"Prebuilt {n_copies}-copy static deltas in {time.monotonic()-tick:.1f}s", flush=True)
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

    write(dict(kind=kind, model="transformer", seed=42, batch=BATCH, epochs=EPOCHS, lr=LR), folder / "config.json")
    tr = Data("train", True)
    va = Data("val", True)

    static_deltas = None
    n_total_copies = 1
    if kind == "static2x":
        static_deltas = prebuild_static_k_deltas(tr, 1)
        n_total_copies = 2
    elif kind == "static5x":
        static_deltas = prebuild_static_k_deltas(tr, 4)
        n_total_copies = 5

    for ep in range(start_ep + 1, EPOCHS + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        gen = torch.Generator(device="cuda").manual_seed(32700 + ep)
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

            if static_deltas is not None:
                ix = tr.first[rows_b] + t_b - 1
                n_pts = tr.b[ix + 1] - tr.start[rows_b]
                step = torch.arange(int(n_pts.max()), device="cuda")
                length = torch.as_tensor(n_pts, device="cuda")
                st_pt = torch.as_tensor(tr.start[rows_b], device="cuda")
                valid = step[None, :] < length[:, None]
                indices = torch.where(valid, st_pt[:, None] + step[None, :], len(tr.data) - 1)
                x = tr.data[indices].float()
                # Match ~33% clean + ~67% evenly split across the (n_total_copies - 1) fixed smooth copies!
                copy_sel = torch.as_tensor((rows_b + ep) % n_total_copies, device="cuda")
                add = torch.zeros_like(x[..., :2])
                for ci in range(1, n_total_copies):
                    add = torch.where((copy_sel == ci)[:, None, None], static_deltas[ci - 1][indices].float(), add)
                xy = x[..., :2] + add * valid[:, :, None]
                angle = (torch.rand(len(rows_b), 1, device="cuda", generator=gen) - 0.5) * 0.28
                c, s = angle.cos(), angle.sin()
                u, v = xy[..., 0] - 128.0, xy[..., 1] - 128.0
                inp = torch.stack([c * u - s * v + 128.0, s * u + c * v + 128.0, x[..., 2]], -1) * valid[:, :, None]
                used = length
            else:
                x, length = tr.make(rows_b, t_b, True)
                b, l = x.shape[:2]
                step = torch.arange(l, device="cuda")[None, :]
                visible = step < length[:, None]
                end = x[..., 2].bool() & visible
                start = F.pad(end[:, :-1], (1, 0), value=True) & visible
                gen.manual_seed(ep * 100000 + i)
                if kind == "amp25":
                    xy = smooth_whole_sketch_torch(x[..., :2], visible, start, end, gen, prob=0.67, wave_amp=2.5, stroke_shift=1.2, max_clip=3.5)
                elif kind == "amp75":
                    xy = smooth_whole_sketch_torch(x[..., :2], visible, start, end, gen, prob=0.67, wave_amp=7.5, stroke_shift=3.5, max_clip=9.5)
                else:
                    raise ValueError(kind)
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
        rec = dict(kind=kind, epoch=ep, prefix_signature=signature, loss=losses / seen, seconds=round(time.monotonic() - tick, 2), **score)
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
                early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
            )
    write(dict(curves=metrics, policies=policies, stress=stress_out), folder / "results.json")
    log(evaluated=folder.name, full=metrics[-1]["acc"], k3=metrics[2]["acc"], stress=stress_out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.11)
    kind = sys.argv[1]
    assert kind in ARMS
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
