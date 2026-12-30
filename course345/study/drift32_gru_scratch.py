"""From-scratch cross-architecture validation (2-Layer GRU, 0 -> 24 epochs, seed 42).

Tests whether Whole-Sketch Smooth Hand-Tremor works as a general from-scratch trajectory
preprocessing method on an entirely different architecture (RNN/GRU instead of Transformer):
  - gru_base   : standard +/-8 deg rotation only
  - gru_smooth : standard rotation + whole-sketch smooth hand-tremor (70%, wave=4.5, shift=2.0, clip=6)
  - gru_combo  : standard rotation + whole-sketch smooth (65%) + local slip spike (35%, +/-4 or +/-8)

All three arms share identical random initialization, batch order, prefix sampling, and cosine LR.
After training, evaluates both full 103,500 clean test AND smooth_whole + slip_s1_amp8 stress axes.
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
from study.fast_eval import BUDGETS, RULES, Replay, predict, write
from study.fast_train import Data, log, model, validate

ROOT = Path("runs/drift32/gru_scratch")
ARMS = ("gru_base", "gru_smooth", "gru_combo")
BATCH = 384
EPOCHS = 24
LR = 0.002


def apply_gru_view(x: torch.Tensor, length: torch.Tensor, kind: str, gen: torch.Generator):
    if kind == "gru_base":
        return x, length
    b, l = x.shape[:2]
    dev = x.device
    j = torch.arange(l, device=dev)[None, :]
    visible = j < length[:, None]
    end = x[..., 2].bool() & visible
    start = F.pad(end[:, :-1], (1, 0), value=True) & visible
    xy = x[..., :2].clone()
    if kind == "gru_smooth":
        xy = smooth_whole_sketch_torch(xy, visible, start, end, gen, prob=0.70, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
    elif kind == "gru_combo":
        xy = smooth_whole_sketch_torch(xy, visible, start, end, gen, prob=0.65, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
        xy = local_slip_spike_torch(xy, visible, start, end, gen, prob=0.35, max_len=8, amps=(4.0, 8.0))
    else:
        raise ValueError(kind)
    return torch.cat([xy, x[..., 2:3]], dim=-1) * visible[:, :, None], length


def train(kind: str, folder: Path) -> None:
    torch.manual_seed(42)
    net = model("gru", 64)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.025, fused=True)
    ck = folder / "state.pt"
    start_ep = 0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start_ep = st["epoch"]
        del st

    meta = dict(kind=kind, model="gru", seed=42, batch=BATCH, epochs=EPOCHS, lr=LR)
    write(meta, folder / "config.json")
    tr = Data("train", True)
    va = Data("val", True)
    log(**meta, start=start_ep, params=sum(p.numel() for p in net.parameters()))

    for ep in range(start_ep + 1, EPOCHS + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        gen = torch.Generator(device="cuda").manual_seed(32500 + ep)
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
            x, length = tr.make(rows[j], t[j], True)
            gen.manual_seed(ep * 100000 + i)
            inp, used = apply_gru_view(x, length, kind, gen)
            labels = torch.as_tensor(tr.y[rows[j]], device="cuda")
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


@torch.inference_mode()
def infer_packed(net: torch.nn.Module, packed) -> Replay:
    ids, y, n, points, start, length = packed
    top = np.empty((len(length), 5), dtype=np.int16)
    prob = np.empty((len(length), 5), dtype=np.float32)
    groups = np.searchsorted([16, 32, 48, 64, 96, 128, 192, 256, 384, 512], length)
    for g in np.unique(groups):
        take = np.flatnonzero(groups == g)
        batch = min(384, max(1, 24576 // int(length[take].max())))
        for i in range(0, len(take), batch):
            ix = take[i : i + batch]
            count = torch.as_tensor(length[ix], device="cuda")
            j = torch.arange(int(length[ix].max()), device="cuda")[None, :]
            offset = torch.as_tensor(start[ix], device="cuda")[:, None]
            x = points[torch.where(j < count[:, None], offset + j, len(points) - 1)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = net(x, count)
            v, c = a.float().softmax(1).topk(5)
            top[ix] = c.cpu().numpy().astype(np.int16)
            prob[ix] = v.cpu().numpy()
    return Replay(n, y, top, prob)


def evaluate(folder: Path) -> None:
    net = model("gru", 64)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict(net, "val", True, False, 64, folder)
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
    test = predict(net, "test", True, False, 64, folder)
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

    # Also evaluate robustness on smooth_whole and slip_s1_amp8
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
    torch.cuda.set_per_process_memory_fraction(0.11)
    kind = sys.argv[1]
    assert kind in ARMS
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
