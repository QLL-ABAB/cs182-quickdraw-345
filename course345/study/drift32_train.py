"""Matched 50->66 epoch Coordinate Transformer training comparing whole-sketch smooth drift
vs. local slip spike, starting from the exact same initial50.pt checkpoint, AdamW state,
LR schedule, and per-epoch prefix sampling order as aug29.

Arms:
  - smooth_only : base (+/-8 deg rotation) + whole-sketch smooth drift (NO global stretch/thinning)
  - smooth_geo  : geometry (stretch/shear/corner-safe thinning) + whole-sketch smooth drift
  - combo       : geometry + whole-sketch smooth drift + local slip spike (dual-mechanism)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from study.aug29 import BASE, BATCH, END, checksum, save
from study.drift32 import local_slip_spike_torch, smooth_whole_sketch_torch
from study.fast_eval import BUDGETS, RULES, predict, write
from study.fast_train import Data, log, model, validate

ROOT = Path("runs/drift32")
ARMS = ("smooth_only", "smooth_geo", "combo")


def view_drift(points: torch.Tensor, n: torch.Tensor, kind: str, rng: torch.Generator):
    """Apply matched online trajectory preprocessing/augmentation on visible strokes only."""
    b, l = points.shape[:2]
    dev = n.device
    j = torch.arange(l, device=dev)[None, :]
    visible = j < n[:, None]
    end = points[..., 2].bool() & visible
    start = F.pad(end[:, :-1], (1, 0), value=True) & visible

    xy = points[:, :, :2].clone()
    remove = torch.zeros((b, l), dtype=torch.bool, device=dev)

    if kind in ("smooth_geo", "combo"):
        # Exact same global stretch/shear + corner-safe thinning draw order as aug29/geometry
        p, sx, sy, sh = torch.rand((4, b, 1), device=dev, generator=rng)
        use = (p < 0.75).float()
        u, v = (xy - 128.0).unbind(-1)
        xy = torch.stack(
            [u * (1.0 + 0.15 * use * (sx * 2.0 - 1.0)) + 0.10 * use * (sh * 2.0 - 1.0) * v,
             v * (1.0 + 0.15 * use * (sy * 2.0 - 1.0))],
            -1,
        ) + 128.0
        delta = F.normalize(xy[:, 1:] - xy[:, :-1], dim=-1)
        similarity = F.pad((delta[:, 1:] * delta[:, :-1]).sum(-1), (1, 1))[:, :l]
        remove = (torch.rand((b, l), device=dev, generator=rng) < 0.18) & (similarity > 0.90) & visible & ~start & ~end

    if kind == "smooth_only":
        # Pure universal whole-sketch smooth hand-tremor preprocessing
        xy = smooth_whole_sketch_torch(
            xy, visible, start, end, rng, prob=0.70, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3
        )
    elif kind == "smooth_geo":
        xy = smooth_whole_sketch_torch(
            xy, visible, start, end, rng, prob=0.70, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3
        )
    elif kind == "combo":
        # Dual-mechanism: whole-sketch smooth drift (65%) + local abrupt slip spike (35%)
        xy = smooth_whole_sketch_torch(
            xy, visible, start, end, rng, prob=0.65, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3
        )
        xy = local_slip_spike_torch(xy, visible, start, end, rng, prob=0.35, max_len=8, amps=(4.0, 8.0))
    else:
        raise ValueError(f"Unknown arm: {kind}")

    keep = visible & ~remove
    order = torch.where(keep, keep.long().cumsum(1) - 1, keep.sum(1, keepdim=True) + (~keep).long().cumsum(1) - 1)
    batch = torch.cat([xy, end.float()[:, :, None]], -1) * keep[:, :, None]
    return torch.zeros_like(batch).scatter_(1, order[:, :, None].expand_as(batch), batch), keep.sum(1)


def train(kind: str, folder: Path) -> None:
    torch.manual_seed(42)
    m = model("transformer", 64)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.025, fused=True)
    ck = folder / "state.pt"
    source = BASE / "state.pt"
    init = json.loads((BASE / "frozen.json").read_text())
    assert init["args"]["seed"] == 42 and init["args"]["epochs"] == 50
    state = torch.load(ck if ck.exists() else source, map_location="cpu", weights_only=True)
    if ck.exists():
        assert state["kind"] == kind
    else:
        assert state["epoch"] == 50 and state["args"]["name"] == "transformer"
        original = torch.load(BASE / "model.pt", map_location="cpu", weights_only=True)
        assert checksum(BASE / "model.pt") == init["sha256"]
        assert all(torch.equal(original[k], v) for k, v in state["net"].items())

    meta = dict(
        kind=kind,
        seed=42,
        batch=BATCH,
        from_epoch=50,
        until=END,
        parent_sha256=init["sha256"],
        optimizer_start_sha256=checksum(source),
        lr_max=0.00025,
        lr_min=0.00002,
        smooth_cfg=dict(prob=0.65 if kind == "combo" else 0.70, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0, passes=3),
        slip_cfg=dict(prob=0.35, max_len=8, amps=[4.0, 8.0]) if kind == "combo" else None,
    )
    write(meta, folder / "config.json")
    m.load_state_dict(state["net"])
    opt.load_state_dict(state["opt"])
    start_ep = state["epoch"]
    del state

    tr = Data("train", True)
    va = Data("val", True)
    assert len(tr.n) == 483000 and len(va.n) == 103500
    log(**meta, start=start_ep)

    for ep in range(start_ep + 1, END + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        gen = torch.Generator(device="cuda").manual_seed(29000 + ep)
        rows = rng.permutation(len(tr.y))
        n = tr.n[rows]
        t = np.where(rng.random(len(rows)) < 0.4, n, 1 + (rng.random(len(rows)) * n).astype("int64"))
        steps = list(tr.batches(rows, t, BATCH, rng))
        signature = hashlib.sha256(rows.tobytes() + t.tobytes()).hexdigest()

        m.train()
        losses = 0.0
        seen = 0
        removed = 0
        before = 0
        for i, j in enumerate(steps):
            progress = ep - 51 + (i + 1) / len(steps)
            lr = (
                0.00003 + 0.00022 * progress
                if progress < 1
                else 0.00002 + 0.000115 * (1 + math.cos(math.pi * (progress - 1) / 15))
            )
            opt.param_groups[0]["lr"] = lr
            x, length = tr.make(rows[j], t[j], True)
            gen.manual_seed(ep * 100000 + i)
            inp, used = view_drift(x, length, kind, gen)
            removed += int((length - used).sum())
            before += int(length.sum())
            labels = torch.as_tensor(tr.y[rows[j]], device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(inp, used), labels, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
            losses += float(loss.detach()) * len(j)
            seen += len(j)
            if i in (0, 49) or (i + 1) % 400 == 0:
                log(
                    kind=kind,
                    epoch=ep,
                    step=i + 1,
                    steps=len(steps),
                    seconds=round(time.monotonic() - tick, 2),
                    seen=seen,
                    loss=round(losses / seen, 5),
                    peak_MB=int(torch.cuda.max_memory_allocated() / 1e6),
                )
                assert math.isfinite(losses)
        assert seen == 483000
        score = validate(m, va, BATCH, 30, False)
        record = dict(
            kind=kind,
            epoch=ep,
            train_n=seen,
            full_views=int((t == n).sum()),
            prefix_signature=signature,
            lr=lr,
            loss=losses / seen,
            seconds=round(time.monotonic() - tick, 2),
            points=before,
            deleted=removed,
            val_n=10350,
            **score,
        )
        log(**record)
        save(dict(kind=kind, epoch=ep, net=m.state_dict(), opt=opt.state_dict()), ck)
        with (folder / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(record) + "\n")
        if ep in (54, 58, 62, 66):
            save(m.state_dict(), folder / f"e{ep}.pt")
    save(m.state_dict(), folder / "model.pt")


def evaluate(folder: Path) -> None:
    m = model("transformer", 64)
    m.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    m.eval()
    val = predict(m, "val", True, False, 64, folder)
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
    test = predict(m, "test", True, False, 64, folder)
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]
    write(dict(curves=metrics, policies=policies), folder / "results.json")
    log(evaluated=folder.name, full=metrics[-1], k3=metrics[2])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.11)
    kind = sys.argv[1]
    assert kind in ARMS, f"Expected one of {ARMS}, got {kind}"
    folder = ROOT / kind
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
