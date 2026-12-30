"""Cross-architecture vision validation on 128x128 ViT (6-Layer, 50 -> 58 epochs, seed 42).

Tests whether trajectory-level preprocessing (Whole-Sketch Smooth Drift + Local Slip BEFORE
rasterization) also generalizes to Vision Transformers (patch-attention vision architecture),
completing 4-architecture coverage: Coord Transformer, 2-Layer GRU, ResNet-18 CNN, ViT-128px.

Arms starting from identical long50/runs/vit/state.pt:
  - vit_base  : static 128px raster + pixel affine (matched 8-epoch continuation control)
  - vit_combo : trajectory-level whole-sketch smooth (65%) + local slip (35%) -> raster128 -> pixel affine
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from study.aug29 import checksum, save
from study.drift32_eval import gen_axis_samples, load_base_10350
from study.drift32_vision import (
    Gray128Data,
    OnlineTrajectoryRasterDataset,
    apply_pixel_affine,
    load_train_points,
    predict_gray128,
    rasterize_128,
    validate_gray128,
)
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import log, model

BASE_VIT = Path("long50/runs/vit")
ROOT = Path("runs/drift32/vit")
ARMS = ("vit_base", "vit_combo")
BATCH = 256
START_EP = 50
END_EP = 58


def train(kind: str, folder: Path) -> None:
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    net = model("vit", 128)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025, fused=True)

    ck = folder / "state.pt"
    source = BASE_VIT / "state.pt"
    init = json.loads((BASE_VIT / "frozen.json").read_text())
    state = torch.load(ck if ck.exists() else source, map_location="cpu", weights_only=True)
    if ck.exists():
        assert state["kind"] == kind
    else:
        assert state["epoch"] == 50 and state["args"]["name"] == "vit"
        assert checksum(BASE_VIT / "model.pt") == init["sha256"]

    meta = dict(
        kind=kind,
        model="vit",
        side=128,
        seed=42,
        batch=BATCH,
        from_epoch=START_EP,
        until=END_EP,
        parent_sha256=init["sha256"],
        lr_max=0.00018,
        lr_min=0.000015,
    )
    write(meta, folder / "config.json")
    net.load_state_dict(state["net"])
    opt.load_state_dict(state["opt"])
    start_ep = state["epoch"]
    del state

    xy_all, sizes_all, n_arr, first_s, b_ptr, y_all = load_train_points()
    va = Gray128Data("val")
    ds_kind = "r18_base" if kind == "vit_base" else "r18_combo"
    log(**meta, start=start_ep, train_n=len(n_arr))

    for ep in range(start_ep + 1, END_EP + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        rows = rng.permutation(len(y_all))
        n_sel = n_arr[rows]
        t_sel = np.where(rng.random(len(rows)) < 0.4, n_sel, 1 + (rng.random(len(rows)) * n_sel).astype(np.int64))
        signature = hashlib.sha256(rows.tobytes() + t_sel.tobytes()).hexdigest()

        ds = OnlineTrajectoryRasterDataset(xy_all, sizes_all, first_s, b_ptr, y_all, rows, t_sel, ds_kind, ep)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=False)

        net.train()
        losses = 0.0
        seen = 0
        steps = len(loader)
        for i, (imgs, labels) in enumerate(loader):
            progress = ep - (START_EP + 1) + (i + 1) / steps
            lr = (
                0.000025 + 0.000155 * progress
                if progress < 1.0
                else 0.000015 + 0.0000825 * (1.0 + math.cos(math.pi * (progress - 1.0) / (END_EP - START_EP - 1)))
            )
            opt.param_groups[0]["lr"] = lr
            x = imgs.to("cuda", non_blocking=True).float().div_(255.0).unsqueeze(1).expand(-1, 2, -1, -1)
            x = apply_pixel_affine(x).contiguous(memory_format=torch.channels_last)
            y_dev = labels.to("cuda", non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x), y_dev, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses += float(loss.detach()) * len(y_dev)
            seen += len(y_dev)
        assert seen == 483000
        score = validate_gray128(net, va, BATCH, 30)
        rec = dict(
            kind=kind,
            epoch=ep,
            prefix_signature=signature,
            lr=lr,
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
def evaluate(folder: Path) -> None:
    net = model("vit", 128)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict_gray128(net, "val", folder)
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
    test = predict_gray128(net, "test", folder)
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

    # Stress evaluate on smooth_whole and slip_s1_amp8
    base_sk = load_base_10350()
    q3 = next(p["q"] for p in q if p["rule"] == "confidence" and p["k"] == 3)
    stress_out = {}
    cv2.setNumThreads(1)
    for axis in ("smooth_whole", "slip_s1_amp8"):
        ids_l, y_l, n_l, buf, tops, probs = [], [], [], [], [], []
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

        for kid, y, xy, sizes in gen_axis_samples(base_sk, axis):
            ids_l.append(kid); y_l.append(y); n_l.append(len(sizes))
            ends = np.cumsum(sizes)
            for s_i in range(len(sizes)):
                buf.append(rasterize_128(xy[: int(ends[s_i])], sizes[: s_i + 1]))
                if len(buf) == 256:
                    flush()
        flush()
        r = Replay(np.asarray(n_l, np.int64), np.asarray(y_l, np.int64), np.concatenate(tops, 0), np.concatenate(probs, 0))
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
                full_acc=float((r.top[r.end, 0] == r.y)[which].mean()),
                conf3_acc=float(hc[which].mean()),
                early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
            )
    write(dict(curves=metrics, policies=policies, stress=stress_out), folder / "results.json")
    log(evaluated=folder.name, full=metrics[-1]["acc"], k3=metrics[2]["acc"], stress=stress_out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.16)
    kind = sys.argv[1]
    assert kind in ARMS
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
