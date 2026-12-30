"""Cross-modality universal preprocessing validation on 128x128 ResNet-18 (50->58 epochs).

Demonstrates that Whole-Sketch Smooth Hand-Tremor is NOT sequence-model specific:
applying trajectory-level smooth drift (and optional local slip) BEFORE 128x128 rasterization
gives vision models elastic stroke-level data generation impossible with pixel-only affine transforms.

Matched arms starting from the exact same 50-epoch ResNet-18 checkpoint (long50/runs/resnet18/state.pt):
  - r18_base   : standard static 128px raster + pixel affine (matched 8-epoch continuation control)
  - r18_smooth : online trajectory-level whole-sketch smooth drift (70%) -> exact raster128 -> pixel affine
  - r18_combo  : online whole-sketch smooth drift (65%) + local slip (35%) -> exact raster128 -> pixel affine
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from study.aug29 import checksum, save
from study.drift32 import local_slip_numpy, smooth_whole_sketch_numpy
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import log, model

BASE_R18 = Path("long50/runs/resnet18")
ROOT = Path("runs/drift32/vision")
ARMS = ("r18_base", "r18_smooth", "r18_combo")
BATCH = 256
START_EP = 50
END_EP = 58


def rasterize_128(xy: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Bit-identical rasterization geometry to course345/study/raster128.py."""
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    scale = 112.0 / max(1.0, float(max(hi - lo)))
    pts = np.rint(((xy - (lo + hi) * 0.5) * scale + 63.5) * 16.0).astype(np.int32)
    canvas = np.zeros((128, 128), dtype=np.uint8)
    paths = []
    cur = 0
    for s in sizes:
        s_int = int(s)
        part = pts[cur : cur + s_int]
        if len(part) == 1:
            part = np.repeat(part, 2, axis=0)
        paths.append(part)
        cur += s_int
    cv2.polylines(canvas, paths, False, 255, 4, cv2.LINE_AA, 4)
    return canvas


class OnlineTrajectoryRasterDataset(Dataset):
    """Serves exact (rows, t) prefixes for one epoch with optional trajectory-level preprocessing."""

    def __init__(self, xy_all, sizes_all, first_stroke, b_ptr, y_all, rows, t_arr, kind: str, ep: int):
        self.xy_all = xy_all
        self.sizes_all = sizes_all
        self.first_stroke = first_stroke
        self.b_ptr = b_ptr
        self.y_all = y_all
        self.rows = rows
        self.t_arr = t_arr
        self.kind = kind
        self.ep = ep

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        cv2.setNumThreads(1)
        row = int(self.rows[idx])
        t = int(self.t_arr[idx])
        s0 = int(self.first_stroke[row])
        s1 = s0 + t
        sizes = self.sizes_all[s0:s1]
        p0 = int(self.b_ptr[s0])
        p1 = int(self.b_ptr[s1])
        xy = self.xy_all[p0:p1].astype(np.float32, copy=True)

        if self.kind != "r18_base":
            rng = np.random.default_rng([3200, self.ep, idx])
            p_smooth = 0.70 if self.kind == "r18_smooth" else 0.65
            if rng.random() < p_smooth:
                strength = 0.35 + 0.65 * float(rng.random())
                xy = smooth_whole_sketch_numpy(
                    xy,
                    sizes,
                    rng,
                    wave_amp=4.5 * strength,
                    stroke_shift=2.0 * strength,
                    max_clip=6.0,
                    passes=3,
                )
            if self.kind == "r18_combo" and rng.random() < 0.35:
                s_pick = int(rng.integers(0, len(sizes)))
                amp = 4.0 if rng.random() < 0.5 else 8.0
                xy = local_slip_numpy(xy, sizes, rng, stroke_idx=s_pick, amplitude=amp, max_len=8)

        img = rasterize_128(xy, sizes)
        return img, int(self.y_all[row])


class Gray128Data:
    """Self-contained memmap reader for fastdata/{split}.gray128 (independent of study/fast_train.py version)."""

    def __init__(self, split: str):
        counts, ids = [], []
        for i in range(345):
            with np.load(Path("fastdata") / split / f"{i:03}.npz") as z:
                counts.append(z["n"])
                ids.append(z["ids"])
        self.ids = np.concatenate(ids)
        self.n = np.concatenate(counts).astype(np.int64)
        self.y = np.repeat(np.arange(345, dtype=np.int64), len(self.n) // 345)
        self.end = self.n.cumsum()
        self.first = self.end - self.n
        cache = Path("fastdata") / f"{split}.gray128"
        assert cache.stat().st_size == int(self.end[-1]) * 128 * 128
        self.data = np.memmap(cache, mode="r", dtype=np.uint8, shape=(int(self.end[-1]), 128, 128, 1))


@torch.inference_mode()
def validate_gray128(net: torch.nn.Module, data: Gray128Data, batch: int = 256, each: int = 30) -> dict:
    net.eval()
    rows = np.arange(len(data.n)).reshape(345, -1)[:, :each].reshape(-1)
    out = {}
    for key, t in [("k3", np.minimum(3, data.n[rows])), ("full", data.n[rows])]:
        ix = data.first[rows] + t - 1
        good = 0
        for j in range(0, len(ix), batch):
            sl = ix[j : j + batch]
            x = torch.as_tensor(np.array(data.data[sl]), device="cuda").permute(0, 3, 1, 2).float().div_(255.0)
            x = x.expand(-1, 2, -1, -1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)
            good += int((pred.argmax(1).cpu().numpy() == data.y[rows[j : j + batch]]).sum())
        out[key] = good / len(rows)
    return out


@torch.inference_mode()
def predict_gray128(net: torch.nn.Module, split: str, folder: Path, batch: int = 384) -> Replay:
    out_npz = folder / f"{split}.npz"
    data = Gray128Data(split)
    if out_npz.exists():
        z = np.load(out_npz)
        return Replay(z["n"], z["y"], z["top"], z["prob"])
    net.eval()
    total = int(data.end[-1])
    top = np.empty((total, 5), dtype=np.int16)
    prob = np.empty((total, 5), dtype=np.float32)
    for j in range(0, total, batch):
        sl = slice(j, min(j + batch, total))
        x = torch.as_tensor(np.array(data.data[sl]), device="cuda").permute(0, 3, 1, 2).float().div_(255.0)
        x = x.expand(-1, 2, -1, -1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        v, c = logits.float().softmax(1).topk(5)
        top[sl] = c.cpu().numpy().astype(np.int16)
        prob[sl] = v.cpu().numpy()
    np.savez_compressed(out_npz, ids=data.ids, n=data.n, y=data.y, top=top, prob=prob)
    return Replay(data.n, data.y, top, prob)


def load_train_points():
    counts, samples, sizes = [], [], []
    for i in range(345):
        with np.load(Path("fastdata/train") / f"{i:03}.npz") as z:
            counts.append(z["n"])
            sizes.append(z["sizes"])
            samples.append(z["xy"])
    n = np.concatenate(counts).astype(np.int64)
    y = np.repeat(np.arange(345, dtype=np.int64), len(n) // 345)
    end = n.cumsum()
    first = end - n
    sizes_all = np.concatenate(sizes).astype(np.int32)
    b_ptr = np.r_[0, sizes_all.cumsum()]
    xy_all = np.concatenate(samples, axis=0)  # uint8 (N_pts, 2)
    return xy_all, sizes_all, n, first, b_ptr, y


def apply_pixel_affine(x: torch.Tensor) -> torch.Tensor:
    """Identical GPU pixel affine augmentation to fast_train.py."""
    a, b, c, d, e, f = torch.rand(6, len(x), device=x.device) * 2 - 1
    theta = torch.stack([1 + 0.11 * a, 0.15 * b + 0.05 * c, 0.085 * d, -0.15 * b, 1 + 0.11 * e, 0.085 * f], 1).view(
        -1, 2, 3
    )
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)


def train(kind: str, folder: Path) -> None:
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    net = model("resnet18", 128)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025, fused=True)

    ck = folder / "state.pt"
    source = BASE_R18 / "state.pt"
    init = json.loads((BASE_R18 / "frozen.json").read_text())
    state = torch.load(ck if ck.exists() else source, map_location="cpu", weights_only=True)
    if ck.exists():
        assert state["kind"] == kind
    else:
        assert state["epoch"] == 50 and state["args"]["name"] == "resnet18"
        assert checksum(BASE_R18 / "model.pt") == init["sha256"]

    meta = dict(
        kind=kind,
        model="resnet18",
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
    log(**meta, start=start_ep, train_n=len(n_arr))

    for ep in range(start_ep + 1, END_EP + 1):
        tick = time.monotonic()
        torch.manual_seed(42 + ep)
        rng = np.random.default_rng(42 + ep)
        rows = rng.permutation(len(y_all))
        n_sel = n_arr[rows]
        t_sel = np.where(rng.random(len(rows)) < 0.4, n_sel, 1 + (rng.random(len(rows)) * n_sel).astype(np.int64))
        signature = hashlib.sha256(rows.tobytes() + t_sel.tobytes()).hexdigest()

        ds = OnlineTrajectoryRasterDataset(xy_all, sizes_all, first_s, b_ptr, y_all, rows, t_sel, kind, ep)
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
            if i in (0, 49) or (i + 1) % 500 == 0:
                log(
                    kind=kind,
                    epoch=ep,
                    step=i + 1,
                    steps=steps,
                    seconds=round(time.monotonic() - tick, 2),
                    seen=seen,
                    loss=round(losses / seen, 5),
                    peak_MB=int(torch.cuda.max_memory_allocated() / 1e6),
                )
        assert seen == 483000
        score = validate_gray128(net, va, BATCH, 30)
        record = dict(
            kind=kind,
            epoch=ep,
            train_n=seen,
            prefix_signature=signature,
            lr=lr,
            loss=losses / seen,
            seconds=round(time.monotonic() - tick, 2),
            val_n=10350,
            **score,
        )
        log(**record)
        save(dict(kind=kind, epoch=ep, net=net.state_dict(), opt=opt.state_dict()), ck)
        with (folder / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(record) + "\n")
    save(net.state_dict(), folder / "model.pt")


def evaluate(folder: Path) -> None:
    net = model("resnet18", 128)
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict_gray128(net, "val", folder)
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
    test = predict_gray128(net, "test", folder)
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]
    write(dict(curves=metrics, policies=policies), folder / "results.json")
    log(evaluated=folder.name, full=metrics[-1], k3=metrics[2])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.16)
    kind = sys.argv[1]
    assert kind in ARMS, f"Expected one of {ARMS}, got {kind}"
    folder = ROOT / kind
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / "model.pt").exists():
        train(kind, folder)
    if not (folder / "results.json").exists():
        evaluate(folder)
