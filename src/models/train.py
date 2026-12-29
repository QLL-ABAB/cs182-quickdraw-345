"""Train fixed-epoch classifiers. Only training prefixes enter the optimizer."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.render import cache


def net(ch):
    layers = []
    for width in [32, 64, 128, 192]:
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(ch, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            ch = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch * 9, 15))


def transform(x):
    r = torch.rand(len(x), 4, device=x.device) - 0.5
    a = r[:, 0] * 0.38
    c = a.cos() * (1 + 0.2 * r[:, 1])
    s = a.sin() * (1 + 0.2 * r[:, 1])
    m = torch.stack([c, -s, 0.13 * r[:, 2], s, c, 0.13 * r[:, 3]], 1).reshape(-1, 2, 3)
    return F.grid_sample(
        x, F.affine_grid(m, x.shape, align_corners=False), align_corners=False
    )


def train(root, mode, seed, epochs, fold):
    tag = f"{mode}{seed}" + (f"_fold{fold}" if fold >= 0 else "")
    start = time.time()
    print(tag, epochs, root, torch.__version__, torch.cuda.get_device_name())
    torch.manual_seed(seed)
    z = dict(np.load(root / "data.npz"))
    idx = np.repeat(np.arange(len(z["y"])), np.diff(z["b"]))
    mask = z["split"] == 0
    if fold >= 0:
        mask &= z["fold"] != fold
    tr = torch.as_tensor(np.flatnonzero(mask[idx]), device="cuda")
    val = np.flatnonzero(z["split"][idx] == 1)
    y = torch.as_tensor(z["y"][idx], device="cuda")
    ch = 2 if mode == "order" else 1
    x = torch.from_numpy(cache(root, z)[:, :ch]).cuda().contiguous()
    if mode == "aug":
        noise = torch.from_numpy(cache(root, z, True)[:, :ch]).cuda().contiguous()
    model = net(ch).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    print("train", len(tr), "validation", len(val), "seconds", time.time() - start)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return torch.cat(
            [model(x[j].float() / 255).softmax(1) for j in rows.split(512)]
        )

    for e in range(epochs):
        model.train()
        total = torch.zeros((), device="cuda")
        for j in tr[torch.randperm(len(tr), device="cuda")].split(512):
            batch = x[j]
            if mode == "aug":
                batch = torch.where(
                    torch.rand(len(j), 1, 1, 1, device="cuda") < 0.5, noise[j], batch
                )
            batch = transform(batch.float() / 255).contiguous(
                memory_format=torch.channels_last
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(batch), y[j])
            loss.backward()
            opt.step()
            total += loss.detach() * len(j)
        sched.step()
        pv = predict(torch.as_tensor(val, device="cuda"))
        print(
            f"epoch {e + 1} loss {total.item() / len(tr):.5f} val_prefix {(pv.argmax(1) == y[val]).float().mean().item():.5f} seconds {time.time() - start:.1f}"
        )
    torch.save(model.state_dict(), root / (tag + ".pt"))
    rows = np.flatnonzero(z["fold"][idx] == fold)  # -1 covers validation and test
    probs = np.zeros((len(idx), 15), np.float32)
    probs[rows] = predict(torch.as_tensor(rows, device="cuda")).cpu().numpy()
    assert np.allclose(probs[rows].sum(1), 1)
    np.save(root / (tag + "_probs.npy"), probs)
    print("DONE", tag, time.time() - start)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("mode", choices=["gray", "order", "aug"])
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--epochs", type=int, default=16)
    a.add_argument("--fold", type=int, choices=[-1, 0, 1, 2], default=-1)
    train(**vars(a.parse_args()))
