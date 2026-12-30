"""Fast 224x224 high-res fine-tuning of Ours-Vision-ConvNeXt-Tiny & Ours-Vision-R50 from 128px checkpoints.

Warm-starts from our own 128px full-sketch models (83.06% ConvNeXt-T & 82.34% R50, zero QuickDraw pretraining),
upgrades resolution 128px -> native 224px with ours_3ch + drift32 + EMA + Flip-TTA, and saves full 103.5k test
and 103.5k val logits/top-k for ensemble evaluation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision

from model import NUM_CLASSES, local_slip_spike_torch, render_chrono_3ch, smooth_whole_sketch_torch
from train import CompactVectorData, ModelEMA, apply_mixup, sha256_file, stratified_val_rows


def build_backbone(arch: str, init_ckpt: Path) -> nn.Module:
    if arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(768, NUM_CLASSES)
    elif arch == "resnet50":
        m = torchvision.models.resnet50(weights=None)
        m.fc = nn.Linear(2048, NUM_CLASSES)
    else:
        raise ValueError(arch)

    sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    # paper_bench wraps torchvision model inside self.net.*
    cleaned = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
    m.load_state_dict(cleaned, strict=True)
    return m


def make_param_groups(arch: str, model: nn.Module, trunk_lr: float, head_lr: float, wd: float) -> list[dict]:
    head_prefix = "classifier.2." if arch == "convnext_tiny" else "fc."
    trunk_d, trunk_nd, head_d, head_nd = [], [], [], []
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = (p.ndim == 1) or k.endswith(".bias") or ("layer_scale" in k)
        if k.startswith(head_prefix):
            (head_nd if nd else head_d).append(p)
        else:
            (trunk_nd if nd else trunk_d).append(p)
    groups = []
    for ps, lr, w in [
        (trunk_d, trunk_lr, wd), (trunk_nd, trunk_lr, 0.0),
        (head_d, head_lr, wd), (head_nd, head_lr, 0.0),
    ]:
        if ps:
            groups.append({"params": ps, "lr": lr, "peak_lr": lr, "weight_decay": w})
    return groups


@torch.inference_mode()
def evaluate_vision(
    model: nn.Module,
    data: CompactVectorData,
    rows: np.ndarray,
    side: int,
    batch_size: int,
    tta_flip: bool = False,
    save_logits_top: int = 0,
) -> dict:
    model.eval()
    top1_hits = 0
    top5_hits = 0
    total = 0
    pred_topk = np.empty((len(data.ids), save_logits_top), dtype=np.int16) if save_logits_top > 0 else None
    prob_topk = np.empty((len(data.ids), save_logits_top), dtype=np.float16) if save_logits_top > 0 else None

    for br in data.length_batches(rows, batch_size):
        x, length, y = data.make_batch(br, aug=False, rng_gpu=None)
        img, _, _ = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img.contiguous(memory_format=torch.channels_last))
        probs = logits.float().softmax(dim=1)
        if tta_flip:
            img_f, _, _ = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_f = model(img_f.contiguous(memory_format=torch.channels_last))
            probs = 0.5 * (probs + logits_f.float().softmax(dim=1))

        k = max(5, save_logits_top)
        vals, idx = probs.topk(k, dim=1)
        top1_hits += int((idx[:, 0] == y).sum().item())
        top5_hits += int((idx[:, :5] == y[:, None]).any(dim=1).sum().item())
        total += len(br)
        if save_logits_top > 0:
            pred_topk[br] = idx[:, :save_logits_top].cpu().numpy().astype(np.int16)
            prob_topk[br] = vals[:, :save_logits_top].cpu().numpy().astype(np.float16)

    out = dict(n=total, top1_correct=top1_hits, top5_correct=top5_hits,
               top1=top1_hits / total, top5=top5_hits / total)
    if save_logits_top > 0:
        out["pred_topk"] = pred_topk[rows]
        out["prob_topk"] = prob_topk[rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["convnext_tiny", "resnet50"], required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--vec-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--side", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--trunk-lr", type=float, default=1.2e-4)
    ap.add_argument("--head-lr", type=float, default=5.0e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--mixup-prob", type=float, default=0.25)
    ap.add_argument("--ls", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--mem-frac", type=float, default=0.18)
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr = CompactVectorData(args.vec_dir / "train.npz", "train", "cuda")
    val = CompactVectorData(args.vec_dir / "val.npz", "val", "cuda")
    val_fast = stratified_val_rows(20, seed=42)

    model = build_backbone(args.arch, args.init_ckpt).cuda().to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=args.ema_decay)
    opt = torch.optim.AdamW(make_param_groups(args.arch, model, args.trunk_lr, args.head_lr, args.wd), fused=True)

    print(f"[START] Ours-{args.arch}-{args.side}px (warm-start from {args.init_ckpt.name}) | params={n_params:,} | epochs={args.epochs}", flush=True)
    rng_gpu = torch.Generator(device="cuda")
    best_val = -1.0
    best_kind = "raw"
    best_ep = 0
    best_path = args.out_dir / "best_bf16.pt"
    history = []

    for ep in range(args.epochs):
        t_ep = time.monotonic()
        model.train()
        if args.max_per_class > 0:
            # Build deterministic stratified rows over train (1400/class)
            rng_s = np.random.default_rng(args.seed + ep * 31)
            per_c = len(tr.ids) // NUM_CLASSES
            tr_rows = np.concatenate([c * per_c + rng_s.permutation(per_c)[:args.max_per_class] for c in range(NUM_CLASSES)])
        else:
            tr_rows = np.arange(len(tr.ids))
        batches = tr.length_batches(tr_rows, args.batch, np.random.default_rng(args.seed + ep * 97))
        n_batches = len(batches)
        in_cooldown = (ep == args.epochs - 1)
        cur_mix_p = 0.0 if in_cooldown else args.mixup_prob
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0

        for j, br in enumerate(batches):
            progress = (ep + j / n_batches) / args.epochs
            warm = 0.10 if args.epochs == 1 else 0.15
            if progress < warm:
                mult = 0.1 + 0.9 * (progress / warm)
            else:
                mult = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (progress - warm) / (1.0 - warm)))
            for g in opt.param_groups:
                g["lr"] = g["peak_lr"] * mult

            step_mix_p = (0.0 if progress >= 0.45 else args.mixup_prob) if args.epochs == 1 else cur_mix_p
            rng_gpu.manual_seed(args.seed * 100000 + ep * 10000 + j)
            x, length, y = tr.make_batch(br, aug=True, rng_gpu=rng_gpu)
            img, ink, age = render_chrono_3ch(x, length, side=args.side, training=True, rng_gpu=rng_gpu)
            img, ink, age, targets = apply_mixup(img, ink, age, y, step_mix_p, 0.20, args.ls, rng_gpu)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img.contiguous(memory_format=torch.channels_last))
                loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach().item()) * len(br)
            seen += len(br)
            if (j + 1) % args.grad_accum == 0 or (j + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            if (j + 1) % 300 == 0:
                el = time.monotonic() - t_ep
                print(f"  [{args.arch}] ep {ep+1}/{args.epochs} step {j+1}/{n_batches} | loss={loss_sum/seen:.4f} | {seen/el:.0f} img/s", flush=True)

        v_raw = evaluate_vision(model, val, val_fast, args.side, args.eval_batch, tta_flip=False)
        v_ema = evaluate_vision(ema.ema, val, val_fast, args.side, args.eval_batch, tta_flip=False)
        ep_sec = time.monotonic() - t_ep
        cand = max(v_raw["top1"], v_ema["top1"])
        kind = "ema" if v_ema["top1"] >= v_raw["top1"] else "raw"
        tag = ""
        if cand > best_val:
            best_val = cand
            best_kind = kind
            best_ep = ep + 1
            src = ema.ema if kind == "ema" else model
            sd = {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
                  for k, v in src.state_dict().items()}
            tmp = best_path.with_suffix(".tmp.pt")
            torch.save(sd, tmp)
            tmp.replace(best_path)
            tag = f" *BEST({kind})*"
        rec = dict(epoch=ep + 1, train_loss=round(loss_sum / seen, 5),
                   val_raw=round(v_raw["top1"], 6), val_ema=round(v_ema["top1"], 6), sec=round(ep_sec, 1))
        history.append(rec)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[EP {ep+1}/{args.epochs} {args.arch}-{args.side}] loss={rec['train_loss']:.4f} | raw={v_raw['top1']*100:.2f}% | ema={v_ema['top1']*100:.2f}% | {ep_sec/60:.1f}m{tag}", flush=True)

    # Load best and evaluate full val (top-15 for ensemble calibration) & full sealed test (top-15)
    del tr, opt, ema
    torch.cuda.empty_cache()
    eval_m = build_backbone(args.arch, args.init_ckpt)
    sd = torch.load(best_path, map_location="cpu", weights_only=True)
    eval_m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    eval_m = eval_m.cuda().to(memory_format=torch.channels_last).eval()

    all_val = np.arange(len(val.ids))
    v1 = evaluate_vision(eval_m, val, all_val, args.side, args.eval_batch, tta_flip=False, save_logits_top=15)
    v2 = evaluate_vision(eval_m, val, all_val, args.side, args.eval_batch, tta_flip=True, save_logits_top=15)
    np.savez_compressed(args.out_dir / "val_top15_1view.npz", ids=val.ids, y=val.y, pred=v1.pop("pred_topk"), prob=v1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "val_top15_2view.npz", ids=val.ids, y=val.y, pred=v2.pop("pred_topk"), prob=v2.pop("prob_topk"))

    del val
    torch.cuda.empty_cache()
    test = CompactVectorData(args.vec_dir / "test.npz", "test", "cuda")
    all_test = np.arange(len(test.ids))
    t1 = evaluate_vision(eval_m, test, all_test, args.side, args.eval_batch, tta_flip=False, save_logits_top=15)
    t2 = evaluate_vision(eval_m, test, all_test, args.side, args.eval_batch, tta_flip=True, save_logits_top=15)
    np.savez_compressed(args.out_dir / "test_top15_1view.npz", ids=test.ids, y=test.y, pred=t1.pop("pred_topk"), prob=t1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "test_top15_2view.npz", ids=test.ids, y=test.y, pred=t2.pop("pred_topk"), prob=t2.pop("prob_topk"))

    res = dict(
        model=f"Ours-{args.arch}-{args.side}px",
        params=n_params,
        side=args.side,
        epochs=args.epochs,
        best_epoch=best_ep,
        best_kind=best_kind,
        best_sha256=sha256_file(best_path),
        total_sec=round(time.monotonic() - t0, 1),
        val_1view=v1, val_2view=v2, test_1view=t1, test_2view=t2, history=history,
    )
    (args.out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[DONE {res['model']}] TEST 1v={t1['top1']*100:.3f}% (Top5={t1['top5']*100:.3f}%) | "
        f"2v-Flip={t2['top1']*100:.3f}% (Top5={t2['top5']*100:.3f}%) | {(time.monotonic()-t0)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
