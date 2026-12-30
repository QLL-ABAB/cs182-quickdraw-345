"""Ours-ChronoSwinV2-S: Custom Hierarchical Window-ViT Expert with 3ch Spatio-Temporal Sketch Ink + Ink-Chrono Pool.

Designed to run standalone on an idle RTX 4090 (4090-C) in ~18 minutes (4 fast cosine epochs on 483k full sketches,
native 256x256 SwinV2 window attention, zero external QuickDraw weights — only ImageNet-1K V1 generic init).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision

from model import NUM_CLASSES, render_chrono_3ch
from train import CompactVectorData, ModelEMA, apply_mixup, sha256_file, stratified_val_rows


class OursChronoSwinV2(nn.Module):
    """SwinV2 (ImageNet-1K V1) + Ink-Guided Chrono-Pooling Head (adapts ViT window features to sparse sketches)."""

    def __init__(self, arch: str = "swin_v2_t", pretrained_path: Path | None = None, head_drop: float = 0.20):
        super().__init__()
        self.arch = arch
        builder = getattr(torchvision.models, arch)
        weights_enum = {
            "swin_v2_t": torchvision.models.Swin_V2_T_Weights.IMAGENET1K_V1,
            "swin_v2_s": torchvision.models.Swin_V2_S_Weights.IMAGENET1K_V1,
        }[arch]
        if pretrained_path is not None and pretrained_path.exists():
            base = builder(weights=None)
            sd = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            base.load_state_dict(sd, strict=True)
        else:
            base = builder(weights=weights_enum)

        self.features = base.features
        self.norm = base.norm
        c = 768
        self.ink_norm = nn.LayerNorm(c, eps=1e-6)
        self.diff_norm = nn.LayerNorm(c, eps=1e-6)
        self.chrono_gate = nn.Sequential(nn.Linear(c * 2, 192), nn.GELU(), nn.Linear(192, 1))
        nn.init.zeros_(self.chrono_gate[2].weight)
        nn.init.constant_(self.chrono_gate[2].bias, -1.0)
        self.classifier = nn.Sequential(nn.LayerNorm(c * 3, eps=1e-6), nn.Dropout(head_drop), nn.Linear(c * 3, NUM_CLASSES))

    @staticmethod
    def _wpool(feat: torch.Tensor, wmap: torch.Tensor) -> torch.Tensor:
        w = wmap.flatten(2)
        w = w / w.sum(dim=2, keepdim=True).clamp_min(1e-5)
        return (feat.flatten(2) * w).sum(dim=2)

    def forward(self, img: torch.Tensor, ink: torch.Tensor, age: torch.Tensor, chrono_mode: str = "full") -> torch.Tensor:
        # SwinV2 features returns (B, H, W, C)
        x = self.norm(self.features(img))  # (B, 8, 8, 768) at 256px (or 7, 7 at 224px)
        f4 = x.permute(0, 3, 1, 2).float()  # (B, 768, H, W)
        m = F.adaptive_avg_pool2d(ink.float(), f4.shape[-2:])
        a = F.adaptive_avg_pool2d(age.float(), f4.shape[-2:]).clamp_max(m)
        if chrono_mode == "no_order":
            a = 0.5 * m
        elif chrono_mode == "reverse_order":
            a = (m - a).clamp_min(0.0)

        f_gap = f4.mean(dim=(2, 3))
        f_ink = self.ink_norm(self._wpool(f4, m))
        f_late = self._wpool(f4, 0.08 * m + a)
        f_early = self._wpool(f4, 1.08 * m - a)
        gate = torch.sigmoid(self.chrono_gate(torch.cat((f_gap, f_ink), dim=1)))
        f_diff = gate * self.diff_norm(f_late - f_early)
        return self.classifier(torch.cat((f_gap, f_ink, f_diff), dim=1))


@torch.inference_mode()
def eval_swin(model: nn.Module, data: CompactVectorData, rows: np.ndarray, side: int, batch_size: int,
              tta_flip: bool = False, save_topk: int = 0) -> dict:
    model.eval()
    top1 = top5 = total = 0
    pred_k = np.empty((len(data.ids), save_topk), dtype=np.int16) if save_topk > 0 else None
    prob_k = np.empty((len(data.ids), save_topk), dtype=np.float16) if save_topk > 0 else None
    for br in data.length_batches(rows, batch_size):
        x, length, y = data.make_batch(br, aug=False, rng_gpu=None)
        img, ink, age = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, ink, age)
        probs = logits.float().softmax(dim=1)
        if tta_flip:
            img_f, ink_f, age_f = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_f = model(img_f, ink_f, age_f)
            probs = 0.5 * (probs + logits_f.float().softmax(dim=1))
        k = max(5, save_topk)
        vals, idx = probs.topk(k, dim=1)
        top1 += int((idx[:, 0] == y).sum().item())
        top5 += int((idx[:, :5] == y[:, None]).any(dim=1).sum().item())
        total += len(br)
        if save_topk > 0:
            pred_k[br] = idx[:, :save_topk].cpu().numpy().astype(np.int16)
            prob_k[br] = vals[:, :save_topk].cpu().numpy().astype(np.float16)
    out = dict(n=total, top1_correct=top1, top5_correct=top5, top1=top1 / total, top5=top5 / total)
    if save_topk > 0:
        out["pred_topk"] = pred_k[rows]
        out["prob_topk"] = prob_k[rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["swin_v2_t", "swin_v2_s"], default="swin_v2_t")
    ap.add_argument("--vec-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--side", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--trunk-lr", type=float, default=2.5e-4)
    ap.add_argument("--head-lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tr = CompactVectorData(args.vec_dir / "train.npz", "train", "cuda")
    val = CompactVectorData(args.vec_dir / "val.npz", "val", "cuda")
    val_fast = stratified_val_rows(20, seed=42)

    model = OursChronoSwinV2(args.arch, args.pretrained).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=0.999)

    trunk_d, trunk_nd, head_d, head_nd = [], [], [], []
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = (p.ndim == 1) or k.endswith(".bias") or ("logit_scale" in k) or ("cpb_mlp" in k)
        if k.startswith(("features.", "norm.")):
            (trunk_nd if nd else trunk_d).append(p)
        else:
            (head_nd if nd else head_d).append(p)
    pg = [
        {"params": trunk_d, "lr": args.trunk_lr, "peak_lr": args.trunk_lr, "weight_decay": args.wd},
        {"params": trunk_nd, "lr": args.trunk_lr, "peak_lr": args.trunk_lr, "weight_decay": 0.0},
        {"params": head_d, "lr": args.head_lr, "peak_lr": args.head_lr, "weight_decay": args.wd},
        {"params": head_nd, "lr": args.head_lr, "peak_lr": args.head_lr, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(pg, fused=True)
    tag_name = "SwinV2-T" if args.arch == "swin_v2_t" else "SwinV2-S"
    print(f"[START] Ours-Chrono{tag_name} ({args.side}px) | params={n_params:,} | epochs={args.epochs}", flush=True)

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
            rng_s = np.random.default_rng(args.seed + ep * 31)
            per_c = len(tr.ids) // NUM_CLASSES
            tr_rows = np.concatenate([c * per_c + rng_s.permutation(per_c)[:args.max_per_class] for c in range(NUM_CLASSES)])
        else:
            tr_rows = np.arange(len(tr.ids))
        batches = tr.length_batches(tr_rows, args.batch, np.random.default_rng(args.seed + ep * 89))
        n_batches = len(batches)
        cur_mix_p = 0.0 if ep == args.epochs - 1 else 0.25
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0

        for j, br in enumerate(batches):
            progress = (ep + j / n_batches) / args.epochs
            warm = 0.12 if args.epochs == 1 else 0.15
            mult = (0.1 + 0.9 * (progress / warm)) if progress < warm else (
                0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (progress - warm) / (1.0 - warm)))
            )
            for g in opt.param_groups:
                g["lr"] = g["peak_lr"] * mult

            step_mix_p = (0.0 if progress >= 0.60 else 0.25) if args.epochs == 1 else cur_mix_p
            rng_gpu.manual_seed(args.seed * 100000 + ep * 10000 + j)
            x, length, y = tr.make_batch(br, aug=True, rng_gpu=rng_gpu)
            img, ink, age = render_chrono_3ch(x, length, side=args.side, training=True, rng_gpu=rng_gpu)
            img, ink, age, targets = apply_mixup(img, ink, age, y, step_mix_p, 0.20, 0.05, rng_gpu)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img, ink, age)
                loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach().item()) * len(br)
            seen += len(br)
            if (j + 1) % args.grad_accum == 0 or (j + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            if (j + 1) % 500 == 0:
                el = time.monotonic() - t_ep
                print(f"  [{tag_name}] ep {ep+1}/{args.epochs} step {j+1}/{n_batches} | loss={loss_sum/seen:.4f} | {seen/el:.0f} img/s", flush=True)

        v_raw = eval_swin(model, val, val_fast, args.side, args.eval_batch, tta_flip=False)
        v_ema = eval_swin(ema.ema, val, val_fast, args.side, args.eval_batch, tta_flip=False)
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
        print(f"[EP {ep+1}/{args.epochs} {tag_name}] loss={rec['train_loss']:.4f} | raw={v_raw['top1']*100:.2f}% | ema={v_ema['top1']*100:.2f}% | {ep_sec/60:.1f}m{tag}", flush=True)

    del tr, opt, ema
    torch.cuda.empty_cache()
    eval_m = OursChronoSwinV2(args.arch, args.pretrained).cuda()
    sd = torch.load(best_path, map_location="cpu", weights_only=True)
    eval_m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    eval_m.eval()

    all_val = np.arange(len(val.ids))
    v1 = eval_swin(eval_m, val, all_val, args.side, args.eval_batch, tta_flip=False, save_topk=15)
    v2 = eval_swin(eval_m, val, all_val, args.side, args.eval_batch, tta_flip=True, save_topk=15)
    np.savez_compressed(args.out_dir / "val_top15_1view.npz", ids=val.ids, y=val.y, pred=v1.pop("pred_topk"), prob=v1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "val_top15_2view.npz", ids=val.ids, y=val.y, pred=v2.pop("pred_topk"), prob=v2.pop("prob_topk"))

    del val
    torch.cuda.empty_cache()
    test = CompactVectorData(args.vec_dir / "test.npz", "test", "cuda")
    all_test = np.arange(len(test.ids))
    t1 = eval_swin(eval_m, test, all_test, args.side, args.eval_batch, tta_flip=False, save_topk=15)
    t2 = eval_swin(eval_m, test, all_test, args.side, args.eval_batch, tta_flip=True, save_topk=15)
    np.savez_compressed(args.out_dir / "test_top15_1view.npz", ids=test.ids, y=test.y, pred=t1.pop("pred_topk"), prob=t1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "test_top15_2view.npz", ids=test.ids, y=test.y, pred=t2.pop("pred_topk"), prob=t2.pop("prob_topk"))

    res = dict(
        model=f"Ours-Chrono{tag_name}-{args.side}px",
        params=n_params, side=args.side, epochs=args.epochs,
        best_epoch=best_ep, best_kind=best_kind, best_sha256=sha256_file(best_path),
        total_sec=round(time.monotonic() - t0, 1),
        val_1view=v1, val_2view=v2, test_1view=t1, test_2view=t2, history=history,
    )
    (args.out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE {tag_name}] TEST 1v={t1['top1']*100:.3f}% (Top5={t1['top5']*100:.3f}%) | 2v-Flip={t2['top1']*100:.3f}% (Top5={t2['top5']*100:.3f}%) | {(time.monotonic()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
