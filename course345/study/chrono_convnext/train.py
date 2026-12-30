"""Train and evaluate Ours-ChronoConvNeXt-Base on full-sketch Quick, Draw! 345.

Strict scientific protocol:
- Training data: 483,000 official course full sketches only (zero external QuickDraw weights/data).
- Validation: 103,500 official course val sketches (34,500 stratified per-epoch fast val, full 103.5k freeze check).
- Test: 103,500 frozen official course test sketches evaluated ONCE after freezing best model & TTA choice on val.
- Reports both 1-View (single forward) and 2-View Flip-TTA, plus zero-cost chrono-order ablations.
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

from model import (
    NUM_CLASSES,
    OursChronoConvNeXt,
    local_slip_spike_torch,
    render_chrono_3ch,
    smooth_whole_sketch_torch,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CompactVectorData:
    """Loads compact single-file vector split (.npz) straight onto GPU (~30-90 MB VRAM)."""

    def __init__(self, npz_path: Path, split: str, device: str = "cuda"):
        self.split = split
        self.device = device
        with np.load(npz_path) as z:
            self.ids = z["ids"].astype(np.int64)
            self.n = z["n"].astype(np.int64)
            self.s = z["sizes"].astype(np.int64)
            xy = z["xy"].astype(np.uint8)

        expected = 483000 if split == "train" else 103500
        assert len(self.ids) == expected and len(np.unique(self.ids)) == expected
        per_class = expected // NUM_CLASSES
        self.y = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), per_class)

        self.stroke_end = self.n.cumsum()
        self.stroke_start = self.stroke_end - self.n
        self.pt_end_stroke = self.s.cumsum()
        self.pt_start_stroke = self.pt_end_stroke - self.s
        self.pt_start = self.pt_start_stroke[self.stroke_start]
        self.pt_len = self.pt_end_stroke[self.stroke_end - 1] - self.pt_start
        assert int(self.pt_len.sum()) == len(xy)

        packed = np.zeros((len(xy) + 1, 3), dtype=np.uint8)
        packed[:-1, :2] = xy
        packed[self.pt_end_stroke - 1, 2] = 1
        self.packed_gpu = torch.as_tensor(packed, device=device)

    def length_batches(
        self,
        rows: np.ndarray,
        batch_size: int,
        rng: np.random.Generator | None = None,
        max_tokens: int = 24576,
    ) -> list[np.ndarray]:
        lens = self.pt_len[rows]
        bins = np.searchsorted([24, 40, 64, 96, 144, 224, 384], lens)
        batches: list[np.ndarray] = []
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            if rng is not None:
                rng.shuffle(idx)
            max_l = int(lens[idx].max())
            bs = min(batch_size, max(8, max_tokens // max(1, max_l)))
            for j in range(0, len(idx), bs):
                batches.append(rows[idx[j : j + bs]])
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def make_batch(
        self,
        rows: np.ndarray,
        aug: bool,
        rng_gpu: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.device
        lens = self.pt_len[rows]
        max_l = int(lens.max())
        length = torch.as_tensor(lens, device=dev, dtype=torch.long)
        start = torch.as_tensor(self.pt_start[rows], device=dev, dtype=torch.long)
        step = torch.arange(max_l, device=dev)
        valid = step[None, :] < length[:, None]
        idx = torch.where(valid, start[:, None] + step[None, :], len(self.packed_gpu) - 1)
        x = self.packed_gpu[idx].float()
        y = torch.as_tensor(self.y[rows], device=dev, dtype=torch.long)

        if aug:
            assert rng_gpu is not None
            end = (x[..., 2] > 0.5) & valid
            st = F.pad(end[:, :-1], (1, 0), value=True) & valid
            xy = x[..., :2]
            # Dual-mechanism drift32 trajectory augmentation
            xy = smooth_whole_sketch_torch(
                xy, valid, st, end, rng_gpu,
                prob=0.65, wave_amp=4.2, stroke_shift=1.8, max_clip=5.5,
            )
            xy = local_slip_spike_torch(
                xy, valid, st, end, rng_gpu,
                prob=0.25, max_len=7, amps=(3.5, 6.0),
            )
            # Vector geometric transforms: rotation +/-11 deg, 35% horizontal flip
            b = len(rows)
            ang = (torch.rand((b, 1), device=dev, generator=rng_gpu) - 0.5) * 0.38
            c, s = ang.cos(), ang.sin()
            u, v = xy[..., 0] - 128.0, xy[..., 1] - 128.0
            rx = c * u - s * v + 128.0
            ry = s * u + c * v + 128.0
            flip = (torch.rand((b, 1), device=dev, generator=rng_gpu) < 0.35).float()
            rx = torch.where(flip > 0.5, 255.0 - rx, rx)
            xy = torch.stack((rx, ry), dim=-1)
            x = torch.cat((xy, x[..., 2:3]), dim=-1)

        return x, length, y


class ModelEMA:
    """Exponential Moving Average of model weights with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.9994):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def apply_mixup(
    img: torch.Tensor,
    ink: torch.Tensor,
    age: torch.Tensor,
    y: torch.Tensor,
    prob: float,
    alpha: float,
    label_smoothing: float,
    rng_gpu: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = img.size(0)
    dev = img.device
    smooth_off = label_smoothing / NUM_CLASSES
    targets = torch.full((b, NUM_CLASSES), smooth_off, device=dev, dtype=torch.float32)
    targets.scatter_(1, y[:, None], 1.0 - label_smoothing + smooth_off)

    if prob <= 0.0 or b < 2:
        return img, ink, age, targets
    if float(torch.rand((), device=dev, generator=rng_gpu).item()) >= prob:
        return img, ink, age, targets

    # Beta(alpha, alpha) sample on CPU via deterministic scalar derived from rng_gpu
    seed_i = int(torch.randint(0, 2**31 - 1, (), device=dev, generator=rng_gpu).item())
    lam = float(np.random.default_rng(seed_i).beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(b, device=dev, generator=rng_gpu)

    img = lam * img + (1.0 - lam) * img[perm]
    ink = lam * ink + (1.0 - lam) * ink[perm]
    age = lam * age + (1.0 - lam) * age[perm]
    targets = lam * targets + (1.0 - lam) * targets[perm]
    return img, ink, age, targets


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    data: CompactVectorData,
    rows: np.ndarray,
    side: int,
    batch_size: int,
    tta_flip: bool = False,
    chrono_mode: str = "full",
    save_top5: bool = False,
) -> dict:
    model.eval()
    top1_hits = 0
    top5_hits = 0
    total = 0
    pred_top5 = np.empty((len(data.ids), 5), dtype=np.int16) if save_top5 else None
    prob_top5 = np.empty((len(data.ids), 5), dtype=np.float16) if save_top5 else None

    for br in data.length_batches(rows, batch_size):
        x, length, y = data.make_batch(br, aug=False, rng_gpu=None)
        img, ink, age = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img.contiguous(memory_format=torch.channels_last), ink, age, chrono_mode=chrono_mode)
        probs = logits.float().softmax(dim=1)

        if tta_flip:
            img_f, ink_f, age_f = render_chrono_3ch(x, length, side=side, training=False, hflip_eval=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_f = model(img_f.contiguous(memory_format=torch.channels_last), ink_f, age_f, chrono_mode=chrono_mode)
            probs = 0.5 * (probs + logits_f.float().softmax(dim=1))

        vals, idx = probs.topk(5, dim=1)
        top1_hits += int((idx[:, 0] == y).sum().item())
        top5_hits += int((idx == y[:, None]).any(dim=1).sum().item())
        total += len(br)
        if save_top5:
            pred_top5[br] = idx.cpu().numpy().astype(np.int16)
            prob_top5[br] = vals.cpu().numpy().astype(np.float16)

    out = dict(
        n=total,
        top1_correct=top1_hits,
        top5_correct=top5_hits,
        top1=top1_hits / total,
        top5=top5_hits / total,
    )
    if save_top5:
        out["pred_top5"] = pred_top5[rows]
        out["prob_top5"] = prob_top5[rows]
    return out


def stratified_val_rows(n_per_class: int = 100, seed: int = 42) -> np.ndarray:
    """Fixed 34,500 stratified val subset (100/class) for fast per-epoch checkpoint selection."""
    chosen = []
    for c in range(NUM_CLASSES):
        rng = np.random.default_rng(seed + c * 9973)
        perm = rng.permutation(300)
        chosen.append(c * 300 + perm[:n_per_class])
    return np.concatenate(chosen)


def save_bf16_state(model: nn.Module, path: Path) -> str:
    sd = {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
          for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp.pt")
    torch.save(sd, tmp)
    tmp.replace(path)
    return sha256_file(path)


def load_state_into(model: nn.Module, path: Path) -> None:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    cast = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(cast, strict=True)


def run_smoke(args: argparse.Namespace) -> None:
    print("=== SMOKE TEST: Ours-ChronoConvNeXt-Base ===", flush=True)
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    tr = CompactVectorData(args.vec_dir / "train.npz", "train", "cuda")
    model = OursChronoConvNeXt(drop_path_rate=args.drop_path, head_drop=args.head_drop).cuda()
    loaded = model.load_meta_pretrained(args.pretrained)
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Loaded {loaded} pretrained tensors from {args.pretrained.name} | total params={n_params:,}", flush=True)

    pg = model.get_param_groups(args.trunk_lr, args.head_lr, args.wd, args.layer_decay)
    opt = torch.optim.AdamW(pg, fused=True)
    rng_gpu = torch.Generator(device="cuda").manual_seed(1234)

    batches = tr.length_batches(np.arange(len(tr.ids)), args.batch, np.random.default_rng(1234))
    n_steps = min(40, len(batches))
    torch.cuda.reset_peak_memory_stats()
    model.train()

    # Warmup 4 steps then time next 36 steps
    t_start = 0.0
    n_imgs = 0
    for i in range(n_steps):
        if i == 4:
            torch.cuda.synchronize()
            t_start = time.monotonic()
            n_imgs = 0
        br = batches[i]
        x, length, y = tr.make_batch(br, aug=True, rng_gpu=rng_gpu)
        img, ink, age = render_chrono_3ch(x, length, side=args.side, training=True, rng_gpu=rng_gpu)
        img, ink, age, targets = apply_mixup(img, ink, age, y, args.mixup_prob, args.mixup_alpha, args.ls, rng_gpu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img.contiguous(memory_format=torch.channels_last), ink, age)
            loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
        loss.backward()
        if i == 0:
            # Verify grads reach both custom head and earliest backbone conv
            g_head = model.chrono_gate[2].bias.grad
            g_stem = model.downsample_layers[0][0].weight.grad
            assert g_head is not None and torch.isfinite(g_head).all()
            assert g_stem is not None and torch.isfinite(g_stem).all() and g_stem.abs().sum().item() > 0
            print(f"[OK] Gradients finite & flowing (loss={loss.item():.4f})", flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        n_imgs += len(br)

    torch.cuda.synchronize()
    dt = time.monotonic() - t_start
    ips = n_imgs / max(dt, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    est_ep_s = 483000.0 / ips
    print(
        f"[SMOKE PASS] side={args.side} | batch={args.batch} | throughput={ips:.1f} img/s | "
        f"peak_vram={peak_mb:.0f} MiB | est_epoch={est_ep_s/60:.2f} min | "
        f"est_{args.epochs}ep={est_ep_s*args.epochs/3600:.2f} h",
        flush=True,
    )


def run_train(args: argparse.Namespace) -> None:
    t_total = time.monotonic()
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_ckpt_dir = args.shm_dir / "ckpt"
    shm_ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr = CompactVectorData(args.vec_dir / "train.npz", "train", "cuda")
    val = CompactVectorData(args.vec_dir / "val.npz", "val", "cuda")
    assert not np.intersect1d(tr.ids, val.ids).size, "Train/Val ID overlap!"
    val_fast_rows = stratified_val_rows(100, seed=42)

    model = OursChronoConvNeXt(drop_path_rate=args.drop_path, head_drop=args.head_drop).cuda()
    loaded = model.load_meta_pretrained(args.pretrained)
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=args.ema_decay)

    pg = model.get_param_groups(args.trunk_lr, args.head_lr, args.wd, args.layer_decay)
    opt = torch.optim.AdamW(pg, fused=True)

    start_ep = 0
    best_val = -1.0
    best_kind = "raw"
    best_ep = 0
    history: list[dict] = []
    resume_path = shm_ckpt_dir / "resume_state.pt"
    if args.resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema.ema.load_state_dict(st["ema"])
        ema.updates = int(st["ema_updates"])
        opt.load_state_dict(st["opt"])
        start_ep = int(st["epoch"])
        best_val = float(st["best_val"])
        best_kind = str(st["best_kind"])
        best_ep = int(st["best_ep"])
        history = list(st["history"])
        print(f"[RESUME] Resumed from epoch {start_ep}/{args.epochs} (best_val={best_val*100:.2f}% {best_kind}@ep{best_ep})", flush=True)

    cfg = dict(
        model="Ours-ChronoConvNeXt-Base",
        pretrained=args.pretrained.name,
        pretrained_sha256=sha256_file(args.pretrained),
        loaded_tensors=loaded,
        params=n_params,
        side=args.side,
        stage1_side=args.stage1_side,
        stage1_epochs=args.stage1_epochs,
        epochs=args.epochs,
        cooldown_epochs=args.cooldown_epochs,
        batch=args.batch,
        stage1_batch=args.stage1_batch,
        grad_accum=args.grad_accum,
        stage1_grad_accum=args.stage1_grad_accum,
        trunk_lr=args.trunk_lr,
        head_lr=args.head_lr,
        layer_decay=args.layer_decay,
        wd=args.wd,
        drop_path=args.drop_path,
        head_drop=args.head_drop,
        mixup_prob=args.mixup_prob,
        mixup_alpha=args.mixup_alpha,
        label_smoothing=args.ls,
        ema_decay=args.ema_decay,
        seed=args.seed,
        train_n=len(tr.ids),
        val_n=len(val.ids),
        protocol="pure_full_sketch_no_quickdraw_pretraining",
    )
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[START] {cfg['model']} | params={n_params:,} | side={args.side} | epochs={args.epochs} | cooldown={args.cooldown_epochs}", flush=True)

    rng_gpu = torch.Generator(device="cuda")
    best_path = out_dir / "best_bf16.pt"

    for ep in range(start_ep, args.epochs):
        t_ep = time.monotonic()
        model.train()
        in_stage1 = (args.stage1_epochs > 0) and (ep < args.stage1_epochs)
        cur_side = args.stage1_side if in_stage1 else args.side
        cur_batch = args.stage1_batch if in_stage1 else args.batch
        cur_accum = args.stage1_grad_accum if in_stage1 else args.grad_accum
        if (args.stage1_epochs > 0) and (ep == args.stage1_epochs):
            # Transition to native high-res 224px: reset best_val tracker so final ckpt is native 224px
            best_val = -1.0
            print(f"[STAGE 2] Switching progressive resolution {args.stage1_side}px -> {args.side}px (batch={cur_batch}x{cur_accum})", flush=True)

        batches = tr.length_batches(np.arange(len(tr.ids)), cur_batch, np.random.default_rng(args.seed + ep * 101))
        n_batches = len(batches)
        in_cooldown = ep >= (args.epochs - args.cooldown_epochs)
        cur_mix_p = 0.0 if in_cooldown else args.mixup_prob

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0

        for j, br in enumerate(batches):
            # Cosine LR schedule with linear warmup over first 1.0 epoch
            progress = (ep + j / n_batches) / args.epochs
            warmup_frac = 1.0 / args.epochs
            if progress < warmup_frac:
                mult = 0.05 + 0.95 * (progress / warmup_frac)
            else:
                cos_p = (progress - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
                mult = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * cos_p))
            for g in opt.param_groups:
                g["lr"] = g["peak_lr"] * mult

            rng_gpu.manual_seed(args.seed * 100000 + ep * 10000 + j)
            x, length, y = tr.make_batch(br, aug=True, rng_gpu=rng_gpu)
            img, ink, age = render_chrono_3ch(x, length, side=cur_side, training=True, rng_gpu=rng_gpu)
            img, ink, age, targets = apply_mixup(img, ink, age, y, cur_mix_p, args.mixup_alpha, args.ls, rng_gpu)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img.contiguous(memory_format=torch.channels_last), ink, age)
                loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()

            (loss / cur_accum).backward()
            loss_sum += float(loss.detach().item()) * len(br)
            seen += len(br)

            if (j + 1) % cur_accum == 0 or (j + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

            if (j + 1) % 600 == 0:
                el = time.monotonic() - t_ep
                print(
                    f"  ep {ep+1:2d}/{args.epochs} ({cur_side}px) step {j+1:4d}/{n_batches} | "
                    f"loss={loss_sum/seen:.4f} | lr={opt.param_groups[0]['lr']:.2e} | "
                    f"{seen/el:.0f} img/s | {'COOLDOWN' if in_cooldown else 'MIXUP'}",
                    flush=True,
                )

        assert seen == len(tr.ids)
        # Fast stratified validation (34,500 sketches = 100/class) for both Raw & EMA
        eval_bs = args.eval_batch if not in_stage1 else max(args.eval_batch, 256)
        v_raw = evaluate_model(model, val, val_fast_rows, cur_side, eval_bs, tta_flip=False)
        v_ema = evaluate_model(ema.ema, val, val_fast_rows, cur_side, eval_bs, tta_flip=False)
        ep_sec = time.monotonic() - t_ep

        cand_val = max(v_raw["top1"], v_ema["top1"])
        cand_kind = "ema" if v_ema["top1"] >= v_raw["top1"] else "raw"
        tag = ""
        if cand_val > best_val:
            best_val = cand_val
            best_kind = cand_kind
            best_ep = ep + 1
            save_bf16_state(ema.ema if cand_kind == "ema" else model, best_path)
            tag = f" *BEST({cand_kind})*"

        rec = dict(
            epoch=ep + 1,
            side=cur_side,
            cooldown=in_cooldown,
            train_loss=round(loss_sum / seen, 5),
            val_raw_top1=round(v_raw["top1"], 6),
            val_raw_top5=round(v_raw["top5"], 6),
            val_ema_top1=round(v_ema["top1"], 6),
            val_ema_top5=round(v_ema["top5"], 6),
            sec=round(ep_sec, 1),
        )
        history.append(rec)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Atomic resume checkpoint in /dev/shm (zero root disk bloat)
        tmp_r = resume_path.with_suffix(".tmp.pt")
        torch.save(
            dict(
                epoch=ep + 1,
                model=model.state_dict(),
                ema=ema.ema.state_dict(),
                ema_updates=ema.updates,
                opt=opt.state_dict(),
                best_val=best_val,
                best_kind=best_kind,
                best_ep=best_ep,
                history=history,
            ),
            tmp_r,
        )
        tmp_r.replace(resume_path)

        print(
            f"[EP {ep+1:2d}/{args.epochs} | {cur_side}px] loss={rec['train_loss']:.4f} | "
            f"val_raw={v_raw['top1']*100:.2f}% | val_ema={v_ema['top1']*100:.2f}% "
            f"(top5={max(v_raw['top5'], v_ema['top5'])*100:.2f}%) | {ep_sec/60:.1f}m{tag}",
            flush=True,
        )

    # ---- Freeze Best Model on Full 103,500 Val (verify 1-View vs 2-View Flip-TTA) ----
    del tr, opt, ema
    torch.cuda.empty_cache()

    eval_model = OursChronoConvNeXt(drop_path_rate=0.0, head_drop=0.0).cuda()
    load_state_into(eval_model, best_path)
    eval_model = eval_model.to(memory_format=torch.channels_last).eval()
    best_sha = sha256_file(best_path)

    all_val_rows = np.arange(len(val.ids))
    val_1v = evaluate_model(eval_model, val, all_val_rows, args.side, args.eval_batch, tta_flip=False)
    val_2v = evaluate_model(eval_model, val, all_val_rows, args.side, args.eval_batch, tta_flip=True)
    use_tta = val_2v["top1"] > val_1v["top1"]
    frozen = dict(
        best_epoch=best_ep,
        best_kind=best_kind,
        best_ckpt_sha256=best_sha,
        val_full_1view=val_1v,
        val_full_2view_flip=val_2v,
        selected_inference="2view_flip" if use_tta else "1view",
    )
    (out_dir / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(
        f"[FROZEN VAL 103.5k] 1-View={val_1v['top1']*100:.3f}% (Top5={val_1v['top5']*100:.3f}%) | "
        f"2-View Flip={val_2v['top1']*100:.3f}% (Top5={val_2v['top5']*100:.3f}%) | "
        f"selected={frozen['selected_inference']}",
        flush=True,
    )

    # ---- Final Sealed Test Evaluation (103,500 sketches) ----
    del val
    torch.cuda.empty_cache()
    test = CompactVectorData(args.vec_dir / "test.npz", "test", "cuda")
    all_test_rows = np.arange(len(test.ids))

    test_1v = evaluate_model(eval_model, test, all_test_rows, args.side, args.eval_batch, tta_flip=False, save_top5=True)
    test_2v = evaluate_model(eval_model, test, all_test_rows, args.side, args.eval_batch, tta_flip=True, save_top5=True)

    # Save top-5 predictions for paired CI comparison & optional dual-tower check
    np.savez_compressed(
        out_dir / "test_top5_1view.npz",
        ids=test.ids, y=test.y,
        pred_top5=test_1v.pop("pred_top5"), prob_top5=test_1v.pop("prob_top5"),
    )
    np.savez_compressed(
        out_dir / "test_top5_2view.npz",
        ids=test.ids, y=test.y,
        pred_top5=test_2v.pop("pred_top5"), prob_top5=test_2v.pop("prob_top5"),
    )

    # Zero-cost mechanism ablation on test (same frozen weights, only change chrono pooling order)
    abl_no_order = evaluate_model(eval_model, test, all_test_rows, args.side, args.eval_batch, tta_flip=False, chrono_mode="no_order")
    abl_rev_order = evaluate_model(eval_model, test, all_test_rows, args.side, args.eval_batch, tta_flip=False, chrono_mode="reverse_order")

    result = dict(
        model=cfg["model"],
        params=n_params,
        side=args.side,
        epochs=args.epochs,
        best_epoch=best_ep,
        best_kind=best_kind,
        best_ckpt_sha256=best_sha,
        total_sec=round(time.monotonic() - t_total, 1),
        val_full_1view=val_1v,
        val_full_2view_flip=val_2v,
        test_1view=test_1v,
        test_2view_flip=test_2v,
        chrono_ablation_test_1view=dict(
            full=test_1v,
            no_order=abl_no_order,
            reverse_order=abl_rev_order,
        ),
        history=history,
    )
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"\n[FINAL TEST 103.5k] Ours-ChronoConvNeXt-Base ({args.side}px):\n"
        f"  1-View Single Forward : Top-1 = {test_1v['top1']*100:.3f}% ({test_1v['top1_correct']}/103500) | Top-5 = {test_1v['top5']*100:.3f}%\n"
        f"  2-View Flip-TTA       : Top-1 = {test_2v['top1']*100:.3f}% ({test_2v['top1_correct']}/103500) | Top-5 = {test_2v['top5']*100:.3f}%\n"
        f"  Chrono Ablation (1v)  : full={test_1v['top1']*100:.3f}% | no_order={abl_no_order['top1']*100:.3f}% | reverse={abl_rev_order['top1']*100:.3f}%\n"
        f"  Total Time            : {(time.monotonic() - t_total)/60:.1f} min",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vec-dir", type=Path, required=True)
    ap.add_argument("--pretrained", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shm-dir", type=Path, required=True)
    ap.add_argument("--side", type=int, default=224)
    ap.add_argument("--stage1-side", type=int, default=160)
    ap.add_argument("--stage1-epochs", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--cooldown-epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--stage1-batch", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--stage1-grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--trunk-lr", type=float, default=1.8e-4)
    ap.add_argument("--head-lr", type=float, default=1.2e-3)
    ap.add_argument("--layer-decay", type=float, default=0.80)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.25)
    ap.add_argument("--head-drop", type=float, default=0.25)
    ap.add_argument("--mixup-prob", type=float, default=0.35)
    ap.add_argument("--mixup-alpha", type=float, default=0.20)
    ap.add_argument("--ls", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.9994)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mem-frac", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
