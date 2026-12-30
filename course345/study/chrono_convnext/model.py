"""Ours-ChronoConvNeXt: Custom high-resolution 3-ch Spatio-Temporal Sketch Vision Backbone.

Key original integrations tailored specifically to full-sketch recognition (zero QuickDraw pretraining):
1. Native 224x224 GPU differentiable bilinear rasterization into 3-channel spatio-temporal ink:
   - Ch0: Full anti-aliased geometry outline (ink density)
   - Ch1: Stroke-order temporal ramp (1/S .. S/S)
   - Ch2: Stroke-endpoint topology + final-stroke recency emphasis
   Preserves standard 3-channel ImageNet RGB stem with zero distortion.
2. Ink-Guided Multi-Scale Chrono-Pooling Head attached to ConvNeXt-Base Stage-3 (14x14) & Stage-4 (7x7):
   - Global average pool (layout & canvas occupancy)
   - Stage-4 ink-mass weighted pool (eliminates ~85% white-canvas background dilution)
   - Gated late-vs-early stroke temporal difference pool (adaptive stroke-order evolution)
   - Stage-3 high-resolution (14x14) ink-weighted detail pool (preserves fine local strokes)
3. Exact Meta ConvNeXt-Base structure supporting strict=True loading of official ImageNet-22K->1K weights.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

NUM_CLASSES = 345
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Vector normalization, drift32 dual-mechanism augmentation & 224px GPU render
# ---------------------------------------------------------------------------
def smooth_whole_sketch_torch(
    xy: torch.Tensor,
    visible: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    rng: torch.Generator,
    prob: float = 0.65,
    wave_amp: float = 4.2,
    stroke_shift: float = 1.8,
    max_clip: float = 5.5,
    passes: int = 3,
    min_scale: float = 0.35,
) -> torch.Tensor:
    """Stroke-isolated low-frequency elastic drift (drift32 Mechanism 1)."""
    b, l = xy.shape[:2]
    dev = xy.device
    vis_f = visible.float()

    trigger = (torch.rand((b, 1, 1), device=dev, generator=rng) < prob).float()
    strength = min_scale + (1.0 - min_scale) * torch.rand((b, 1, 1), device=dev, generator=rng)
    scale = trigger * strength

    stroke_id = (start.long().cumsum(1) - 1).clamp_min(0)
    max_s = int(stroke_id.max().item()) + 1

    raw_shift = (torch.rand((b, max_s, 2), device=dev, generator=rng) * 2.0 - 1.0) * stroke_shift
    shift = raw_shift.gather(1, stroke_id.unsqueeze(-1).expand(-1, -1, 2))

    raw = torch.randn((b, l, 2), device=dev, generator=rng) * vis_f.unsqueeze(-1)
    has_prev = (~start) & visible
    has_next = (~end) & visible
    both = has_prev & has_next
    w_l = torch.where(both, 0.25, torch.where(has_prev, 0.30, 0.0)).unsqueeze(-1)
    w_r = torch.where(both, 0.25, torch.where(has_next, 0.30, 0.0)).unsqueeze(-1)
    w_c = (1.0 - w_l - w_r) * vis_f.unsqueeze(-1)

    for _ in range(passes):
        left_val = F.pad(raw[:, :-1], (0, 0, 1, 0))
        right_val = F.pad(raw[:, 1:], (0, 0, 0, 1))
        raw = w_l * left_val + w_c * raw + w_r * right_val

    counts = torch.zeros((b, max_s), device=dev, dtype=torch.float32)
    counts.scatter_add_(1, stroke_id, vis_f)
    sq_sum = torch.zeros((b, max_s), device=dev, dtype=torch.float32)
    sq_sum.scatter_add_(1, stroke_id, (raw.pow(2).sum(-1) * 0.5) * vis_f)
    rms_per_stroke = (sq_sum / counts.clamp_min(1.0)).sqrt().clamp_min(1e-5)

    pt_counts = counts.gather(1, stroke_id)
    pt_rms = rms_per_stroke.gather(1, stroke_id).unsqueeze(-1)
    len_scale = torch.where(pt_counts >= 3.0, (pt_counts / 6.0).clamp_max(1.0), 0.0).unsqueeze(-1)
    wave = (raw / pt_rms) * (wave_amp * 0.65) * len_scale

    delta = ((shift + wave) * scale).clamp(-max_clip, max_clip)
    return xy + delta * vis_f.unsqueeze(-1)


def local_slip_spike_torch(
    xy: torch.Tensor,
    visible: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    rng: torch.Generator,
    prob: float = 0.25,
    max_len: int = 7,
    amps: tuple[float, float] = (3.5, 6.0),
) -> torch.Tensor:
    """Single-position abrupt local hand slip (drift32 Mechanism 2)."""
    b, l = xy.shape[:2]
    dev = xy.device
    j = torch.arange(l, device=dev)[None, :]
    pick, anchor, flip, size = torch.rand((4, b, 1), device=dev, generator=rng)
    no = start.long().cumsum(1) - 1
    selected = (no == (end.sum(1, keepdim=True) * pick).long()) & visible
    first = selected.long().argmax(1, keepdim=True)
    length = selected.sum(1, keepdim=True)
    left = first + ((length - max_len + 1).clamp_min(1) * anchor).long()
    area = selected & (j >= left) & (j < left + max_len) & (flip < prob)
    offset = torch.where(size < 0.5, amps[0], amps[1])
    noise = (torch.rand((b, l, 2), device=dev, generator=rng) < 0.5).float() * 2.0 - 1.0
    return xy + area[:, :, None] * noise * offset[:, :, None]


def normalize_xy(
    x: torch.Tensor, length: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, l = x.shape[:2]
    idx = torch.arange(l, device=x.device)
    valid = idx[None, :] < length[:, None]
    mask = valid[..., None]
    xy = x[..., :2].float().masked_fill(~mask, 0.0)
    lo = xy.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    hi = xy.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)
    scale = (hi - lo).amax(-1, keepdim=True).clamp_min(1.0)
    xy = ((2.0 * xy - lo - hi) / scale).masked_fill(~mask, 0.0)
    end = (x[..., 2] > 0.5) & valid
    start = F.pad(end[:, :-1], (1, 0), value=True) & valid
    return xy, valid, start, end


def rasterize_lines_gpu(
    xy: torch.Tensor,
    valid: torch.Tensor,
    start: torch.Tensor,
    point_weights: torch.Tensor,
    side: int = 224,
    margin: float = 0.07,
    max_steps: int = 112,
    scale_jitter: torch.Tensor | None = None,
    shift_jitter: torch.Tensor | None = None,
) -> torch.Tensor:
    """High-resolution vectorized bilinear line rasterizer on GPU."""
    b, l, c = point_weights.shape
    dev = xy.device
    coords = xy
    if scale_jitter is not None:
        coords = coords * scale_jitter[:, None, None]
    if shift_jitter is not None:
        coords = coords + shift_jitter[:, None, :]

    half = 0.5 * (side - 3.0) * (1.0 - margin)
    center = 0.5 * (side - 1.0)
    px = (center + half * coords).clamp(1.0, side - 2.001)

    prev_px = F.pad(px[:, :-1], (0, 0, 1, 0))
    prev_w = F.pad(point_weights[:, :-1], (0, 0, 1, 0))
    is_seg = (~start) & valid
    delta = (px - prev_px) * is_seg[..., None].float()

    seg_len = delta.abs().amax(-1).ceil().clamp(1.0, float(max_steps))
    k_steps = int(seg_len.max().item())
    j = torch.arange(k_steps, device=dev, dtype=torch.float32)
    active = (j[None, None, :] < seg_len[..., None]) & valid[..., None]
    u = (j[None, None, :] / seg_len[..., None]).clamp_max(1.0)

    q = (px.unsqueeze(2) - u.unsqueeze(-1) * delta.unsqueeze(2)).clamp(0.0, side - 1.001)
    base = q.floor()
    dx = q[..., 0] - base[..., 0]
    dy = q[..., 1] - base[..., 1]
    near = base[..., 1].long() * side + base[..., 0].long()

    ix = torch.stack((near, near + 1, near + side, near + side + 1), dim=-1).reshape(b, -1)
    bilin = torch.stack(
        ((1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy), dim=-1
    ) * active.unsqueeze(-1).float()

    w_interp = point_weights.unsqueeze(2) + (prev_w - point_weights).unsqueeze(2) * u.unsqueeze(-1)
    contrib = (bilin.unsqueeze(-1) * w_interp.unsqueeze(3)).reshape(b, -1, c)

    canvas = torch.zeros((b, side * side, c), device=dev, dtype=torch.float32)
    canvas.scatter_add_(1, ix.unsqueeze(-1).expand(-1, -1, c), contrib)
    canvas = 1.0 - torch.exp(-2.2 * canvas)
    return canvas.permute(0, 2, 1).reshape(b, c, side, side)


def render_chrono_3ch(
    x: torch.Tensor,
    length: torch.Tensor,
    side: int = 224,
    training: bool = False,
    rng_gpu: torch.Generator | None = None,
    hflip_eval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render vector batch into (img_norm [B,3,H,W], ink_map [B,1,H,W], age_map [B,1,H,W])."""
    xy, valid, start, end = normalize_xy(x, length)
    if hflip_eval:
        xy = torch.stack((-xy[..., 0], xy[..., 1]), dim=-1)

    b = x.size(0)
    dev = x.device
    scale_j = shift_j = None
    if training and rng_gpu is not None:
        scale_j = 0.88 + 0.24 * torch.rand(b, device=dev, generator=rng_gpu)
        shift_j = (torch.rand((b, 2), device=dev, generator=rng_gpu) - 0.5) * 0.12

    ch0 = valid.float()
    sid = start.long().cumsum(1).float()
    total_s = sid.amax(1, keepdim=True).clamp_min(1.0)
    ch1 = (sid / total_s) * valid.float()
    is_recent = (sid >= (total_s - 1.0).clamp_min(1.0)).float()
    is_term = (start | end).float()
    ch2 = (0.25 + 0.45 * is_recent + 0.30 * is_term) * valid.float()

    w = torch.stack((ch0, ch1, ch2), dim=-1)
    img = rasterize_lines_gpu(
        xy, valid, start, w, side=side, max_steps=min(64, max(44, side // 3)),
        scale_jitter=scale_j, shift_jitter=shift_j,
    )

    # At 224px, lines are crisp 1-2px wide; apply a subtle base thickness enhancement + random dilation
    dil = F.max_pool2d(img, 3, stride=1, padding=1)
    if training and rng_gpu is not None:
        alpha = (0.25 + 0.75 * torch.rand((b, 1, 1, 1), device=dev, generator=rng_gpu)).clamp(0.0, 1.0)
    else:
        alpha = 0.55
    img = (img + alpha * (dil - img)).clamp(0.0, 1.0)

    ink_map = img[:, 0:1].contiguous()
    age_map = torch.minimum(ink_map, img[:, 1:2]).contiguous()

    mean = img.new_tensor(IMG_MEAN).view(1, 3, 1, 1)
    std = img.new_tensor(IMG_STD).view(1, 3, 1, 1)
    img_norm = ((1.0 - img) - mean) / std
    return img_norm, ink_map, age_map


# ---------------------------------------------------------------------------
# Official Meta ConvNeXt Backbone (exact state_dict match) + Chrono-Pooling Head
# ---------------------------------------------------------------------------
def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class LayerNorm2d(nn.Module):
    """Channels-first or channels-last LayerNorm matching Meta ConvNeXt exactly."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, drop_path_rate: float = 0.0, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6, data_format="channels_last")
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path_rate = drop_path_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return residual + drop_path(x, self.drop_path_rate, self.training)


class OursChronoConvNeXt(nn.Module):
    """ConvNeXt-Base (IN-22K->1K generic visual init) + Ink-Guided Multi-Scale Chrono-Pooling Head."""

    def __init__(
        self,
        depths: tuple[int, ...] = (3, 3, 27, 3),
        dims: tuple[int, ...] = (128, 256, 512, 1024),
        drop_path_rate: float = 0.25,
        head_drop: float = 0.25,
        stage3_proj_dim: int = 384,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.depths = depths
        self.dims = dims

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm2d(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtBlock(dim=dims[i], drop_path_rate=dp_rates[cur + j]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # Keep official final norm on Stage-4 GAP path
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)

        # ---- Custom Sketch-Specific Ink-Guided Multi-Scale Chrono-Pooling Head ----
        c3, c4 = dims[2], dims[3]
        self.ink4_norm = nn.LayerNorm(c4, eps=1e-6)
        self.diff_norm = nn.LayerNorm(c4, eps=1e-6)
        self.chrono_gate = nn.Sequential(
            nn.Linear(c4 * 2, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        # Mild warm-start bias so gate starts softly (~0.27) and learns true stroke-order reliance
        nn.init.zeros_(self.chrono_gate[2].weight)
        nn.init.constant_(self.chrono_gate[2].bias, -1.0)

        self.stage3_proj = nn.Sequential(
            nn.LayerNorm(c3, eps=1e-6),
            nn.Linear(c3, stage3_proj_dim),
            nn.GELU(),
            nn.LayerNorm(stage3_proj_dim, eps=1e-6),
        )

        fused_dim = c4 * 3 + stage3_proj_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim, eps=1e-6),
            nn.Dropout(head_drop),
            nn.Linear(fused_dim, num_classes),
        )

    def load_meta_pretrained(self, ckpt_path: Path) -> int:
        """Load official Meta ConvNeXt ImageNet-22K->1K checkpoint with strict backbone verification."""
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        backbone_sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        missing, extra = self.load_state_dict(backbone_sd, strict=False)
        assert not extra, f"Unexpected keys from pretrained ckpt: {extra[:10]}"
        expected_head_prefixes = ("ink4_norm.", "diff_norm.", "chrono_gate.", "stage3_proj.", "classifier.")
        bad_missing = [k for k in missing if not k.startswith(expected_head_prefixes)]
        assert not bad_missing, f"Missing backbone weights: {bad_missing[:10]}"
        assert len(backbone_sd) >= 340, f"Too few backbone tensors loaded: {len(backbone_sd)}"
        return len(backbone_sd)

    def get_param_groups(self, trunk_lr: float, head_lr: float, weight_decay: float = 0.05, layer_decay: float = 0.80) -> list[dict]:
        """Layer-wise LR decay for ConvNeXt-Base (12 logical depth groups) + high LR for custom head."""
        # Standard Meta ConvNeXt-Base 12-group depth mapping (depths 3,3,27,3 -> 12 groups of 3 blocks)
        num_layers = 12
        groups: dict[tuple[float, float], list[nn.Parameter]] = {}

        def _layer_id(name: str) -> int:
            if name.startswith("downsample_layers.0"):
                return 0
            if name.startswith("stages.0"):
                return 1
            if name.startswith("downsample_layers.1") or name.startswith("stages.1"):
                return 2
            if name.startswith("downsample_layers.2"):
                return 3
            if name.startswith("stages.2."):
                blk = int(name.split(".")[2])
                return 3 + blk // 3  # 0..26 -> 3..11
            if name.startswith("downsample_layers.3") or name.startswith("stages.3") or name.startswith("norm."):
                return 12
            return 13  # Custom Chrono-Pooling Head

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (p.ndim == 1) or name.endswith(".bias") or (".gamma" in name)
            wd = 0.0 if no_decay else weight_decay
            lid = _layer_id(name)
            if lid >= 13:
                lr = head_lr
            else:
                lr = trunk_lr * (layer_decay ** (num_layers - lid))
            key = (round(lr, 10), wd)
            groups.setdefault(key, []).append(p)

        return [{"params": ps, "lr": lr, "peak_lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    @staticmethod
    def _weighted_pool(feat: torch.Tensor, weight_map: torch.Tensor) -> torch.Tensor:
        """Spatial ink-weighted pooling: feat [B, C, H, W], weight_map [B, 1, H, W] -> [B, C]."""
        w = weight_map.flatten(2)  # (B, 1, HW)
        w = w / w.sum(dim=2, keepdim=True).clamp_min(1e-5)
        x = feat.flatten(2)  # (B, C, HW)
        return (x * w).sum(dim=2)

    def forward(
        self,
        img: torch.Tensor,
        ink_map: torch.Tensor,
        age_map: torch.Tensor,
        chrono_mode: str = "full",
    ) -> torch.Tensor:
        x = self.stages[0](self.downsample_layers[0](img))
        x = self.stages[1](self.downsample_layers[1](x))
        f3 = self.stages[2](self.downsample_layers[2](x))  # (B, 512, 14, 14)
        f4 = self.stages[3](self.downsample_layers[3](f3))  # (B, 1024, 7, 7)

        # Compute ink & stroke-order pooling maps in float32 for numerical stability
        f3_f = f3.float()
        f4_f = f4.float()
        m3 = F.adaptive_avg_pool2d(ink_map.float(), f3_f.shape[-2:])
        m4 = F.adaptive_avg_pool2d(ink_map.float(), f4_f.shape[-2:])
        a4 = F.adaptive_avg_pool2d(age_map.float(), f4_f.shape[-2:]).clamp_max(m4)

        if chrono_mode == "no_order":
            a4 = 0.5 * m4
        elif chrono_mode == "reverse_order":
            a4 = (m4 - a4).clamp_min(0.0)
        elif chrono_mode != "full":
            raise ValueError(f"Unknown chrono_mode: {chrono_mode}")

        f_gap = self.norm(f4_f.mean(dim=(2, 3)))
        f_ink4 = self.ink4_norm(self._weighted_pool(f4_f, m4))
        f_late = self._weighted_pool(f4_f, 0.08 * m4 + a4)
        f_early = self._weighted_pool(f4_f, 1.08 * m4 - a4)
        gate = torch.sigmoid(self.chrono_gate(torch.cat((f_gap, f_ink4), dim=1)))
        f_diff = gate * self.diff_norm(f_late - f_early)
        f_ink3 = self.stage3_proj(self._weighted_pool(f3_f, m3))

        fused = torch.cat((f_gap, f_ink4, f_diff, f_ink3), dim=1)
        return self.classifier(fused)
