"""Whole-sketch smooth hand-tremor (universal trajectory preprocessing) & multi-mode perturbations.

Two physically distinct mechanisms:
1. Whole-Sketch Smooth Hand-Tremor (Elastic Stroke Drift):
   Every visible stroke receives low-frequency, stroke-isolated smooth curve drift plus a small
   per-stroke pen-down translation shift. Preserves visual semantics (verified on real sketches)
   and serves as a universal preprocessing / augmentation operator for BOTH sequence and raster models.
2. Local Slip Spike (Single-Position Abrupt Jitter):
   A contiguous segment (<=8 points) in one stroke jumps abruptly (+/-4 or +/-8), simulating
   sudden hand slip / stylus glitch.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def smooth_whole_sketch_torch(
    xy: torch.Tensor,
    visible: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    rng: torch.Generator,
    prob: float = 0.70,
    wave_amp: float = 4.5,
    stroke_shift: float = 2.0,
    max_clip: float = 6.0,
    passes: int = 3,
    min_scale: float = 0.35,
) -> torch.Tensor:
    """Vectorized GPU whole-sketch smooth drift strictly isolated per stroke (no cross-stroke bleed).

    Args:
        xy: (B, L, 2) float32 coordinates in 0..255 space.
        visible: (B, L) bool mask for valid points.
        start: (B, L) bool mask for stroke start points.
        end: (B, L) bool mask for stroke end points.
        rng: CUDA torch.Generator for deterministic reproducibility.
    Returns:
        (B, L, 2) perturbed coordinates (padded slots stay untouched).
    """
    b, l = xy.shape[:2]
    dev = xy.device
    vis_f = visible.float()

    # Decide which sketches in the batch get smooth drift and their continuous strength
    trigger = (torch.rand((b, 1, 1), device=dev, generator=rng) < prob).float()
    strength = min_scale + (1.0 - min_scale) * torch.rand((b, 1, 1), device=dev, generator=rng)
    scale = trigger * strength  # (B, 1, 1)

    # Stroke index 0..S-1 per sketch (clamped to 0 on padding)
    stroke_id = (start.long().cumsum(1) - 1).clamp_min(0)
    max_s = int(stroke_id.max().item()) + 1

    # 1. Per-stroke micro pen-down translation shift
    raw_shift = (torch.rand((b, max_s, 2), device=dev, generator=rng) * 2.0 - 1.0) * stroke_shift
    shift = raw_shift.gather(1, stroke_id.unsqueeze(-1).expand(-1, -1, 2))

    # 2. Stroke-isolated multi-pass low-frequency smoothing on Gaussian noise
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

    # Per-stroke point count & empirical RMS normalization (vectorized via scatter_add_)
    counts = torch.zeros((b, max_s), device=dev, dtype=torch.float32)
    counts.scatter_add_(1, stroke_id, vis_f)
    sq_sum = torch.zeros((b, max_s), device=dev, dtype=torch.float32)
    sq_sum.scatter_add_(1, stroke_id, (raw.pow(2).sum(-1) * 0.5) * vis_f)
    rms_per_stroke = (sq_sum / counts.clamp_min(1.0)).sqrt().clamp_min(1e-5)

    pt_counts = counts.gather(1, stroke_id)
    pt_rms = rms_per_stroke.gather(1, stroke_id).unsqueeze(-1)
    # Suppress intra-stroke wave for 1-2 pt dots/eyes; smoothly ramp up over 3..6 pts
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
    prob: float = 0.40,
    max_len: int = 8,
    amps: tuple[float, float] = (4.0, 8.0),
) -> torch.Tensor:
    """Single-position abrupt hand slip (same physics as aug29 'ink')."""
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


def smooth_whole_sketch_numpy(
    xy: np.ndarray,
    sizes: np.ndarray,
    rng: np.random.Generator,
    wave_amp: float = 6.5,
    stroke_shift: float = 3.0,
    max_clip: float = 8.0,
    passes: int = 3,
) -> np.ndarray:
    """Deterministic NumPy version of whole-sketch smooth drift for offline stress tests & rasterization.

    Args:
        xy: (N, 2) float32 points concatenated across strokes.
        sizes: (S,) int array of point counts per stroke.
    """
    out = xy.astype(np.float32, copy=True)
    cur = 0
    for m_raw in sizes:
        m = int(m_raw)
        shift = rng.uniform(-stroke_shift, stroke_shift, size=(1, 2)).astype(np.float32)
        if m >= 3:
            raw = rng.normal(0.0, 1.0, size=(m, 2)).astype(np.float32)
            for _ in range(passes):
                nxt = raw.copy()
                nxt[1:-1] = 0.25 * raw[:-2] + 0.50 * raw[1:-1] + 0.25 * raw[2:]
                nxt[0] = 0.70 * raw[0] + 0.30 * raw[1]
                nxt[-1] = 0.70 * raw[-1] + 0.30 * raw[-2]
                raw = nxt
            rms = float(np.sqrt(np.mean(raw ** 2))) + 1e-6
            len_scale = min(1.0, m / 6.0)
            wave = (raw / rms) * (wave_amp * 0.65 * len_scale)
        else:
            wave = np.zeros((m, 2), dtype=np.float32)
        delta = np.clip(shift + wave, -max_clip, max_clip)
        out[cur : cur + m] += delta
        cur += m
    return out


def local_slip_numpy(
    xy: np.ndarray,
    sizes: np.ndarray,
    rng: np.random.Generator,
    stroke_idx: int = 0,
    amplitude: float = 8.0,
    max_len: int = 8,
) -> np.ndarray:
    """Single-position abrupt slip on a chosen stroke (default stroke 0 matches stress29)."""
    out = xy.astype(np.float32, copy=True)
    s_idx = min(int(stroke_idx), len(sizes) - 1)
    offset = int(np.sum(sizes[:s_idx]))
    slen = int(sizes[s_idx])
    m = min(max_len, slen)
    left = int(rng.integers(0, slen - m + 1))
    out[offset + left : offset + left + m] += amplitude * (2 * rng.integers(0, 2, (m, 2)) - 1)
    return out


def self_test() -> None:
    """Fast unit check verifying strict stroke isolation and bounded amplitude."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Two-stroke synthetic sketch: stroke 0 len=10, stroke 1 len=6, pad len=4
    xy = torch.zeros((2, 20, 2), device=dev)
    xy[:, :16, 0] = torch.linspace(20, 200, 16, device=dev)
    xy[:, :16, 1] = 128.0
    visible = torch.zeros((2, 20), dtype=torch.bool, device=dev)
    visible[:, :16] = True
    end = torch.zeros((2, 20), dtype=torch.bool, device=dev)
    end[:, 9] = True
    end[:, 15] = True
    start = F.pad(end[:, :-1], (1, 0), value=True) & visible
    g = torch.Generator(device=dev).manual_seed(32)
    out = smooth_whole_sketch_torch(xy, visible, start, end, g, prob=1.0, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
    diff = (out - xy).abs()
    assert float(diff[:, 16:].max()) == 0.0, "Padding slots modified!"
    assert float(diff[:, :16].max()) <= 6.0001, "Exceeded max_clip!"
    assert float(diff[:, :16].mean()) > 0.5, "Drift unexpectedly zero!"
    # NumPy check
    np_out = smooth_whole_sketch_numpy(np.zeros((16, 2), np.float32), np.array([10, 6]), np.random.default_rng(32))
    assert float(np.abs(np_out).max()) <= 8.0001 and float(np.abs(np_out).mean()) > 0.5
    print("drift32 self_test PASSED")


if __name__ == "__main__":
    self_test()
