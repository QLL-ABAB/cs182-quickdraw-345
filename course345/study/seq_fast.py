"""Coordinate-only Quick Draw baselines. Requires PyTorch 2.x.

Pass a padded (B, L, 3) tensor of [x, y, is_stroke_end] and integer point
counts (B,), 1 <= length <= L. Both must be on the model's device.
Counts refer to the visible drawing only. Re-run on each new prefix:
the bounding box and the attention context change with the visible points.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def point_features(x, length):
    """Return 12 features per point and a Boolean mask (True = visible)."""
    idx = torch.arange(x.size(1), device=x.device)
    keep = idx[None, :] < length[:, None]
    mask = keep[..., None]
    x = x.float().masked_fill(~mask, 0)
    xy = x[..., :2]
    low = xy.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    high = xy.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)
    scale = (high - low).amax(-1, keepdim=True).clamp_min(1)
    xy = (2 * xy - low - high) / scale

    # An inter-stroke jump and a line segment are different observations.
    end = x[..., 2:]
    start = F.pad(end[:, :-1], (0, 0, 1, 0), value=1.0).masked_fill(~mask, 0)
    delta = F.pad(xy[:, 1:] - xy[:, :-1], (0, 0, 1, 0))
    line = delta * (1 - start)
    distance = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
    direction = line / distance.clamp_min(1e-6)
    order = start.cumsum(1) / start.sum(1, keepdim=True)
    features = torch.cat((xy, line, delta * start, direction, distance,
                          start, end, order), dim=-1)
    return features.masked_fill(~mask, 0), keep


class AttentionBlock(nn.Module):
    """Four attention heads. Only visible keys can contribute to any output."""
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(0.1))
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width),
                                 nn.GELU(), nn.Linear(3 * width, width), nn.Dropout(0.1))

    def forward(self, x, keep):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 4, c // 4).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(x)


class PointClassifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in ('gru', 'transformer'):
            raise ValueError(f'Unknown sequence model: {name}')
        self.name = name
        width = 192 if name == 'gru' else 128
        self.embed = nn.Sequential(nn.Linear(12, width), nn.LayerNorm(width), nn.GELU())
        if name == 'gru':
            self.rnn = nn.GRU(width, width, num_layers=2, dropout=0.1, batch_first=True)
        else:
            inv = torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
            self.register_buffer('inv', inv)
            self.blocks = nn.ModuleList(AttentionBlock(width) for _ in range(4))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.LayerNorm(3 * width), nn.Dropout(0.15),
                                  nn.Linear(3 * width, 345))

    def forward(self, x, length):
        features, keep = point_features(x, length)
        h = self.embed(features)
        if self.name == 'gru':
            # One-way GRU: padded steps cannot change any visible hidden state.
            # Keep cuDNN recurrent inputs and weights in the same dtype under AMP.
            with torch.autocast(device_type=x.device.type, enabled=False):
                h, _ = self.rnn(h.to(self.rnn.weight_ih_l0.dtype))
        else:
            phase = torch.arange(h.size(1), device=h.device)[:, None] * self.inv
            pos = torch.cat((phase.sin(), phase.cos()), dim=-1)
            h = h + pos.to(h.dtype)
            for block in self.blocks:
                h = block(h, keep)
        h = self.norm(h)
        mask = keep[..., None]
        mean = h.masked_fill(~mask, 0).sum(1, dtype=torch.float32) / length[:, None]
        peak = h.masked_fill(~mask, -torch.inf).amax(1)
        last = h[torch.arange(h.size(0), device=h.device), length - 1]
        return self.head(torch.cat((last, mean.to(h.dtype), peak), dim=-1))


def build_seq(name):
    """Build 'gru' or 'transformer'; forward returns (B, 345) raw logits."""
    return PointClassifier(name)
