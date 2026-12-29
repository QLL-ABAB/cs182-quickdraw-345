"""Quick, Draw! classifiers for two-channel visible rasters, trained from scratch.

Input: floating [B,2,side,side], ink plus ink or stroke-order intensity.
Output: 345 unnormalized class scores. All four use only PyTorch 2.x.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _conv(cin, cout, kernel=3, stride=1, act=True):
    modules = [
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if act:
        modules.append(nn.ReLU(inplace=True))
    return nn.Sequential(*modules)


def _head(width):
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(width, 345))


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.path = nn.Sequential(
            _conv(cin, cout, stride=stride), _conv(cout, cout, act=False)
        )
        self.skip = (_conv(cin, cout, 1, stride, act=False)
                     if cin != cout or stride != 1 else nn.Identity())

    def forward(self, x):
        return F.relu(self.path(x) + self.skip(x))


def _resnet18(stride):
    # No initial max-pool: preserve the fine contours of sparse sketches.
    layers = [_conv(2, 64, 3, stride)]
    cin = 64
    for cout in (64, 128, 256, 512):
        layers.extend([_Residual(cin, cout, 2 if cin != cout else 1),
                       _Residual(cout, cout, 1)])
        cin = cout
    return nn.Sequential(*layers, _head(cin))


def _preact(cin, cout, kernel):
    return nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
                         nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False))


class _DenseLayer(nn.Module):
    def __init__(self, cin, growth):
        super().__init__()
        self.path = nn.Sequential(_preact(cin, 4 * growth, 1),
                                  _preact(4 * growth, growth, 3))

    def forward(self, x):
        return torch.cat((x, self.path(x)), dim=1)


def _densenet(stride):
    # Compact DenseNet-BC, 22 bottlenecks, growth=32, transition compression=0.5.
    layers = [_conv(2, 64, 3, stride)]
    cin = 64
    for i, depth in enumerate((4, 6, 8, 4)):
        if i:
            layers.extend([_preact(cin, cin // 2, 1), nn.AvgPool2d(2)])
            cin //= 2
        for _ in range(depth):
            layers.append(_DenseLayer(cin, 32))
            cin += 32
    return nn.Sequential(*layers, nn.BatchNorm2d(cin), nn.ReLU(), _head(cin))


class _LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _NextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width * 4),
            nn.GELU(), nn.Linear(width * 4, width)
        )
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        z = self.mlp(self.dw(x).permute(0, 2, 3, 1))
        return x + (z * self.scale.to(z.dtype)).permute(0, 3, 1, 2)


def _convnext(stride):
    # Reduced-width ConvNeXt, not the standard ImageNet ConvNeXt-Tiny.
    patch = 2 * stride
    layers = [nn.Conv2d(2, 64, patch, stride=patch), _LayerNorm2d(64)]
    cin = 64
    for cout, depth in zip((64, 128, 256, 384), (2, 2, 4, 2)):
        if cin != cout:
            layers.extend([_LayerNorm2d(cin), nn.Conv2d(cin, cout, 2, stride=2)])
        layers.extend(_NextBlock(cout) for _ in range(depth))
        cin = cout
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
                         nn.LayerNorm(cin), nn.Linear(cin, 345))


class _AttentionBlock(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        batch, count, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, count, 3, 3, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(z.transpose(1, 2).reshape(batch, count, width))
        return x + self.mlp(x)


class _RasterViT(nn.Module):
    """Small raster ViT with a convolutional stem and mean token pooling."""
    def __init__(self, side, stride):
        super().__init__()
        self.stem = nn.Sequential(_conv(2, 48, stride=stride), _conv(48, 96, stride=2),
                                  _conv(96, 192, stride=2, act=False))
        self.pos = nn.Parameter(torch.randn(1, (side // (stride * 4)) ** 2, 192) * 0.02)
        self.blocks = nn.Sequential(*(_AttentionBlock() for _ in range(6)))
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 345))

    def forward(self, x):
        tokens = self.stem(x).flatten(2).transpose(1, 2)
        z = self.blocks(tokens + self.pos.to(tokens.dtype))
        return self.head(z.mean(dim=1))


def build_image(name, side=64):
    """Construct a raster classifier. Use the same side at train and evaluation."""
    if side < 32 or side % 8:
        raise ValueError("side must be at least 32 and divisible by 8")
    stride = 2 if side >= 64 else 1
    if name == "resnet18":
        return _resnet18(stride)
    if name == "densenet":
        return _densenet(stride)
    if name == "convnext":
        return _convnext(stride)
    if name == "vit":
        return _RasterViT(side, stride)
    raise ValueError(f"unknown raster architecture: {name}")
