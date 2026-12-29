from pathlib import Path

import cv2
import numpy as np

SIDE = 48


def sketch(data, i):
    p = data["p"]
    return [data["xy"][p[j] : p[j + 1]] for j in range(*data["b"][i : i + 2])]


def raster(d):
    a = np.concatenate(d)
    lo = a.min(0)
    hi = a.max(0)
    a = np.rint(
        (
            (a - (lo + hi) * 0.5) * ((SIDE - 7) / max(float((hi - lo).max()), 1))
            + (SIDE - 1) * 0.5
        )
        * 16
    ).astype(np.int32)
    im = np.zeros((2, SIDE, SIDE), np.uint8)
    pos = 0
    for j, s in enumerate(d):
        line = a[pos : pos + len(s)]
        pos += len(s)
        if len(line) == 1:
            line = np.repeat(line, 2, axis=0)
        for channel, color in zip(im, (255, round(255 * (j + 1) / len(d)))):
            cv2.polylines(channel, [line], False, color, 1, cv2.LINE_AA, 4)
    return im


def jitter(d, rng, eps=6):
    z = [s.copy() for s in d]
    s = z[rng.integers(len(z))]
    size = min(len(s), 8)
    k = rng.integers(len(s) - size + 1)
    s[k : k + size] += rng.choice([-eps, eps], (size, 2))
    return z


def cache(root, data, augment=False):
    path = Path(root) / ("aug.npy" if augment else "ink.npy")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        x = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.uint8, shape=(int(data["b"][-1]), 2, SIDE, SIDE)
        )
        rng = np.random.default_rng(102)
        for i, start in enumerate(data["b"][:-1]):
            if augment and data["split"][i] != 0:
                continue
            d = sketch(data, i)
            for t in range(len(d)):
                visible = d[: t + 1]
                x[start + t] = raster(jitter(visible, rng) if augment else visible)
        del x
        tmp.replace(path)
    return np.load(path, mmap_mode="c")
