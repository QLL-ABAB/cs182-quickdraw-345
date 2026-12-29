"""Convert visible strokes to normalized coordinates, grayscale images or deltas."""

from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .dataset import Strokes

CoordinateMode = Literal["prefix", "fixed"]


def extract_prefix(strokes: Sequence[np.ndarray], budget: int) -> Strokes:
    """Copy up to budget complete strokes without touching any later points."""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    return tuple(np.array(stroke, dtype=np.float32, copy=True) for stroke in strokes[:budget])


def iter_prefixes(
    strokes: Iterable[np.ndarray], max_budget: int | None = None
) -> Iterator[Strokes]:
    """Yield each visible prefix once. Prefixes share read-only copies of past strokes."""
    if max_budget is not None and (type(max_budget) is not int or max_budget < 1):
        raise ValueError("max_budget must be a positive integer or None")
    visible = []
    for stroke in islice(strokes, max_budget):
        copied = np.array(stroke, dtype=np.float32, copy=True)
        copied.setflags(write=False)
        visible.append(copied)
        yield tuple(visible)


def normalize_prefix(
    prefix: Sequence[np.ndarray],
    padding: float = 0.05,
    *,
    mode: CoordinateMode = "prefix",
) -> Strokes:
    """Fit visible bounds or the fixed [0, 255] canvas into a padded unit square."""
    if mode not in ("prefix", "fixed"):
        raise ValueError("mode must be 'prefix' or 'fixed'")
    if not 0 <= padding < 0.5:
        raise ValueError("padding must be in [0, 0.5)")
    if not len(prefix):
        raise ValueError("A prefix needs at least one visible stroke")

    strokes = tuple(np.asarray(stroke, dtype=np.float32) for stroke in prefix)
    for stroke in strokes:
        if stroke.ndim != 2 or stroke.shape[1] != 2 or not len(stroke):
            raise ValueError("Each stroke must be a non-empty (N, 2) array")
    points = np.concatenate(strokes)
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite")

    if mode == "fixed":
        if points.min() < 0 or points.max() > 255:
            raise ValueError("Fixed mode expects coordinates in [0, 255]")
        return tuple(stroke / 255.0 * (1 - 2 * padding) + padding for stroke in strokes)

    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) / 2
    extent = float((upper - lower).max())
    scale = (1 - 2 * padding) / extent if extent else 0.0
    return tuple((stroke - center) * scale + 0.5 for stroke in strokes)


def rasterize_prefix(
    prefix: Sequence[np.ndarray],
    size: int = 128,
    line_width: int = 2,
    padding: float = 0.05,
    *,
    mode: CoordinateMode = "prefix",
) -> NDArray[np.float32]:
    """Render separate strokes as white ink on a black (size, size) float image."""
    if type(size) is not int or size < 1 or type(line_width) is not int or line_width < 1:
        raise ValueError("size and line_width must be positive integers")
    strokes = normalize_prefix(prefix, padding, mode=mode)
    canvas = Image.new("L", (size, size))
    draw = ImageDraw.Draw(canvas)
    for stroke in strokes:
        pixels = np.rint(stroke * (size - 1)).astype(int)
        if np.all(pixels == pixels[0]):
            left, top = pixels[0].tolist()
            left -= line_width // 2
            top -= line_width // 2
            draw.rectangle((left, top, left + line_width - 1, top + line_width - 1), fill=255)
        else:
            draw.line([tuple(point) for point in pixels.tolist()], fill=255, width=line_width)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def prefix_to_sequence(
    prefix: Sequence[np.ndarray],
    padding: float = 0.05,
    *,
    mode: CoordinateMode = "prefix",
) -> NDArray[np.float32]:
    """Return (dx, dy, stroke_end) per point, including pen-up jumps, starting at zero."""
    strokes = normalize_prefix(prefix, padding, mode=mode)
    points = np.concatenate(strokes)
    sequence = np.zeros((len(points), 3), dtype=np.float32)
    sequence[1:, :2] = np.diff(points, axis=0)
    sequence[np.cumsum([len(stroke) for stroke in strokes]) - 1, 2] = 1.0
    return sequence
