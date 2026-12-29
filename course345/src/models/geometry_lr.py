"""Visible geometry and multinomial logistic regression. See docs/methods.md for definitions."""

import numpy as np

from ..data.dataset import Strokes
from ..data.transforms import CoordinateMode, normalize_prefix
from ..evaluation import PrefixClassifier

GRID = 5
FEATURE_NAMES = (
    "log_strokes", "log_points", "width", "height", "mean_x", "mean_y", "std_x", "std_y",
    "cov_xy", "first_x", "first_y", "last_x", "last_y", "ink_length", "longest_stroke",
    "straightness", "pen_up_distance", "absolute_turn", "signed_turn",
    *(f"{fn}_{order}" for fn in ("cos", "sin") for order in range(1, 5)),
    *(f"cell_{row}_{col}" for row in range(GRID) for col in range(GRID)),
)


def geometry_features(prefix: Strokes, *, mode: CoordinateMode = "prefix") -> np.ndarray:
    """Return a finite vector, excluding pen-up jumps from length and direction."""
    strokes = normalize_prefix(prefix, padding=0.0, mode=mode)
    points = np.concatenate(strokes).astype(np.float64)
    ends = np.cumsum([len(stroke) for stroke in strokes]) - 1
    starts = np.r_[0, ends[:-1] + 1]
    delta = np.diff(points, axis=0, append=points[-1:])
    lengths = np.hypot(*delta.T)
    pen_up = lengths[ends].sum()
    lengths[ends] = 0
    ink = lengths.sum()
    chords = np.hypot(*(points[ends] - points[starts]).T)
    longest = np.add.reduceat(lengths, starts).max()

    moving = np.flatnonzero(lengths)
    angles = np.arctan2(delta[moving, 1], delta[moving, 0])
    same_stroke = np.diff(np.searchsorted(ends, moving)) == 0
    turns = np.diff(angles)[same_stroke]
    turns = np.arctan2(np.sin(turns), np.cos(turns)) / np.pi
    harmonics = np.arange(1, 5)[:, None] * angles
    weights = lengths[moving] / ink if ink else lengths[moving]

    centered = points - points.mean(axis=0)
    cells = np.minimum((points * GRID).astype(int), GRID - 1)
    density = np.bincount(cells[:, 1] * GRID + cells[:, 0], minlength=GRID**2) / len(points)
    return np.array([
        np.log1p(len(strokes)), np.log1p(len(points)), *np.ptp(points, axis=0),
        *points.mean(axis=0), *points.std(axis=0), np.mean(centered[:, 0] * centered[:, 1]),
        *points[0], *points[-1], ink, longest, chords.sum() / ink if ink else 0.0,
        pen_up, np.abs(turns).sum(), turns.sum(),
        *(np.cos(harmonics) @ weights), *(np.sin(harmonics) @ weights), *density,
    ])


def _coordinate_mode(saved):
    # Original checkpoints predate this field and always used visible bounds.
    mode = str(saved.get("coordinate_mode", "prefix"))
    if mode not in ("prefix", "fixed"):
        raise ValueError("Unknown coordinate mode in geometry LR checkpoint")
    return mode


def geometry_preprocessing(checkpoint):
    if not checkpoint:
        raise ValueError("geometry_lr requires --checkpoint")
    with np.load(checkpoint, allow_pickle=False) as saved:
        return {
            "input": "geometry", "mode": _coordinate_mode(saved), "padding": 0.0,
            "features": list(FEATURE_NAMES), "standardization": "train_only",
        }


class GeometryLR(PrefixClassifier):
    def __init__(self, categories, checkpoint):
        super().__init__(categories)
        with np.load(checkpoint, allow_pickle=False) as saved:
            if tuple(saved["categories"]) != self.categories:
                raise ValueError("Geometry LR checkpoint does not follow categories.txt")
            if tuple(saved["features"]) != FEATURE_NAMES:
                raise ValueError("Geometry feature definitions do not match checkpoint")
            self.coordinate_mode = _coordinate_mode(saved)
            self.mean = saved["mean"]
            self.scale = saved["scale"]
            self.weight = saved["weight"]
            self.bias = saved["bias"]
        count, width = len(categories), len(FEATURE_NAMES)
        if (self.weight.shape != (count, width) or self.bias.shape != (count,)
                or self.mean.shape != (width,) or self.scale.shape != (width,)
                or np.any(self.scale <= 0)):
            raise ValueError("Invalid geometry LR checkpoint")

    def predict_proba(self, prefix):
        return self.predict_proba_batch([prefix])[0]

    def predict_proba_batch(self, prefixes):
        features = np.stack([geometry_features(prefix, mode=self.coordinate_mode) for prefix in prefixes])
        scores = ((features - self.mean) / self.scale) @ self.weight.T + self.bias
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        return scores / scores.sum(axis=1, keepdims=True)


def load_geometry_lr(categories, checkpoint, device, seed):
    if not checkpoint or device != "cpu":
        raise ValueError("geometry_lr requires --checkpoint and --device cpu")
    return GeometryLR(categories, checkpoint)
