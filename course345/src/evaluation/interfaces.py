"""Model and policy boundaries for prefix-only inference."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..data.dataset import Strokes, build_label_map

Probabilities = NDArray[np.float64]


class PrefixClassifier(ABC):
    """Probability columns follow categories. Batch rows must be independent."""

    def __init__(self, categories: Sequence[str]):
        self.categories = tuple(build_label_map(categories))

    @abstractmethod
    def predict_proba(self, prefix: Strokes) -> ArrayLike:
        """Return one vector of shape (C,) in evaluation mode."""

    def predict_proba_batch(self, prefixes: Sequence[Strokes]) -> ArrayLike:
        """Override for native batched inference with output shape (B, C)."""
        return np.stack([self.predict_proba(prefix) for prefix in prefixes])


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """Visible strokes, current probabilities and earlier predictions for this drawing."""

    prefix: Strokes
    probabilities: Probabilities
    history: tuple[Probabilities, ...]

    @property
    def strokes_seen(self) -> int:
        return len(self.prefix)


StopPolicy = Callable[[PolicyInput], bool]


def predict_batch(model: PrefixClassifier, prefixes: Sequence[Strokes]) -> Probabilities:
    """Validate probabilities before exposing predictions to policies or metrics."""
    return validate_probabilities(model.predict_proba_batch(prefixes), len(prefixes), len(model.categories))


def validate_probabilities(scores: ArrayLike, rows: int, classes: int) -> Probabilities:
    values = np.asarray(scores, dtype=np.float64)
    expected = (rows, classes)
    if values.shape != expected:
        raise ValueError(f"Expected probabilities of shape {expected}, got {values.shape}")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Each probability vector must sum to one")
    return values
