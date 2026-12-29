"""Stateless stopping decisions using only the current PolicyInput."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..evaluation import PolicyInput, StopPolicy

DEFAULT_THRESHOLD = 0.8
DEFAULT_PATIENCE = 2


def wait(state: PolicyInput) -> bool:
    """Leave the final decision to the evaluator at the end of the drawing."""
    return False


@dataclass(frozen=True, slots=True)
class FixedBudget:
    """A callable policy whose decision step is known before inference."""

    budget: int

    def __post_init__(self):
        if type(self.budget) is not int or self.budget < 1:
            raise ValueError("Stroke budget must be a positive integer")

    def __call__(self, state: PolicyInput) -> bool:
        return state.strokes_seen >= self.budget


def fixed(budget: int) -> FixedBudget:
    """Stop at the requested stroke count, subject to the forced final decision."""
    return FixedBudget(budget)


def confidence(threshold: float = DEFAULT_THRESHOLD, *, inclusive: bool = False) -> StopPolicy:
    """Use a strict threshold by default. Inclusive comparison reproduces older runs."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")

    def stop(state: PolicyInput) -> bool:
        maximum = float(state.probabilities.max())
        return maximum >= threshold if inclusive else maximum > threshold

    return stop


def stability(patience: int = DEFAULT_PATIENCE) -> StopPolicy:
    """Stop after consecutive matching top-1 predictions."""
    if type(patience) is not int or patience < 1:
        raise ValueError("Patience must be a positive integer")

    def stop(state: PolicyInput) -> bool:
        if state.strokes_seen < patience:
            return False
        current = int(state.probabilities.argmax())
        return all(int(state.history[-back].argmax()) == current for back in range(1, patience))

    return stop
