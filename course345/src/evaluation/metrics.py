"""Streaming classification and stroke-cost statistics for a shared cohort."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Metrics:
    """Rates are fractions. Confusion rows are true classes, columns are predictions."""

    sample_count: int
    top1_accuracy: float
    top5_accuracy: float
    per_class_accuracy: dict[str, float | None]
    confusion_matrix: NDArray[np.int64]
    average_strokes: float
    stroke_saving_rate: float
    unfinished_count: int
    unfinished_accuracy: float | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """All modes share the same IDs and the same ordered probability columns."""

    categories: tuple[str, ...]
    drawing_ids: frozenset[str]
    full: Metrics | None
    fixed: dict[int, Metrics]
    dynamic: dict[str, Metrics]
    split: str | None = None

    @property
    def accuracy_by_budget(self) -> dict[int, float]:
        return {budget: stats.top1_accuracy for budget, stats in self.fixed.items()}

    @property
    def tradeoff(self) -> dict[str, tuple[float, float]]:
        """Return (average actual strokes, top-1 accuracy) for every operating point."""
        points = {"full": self.full} if self.full is not None else {}
        points.update({f"fixed:{budget}": stats for budget, stats in self.fixed.items()})
        points.update({f"dynamic:{name}": stats for name, stats in self.dynamic.items()})
        return {
            name: (stats.average_strokes, stats.top1_accuracy)
            for name, stats in points.items()
        }


class MetricAccumulator:
    """Count one final prediction per drawing, without storing its prefix scores."""

    def __init__(self, categories: tuple[str, ...]):
        self.categories = categories
        self.matrix = np.zeros((len(categories), len(categories)), dtype=np.int64)
        self.top5_hits = 0
        self.used = 0
        self.available = 0
        self.unfinished_count = 0
        self.unfinished_hits = 0

    def record(self, target: int, top5: NDArray[np.intp], used: int, total: int) -> None:
        self.matrix[target, top5[0]] += 1
        self.top5_hits += int(target in top5)
        self.used += used
        self.available += total
        if used < total:
            self.unfinished_count += 1
            self.unfinished_hits += int(target == top5[0])

    def finish(self, sample_count: int) -> Metrics:
        support = self.matrix.sum(axis=1)
        if support.sum() != sample_count:
            raise RuntimeError("Every evaluation mode must score every drawing exactly once")
        per_class = {
            name: int(self.matrix[index, index]) / int(count) if count else None
            for index, (name, count) in enumerate(zip(self.categories, support))
        }
        self.matrix.setflags(write=False)
        return Metrics(
            sample_count=sample_count,
            top1_accuracy=int(self.matrix.trace()) / sample_count,
            top5_accuracy=self.top5_hits / sample_count,
            per_class_accuracy=per_class,
            confusion_matrix=self.matrix,
            average_strokes=self.used / sample_count,
            stroke_saving_rate=1 - self.used / self.available,
            unfinished_count=self.unfinished_count,
            unfinished_accuracy=(
                self.unfinished_hits / self.unfinished_count if self.unfinished_count else None
            ),
        )
