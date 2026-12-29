"""One-pass evaluation with per-drawing stopping and shared batch inference."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import Literal

import numpy as np

from ..data.dataset import Sketch, Strokes, build_label_map, iter_sketches, read_categories
from ..data.split import ARCHIVE_PATH, SPLIT_PATH, read_split_ids, verify_archive
from ..data.transforms import extract_prefix, iter_prefixes
from ..policies.baselines import FixedBudget, fixed, wait
from .interfaces import PolicyInput, PrefixClassifier, Probabilities, StopPolicy, predict_batch
from .metrics import EvaluationReport, MetricAccumulator


class _Drawing:
    """Private scoring state. Only a PolicyInput may cross the policy boundary."""

    def __init__(
        self,
        sketch: Sketch,
        policies: Mapping[str, StopPolicy],
        trace_all: bool,
    ):
        self.drawing_id = sketch.drawing_id
        self.strokes = sketch.strokes
        self.scheduled = defaultdict(list)
        self.pending = {}
        for name, policy in policies.items():
            if policy is wait:
                self.scheduled[sketch.num_strokes].append(name)
            elif isinstance(policy, FixedBudget):
                self.scheduled[min(policy.budget, sketch.num_strokes)].append(name)
            else:
                self.pending[name] = policy
        self.trace_all = trace_all
        self.decisions = {}
        self.predictions = {}
        self.prefixes = iter_prefixes(self.strokes)
        self.history: list[Probabilities] = []

    def next_prefix(self) -> Strokes:
        if self.pending or self.trace_all:
            return next(self.prefixes)
        return extract_prefix(self.strokes, min(self.scheduled))

    def score(
        self,
        prefix: Strokes,
        probabilities: Probabilities,
    ) -> None:
        used = len(prefix)
        total = len(self.strokes)
        top5 = np.argsort(-probabilities, kind="stable")[:5]
        for name in self.scheduled.pop(used, ()):
            self.decisions[name] = (used, top5)
        if self.trace_all:
            self.predictions[used] = probabilities.copy()
            self.trace_all = used < total

        if self.pending:
            current = np.frombuffer(probabilities.tobytes(), dtype=np.float64)
            state = PolicyInput(prefix, current, tuple(self.history))
            for name, policy in tuple(self.pending.items()):
                stop = policy(state)
                if not isinstance(stop, (bool, np.bool_)):
                    raise TypeError("A policy must return a boolean stop decision")
                if stop or used == total:
                    self.decisions[name] = (used, top5)
                    del self.pending[name]
            if self.pending:
                self.history.append(current)
            else:
                self.history.clear()


def score_batch(
    model: PrefixClassifier | None,
    batch: list[Sketch],
    *,
    full: bool,
    budgets: tuple[int, ...],
    policies: Mapping[str, StopPolicy],
    trace_ids: set[str] | None = None,
    cached: Mapping[str, Probabilities] | None = None,
) -> list[_Drawing]:
    """Score a batch once, optionally tracing all steps or replaying validated rows."""
    points = {f"dynamic:{name}": policy for name, policy in policies.items()}
    points.update({f"fixed:{budget}": fixed(budget) for budget in budgets})
    if full:
        points["full"] = wait
    drawings = [
        _Drawing(sketch, points, bool(trace_ids and sketch.drawing_id in trace_ids))
        for sketch in batch
    ]
    active = drawings
    while active:
        prefixes = [drawing.next_prefix() for drawing in active]
        if cached is None:
            if model is None:
                raise ValueError("Missing classifier or cached probabilities")
            predictions = predict_batch(model, prefixes)
        else:
            predictions = [
                cached[drawing.drawing_id][len(prefix) - 1]
                for drawing, prefix in zip(active, prefixes)
            ]
        for drawing, prefix, scores in zip(active, prefixes, predictions):
            drawing.score(prefix, scores)
        active = [item for item in active if item.pending or item.scheduled or item.trace_all]
    return drawings


def evaluate(
    model: PrefixClassifier,
    sketches: Iterable[Sketch],
    *,
    full: bool = True,
    budgets: Iterable[int] = (),
    policies: Mapping[str, StopPolicy] | None = None,
    batch_size: int = 128,
) -> EvaluationReport:
    """Score all requested modes on one stream. Disable full for early-only evaluation."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    budgets = tuple(budgets)
    if any(type(budget) is not int or budget < 1 for budget in budgets):
        raise ValueError("Stroke budgets must be positive integers")
    policies = dict(policies or {})
    if not (full or budgets or policies):
        raise ValueError("Select at least one evaluation mode")

    labels = build_label_map(model.categories)
    categories = tuple(labels)
    complete = MetricAccumulator(categories) if full else None
    fixed = {budget: MetricAccumulator(categories) for budget in sorted(set(budgets))}
    dynamic = {name: MetricAccumulator(categories) for name in policies}
    accumulators = {f"fixed:{budget}": stats for budget, stats in fixed.items()}
    accumulators.update({f"dynamic:{name}": stats for name, stats in dynamic.items()})
    if complete is not None:
        accumulators["full"] = complete
    seen = set()
    stream = iter(sketches)
    while batch := list(islice(stream, batch_size)):
        for sketch in batch:
            if sketch.drawing_id in seen:
                raise ValueError(f"Duplicate drawing ID: {sketch.drawing_id}")
            if sketch.category not in labels or not sketch.strokes:
                raise ValueError(f"Unknown category or empty drawing: {sketch.drawing_id}")
            seen.add(sketch.drawing_id)
        drawings = score_batch(model, batch, full=full, budgets=tuple(fixed), policies=policies)
        for sketch, drawing in zip(batch, drawings):
            for name, (used, top5) in drawing.decisions.items():
                accumulators[name].record(labels[sketch.category], top5, used, sketch.num_strokes)

    if not seen:
        raise ValueError("Cannot evaluate an empty cohort")
    return EvaluationReport(
        categories=categories,
        drawing_ids=frozenset(seen),
        full=complete.finish(len(seen)) if complete is not None else None,
        fixed={budget: stats.finish(len(seen)) for budget, stats in fixed.items()},
        dynamic={name: stats.finish(len(seen)) for name, stats in dynamic.items()},
    )


def validate_eval_split(split: str, frozen: bool) -> None:
    if split not in ("val", "test"):
        raise ValueError("Evaluation requires the validation or test split")
    if split == "test" and frozen is not True:
        raise ValueError("Freeze experiment settings explicitly with --frozen before test use")


def evaluate_split(
    model: PrefixClassifier,
    *,
    split: Literal["val", "test"] = "val",
    frozen: bool = False,
    data_dir: str | Path = "data",
    **options,
) -> EvaluationReport:
    """Apply the shared course split. Test requires explicit confirmation of a frozen setup."""
    validate_eval_split(split, frozen)
    root = Path(data_dir)
    archive = root / ARCHIVE_PATH
    selected = set(read_split_ids(root / SPLIT_PATH)[split])
    verify_archive(archive)
    if tuple(model.categories) != read_categories(archive):
        raise ValueError("Model probability columns must follow categories.txt")
    samples = (sketch for sketch in iter_sketches(archive) if sketch.drawing_id in selected)
    report = evaluate(model, samples, **options)
    if report.drawing_ids != selected:
        raise ValueError("Archive does not cover the requested split IDs")
    return replace(report, split=split)
