"""Unified evaluation protocol for Quick, Draw!

Use evaluate_split for the shared 70/15/15 ID split (seed 42, exact duplicate
trajectories grouped). Use validation for model, hyperparameter and policy
selection. Only request test with frozen=True after freezing all choices.
Use evaluate directly for synthetic tests or explicitly supplied cohorts.

Models must return independent probability rows in manifest class order.
Policies are stateless functions of PolicyInput. True stops with the current
top prediction, False waits. The evaluator forces a decision on the last stroke.
Full uses every stroke even beyond 15. Fixed uses min(budget, drawing length).
Ties use ascending class index. Top-5 uses min(5, number of classes).
Savings equal 1 - sum(used) / sum(available). Unfinished accuracy conditions
on used < available. Empty subsets and absent classes have accuracy None.
"""

from .evaluator import evaluate, evaluate_split
from .interfaces import PolicyInput, PrefixClassifier, StopPolicy
from .metrics import EvaluationReport, Metrics

__all__ = [
    "EvaluationReport",
    "Metrics",
    "PolicyInput",
    "PrefixClassifier",
    "StopPolicy",
    "evaluate",
    "evaluate_split",
]
