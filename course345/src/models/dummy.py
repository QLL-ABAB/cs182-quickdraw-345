"""Reproducible chance baseline for checking the evaluation pipeline."""

from collections.abc import Sequence
from hashlib import blake2b

import numpy as np

from ..data.dataset import Strokes
from ..evaluation.interfaces import PrefixClassifier, Probabilities


class RandomClassifier(PrefixClassifier):
    """Draw symmetric Dirichlet probabilities keyed only by seed and visible strokes."""

    def __init__(self, categories: Sequence[str], seed: int = 42):
        super().__init__(categories)
        self.seed = seed

    def predict_proba(self, prefix: Strokes) -> Probabilities:
        return self.predict_proba_batch([prefix])[0]

    def predict_proba_batch(self, prefixes: Sequence[Strokes]) -> Probabilities:
        scores = np.empty((len(prefixes), len(self.categories)), dtype=np.float64)
        for prefix, row in zip(prefixes, scores):
            digest = blake2b(key=str(self.seed).encode("ascii"), digest_size=16)
            for stroke in prefix:
                digest.update(len(stroke).to_bytes(4, "little"))
                digest.update(stroke.astype("<f4", copy=False).tobytes())
            generator = np.random.default_rng(int.from_bytes(digest.digest(), "little"))
            generator.standard_exponential(out=row)
        scores /= scores.sum(axis=1, keepdims=True)
        return scores
