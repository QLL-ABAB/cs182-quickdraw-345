import unittest

import numpy as np

from src.data.render import raster
from src.evaluation.classical import subset
from src.evaluation.confirm_policy import assign, log_probs, targets
from src.evaluation.confirmation import calibration, paired
from src.evaluation.frozen import views
from src.evaluation.mix_budget import bracket
from src.policies.replay import Stream


class ConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.z = dict(
            split=np.array([2, 2, 2]), b=np.array([0, 1, 4, 6]), y=np.array([1, 0, 1])
        )
        p = np.array([0.01, 0.2, 0.9, 0.95, 0.1, 0.9])
        self.s = Stream(self.z, np.stack([p, 1 - p], axis=-1), 2)

    def test_restricted_horizon(self):
        j, g = targets(self.s, 2)
        np.testing.assert_array_equal(j, [1, 2, 4])
        np.testing.assert_allclose(g, [0.5, 0, -1])
        _, g1 = targets(self.s, 1)
        np.testing.assert_array_equal(g1, [1, 0, -1])

    def test_first_and_only_visible_ink(self):
        d = [
            np.array([[1, 1], [10, 10]], np.float32),
            np.array([[1, 3], [13, 4]], np.float32),
        ]
        single = views(d[:1], np.random.default_rng(7))
        np.testing.assert_array_equal(single[0], single[2])
        for k in range(5):
            v = views(d, np.random.default_rng(k))
            np.testing.assert_array_equal(v[:2], raster(d))

    def test_mixture_when_scores_tie(self):
        self.s.value = np.zeros(6)
        q, r, lo, hi, w = bracket(self.s, "value", 1.25)
        self.assertLess(q, r)
        self.assertEqual((lo, hi, w), (1.0, 2.0, 0.25))

    def test_margin_entropy(self):
        for name in ["entropy", "margin"]:
            key = assign(self.s, name, {})
            threshold = self.s.match(key, 4 / 3)
            indices = self.s.stop(key, threshold)
            np.testing.assert_array_equal(indices, [0, 2, 4])

    def test_calibration(self):
        p = np.array([[0.9, 0.1], [0.3, 0.7]])
        logp = log_probs(p, 2)
        np.testing.assert_array_equal(logp.argmax(1), p.argmax(1))
        self.assertAlmostEqual(
            calibration(log_probs(p, 1), np.array([0, 1]))["ece"], 0.2
        )

    def test_stratification(self):
        np.testing.assert_allclose(
            paired(np.array([1, 1, -1, -1]), np.array([0, 0, 1, 1])), 0
        )
        z = dict(split=np.tile([0, 0, 1, 2], 15), y=np.repeat(np.arange(15), 4))
        a, b = subset(z, 1), subset(z, 2)
        self.assertTrue(set(a) <= set(b))
        self.assertTrue((z["split"][b] == 0).all())
        np.testing.assert_array_equal(np.bincount(z["y"][b]), np.full(15, 2))
