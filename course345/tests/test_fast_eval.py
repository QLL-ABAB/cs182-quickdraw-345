"""Tests for visible-only stroke manipulation and fixed/online replay."""
import unittest
import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from study.fast_eval import Replay, reverse_strokes


@unittest.skipIf(torch is None, "requires torch")
class OnlineTests(unittest.TestCase):
    def test_reverse_visible(self):
        x = torch.tensor([[[0, 3, 0], [5, 1, 1], [7, 1, 1], [9, 1, 0], [4, 3, 1]],
                          [[2, 2, 1], [3, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]])
        n = torch.tensor([5, 2])
        out = reverse_strokes(x, n)
        self.assertEqual(out[:, :, 0].tolist(), [[9, 4, 7, 0, 5], [3, 2, 0, 0, 0]])
        self.assertTrue(reverse_strokes(out, n).equal(x))

    def test_final_and_first_hit(self):
        p = np.array([[.9,.08],[.8,.07],[.6,.3],[.12,.1],[.45,.3],[.51,.45],[.94,.02]])
        r = Replay(np.array([3,1,3]),np.array([0,1,1]),np.zeros((7,5),int),p)
        self.assertEqual(r.fixed(2).tolist(), [1,3,5])
        self.assertEqual(r.stop('confidence',.7).tolist(), [0,3,6])
        self.assertEqual(r.stop('margin',.6).tolist(), [0,3,6])
        self.assertEqual(r.fixed('full').tolist(), [2,3,6])
        self.assertAlmostEqual(r.measure(r.fixed(2))['mean'], 5/3)
        self.assertEqual(r.stop('confidence',r.fit('confidence',2)).sum(),r.fixed(2).sum())
