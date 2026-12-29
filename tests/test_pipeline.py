import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.prepare import records
from src.data.render import raster
from src.evaluation.perturb import choose, edit, positions, replay
from src.policies.replay import Stream


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.z = dict(
            y=np.array([0, 1, 1]),
            split=np.array([1, 1, 1]),
            b=np.array([0, 1, 4, 6]),
            p=np.arange(7) * 10,
        )
        p = np.array([0.9, 0.8, 0.45, 0.06, 0.2, 0.8])
        self.p = np.column_stack([p, 1 - p])
        self.s = Stream(self.z, self.p, 1)

    def test_terminal_and_resets(self):
        s = self.s
        for method, q, expected in [
            ("stable", 0.6, [1, 3, 2]),
            ("confidence", 0.75, [1, 1, 1]),
            ("fixed", 2, [1, 2, 2]),
            ("confidence", 1, [1, 3, 2]),
        ]:
            np.testing.assert_equal(s.t[s.stop(method, q)], expected)
        self.assertFalse(s.stable[s.start].any())
        self.assertTrue(s.stable[3])
        for method in ("stable", "confidence"):
            j = s.stop(method, 0.75)
            for i, (a, b) in enumerate(zip(s.start, s.end)):
                t, p, _, _ = replay(s.p[None, a : b + 1], method, 0.75)
                self.assertEqual(t[0], s.t[j[i]])
                self.assertEqual(p[0], s.pred[j[i]])

    def test_prefix(self):
        x = self.p.copy()
        x[3] = [1, 0]
        s = Stream(self.z, x, 1)
        np.testing.assert_allclose(s.features()[:3], self.s.features()[:3])
        np.testing.assert_equal(
            s.stop("confidence", 0.75), self.s.stop("confidence", 0.75)
        )
        d = [np.arange(20, dtype="f").reshape(-1, 2), np.array([[5, 2]], dtype="f")]
        changed = edit(d, 11, 1, 1, 8, 0)
        np.testing.assert_equal(raster(d[:1]), raster(changed[:1]))
        self.assertGreater(raster(d[1:]).max(), 0)

    def test_budget(self):
        d = [np.arange(20, dtype="f").reshape(-1, 2)] * 2
        for k in range(12):
            x = edit(d, 5, 0, 8, 4, k)
            delta = np.abs(np.concatenate(x) - np.concatenate(d))
            self.assertEqual(delta.max(), 4)
            self.assertEqual((delta.max(1) > 0).sum(), 8)
            self.assertFalse(delta[10:].any())
        pos, m = positions(self.s, self.z)
        self.assertTrue((pos < self.s.n[:, None]).all())
        self.assertTrue((m == 8).all())
        winner = choose(
            np.array([3, 2, 1]), np.array([1, 1, 0]), np.array([0, 0.1, 0.9]), 0, 3
        )
        self.assertEqual(winner, 1)

    def test_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "course.jsonl"
            row = dict(drawing_id=1, label="a", strokes=[[[1, 2], [3, 4], [5, 6]]])
            path.write_text(json.dumps(row) + "\n")
            a = list(records(root, "points"))[0][2][0]
            row.update(strokes=[[[1, 3, 5], [2, 4, 6]]])
            path.write_text(json.dumps(row) + "\n")
            np.testing.assert_equal(a, list(records(root, "axes"))[0][2][0])
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                list(records(root, "axes"))
