"""Independent checks for the 345-class study. Run with unittest from the repo root."""
import gzip
import json
import os
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from src.data.dataset import read_categories
from src.data.split import read_split_ids, verify_archive
from src.evaluation.metrics import MetricAccumulator

if not find_spec("cv2"):
    raise unittest.SkipTest("study tests require OpenCV")

from study import policy, prepare
from study.render import jitter, raster


@unittest.skipUnless(os.getenv("AUDIT345_DATA") == "1", "set AUDIT345_DATA=1 to scan the course ZIP")
class ArchiveAudit(unittest.TestCase):
    """Check identifiers, quotas and grouping without running test prediction."""

    def test_all_drawings(self):
        verify_archive(prepare.archive)
        names = read_categories(prepare.archive)
        self.assertEqual(len(names), 345)
        parts = read_split_ids()
        quotas = {"train": 1400, "val": 300, "test": 300}
        self.assertEqual({s: len(rows) for s, rows in parts.items()},
                         {s: 345 * n for s, n in quotas.items()})
        remaining = {k: s for s, rows in parts.items() for k in rows}
        self.assertEqual(len(remaining), 690000)
        groups = {}
        duplicates = Counter()
        folds = Counter()
        prefixes = Counter()
        with ZipFile(prepare.archive) as bundle:
            for name in names:
                counts = Counter()
                rows = gzip.decompress(bundle.read(name + ".ndjson.gz")).splitlines()
                self.assertEqual(len(rows), 2000)
                for row in rows:
                    item = json.loads(row)
                    self.assertEqual(item["word"], name)
                    self.assertIs(item["recognized"], True)
                    key = str(item["key_id"])
                    self.assertEqual(str(int(key)), key)
                    split = remaining.pop(key)
                    counts[split] += 1
                    d = item["drawing"]
                    self.assertTrue(d)
                    token = sha256(json.dumps(d, separators=(",", ":")).encode()).digest()
                    if token in groups:
                        self.assertEqual(groups[token], split)
                        duplicates[token] += 1
                    groups[token] = split
                    if split == "train":
                        folds[int.from_bytes(token[:8], "big") % 3] += 1
                    if split != "test":
                        prefixes[split] += len(d)
                self.assertEqual(counts, quotas)
        self.assertFalse(remaining)
        self.assertEqual((len(duplicates), sum(duplicates.values()) + len(duplicates)), (27, 97))
        self.assertEqual(prefixes, {"train": 2393367, "val": 513035})
        self.assertEqual(sum(folds.values()), 483000)
        self.assertEqual(set(folds), {0, 1, 2})
        print("Train-only fold support", dict(sorted(folds.items())))


class PrefixAudit(unittest.TestCase):
    def test_order_color_without_extra_ink(self):
        a = np.array([[20., 20.], [20., 40.]], dtype=np.float32)
        b = np.array([[60., 50.], [60., 10.]], dtype=np.float32)
        one = raster([a])
        np.testing.assert_array_equal(one[0], one[1])
        fwd = raster([a, b])
        rev = raster([b, a])
        self.assertEqual(fwd.shape, (2, 32, 32))
        self.assertEqual(fwd.dtype, np.uint8)
        np.testing.assert_array_equal(fwd[0], rev[0])
        self.assertFalse(np.array_equal(fwd[1], rev[1]))

    def test_cache_builder_isolates_future(self):
        # Intercept the actual production builder. Only the second stroke changes.
        a = [[1, 4, 5], [0, 2, 9]]
        def build(b):
            records = [{"word": "probe", "recognized": True, "key_id": str(i),
                        "drawing": [a, b] if i == 0 else [a]} for i in range(2000)]
            index = {str(i): ("train" if i < 1400 else "val" if i < 1700 else "test")
                     for i in range(2000)}
            raw = gzip.compress(b"\n".join(json.dumps(v).encode() for v in records))
            with (
                TemporaryDirectory() as tmp,
                patch.object(prepare, "ZipFile") as z,
                patch.object(prepare, "lookup", index, create=True),
                patch.object(prepare, "root", Path(tmp)),
            ):
                for part in ('train','val'):
                    (Path(tmp)/part).mkdir()
                z.return_value.__enter__.return_value.read.return_value = raw
                prepare.prepare((0, "probe", "fit"))
                seen = {p.parent.name:np.load(p) for p in Path(tmp).glob('*/000.npy')}
            self.assertEqual(set(seen), {"train", "val"})
            self.assertEqual((len(seen["train"]), len(seen["val"])), (1401, 300))
            return seen["train"][:2].copy()

        left = build([[2, 3], [1, 4]])
        right = build([[255, 200], [0, 240]])
        np.testing.assert_array_equal(left[0], right[0])
        self.assertFalse(np.array_equal(left[1], right[1]))

    def test_augmented_points_budget_and_no_mutation(self):
        d = [np.arange(24, dtype=np.float32).reshape(12, 2), np.zeros((3, 2), np.float32)]
        before = [s.copy() for s in d]
        for seed in range(10):
            altered = jitter(d, np.random.default_rng(seed), 4)
            changed = [i for i in range(2) if not np.array_equal(d[i], altered[i])]
            self.assertEqual(len(changed), 1)
            j = changed[0]
            delta = np.abs(altered[j] - d[j])
            at = np.flatnonzero(delta.any(axis=1))
            self.assertEqual(len(at), min(8, len(d[j])))
            np.testing.assert_array_equal(np.diff(at), 1)
            np.testing.assert_array_equal(delta[at], 4)
            for a, b in zip(d, before):
                np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(find_spec("torch"), "requires CPU or GPU torch")
    def test_stable_ties_and_calibration_summaries(self):
        import torch
        from study.infer import summarize
        p = torch.tensor([[.25, .05, .25, .15, .25, .05], [.2, .1, .4, .05, .05, .2]])
        out = summarize(p, 2)
        np.testing.assert_array_equal(out["top"], [[0, 2, 4, 3, 1], [2, 0, 5, 1, 3]])
        np.testing.assert_allclose(out["margin"], [0, .2])
        np.testing.assert_allclose(out["conf"], [.25, .4])
        np.testing.assert_allclose(out["nll"], -np.log(p.numpy()[:, 2]))
        np.testing.assert_allclose(out["brier"], ((p.numpy() - np.eye(6)[2]) ** 2).sum(1), atol=1e-6)
        np.testing.assert_allclose(out["entropy"], -(p.numpy() * np.log(p.numpy())).sum(1), atol=1e-6)


def stream_from_probs(probs, labels):
    """Exercise actual stream initialization without creating a disk cache."""
    n = np.array(list(map(len, probs)), dtype=np.int32)
    meta = np.arange(len(n)), n, np.array(labels), np.r_[0, n.cumsum()]
    p = np.vstack(probs)
    ranks = np.argsort(-p, axis=1, kind="stable")
    v = np.take_along_axis(p, ranks, 1)
    buf = BytesIO()
    np.savez(buf, top=ranks[:, :5], conf=v[:, 0], margin=v[:, 0] - v[:, 1],
             entropy=-(p * np.log(p)).sum(1))
    buf.seek(0)
    with (
        patch.object(policy, "meta", return_value=meta),
        patch.object(policy.np, "load", return_value=np.load(buf)),
    ):
        stream = policy.Stream("val", "synthetic")
    stream.value = .5 - stream.conf
    return stream


class ReplayAudit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7401)
        lengths = [1, 2, 1, 4, 17, 5, 6, 3, 12, 7]
        self.p = [rng.dirichlet(np.ones(7), size=n) for n in lengths]
        self.labels = rng.integers(7, size=len(lengths))
        self.s = stream_from_probs(self.p, self.labels)

    def test_per_drawing_replay_matches_team_metrics(self):
        qs = dict(fixed=None, confidence=.41, stable=.31, margin=.16,
                  entropy=1.54, value=.09, hard=.41)
        self.assertEqual(set(qs), set(policy.METHODS))
        for method, q in qs.items():
            for k in ([1, 2, 3, 15, "full"] if method == "fixed" else [1, 3, 5]):
                with self.subTest(method=method, k=k):
                    team = MetricAccumulator(tuple(map(str, range(7))))
                    expected = []
                    for p, y in zip(self.p, self.labels):
                        prev = None
                        for j, row in enumerate(p, 1):
                            order = np.argsort(-row, kind="stable")
                            score = row[order[0]]
                            if method == "fixed":
                                stop = j == k
                            elif method == "confidence":
                                stop = score >= q
                            elif method == "stable":
                                stop = score >= q and order[0] == prev
                            elif method == "margin":
                                stop = score - row[order[1]] >= q
                            elif method == "entropy":
                                stop = -row @ np.log(row) <= q
                            elif method == "value":
                                stop = .5 - score <= q
                            else:
                                stop = score >= q or j >= k
                            if stop or j == len(p):
                                team.record(y, order[:5], j, len(p))
                                expected.append(j)
                                break
                            prev = order[0]
                    result = team.finish(len(self.labels))
                    idx = self.s.stop(method, k, q)
                    np.testing.assert_array_equal(self.s.t[idx], expected)
                    out = self.s.measure(idx)
                    self.assertEqual(out["acc"], result.top1_accuracy)
                    self.assertEqual(out["top5"], result.top5_accuracy)
                    self.assertEqual(out["mean"], result.average_strokes)
                    self.assertEqual(out["saving"], result.stroke_saving_rate)
                    self.assertEqual(out["earlyAcc"], result.unfinished_accuracy)
                    self.assertEqual(out["unfinished"], result.unfinished_count)

    def test_features_invariant_to_label_history_and_future(self):
        # The incoming drawing is extended and the preceding drawing replaced.
        p = self.p
        short = stream_from_probs([p[1], p[4][:4]], [0, 0])
        long = stream_from_probs([p[7], p[4]], [1, 5])
        np.testing.assert_array_equal(short.features()[2:], long.features()[3:7])
        self.assertFalse(short.same[2])
        self.assertFalse(long.same[3])

    def test_stable_can_exceed_target_and_hard_must_not(self):
        # Changing winners on the first two strokes prohibit a stable stop at t=2.
        part = np.array([[.9, .1], [.1, .9], [.1, .9]])
        s = stream_from_probs([part, part[:1]], [1, 1])
        stable = s.stop("stable", 2, s.match("stable", 2))
        np.testing.assert_array_equal(s.t[stable], [3, 1])
        self.assertGreater(s.measure(stable)["mean"], s.measure(s.fixed(2))["mean"])
        np.testing.assert_array_equal(s.t[s.stop("hard", 2, .95)], [2, 1])

    def test_perturbation_replay_and_denominators(self):
        from study import robust
        for method in ("confidence", "stable"):
            at = self.s.stop(method, 3, .4)
            table = robust.replay(np.vstack(self.p), np.r_[0, self.s.n.cumsum()],
                                  self.labels, method, .4)
            np.testing.assert_array_equal(table[:, 0], self.s.t[at])
            np.testing.assert_array_equal(table[:, 1], self.s.pred[at])
        # Four drawings, three initially correct, two correct and exposed,
        # one correct and exposed early enough for an earlier wrong answer.
        base = np.array([[4, 0], [3, 0], [2, 0], [2, 1]])
        new = np.array([[2, 1], [3, 1], [2, 0], [1, 1]])
        out = robust.summarize(new, base, np.zeros(4, int), np.array([1, 2, 2, 0]))
        self.assertEqual(out["exposed_n"], 3)
        self.assertEqual(out["early_wrong"], 1 / 3)
        self.assertEqual(out["exposed_early_wrong"], 1 / 2)
        self.assertEqual(out["potentially_earlier_wrong"], 1)
        self.assertEqual(out["delta_acc"], -.5)
        self.assertEqual(out["delta_avg"], -.75)

    def test_match_uses_cost_not_labels(self):
        other = stream_from_probs(self.p, (self.labels + 1) % 7)
        for m in ["confidence", "stable", "margin", "entropy", "value"]:
            q = self.s.match(m, 3)
            self.assertEqual(q, other.match(m, 3))
            target = self.s.t[self.s.fixed(3)].sum()
            def error(threshold):
                return abs(self.s.t[self.s.stop(m, 3, threshold)].sum() - target)
            bounds = {"value": (-1., 1.), "entropy": (0., 6.)}.get(m, (0., 1.))
            self.assertLessEqual(error(q), min(error(t) for t in np.linspace(*bounds, 201)))

    @unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
    def test_next_step_target_excludes_last_and_cross_drawing_pairs(self):
        with (
            patch.object(policy, "Stream", return_value=self.s) as init,
            patch("sklearn.ensemble.HistGradientBoostingRegressor") as factory,
        ):
            policy.train_value()
        init.assert_called_once_with("train", "oof")
        x, y = factory.return_value.fit.call_args.args
        independent = np.concatenate([
            np.diff((part.argmax(1) == label).astype(int))
            for part, label in zip(self.p, self.labels)
        ])
        np.testing.assert_array_equal(y, independent)
        np.testing.assert_array_equal(x[:, 0], np.concatenate([np.arange(1, len(v)) for v in self.p]))


class OutputAudit(unittest.TestCase):
    def test_interval_is_paired_at_drawing_level(self):
        from study.results import interval
        # Two drawings after averaging differences within each original drawing.
        ds = np.array([[1, -1], [1, 0], [1, 1]], dtype=float)
        out = interval(ds.mean(0))
        self.assertEqual(out["delta"], .5)
        self.assertAlmostEqual(out["lo"], .5 - .5 * 1.95996398454)
        self.assertAlmostEqual(out["hi"], .5 + .5 * 1.95996398454)

    @unittest.skipUnless(os.getenv("AUDIT345_RESULTS") == "1", "set AUDIT345_RESULTS=1 after frozen evaluation")
    def test_tables_against_paired_decisions(self):
        root = prepare.root
        frozen = json.loads((root / "frozen.json").read_text(encoding="utf-8"))
        table = json.loads((root / "results.json").read_text(encoding="utf-8"))
        self.assertEqual((len(table["names"]), table["n"]), (345, 103500))
        self.assertEqual(len(table["policies"]), len(frozen["val"]))
        expected_ids = set(read_split_ids()["test"])
        for tag in policy.TAGS:
            with np.load(root / f"decisions_{tag}.npz") as z:
                self.assertEqual(set(map(str, z["ids"])), expected_ids)
                n, y = z["n"], z["y"]
                np.testing.assert_array_equal(np.bincount(y), np.full(345, 300))
                self.assertEqual(n.sum(), table["prefixes"])
                self.assertAlmostEqual(n.mean(), table["fullMean"])
                for row in table["policies"]:
                    if row["tag"] != tag:
                        continue
                    method, k = row["method"], row["k"]
                    self.assertEqual(row["threshold"], frozen["thresholds"][tag][str(k)][method])
                    t, pred = z[method + str(k)]
                    self.assertTrue(np.all((t >= 1) & (t <= n)))
                    if method == "fixed":
                        np.testing.assert_array_equal(t, np.minimum(k, n))
                    elif method == "hard":
                        self.assertTrue(np.all(t <= k))
                    elif method == "stable":
                        self.assertTrue(np.all(t >= np.minimum(n, 2)))
                    hit, early = pred == y, t < n
                    self.assertEqual(int(hit.sum()), row["correct"])
                    self.assertEqual(int(early.sum()), row["unfinished"])
                    self.assertAlmostEqual(row["acc"], hit.mean())
                    self.assertAlmostEqual(row["mean"], t.mean())
                    self.assertAlmostEqual(row["saving"], 1. - t.sum() / n.sum())
                    self.assertGreaterEqual(row["top5"], row["acc"])
                    if early.any():
                        self.assertAlmostEqual(row["earlyAcc"], hit[early].mean())
                    else:
                        self.assertIsNone(row["earlyAcc"])
        with np.load(root / "confusion.npz") as z:
            for row in table["curves"]["gray"]:
                mat = z[str(row["k"])]
                np.testing.assert_array_equal(mat.sum(1), np.full(345, 300))
                self.assertEqual(int(mat.trace()), row["correct"])
        for row in table["paired"]:
            self.assertAlmostEqual(row["delta"], np.mean(row["bySeed"]))
            self.assertAlmostEqual(row["delta"], (row["hi"] + row["lo"]) / 2.)


if __name__ == "__main__":
    unittest.main()
