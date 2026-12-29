"""Synthetic checks for scoring, stopping and the frozen evaluation protocol."""

import unittest
from dataclasses import fields
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from src.data.dataset import Sketch
from src.evaluation import PrefixClassifier, evaluate, evaluate_split
from src.policies.baselines import fixed, wait

CATEGORIES = ("a", "b", "c", "d", "e", "f")


def drawing(identifier, category, codes):
    strokes = tuple(np.array([[code, 0]], dtype=np.float32) for code in codes)
    return Sketch(identifier, category, strokes)


class MockClassifier(PrefixClassifier):
    def predict_proba(self, prefix):
        scores = np.arange(len(self.categories), 0, -1, dtype=float)
        scores[int(prefix[-1][0, 0])] += 10
        return scores / scores.sum()


class BatchClassifier(MockClassifier):
    def __init__(self):
        super().__init__(CATEGORIES)
        self.batch_sizes = []

    def predict_proba_batch(self, prefixes):
        self.batch_sizes.append(len(prefixes))
        return super().predict_proba_batch(prefixes)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.model = MockClassifier(CATEGORIES)
        self.samples = [
            drawing("short", "a", [0]),
            drawing("medium", "b", [0, 1, 1]),
            drawing("long", "f", [0] * 15 + [5]),
        ]

    def test_full_and_fixed_share_one_stream_but_not_a_cap(self):
        report = evaluate(self.model, iter(self.samples), budgets=[15, 2, 1, 16, 50, 2])
        self.assertEqual(report.drawing_ids, {"short", "medium", "long"})
        self.assertEqual(report.accuracy_by_budget, {1: 1 / 3, 2: 2 / 3, 15: 2 / 3, 16: 1, 50: 1})
        for stats in report.fixed.values():
            self.assertEqual(stats.sample_count, 3)
            np.testing.assert_array_equal(stats.confusion_matrix.sum(axis=1), [1, 1, 0, 0, 0, 1])
        self.assertEqual(report.tradeoff["fixed:15"], (19 / 3, 2 / 3))
        self.assertEqual(report.tradeoff["full"], (20 / 3, 1))
        self.assertEqual(report.fixed[50].average_strokes, 20 / 3)
        self.assertEqual(report.full.stroke_saving_rate, 0)

    def test_metrics_and_unfinished_denominator(self):
        report = evaluate(self.model, self.samples, full=False, budgets=[1, 2, 3, 16])
        self.assertIsNone(report.full)
        stats = report.fixed[2]
        self.assertEqual(stats.top5_accuracy, 2 / 3)
        self.assertEqual(stats.average_strokes, 5 / 3)
        self.assertEqual(stats.stroke_saving_rate, 0.75)
        self.assertEqual(stats.unfinished_count, 2)
        self.assertEqual(stats.unfinished_accuracy, 0.5)
        self.assertEqual(report.fixed[3].unfinished_count, 1)
        self.assertEqual(report.fixed[16].unfinished_count, 0)
        self.assertIsNone(report.fixed[16].unfinished_accuracy)
        self.assertEqual(stats.per_class_accuracy, dict(a=1, b=1, c=None, d=None, e=None, f=0))
        expected = np.zeros((6, 6), dtype=int)
        expected[0, 0] = expected[1, 1] = expected[5, 0] = 1
        np.testing.assert_array_equal(stats.confusion_matrix, expected)

    def test_top_five_boundary_ties_and_small_class_count(self):
        self.model.predict_proba = lambda prefix: [1 / 6] * 6
        samples = [drawing(name, name, [0]) for name in ("a", "e", "f")]
        stats = evaluate(self.model, samples).full
        self.assertEqual(stats.top1_accuracy, 1 / 3)
        self.assertEqual(stats.top5_accuracy, 2 / 3)
        small = evaluate(MockClassifier(["a", "b"]), [drawing("only", "b", [0])])
        self.assertEqual(small.full.top1_accuracy, 0)
        self.assertEqual(small.full.top5_accuracy, 1)

    def test_policy_isolation_history_and_forced_last_stroke(self):
        calls = []

        def decide(state):
            self.assertEqual(
                {field.name for field in fields(state)}, {"prefix", "probabilities", "history"}
            )
            for key in ("category", "label", "num_strokes", "drawing_id", "future", "is_last"):
                self.assertFalse(hasattr(state, key))
            self.assertEqual(len(state.history), state.strokes_seen - 1)
            for index, previous in enumerate(state.history, 1):
                np.testing.assert_array_equal(previous, self.model.predict_proba(state.prefix[:index]))
            self.assertFalse(state.probabilities.flags.writeable)
            self.assertEqual(len(state.probabilities.base), state.probabilities.nbytes)
            for stroke in state.prefix:
                self.assertFalse(stroke.flags.writeable)
                self.assertIsNone(stroke.base)
            calls.append(state.strokes_seen)
            return state.probabilities[1] > 0.4

        report = evaluate(self.model, self.samples, full=False, policies={"threshold": decide})
        self.assertEqual(calls, [1, 1, 1, 2, 2] + list(range(3, 17)))
        stats = report.dynamic["threshold"]
        self.assertEqual(stats.top1_accuracy, 1)
        self.assertEqual(stats.average_strokes, 19 / 3)
        self.assertEqual(stats.unfinished_count, 1)
        self.assertAlmostEqual(stats.stroke_saving_rate, 1 / 20)

    def test_identical_prefixes_hide_different_labels_and_suffixes(self):
        observed = []

        def stop(state):
            observed.append((state.prefix[0].tobytes(), state.probabilities.tobytes(), state.history))
            return True

        model = BatchClassifier()
        report = evaluate(model, self.samples, full=False, policies={"now": stop})
        self.assertEqual(len(set(observed)), 1)
        self.assertEqual(model.batch_sizes, [3])
        self.assertEqual(report.tradeoff["dynamic:now"], (1, 1 / 3))

    def test_sparse_budgets_after_all_policies_stop(self):
        model = BatchClassifier()
        report = evaluate(
            model, self.samples, full=False, budgets=[1, 3, 15], policies={"now": lambda state: True}
        )
        self.assertEqual(model.batch_sizes, [3, 2, 1])
        self.assertEqual(report.dynamic["now"].average_strokes, 1)
        self.assertEqual(report.fixed[3].average_strokes, 7 / 3)
        self.assertEqual(report.fixed[15].average_strokes, 19 / 3)
        self.assertEqual(report.fixed[15].top1_accuracy, 2 / 3)

    def test_scheduled_policies_share_only_requested_steps(self):
        model = BatchClassifier()
        report = evaluate(model, self.samples, full=False, policies={"wait": wait, "three": fixed(3)})
        self.assertEqual(model.batch_sizes, [3, 1])
        reference = evaluate(self.model, self.samples, budgets=[3])
        for name, expected in (("wait", reference.full), ("three", reference.fixed[3])):
            actual = report.dynamic[name]
            self.assertEqual(actual.average_strokes, expected.average_strokes)
            np.testing.assert_array_equal(actual.confusion_matrix, expected.confusion_matrix)

    def test_all_modes_share_predictions_and_are_reproducible(self):
        model = BatchClassifier()
        policies = {"now": lambda state: True, "wait": lambda state: False}
        options = dict(budgets=[1, 2, 15, 30], policies=policies)
        batched = evaluate(model, self.samples, batch_size=3, **options)
        single = evaluate(self.model, self.samples, batch_size=1, **options)
        self.assertEqual(sum(model.batch_sizes), 20)
        self.assertEqual(max(model.batch_sizes), 3)
        self.assertEqual(batched.tradeoff, single.tradeoff)
        self.assertEqual(batched.tradeoff["dynamic:wait"], batched.tradeoff["full"])
        self.assertEqual(batched.tradeoff["dynamic:now"], batched.tradeoff["fixed:1"])
        self.assertEqual(batched.dynamic["now"].top5_accuracy, 2 / 3)
        for budget, stats in batched.fixed.items():
            np.testing.assert_array_equal(stats.confusion_matrix, single.fixed[budget].confusion_matrix)

    def test_invalid_inputs(self):
        for options in (dict(budgets=[0]), dict(budgets=[-1]), dict(batch_size=0), dict(full=False)):
            with self.assertRaises(ValueError):
                evaluate(self.model, self.samples, **options)
        for samples in ([], self.samples * 2, [drawing("bad", "a", [])], [drawing("bad", "?", [1])]):
            with self.assertRaises(ValueError):
                evaluate(self.model, samples)
        with self.assertRaises(TypeError):
            evaluate(self.model, self.samples, policies={"bad": lambda state: "wait"})
        for scores in ([1], [0] * 6, [-1, 1, 1, 0, 0, 0], [np.nan] * 6):
            self.model.predict_proba = lambda prefix: scores
            with self.assertRaises(ValueError):
                evaluate(self.model, self.samples)

    def test_split_protocol_with_synthetic_ids(self):
        with self.assertRaises(ValueError):
            evaluate_split(self.model, split="train")
        with self.assertRaises(ValueError):
            evaluate_split(self.model, split="test")
        payload = b'{"train":["short"],"val":["medium"],"test":["long"]}'
        with (
            patch("src.data.split.Path.read_bytes", return_value=payload),
            patch("src.evaluation.evaluator.verify_archive"),
            patch("src.evaluation.evaluator.read_categories", return_value=CATEGORIES),
            patch("src.evaluation.evaluator.iter_sketches", return_value=self.samples),
        ):
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate_split(self.model)
            with patch("src.data.split.SPLIT_SHA256", sha256(payload).hexdigest()):
                validation = evaluate_split(self.model)
                self.assertEqual(validation.split, "val")
                self.assertEqual(validation.drawing_ids, {"medium"})
                final = evaluate_split(self.model, split="test", frozen=True)
                self.assertEqual(final.drawing_ids, {"long"})
                with self.assertRaisesRegex(ValueError, "categories"):
                    evaluate_split(MockClassifier(CATEGORIES[::-1]))
