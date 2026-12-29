"""Benchmark integration tests with a temporary course-format archive."""

import gzip
import io
import json
import sqlite3
import unittest
from collections import Counter
from contextlib import chdir, closing, redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scripts.run_benchmark import MODELS, make_policy, parse_args, resolve_options, run
from src.evaluation import PolicyInput, benchmark, evaluate
from src.evaluation.benchmark import decode_sample, read_json, select_samples
from src.evaluation.plots import fixed_points, plot_comparison
from src.models.dummy import RandomClassifier


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.names = tuple(f"class{index}" for index in range(6))
        self.archive = Path("data/raw/01-quickdraw-345.zip")
        self.index = Path("data/processed/split_ids.json")
        self.archive.parent.mkdir(parents=True)
        self.index.parent.mkdir()
        ids = []
        with ZipFile(self.archive, "w") as bundle:
            bundle.writestr("categories.txt", "\n".join(self.names))
            for label, name in enumerate(self.names):
                lines = []
                for index in range(301):
                    key = str(1000 * (label + 1) + index)
                    if index < 300:
                        ids.append(key)
                    strokes = [[[label, step], [index % 200, 12]] for step in range(1 + index % 7)]
                    lines.append(json.dumps(dict(key_id=key, word=name, drawing=strokes)))
                bundle.writestr(name + ".ndjson.gz", gzip.compress("\n".join(lines).encode()))
        payload = json.dumps({"val": ids}).encode()
        self.index.write_bytes(payload)
        self.enterContext(patch("src.data.split.SPLIT_SHA256", sha256(payload).hexdigest()))
        self.enterContext(patch("src.data.split.ARCHIVE_SHA256", sha256(self.archive.read_bytes()).hexdigest()))

    def sample(self, count, seed=42):
        return select_samples(self.archive, self.index, self.names, "val", count, seed)

    def launch(self, *args):
        return run(parse_args(["--no-plots", *map(str, args)]))

    def assert_same(self, first, second):
        for filename in ("metrics.json", "samples.json", "cases.json"):
            self.assertEqual(read_json(first / filename), read_json(second / filename))
        with np.load(first / "confusion.npz") as left, np.load(second / "confusion.npz") as right:
            self.assertEqual(left.files, right.files)
            for key in left.files:
                np.testing.assert_array_equal(left[key], right[key])

    def test_progress_refreshes_one_line_and_logs_each_batch(self):
        terminal = io.StringIO()
        with redirect_stdout(terminal), patch.object(terminal, "isatty", return_value=True):
            directory = self.launch("--batch-size", 4)
        lines = [line for line in terminal.getvalue().split("\n") if "\r" in line]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].count("\r"), 3)
        self.assertIn("100.0% 12/12", lines[0])
        log = (directory / "run.log").read_text(encoding="utf-8")
        self.assertEqual(log.count("drawings |"), 3)
        self.assertNotIn("\r", log)
        with redirect_stdout(io.StringIO()) as redirected:
            self.launch("--batch-size", 4)
        self.assertNotIn("\r", redirected.getvalue())
        self.assertEqual(redirected.getvalue().count("drawings |"), 1)

    def test_sampling_nested_balanced_and_frozen(self):
        debug, pilot, full = [self.sample(count) for count in (2, 30, 300)]
        self.assertEqual(list(debug), list(pilot)[:12])
        self.assertEqual(list(pilot), list(full)[:180])
        self.assertEqual(list(pilot), list(self.sample(30)))
        self.assertNotEqual(list(debug), list(self.sample(2, 43)))
        for count, samples in ((2, debug), (30, pilot), (300, full)):
            self.assertEqual(Counter(name for name, _ in samples.values()), dict.fromkeys(self.names, count))
            self.assertTrue(set(samples) <= set(read_json(self.index)["val"]))
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.launch("--split", "test")

    def test_wait_and_confidence_with_cached_predictions(self):
        source = self.launch("--policy", "wait", "--cache")
        results = read_json(source / "metrics.json")
        self.assertEqual(set(results), {"wait"})
        self.assertEqual(results["wait"]["stroke_saving_rate"], 0)
        replay = self.launch("--replay", source, "--policy", "confidence")
        config = read_json(replay / "config.json")
        self.assertEqual(set(read_json(replay / "metrics.json")), {"confidence"})
        self.assertEqual(config["options"]["threshold"], 0.8)
        self.assertEqual(config["confidence_operator"], ">")
        early = self.launch("--replay", source, "--policy", "confidence", "--threshold", 0)
        first = self.launch("--replay", source, "--policy", "fixed", "--budget", 1)
        self.assertEqual(read_json(early / "metrics.json")["confidence"],
                         read_json(first / "metrics.json")["fixed(1)"])

    def test_changed_archive_is_rejected_before_evaluation(self):
        with self.archive.open("ab") as output:
            output.write(b"modified")
        with self.assertRaisesRegex(ValueError, "ZIP checksum"):
            self.launch()
        self.assertFalse(Path("outputs").exists())

    def test_default_runs_only_confidence_and_stops_inference(self):
        prefix_lengths = []
        predict = RandomClassifier.predict_proba_batch

        def record(model, prefixes):
            prefix_lengths.extend(map(len, prefixes))
            return predict(model, prefixes)

        with patch.object(RandomClassifier, "predict_proba_batch", record):
            directory = self.launch("--threshold", 0)
        self.assertEqual(prefix_lengths, [1] * 12)
        self.assertEqual(set(read_json(directory / "metrics.json")), {"confidence"})
        with np.load(directory / "confusion.npz") as matrices:
            self.assertEqual(matrices.files, ["confidence"])
        self.assertNotIn("modes", read_json(directory / "config.json")["options"])

    def test_fixed_policy_requires_positive_explicit_budgets(self):
        for args in (("--policy", "fixed"), ("--policy", "fixed", "--budget", 0),
                     ("--policy", "wait", "--budgets", 1, 2)):
            with self.assertRaises(ValueError):
                self.launch(*args)
        directory = self.launch("--policy", "fixed", "--budgets", 1, 3, 15, 3)
        results = read_json(directory / "metrics.json")
        self.assertEqual(set(results), {"fixed(1)", "fixed(3)", "fixed(15)"})
        self.assertEqual(results["fixed(1)"]["average_strokes"], 1)
        self.assertEqual(results["fixed(15)"]["stroke_saving_rate"], 0)

    def test_legacy_saved_run_and_policy_only_replay(self):
        source = run({"modes": ["dynamic", "fixed", "full"], "budgets": [1], "cache": True, "plots": False})
        results = read_json(source / "metrics.json")
        self.assertEqual(set(results), {"full", "fixed:1", "dynamic:confidence"})
        self.assert_same(source, self.launch("--config", source / "config.json"))
        replay = self.launch("--replay", source, "--policy", "wait")
        self.assertEqual(read_json(replay / "metrics.json"), {"wait": results["full"]})

    def test_replay_infers_policy_from_legacy_single_mode(self):
        for mode, expected in (("full", "wait"), ("fixed", "fixed(3)")):
            source = run({"modes": [mode], "budgets": [3], "cache": True, "plots": False})
            replay = self.launch("--replay", source)
            original = read_json(source / "metrics.json")
            self.assertEqual(read_json(replay / "metrics.json"), {expected: next(iter(original.values()))})

    def test_old_cli_with_explicit_policy_only_runs_that_policy(self):
        with redirect_stderr(io.StringIO()) as warning:
            directory = self.launch("--modes", "full", "fixed", "dynamic", "--budgets", 1, 3,
                                    "--policy", "confidence")
        self.assertIn("only --policy confidence", warning.getvalue())
        self.assertEqual(set(read_json(directory / "metrics.json")), {"confidence"})

    def test_strict_threshold_and_old_saved_experiments(self):
        options = resolve_options(parse_args(["--policy", "confidence"]))
        current = make_policy(options)["confidence"]
        previous = make_policy(options, legacy=True)["confidence"]
        for maximum, expected in ((0.79, False), (0.8, False), (0.81, True)):
            state = PolicyInput((), np.array([maximum, 1 - maximum]), ())
            self.assertIs(current(state), expected)
            self.assertIs(previous(state), maximum >= 0.8)
        for invalid in ("-0.01", "1.01", "nan"):
            with self.assertRaisesRegex(ValueError, "Threshold"):
                self.launch("--threshold", invalid)

    def test_resume_after_partial_batch_and_reject_mismatch(self):
        original = benchmark.encode
        calls = 0

        def interrupt(value):
            nonlocal calls
            if isinstance(value, dict) and "confidence" in value:
                calls += 1
                if calls == 6:
                    raise KeyboardInterrupt
            return original(value)

        with patch.object(benchmark, "encode", interrupt), self.assertRaises(KeyboardInterrupt):
            self.launch("--cache", "--batch-size", 4)
        directory = next(Path("outputs/benchmarks").iterdir())
        with closing(sqlite3.connect(directory / "run.sqlite3")) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM drawings").fetchone()[0], 4)
        for args in (("--seed", 7), ("--model-seed", 12), ("--threshold", 0.7)):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.launch("--resume", directory, *args)
        self.launch("--resume", directory)
        reference = self.launch("--cache", "--batch-size", 7)
        self.assert_same(reference, directory)
        stored = read_json(directory / "samples.json")
        (directory / "samples.json").write_text(json.dumps(stored[::-1]))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.launch("--resume", directory)

    def test_weight_hash_and_cache_integrity(self):
        def factory(categories, checkpoint, device, seed):
            return RandomClassifier(categories, seed)

        weight = Path("demo.bin")
        weight.write_bytes(b"fixture")
        with patch.dict(MODELS, {"random": (factory, {})}):
            directory = self.launch("--checkpoint", weight, "--cache")
            weight.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.launch("--resume", directory)
            weight.write_bytes(b"fixture")
            with closing(sqlite3.connect(directory / "run.sqlite3")) as database, database:
                database.execute("UPDATE drawings SET probabilities=NULL WHERE position=0")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                self.launch("--replay", directory)

    def test_replay_preserves_checkpoint_path_from_another_machine(self):
        source = self.launch("--cache")
        config = read_json(source / "config.json")
        config["options"]["checkpoint"] = "checkpoints/original.bin"
        with patch("scripts.run_benchmark.read_json", return_value=config):
            options = resolve_options({"replay": str(source)}, None)
        self.assertEqual(options["checkpoint"], config["options"]["checkpoint"])

    def test_cache_replay_changes_policy_without_inference(self):
        source = self.launch("--cache", "--threshold", 0.32)
        online = self.launch("--cache", "--policy", "stability", "--patience", 2, "--batch_size", 1)
        with patch.object(RandomClassifier, "predict_proba_batch", side_effect=AssertionError):
            replay = self.launch("--replay", source, "--policy", "stability", "--batch-size", 5)
        self.assert_same(online, replay)
        config = read_json(source / "config.json")
        repeated = self.launch("--config", source / "config.json")
        self.assert_same(source, repeated)
        self.assertEqual(config, read_json(repeated / "config.json"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.launch("--replay", source, "--seed", 999)

    def test_plot_data_and_case_selection(self):
        directory = self.launch("--cache", "--policy", "fixed", "--budgets", 5, 1, 3)
        saved = read_json(directory / "metrics.json")
        samples = self.sample(2)
        sketches = [decode_sample(samples, key) for key in reversed(samples)]
        report = evaluate(RandomClassifier(self.names), sketches, budgets=[1, 3, 5], batch_size=1)
        self.assertEqual(fixed_points(saved), [
            (budget, stats.average_strokes, stats.top1_accuracy) for budget, stats in report.fixed.items()
        ])
        with np.load(directory / "confusion.npz") as matrices:
            for budget, stats in report.fixed.items():
                np.testing.assert_array_equal(matrices[f"fixed({budget})"], stats.confusion_matrix)
                self.assertEqual(saved[f"fixed({budget})"]["per_class_accuracy"], stats.per_class_accuracy)
        cases = read_json(directory / "cases.json")
        self.assertLessEqual(set(cases["corrected"]), set(cases["premature_error"]))
        self.assertEqual(len(cases["early_correct"] + cases["premature_error"]),
                         sum(sketch.num_strokes > 5 for sketch in sketches))
        with patch("src.evaluation.plots.save") as save:
            plot_comparison([directory, directory], directory)
            budget, cost = [call.args[0] for call in save.call_args_list]
            self.assertEqual(len(budget.axes[0].lines), 2)
            np.testing.assert_array_equal(budget.axes[0].lines[0].get_ydata(), list(report.accuracy_by_budget.values()))
            np.testing.assert_array_equal(cost.axes[0].lines[0].get_xdata(),
                                          [stats.average_strokes for stats in report.fixed.values()])
