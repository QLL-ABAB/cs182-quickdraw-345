"""Synthetic checks for visible geometry, train-only selection and saved inference."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.train_geometry_lr import main, parse_args, sample_train
from src.data.dataset import Sketch
from src.data.transforms import extract_prefix
from src.evaluation.interfaces import predict_batch
from src.models.geometry_lr import FEATURE_NAMES, geometry_features, geometry_preprocessing, load_geometry_lr


class GeometryTests(unittest.TestCase):
    def test_training_config_and_cli_overrides_reach_checkpoint(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "model.npz"
        config = folder / "train.toml"
        config.write_text('C = 0.5\nsolver = "newton-cg"\ncoordinate_mode = "fixed"\nthreads = 1\n',
                          encoding="utf-8")
        categories = ("dog", "cat", "house")
        strokes = [(np.array([[0, 0], [x, 100]]),) for x in (20, 80, 180)]
        samples = [Sketch(str(i), name, strokes[i]) for i, name in enumerate(categories)]
        with (patch("scripts.train_geometry_lr.split.verify_archive"),
              patch("scripts.train_geometry_lr.split.read_split_ids", return_value={"train": ["0", "1", "2"]}),
              patch("scripts.train_geometry_lr.read_categories", return_value=categories),
              patch("scripts.train_geometry_lr.iter_sketches", return_value=samples), redirect_stdout(io.StringIO())):
            main(["--config", str(config), "--checkpoint", str(path), "--samples-per-class", "1",
                  "--C", "0.25", "--max-iter", "60", "--tol", "1e-5", "--seed", "7"])
        with np.load(path) as saved:
            expected = dict(C=0.25, solver="newton-cg", threads=1, max_iter=60, tol=1e-5,
                            seed=7, coordinate_mode="fixed", samples_per_class=1)
            for key, value in expected.items():
                self.assertEqual(saved[key].item(), value)
            features = [geometry_features(s, mode="fixed") for s in strokes]
            np.testing.assert_allclose(saved["mean"], np.mean(features, axis=0))
        scores = load_geometry_lr(categories, path, "cpu", 42).predict_proba_batch(strokes)
        np.testing.assert_allclose(scores.sum(axis=1), 1)

    def test_invalid_training_settings_rejected_before_data_read(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        config = folder / "train.toml"
        for setting in ("max_iters = 3", "C = nan", "threads = 0", 'solver = "invalid"', "tol = -1"):
            config.write_text(setting, encoding="utf-8")
            with self.subTest(setting=setting), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--config", str(config), "--checkpoint", str(folder / "model.npz")])

    def test_fixed_canvas_keeps_location_and_scale_without_suffix(self):
        strokes = (np.array([[51, 102], [102, 102]]), np.array([[255, 0]]))
        visible = extract_prefix(strokes, 1)
        features = geometry_features(visible, mode="fixed")
        values = dict(zip(FEATURE_NAMES, features))
        self.assertAlmostEqual(values["first_x"], 0.2)
        self.assertAlmostEqual(values["first_y"], 0.4)
        self.assertAlmostEqual(values["ink_length"], 0.2)
        self.assertAlmostEqual(geometry_features(visible)[FEATURE_NAMES.index("ink_length")], 1)
        np.testing.assert_array_equal(features, geometry_features(strokes[:1], mode="fixed"))
        np.testing.assert_array_equal(visible[0], strokes[0])

    def test_boundaries_suffix_and_degenerate_strokes(self):
        strokes = (np.array([[0, 0], [2, 0]]), np.array([[2, 2], [2, 0]]))
        visible = extract_prefix(strokes, 2)
        features = geometry_features(visible)
        self.assertEqual(features.shape, (52,))
        values = dict(zip(FEATURE_NAMES, features))
        self.assertEqual(values["ink_length"], 2)
        self.assertEqual(values["pen_up_distance"], 1)
        self.assertEqual(values["absolute_turn"], 0)
        self.assertEqual(features[-25:].sum(), 1)
        extended = (*strokes, np.array([[255, 255]]))
        np.testing.assert_array_equal(features, geometry_features(extract_prefix(extended, 2)))
        np.testing.assert_array_equal(visible, strokes)
        point = geometry_features((np.array([[3, 3], [3, 3]]), np.array([[3, 3]])))
        self.assertTrue(np.isfinite(point).all())
        self.assertEqual(point[FEATURE_NAMES.index("straightness")], 0)

    def test_training_membership_and_order(self):
        samples = [Sketch(f"{name}{index}", name, (np.zeros((1, 2)),))
                   for name in ("cat", "dog") for index in range(6)]
        allowed = {sample.drawing_id for sample in samples if not sample.drawing_id.endswith("0")}
        first = list(sample_train(samples, allowed, 3, 42))
        reordered = samples[:6][::-1] + samples[6:][::-1]
        self.assertEqual(first, list(sample_train(reordered, allowed, 3, 42)))
        self.assertEqual([sample.category for sample in first], ["cat"] * 3 + ["dog"] * 3)
        selected = {sample.drawing_id for sample in first}
        self.assertTrue(selected <= allowed)
        self.assertEqual(len(selected), 6)

    def test_checkpoint_scaling_and_category_order(self):
        categories = ("dog", "cat", "house")
        path = Path(self.enterContext(TemporaryDirectory())) / "model.npz"
        width = len(FEATURE_NAMES)
        weight = np.zeros((3, width))
        weight[1, FEATURE_NAMES.index("ink_length")] = 2
        np.savez(path, features=FEATURE_NAMES, categories=categories, weight=weight,
                 bias=np.zeros(3), mean=np.ones(width), scale=np.full(width, 2.0))
        model = load_geometry_lr(categories, path, "cpu", 42)
        self.assertEqual(geometry_preprocessing(path)["mode"], "prefix")
        line = (np.array([[0, 0], [2, 0]]),)
        point = (np.array([[0, 0]]),)
        scores = predict_batch(model, [line, point])
        np.testing.assert_allclose(scores[0], [1 / 3] * 3)
        np.testing.assert_allclose(scores[1], model.predict_proba(point))
        self.assertAlmostEqual(scores[1, 1] / scores[1, 0], np.exp(-1))
        with self.assertRaisesRegex(ValueError, "categories"):
            load_geometry_lr(categories[::-1], path, "cpu", 42)

        with np.load(path) as saved:
            parameters = dict(saved)
        np.savez(path, coordinate_mode="fixed", **parameters)
        self.assertEqual(geometry_preprocessing(path)["mode"], "fixed")
        fixed = load_geometry_lr(categories, path, "cpu", 42)
        proba = fixed.predict_proba(line)
        self.assertAlmostEqual(proba[1] / proba[0], np.exp(2 / 255 - 1))
        np.savez(path, coordinate_mode="invalid", **parameters)
        with self.assertRaisesRegex(ValueError, "coordinate mode"):
            load_geometry_lr(categories, path, "cpu", 42)
