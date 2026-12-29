"""Check split reproducibility and prefix isolation without the course dataset."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.data.dataset import Sketch
from src.data.split import prepare_split, split_sketches
from src.data.transforms import extract_prefix, iter_prefixes, prefix_to_sequence, rasterize_prefix


class DataTests(unittest.TestCase):
    def test_duplicate_groups_and_reverse_order(self):
        samples = [
            Sketch(f"{name}{number}", name, (np.array([[number, 0]], dtype=np.float32),))
            for name in ("cat", "house") for number in range(20)
        ]
        groups = split_sketches(samples, group_duplicates=True)
        self.assertEqual(groups, split_sketches(reversed(samples), group_duplicates=True))
        self.assertEqual([len(ids) for ids in groups.values()], [28, 6, 6])
        self.assertEqual(set().union(*groups.values()), {sample.drawing_id for sample in samples})
        for ids in groups.values():
            for number in range(20):
                self.assertEqual(f"cat{number}" in ids, f"house{number}" in ids)

    def test_prepare_checks_inputs_and_preserves_existing_index(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        archive = root / "raw" / "01-quickdraw-345.zip"
        archive.parent.mkdir()
        archive.write_bytes(b"fixture")
        target = root / "processed" / "split_ids.json"
        samples = [Sketch("one", "cat", (np.zeros((1, 2), dtype=np.float32),))]
        expected = {"train": ["one"], "val": [], "test": []}
        payload = json.dumps(expected, separators=(",", ":")).encode()
        with self.assertRaisesRegex(ValueError, "ZIP checksum"):
            prepare_split(root)
        with (
            patch("src.data.split.ARCHIVE_SHA256", sha256(b"fixture").hexdigest()),
            patch("src.data.split.iter_sketches", return_value=samples) as reader,
        ):
            with self.assertRaisesRegex(ValueError, "Split checksum"):
                prepare_split(root)
            self.assertFalse(target.exists())
            with patch("src.data.split.SPLIT_SHA256", sha256(payload).hexdigest()):
                self.assertEqual(prepare_split(root), expected)
                reader.reset_mock()
                self.assertEqual(prepare_split(root), expected)
                reader.assert_not_called()
                target.write_bytes(b"edited")
                with self.assertRaisesRegex(ValueError, "Split checksum"):
                    prepare_split(root)
                self.assertEqual(target.read_bytes(), b"edited")

    def test_prefix_transforms_ignore_suffix_and_preserve_inputs(self):
        strokes = (
            np.array([[2, 4], [10, 8]], dtype=np.float32),
            np.array([[24, 12]], dtype=np.float32),
            np.array([[255, 255]], dtype=np.float32),
        )
        original = tuple(stroke.copy() for stroke in strokes)
        visible = extract_prefix(strokes, 2)
        changed = (*strokes[:2], np.zeros_like(strokes[-1]))
        streamed = list(iter_prefixes(changed, max_budget=2))[-1]
        for mode in ("prefix", "fixed"):
            for transform in (prefix_to_sequence, rasterize_prefix):
                np.testing.assert_array_equal(transform(visible, mode=mode), transform(streamed, mode=mode))
        sequence = prefix_to_sequence(visible, mode="fixed", padding=0)
        np.testing.assert_array_equal(sequence[:, 2], [0, 1, 1])
        np.testing.assert_allclose(sequence[-1, :2], np.array([14, 4]) / 255, atol=1e-7)
        visible[0][0] = 0
        for before, after in zip(original, strokes):
            np.testing.assert_array_equal(before, after)
