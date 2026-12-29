"""Load complete sketches from the course ZIP without extracting its files."""

import gzip
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

Strokes = tuple[NDArray[np.float32], ...]


@dataclass(frozen=True, slots=True)
class Sketch:
    """One drawing identified by ID and category, with ordered (N, 2) strokes."""

    drawing_id: str
    category: str
    strokes: Strokes = field(repr=False, compare=False)

    @property
    def num_strokes(self) -> int:
        return len(self.strokes)


def build_label_map(categories: Sequence[str]) -> dict[str, int]:
    """Assign zero-based labels in the caller's explicit category order."""
    if isinstance(categories, str) or not isinstance(categories, Sequence) or not categories:
        raise ValueError("Provide a non-empty ordered sequence of category names")
    labels = {}
    for index, name in enumerate(categories):
        if not isinstance(name, str) or not name.strip() or name in labels:
            raise ValueError(f"Invalid or duplicate category: {name!r}")
        labels[name] = index
    return labels


def read_categories(archive_path: str | Path) -> tuple[str, ...]:
    """Read and validate the course label order independently of ZIP member order."""
    with ZipFile(archive_path) as archive:
        names = tuple(archive.read("categories.txt").decode("utf-8-sig").splitlines())
        members = [name for name in archive.namelist() if name.endswith(".ndjson.gz")]
    labels = build_label_map(names)
    if len(members) != len(labels) or set(members) != {f"{name}.ndjson.gz" for name in labels}:
        raise ValueError("categories.txt and archive class files do not match")
    return names


def _parse_sketch(line: bytes, category: str) -> Sketch:
    record = json.loads(line)
    drawing_id = record.get("key_id")
    if type(drawing_id) not in (str, int) or not str(drawing_id).strip():
        raise ValueError(f"Invalid key_id in {category!r}")
    drawing = record.get("drawing")
    if record.get("word") != category or not isinstance(drawing, list) or not drawing:
        raise ValueError(f"Invalid label or empty drawing for {drawing_id}")

    strokes = []
    for index, axes in enumerate(drawing):
        coordinates = np.asarray(axes)
        if (
            coordinates.ndim != 2
            or coordinates.shape[0] != 2
            or coordinates.shape[1] == 0
            or coordinates.dtype.kind not in "iuf"
            or not np.all((coordinates >= 0) & (coordinates <= 255))
        ):
            raise ValueError(f"Invalid stroke {index} for {drawing_id}")
        strokes.append(coordinates.T.astype(np.float32, order="C"))
    return Sketch(str(drawing_id), category, tuple(strokes))


def iter_sketches(
    archive_path: str | Path,
    categories: Sequence[str] | None = None,
    samples_per_category: int | None = None,
    seed: int = 42,
) -> Iterator[Sketch]:
    """Stream drawings in manifest or requested order, retaining IDs to detect duplicates."""
    if categories is None:
        categories = read_categories(archive_path)
    labels = build_label_map(categories)
    if samples_per_category is not None and (
        type(samples_per_category) is not int or samples_per_category < 1
    ):
        raise ValueError("samples_per_category must be a positive integer or None")

    seen_ids = set()
    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for category in labels:
            filename = f"{category}.ndjson.gz"
            if filename not in members:
                raise ValueError(f"Category missing from archive: {category!r}")
            with archive.open(filename) as member, gzip.open(member, "rb") as records:
                lines = (line for line in records if line.strip())
                if samples_per_category is not None:
                    population = list(lines)
                    if samples_per_category > len(population):
                        raise ValueError(f"Only {len(population)} samples in {category!r}")
                    sampler = Random(f"sample:{seed}:{category}")
                    lines = iter(sampler.sample(population, samples_per_category))
                count = 0
                for line in lines:
                    sketch = _parse_sketch(line, category)
                    if sketch.drawing_id in seen_ids:
                        raise ValueError(f"Duplicate drawing ID: {sketch.drawing_id}")
                    seen_ids.add(sketch.drawing_id)
                    count += 1
                    yield sketch
                if not count:
                    raise ValueError(f"Empty class file for {category!r}")


def load_sketches(
    archive_path: str | Path,
    categories: Sequence[str],
    samples_per_category: int | None = None,
    seed: int = 42,
) -> list[Sketch]:
    """Materialize a debugging subset. Use iter_sketches for full-dataset passes."""
    return list(iter_sketches(archive_path, categories, samples_per_category, seed))
