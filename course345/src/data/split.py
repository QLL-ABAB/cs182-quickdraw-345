"""Reproducible stratified splits of complete drawings, before prefix generation."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from hashlib import file_digest, sha256
from math import floor, isclose
from pathlib import Path
from random import Random

from .dataset import Sketch, iter_sketches

ARCHIVE_PATH = Path("raw/01-quickdraw-345.zip")
SPLIT_PATH = Path("processed/split_ids.json")
SPLIT_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)
GROUP_DUPLICATES = True
ARCHIVE_SHA256 = "8a4292644355b8b925274c5bba2486d9f808d30af3dfd635ce0786fd7f5d1f5d"
SPLIT_SHA256 = "83a427df719da19293d8aecc36e5098ac53e8bc44d6fee2e3996670dfb992b41"


def _split_counts(total: int, ratios: tuple[float, ...]) -> list[int]:
    """Assign leftovers by largest remainder, breaking ties in split order."""
    targets = [total * ratio for ratio in ratios]
    counts = [floor(target) for target in targets]
    remainders = [target - count for target, count in zip(targets, counts)]
    order = sorted(range(len(ratios)), key=remainders.__getitem__, reverse=True)
    for index in order[: total - sum(counts)]:
        counts[index] += 1
    return counts


def _trajectory_key(sketch: Sketch) -> bytes:
    """Include pen boundaries in the digest, but exclude ID and class."""
    digest = sha256()
    for stroke in sketch.strokes:
        digest.update(len(stroke).to_bytes(4, "little"))
        digest.update(stroke.astype("<f4", copy=False).tobytes())
    return digest.digest()


def split_sketches(
    sketches: Iterable[Sketch],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    *,
    group_duplicates: bool = False,
) -> dict[str, list[str]]:
    """Stratify IDs, optionally keeping identical full trajectories together across classes.

    Large duplicate groups get slots first. Raise if a group cannot fit the
    remaining quotas. Very small classes can leave a split empty.
    """
    ratios = (train_ratio, val_ratio, test_ratio)
    if not all(0 <= ratio <= 1 for ratio in ratios) or not isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must be nonnegative and sum to one")

    groups = defaultdict(list)
    category_by_id = {}
    first_by_key = {}
    duplicates = {}
    for sketch in sketches:
        if sketch.drawing_id in category_by_id:
            raise ValueError(f"Duplicate drawing ID: {sketch.drawing_id}")
        category_by_id[sketch.drawing_id] = sketch.category
        groups[sketch.category].append(sketch.drawing_id)
        if group_duplicates:
            key = _trajectory_key(sketch)
            first = first_by_key.setdefault(key, sketch.drawing_id)
            if first != sketch.drawing_id:
                duplicates.setdefault(key, [first]).append(sketch.drawing_id)
    if not groups:
        raise ValueError("Cannot split an empty collection of sketches")
    del first_by_key

    remaining = {name: _split_counts(len(ids), ratios) for name, ids in groups.items()}
    destinations = [[], [], []]
    reserved = set()
    for key in sorted(duplicates, key=lambda key: (-len(duplicates[key]), key)):
        members = sorted(duplicates[key])
        needed = Counter(category_by_id[member] for member in members)
        eligible = [
            index for index in range(len(ratios))
            if all(remaining[name][index] >= count for name, count in needed.items())
        ]
        if not eligible:
            raise ValueError("Cannot keep duplicate trajectories together within split quotas")
        sampler = Random(f"duplicates:{seed}:{key.hex()}")
        target = sampler.choices(eligible, weights=[ratios[index] for index in eligible])[0]
        destinations[target].extend(members)
        reserved.update(members)
        for name, count in needed.items():
            remaining[name][target] -= count

    for category in sorted(groups):
        drawing_ids = sorted(member for member in groups[category] if member not in reserved)
        Random(f"split:{seed}:{category}").shuffle(drawing_ids)
        start = 0
        for destination, count in zip(destinations, remaining[category]):
            destination.extend(drawing_ids[start : start + count])
            start += count
    return dict(zip(("train", "val", "test"), destinations))


def verify_archive(archive: Path) -> str:
    """Verify the exact course ZIP before using the shared ID index."""
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("Course ZIP checksum mismatch. See data/README.md")
    return digest


def _check_split(payload: bytes) -> None:
    if sha256(payload).hexdigest() != SPLIT_SHA256:
        raise ValueError("Split checksum mismatch. See data/README.md")


def read_split_ids(path: str | Path = Path("data") / SPLIT_PATH) -> dict[str, list[str]]:
    """Load the official index after checking its exact file contents."""
    payload = Path(path).read_bytes()
    _check_split(payload)
    return json.loads(payload)


def prepare_split(data_dir: str | Path = "data") -> dict[str, list[str]]:
    """Verify the course ZIP and create the official index only if it is missing."""
    root = Path(data_dir)
    archive = root / ARCHIVE_PATH
    target = root / SPLIT_PATH
    verify_archive(archive)
    if target.exists():
        return read_split_ids(target)
    splits = split_sketches(
        iter_sketches(archive), *SPLIT_RATIOS, seed=SPLIT_SEED, group_duplicates=GROUP_DUPLICATES
    )
    payload = json.dumps(splits, separators=(",", ":")).encode("utf-8")
    _check_split(payload)
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as output:
        output.write(payload)
    return splits


if __name__ == "__main__":
    try:
        print("Checking course ZIP and preparing split_ids.json ...", flush=True)
        for name, ids in prepare_split().items():
            print(f"{name}: {len(ids):,}")
        print(f"Split SHA-256: {SPLIT_SHA256}")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
