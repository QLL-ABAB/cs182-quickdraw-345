"""Normalize schemas, split by ID before prefix generation, and store ragged trajectories."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def records(root, layout):
    seen = set()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".jsonl", ".ndjson", ".json", ".csv"):
            continue
        with path.open(encoding="utf-8-sig") as f:
            rows = (
                csv.DictReader(f)
                if path.suffix == ".csv"
                else json.load(f)
                if path.suffix == ".json"
                else (json.loads(line) for line in f if line.strip())
            )
            for r in rows:

                def get(*keys):
                    return next(r[k] for k in keys if k in r and r[k] not in ("", None))

                uid = str(get("drawing_id", "key_id", "id"))
                if uid in seen:
                    raise ValueError("Duplicate ID " + uid)
                seen.add(uid)
                drawing = get("drawing", "strokes")
                if isinstance(drawing, str):
                    drawing = json.loads(drawing)
                a = [
                    np.asarray(s[:2], np.float32).T
                    if layout == "axes"
                    else np.asarray(s, np.float32)
                    for s in drawing
                ]
                if (
                    not a
                    or any(s.ndim != 2 or s.shape[1] != 2 or not len(s) for s in a)
                    or not np.isfinite(np.concatenate(a)).all()
                ):
                    raise ValueError("Invalid stroke in " + uid)
                yield uid, str(get("category", "word", "label")), a


def prepare(root, out, layout, n):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh output folder to avoid stale caches")
    groups = defaultdict(list)
    for uid, c, d in records(root, layout):
        groups[c].append((uid, d))
    print({c: len(g) for c, g in groups.items()})
    assert len(groups) == 15 and all(len(g) == 2000 for g in groups.values())
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(42)
    ids = []
    strokes = []
    sizes = []
    y = []
    split = []
    folds = []
    hashes = []
    for i, c in enumerate(sorted(groups)):
        g = sorted(groups[c])
        for j, k in enumerate(rng.permutation(len(g))[:n]):
            uid, d = g[k]
            ids.append(uid)
            sizes.append(len(d))
            strokes.extend(d)
            y.append(i)
            split.append(int(j >= 7 * n // 10) + int(j >= 85 * n // 100))
            folds.append(j % 3 if split[-1] == 0 else -1)
            hashes.append(
                hashlib.sha256(
                    b"".join(len(s).to_bytes(4, "little") + s.tobytes() for s in d)
                ).hexdigest()
            )
    assert len(set(hashes)) == len(ids), (
        "Duplicate trajectories, resolve before splitting"
    )
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("id label split fold strokes sha256".split())
        w.writerows(
            zip(
                ids,
                np.array(sorted(groups))[y],
                np.array(["train", "val", "test"])[split],
                folds,
                sizes,
                hashes,
            )
        )
    np.savez_compressed(
        out / "data.npz",
        ids=ids,
        names=sorted(groups),
        y=y,
        split=split,
        fold=folds,
        xy=np.concatenate(strokes),
        p=np.cumsum([0] + list(map(len, strokes))),
        b=np.cumsum([0] + sizes),
    )
    print(
        out, np.bincount(split), sum(sizes), np.percentile(sizes, [0, 50, 90, 99, 100])
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--layout", choices=["axes", "points"], default="axes")
    a.add_argument("--n", type=int, choices=[100, 2000], default=2000)
    prepare(**vars(a.parse_args()))
