"""Pack official 345-class Quick, Draw! course ZIP into compact vector-only .npz files.

Strictly verifies the course archive SHA-256, split_ids.json SHA-256, and categories.txt order
so every sketch ID, stroke sequence, and class label matches the frozen 483k / 103.5k / 103.5k split.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ARCHIVE_SHA256 = "8a4292644355b8b925274c5bba2486d9f808d30af3dfd635ce0786fd7f5d1f5d"
SPLIT_SHA256 = "83a427df719da19293d8aecc36e5098ac53e8bc44d6fee2e3996670dfb992b41"

_ARCHIVE: Path | None = None
_LOOKUP: dict[str, str] | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_worker(archive_str: str, lookup: dict[str, str]) -> None:
    global _ARCHIVE, _LOOKUP
    _ARCHIVE = Path(archive_str)
    _LOOKUP = lookup


def _process_category(args: tuple[int, str]) -> tuple[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    cid, name = args
    assert _ARCHIVE is not None and _LOOKUP is not None
    with ZipFile(_ARCHIVE) as zf:
        raw = gzip.decompress(zf.read(f"{name}.ndjson.gz")).splitlines()
    rows = [json.loads(line) for line in raw if line.strip()]
    assert len(rows) == 2000 and all(r["recognized"] and r["word"] == name for r in rows)

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for split, expected in (("train", 1400), ("val", 300), ("test", 300)):
        part = sorted(
            (r for r in rows if _LOOKUP[str(r["key_id"])] == split),
            key=lambda r: str(r["key_id"]),
        )
        assert len(part) == expected, f"{name}/{split}: {len(part)} != {expected}"
        ids = np.array([int(r["key_id"]) for r in part], dtype=np.int64)
        n = np.array([len(r["drawing"]) for r in part], dtype=np.int32)
        sizes_list: list[int] = []
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for r in part:
            for st in r["drawing"]:
                sx, sy = st[0], st[1]
                k = len(sx)
                assert k > 0 and k == len(sy)
                sizes_list.append(k)
                xs.append(np.asarray(sx, dtype=np.uint8))
                ys.append(np.asarray(sy, dtype=np.uint8))
        sizes = np.asarray(sizes_list, dtype=np.int32)
        xy = np.stack((np.concatenate(xs), np.concatenate(ys)), axis=1)
        out[split] = (ids, n, sizes, xy)
    return cid, out


def pack_all(archive: Path, split_file: Path, out_dir: Path, workers: int = 8) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f"{s}.npz").exists() for s in ("train", "val", "test")):
        print(f"[SKIP] Compact vector packs already exist in {out_dir}", flush=True)
        return

    assert _sha256_file(archive) == ARCHIVE_SHA256, "Archive SHA-256 mismatch!"
    split_bytes = split_file.read_bytes()
    assert hashlib.sha256(split_bytes).hexdigest() == SPLIT_SHA256, "split_ids.json SHA-256 mismatch!"
    splits = json.loads(split_bytes)
    lookup = {str(k): sp for sp, id_list in splits.items() for k in id_list}

    with ZipFile(archive) as zf:
        categories = tuple(zf.read("categories.txt").decode("utf-8-sig").splitlines())
    assert len(categories) == 345

    buckets: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]] = {
        s: [None] * 345 for s in ("train", "val", "test")
    }
    with Pool(workers, initializer=_init_worker, initargs=(str(archive), lookup)) as pool:
        for done, (cid, res) in enumerate(
            pool.imap_unordered(_process_category, list(enumerate(categories))), 1
        ):
            for sp in ("train", "val", "test"):
                buckets[sp][cid] = res[sp]
            if done % 69 == 0 or done == 345:
                print(f"  parsed {done}/345 classes ({time.monotonic() - t0:.1f}s)", flush=True)

    for sp, expected_n in (("train", 483000), ("val", 103500), ("test", 103500)):
        parts = buckets[sp]
        assert all(p is not None for p in parts)
        ids = np.concatenate([p[0] for p in parts])  # type: ignore[index]
        n = np.concatenate([p[1] for p in parts])    # type: ignore[index]
        sizes = np.concatenate([p[2] for p in parts])  # type: ignore[index]
        xy = np.concatenate([p[3] for p in parts], axis=0)  # type: ignore[index]
        assert len(ids) == expected_n and len(np.unique(ids)) == expected_n
        assert set(map(int, ids)) == set(map(int, splits[sp]))
        tmp = out_dir / f"{sp}.tmp.npz"
        np.savez(tmp, ids=ids, n=n, sizes=sizes, xy=xy)
        tmp.replace(out_dir / f"{sp}.npz")
        mb = (out_dir / f"{sp}.npz").stat().st_size / (1024 ** 2)
        print(f"  saved {sp}.npz: n={len(ids):,}, pts={len(xy):,}, size={mb:.1f} MB", flush=True)

    (out_dir / "categories.json").write_text(json.dumps(list(categories), indent=2), encoding="utf-8")
    print(f"[DONE] Packed all 3 splits in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    pack_all(args.archive, args.split, args.out, workers=args.workers)
