"""Draw a second same-source test set, never used to choose models or thresholds."""

import csv
import hashlib
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.fetch import WORDS

WINDOWS = [15, 45, 75, 105, 135]
COUNT = 600


def pool(word):
    rng = random.Random("confirm-v1-" + word)
    url = f"https://storage.googleapis.com/quickdraw_dataset/full/raw/{word}.ndjson"
    rows = []
    for start in WINDOWS:
        a = start * 1000000
        raw = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "90",
                "--range",
                f"{a}-{a + 1199999}",
                url,
            ]
        )
        assert len(raw) == 1200000
        rows.extend((start, line) for line in raw.splitlines()[1:-1])
    rng.shuffle(rows)
    print(word, len(rows), flush=True)
    return rows


def main():
    out = Path("outputs/confirmation")
    out.mkdir(exist_ok=True, parents=True)
    with Path("outputs/proxy/manifest.csv").open() as f:
        old = list(csv.DictReader(f))
    seen = {x["id"] for x in old}
    hashes = {x["sha256"] for x in old}
    assert len(seen) == len(hashes) == 30000
    sizes = []
    labels = []
    ids = []
    strokes = []
    saved = []
    names = sorted(WORDS)
    assert names == np.load("outputs/proxy/data.npz")["names"].tolist()
    with ThreadPoolExecutor(5) as ex:
        for c, candidates in enumerate(ex.map(pool, names)):
            count = 0
            for window, line in candidates:
                row = json.loads(line)
                uid = row["key_id"]
                assert row["word"] == names[c]
                if uid in seen or not row["drawing"]:
                    continue
                d = [np.asarray(s[:2], dtype=np.float32).T for s in row["drawing"]]
                if not all(
                    len(a) > 0 and a.shape[1] == 2 and np.isfinite(a).all() for a in d
                ):
                    continue
                h = hashlib.sha256(
                    b"".join(len(a).to_bytes(4, "little") + a.tobytes() for a in d)
                ).hexdigest()
                if h in hashes:
                    continue
                seen.add(uid)
                hashes.add(h)
                strokes.extend(d)
                sizes.append(len(d))
                labels.append(c)
                ids.append(uid)
                saved.append((uid, names[c], len(d), h, window))
                count += 1
                if count == COUNT:
                    break
            assert count == COUNT
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "strokes", "sha256", "window_MB"])
        w.writerows(saved)
    np.savez_compressed(
        out / "data.npz",
        ids=ids,
        names=names,
        y=labels,
        split=np.full(len(ids), 2),
        fold=np.full(len(ids), -1),
        xy=np.concatenate(strokes),
        p=np.cumsum([0] + list(map(len, strokes))),
        b=np.cumsum([0] + sizes),
    )
    print(
        len(ids),
        sum(sizes),
        hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
