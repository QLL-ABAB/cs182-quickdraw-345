"""Recompute the reported metrics from the compact replay, without model inference."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def verify():
    root = Path(__file__).resolve().parents[1]
    folder = root / "outputs" / "top1_qd42"
    archive = root / "outputs" / "qd42.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "4eb5fccceefc533d93d4176a0843dd5e81e3c39ec5e55a42d87217fba03216fc")
    with ZipFile(archive) as z:
        for name in ("top1_qd42.py", "top1_set42.py", "top1_cal42.py"):
            assert z.read(name) == (root / "study" / name).read_bytes().replace(b"\r\n", b"\n")
        for name in ("frozen.json", "set_frozen.json", "cal_frozen.json"):
            cfg = json.loads(z.read(name))
            assert cfg == json.loads((folder / name).read_text(encoding="utf8"))
            hashes = cfg.get("weights", cfg.get("sha"))
            if isinstance(hashes, str):
                hashes = {"cal.pt": hashes}
            for file, digest in hashes.items():
                assert hashlib.sha256(z.read(file)).hexdigest() == digest
        data = dict(np.load(io.BytesIO(z.read("replay.npz")), allow_pickle=False))
        summary = json.loads(z.read("set_results.json"))
        assert summary == json.loads((folder / "set_results.json").read_text(encoding="utf8"))
    ids, n, y, top = (data[k] for k in ("ids", "n", "y", "top"))
    splits = json.loads((root / "data/processed/split_ids.json").read_text(encoding="utf8"))
    assert len(ids) == len(np.unique(ids)) == 103500
    assert set(map(int, splits["test"])) == set(map(int, ids))
    assert np.all(np.bincount(y) == 300) and len(np.bincount(y)) == 345
    assert n.sum() == 511602 and top.shape == (len(ids), 5)
    assert top.min() >= 0 and top.max() < 345 and (np.diff(np.sort(top, axis=1)) > 0).all()
    hit = top[:, 0] == y
    hit5 = (top == y[:, None]).any(1)
    assert hit.sum() == summary["correct"] and hit5.sum() == summary["top5"]
    print(f"Top-1 {hit.sum()}/{len(y)} ({hit.mean():.5%}), Top-5 {hit5.sum()} ({hit5.mean():.5%})")
    for key in ("trv", "mean30", "purejoint30"):
        old = data[key] == y
        delta = hit.astype(int) - old.astype(int)
        gain, loss = (delta > 0).sum(), (delta < 0).sum()
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(y))
        if key in summary["paired"]:
            r = summary["paired"][key]
            assert (old.sum(), gain, loss) == (r["old"], r["gained"], r["lost"])
            assert np.allclose(r["ci95_pp"], 100 * (delta.mean() + np.array([-half, half])))
        print(f"{key}: {old.sum()} correct, gained {gain}, lost {loss}, "
              f"delta {delta.mean()*100:.4f} pp, 95% CI +/-{half*100:.4f} pp")
    for lo, hi in [(1, 1), (2, 3), (4, 6), (7, 1000)]:
        mask = (n >= lo) & (n <= hi)
        ref = data["mean30"][mask] == y[mask]
        assert summary["by_strokes"][str(lo)] == dict(n=mask.sum(), correct=hit[mask].sum(),
                                                        mean30=ref.sum())
        print(f"n>={lo} to {hi}: {mask.sum()} samples, {ref.mean():.2%} -> {hit[mask].mean():.2%}")


if __name__ == "__main__":
    verify()
