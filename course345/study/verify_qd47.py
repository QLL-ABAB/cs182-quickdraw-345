"""Check frozen script/weight hashes and recompute all QD47 metrics from per-drawing rankings."""
from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "top1_qd47"


def verify():
    with zipfile.ZipFile(OUTPUT / "qd47.zip") as archive:
        lock = json.loads(archive.read("lock.json"))
        for name, expected in lock["weights"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name
            if name.endswith(".py"):
                assert (ROOT / "study" / name).read_bytes().replace(b"\r\n", b"\n") == archive.read(name).replace(b"\r\n", b"\n")
        assert len(lock["paths"]["clean"]) == 39 and len(lock["paths"]["reduced"]) == 32
        assert not set(lock["paths"]["clean"]).intersection(lock["excluded"])
        assert set(lock["paths"]["reduced"]).issubset(lock["paths"]["clean"])
        ids = set()
        for split, size in (("val", 34500), ("test", 103500)):
            report = json.loads(archive.read(split + "_report.json"))
            assert report["lock_sha"] == hashlib.sha256(archive.read("lock.json")).hexdigest()
            assert report["primary"] == lock["selected"]
            with np.load(io.BytesIO(archive.read(f"replay_{split}.npz"))) as z:
                y = z["y"]
                assert len(y) == size == len(set(z["ids"].tolist()))
                assert not ids.intersection(z["ids"].tolist())
                ids.update(z["ids"].tolist())
                assert np.array_equal(y, np.repeat(np.arange(345), size // 345))
                result = {}
                for name, row in report["metrics"].items():
                    top = z[name]
                    assert top.shape == (size, 5) and top.min() >= 0 and top.max() < 345
                    assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
                    hit = top == y[:, None]
                    result[name] = hit[:, 0]
                    assert row["top1"] == hit[:, 0].sum() and row["top5"] == hit.sum()
                    assert abs(row["map3"] - hit[:, :3].mean(0) @ [1, .5, 1/3]) < 1e-12
                for name, row in report["paired"].items():
                    a, b = name.split("_vs_")
                    delta = result[a].astype(float) - result[b]
                    assert row["gained"] == (delta > 0).sum() and row["lost"] == (delta < 0).sum()
                    assert abs(row["delta_pp"] - delta.mean()*100) < 1e-10
                    radius = 1.96 * delta.std(ddof=1) / size**.5
                    assert np.allclose(row["ci95_pp"], 100 * (delta.mean() + np.array([-radius, radius])))
                if split == "val":
                    assert max(lock["options"], key=lambda k: result[k].sum()) == lock["selected"]
                print(split, size, lock["selected"], result[lock["selected"]].sum(), "OK")
        DEST.mkdir(exist_ok=True)
        for key in ("lock", "val_report", "test_report", "input_val", "input_test", "rotation"):
            (DEST / f"{key}.json").write_bytes(archive.read(f"{key}.json"))
        with zipfile.ZipFile(OUTPUT / "qd47_reduced.zip") as extra:
            detail = json.loads(extra.read("lock.json"))
            assert detail["base"] == hashlib.sha256(archive.read("lock.json")).hexdigest()
            assert detail["script"] == hashlib.sha256(extra.read("qd47_reduced.py")).hexdigest()
            for name, expected in detail["weights"].items():
                assert hashlib.sha256(extra.read(name)).hexdigest() == expected
            for split in ("val", "test"):
                summary = json.loads(extra.read(f"{split}.json"))
                with np.load(io.BytesIO(extra.read(f"{split}.npz"))) as z, np.load(
                    io.BytesIO(archive.read(f"replay_{split}.npz"))
                ) as orig:
                    assert all(np.array_equal(z[k], orig[k]) for k in ("ids", "y"))
                    hit = z["top"] == z["y"][:, None]
                    assert summary["metrics"]["top1"] == hit[:, 0].sum()
                    assert summary["metrics"]["top5"] == hit.sum()
                    for k, stats in summary["paired"].items():
                        old = orig[k][:, 0] == orig["y"]
                        assert stats["gained"] == (hit[:, 0] & ~old).sum()
                        assert stats["lost"] == (~hit[:, 0] & old).sum()
                    print(split, "reduced", hit[:, 0].sum(), "OK")
            for key in ("lock", "val", "test"):
                (DEST / f"reduced_{key}.json").write_bytes(extra.read(f"{key}.json"))


if __name__ == "__main__":
    verify()
