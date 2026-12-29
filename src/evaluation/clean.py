"""Validation-matched operating points, held-out curves and paired uncertainty."""

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

from src.policies.replay import Stream, learn_value


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def ci(x):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(42)
    values, counts = np.unique(x, return_counts=True)
    weights = rng.multinomial(len(x), counts / len(x), size=2000)
    means = (weights @ values) / len(x)
    return np.quantile(means, [0.025, 0.975])


def streams(root, z, tag):
    probs = np.load(root / f"{tag}_probs.npy")
    return Stream(z, probs, 1), Stream(z, probs, 2)


def main(root):
    z = dict(np.load(root / "data.npz"))
    curves = []
    matches = []
    classes = []
    decisions = []
    pairs = []
    tags = ["geometry"] + [
        m + str(i) for i in [42, 43, 44] for m in ["gray", "order", "aug"]
    ]
    pooled = {}
    gray_reference = {}
    for tag in tags:
        print("evaluating", tag)
        v, s = streams(root, z, tag)
        methods = ["confidence", "stable"]
        if tag.startswith(("gray", "order")):
            value = learn_value(root, z, tag)
            (root / f"{tag}_value.pkl").write_bytes(pickle.dumps(value))
            methods.append("value")
            for a in [v, s]:
                a.value = value.predict(a.features())
        for method, grid in [
            ("fixed", list(range(1, 16)) + [int(np.diff(z["b"]).max())]),
            (
                "confidence",
                [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999],
            ),
            (
                "stable",
                [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999],
            ),
        ]:
            for q in grid:
                j = s.stop(method, q)
                curves.append(
                    dict(
                        model=tag,
                        policy=method,
                        param=q,
                        accuracy=s.ok[j].mean(),
                        strokes=s.t[j].mean(),
                    )
                )
        for k in [3, 4, 5]:
            target = v.t[v.stop("fixed", k)].mean()
            reference = s.stop("fixed", k)
            base = None
            for method in ["fixed"] + methods:
                q = k if method == "fixed" else v.match(method, target)
                j = s.stop(method, q)
                if method == "confidence":
                    base = j
                diff = s.ok[j].astype(int) - s.ok[reference]
                lo, hi = ci(diff) if method != "fixed" else (0, 0)
                row = dict(
                    model=tag,
                    k=k,
                    policy=method,
                    param=q,
                    val_target=target,
                    val_tau=v.t[v.stop(method, q)].mean(),
                    val_acc=v.ok[v.stop(method, q)].mean(),
                    accuracy=s.ok[j].mean(),
                    tau=s.t[j].mean(),
                    delta_acc=diff.mean(),
                    lo=lo,
                    hi=hi,
                    delta_tau=(s.t[j] - s.t[reference]).mean(),
                )
                matches.append(row)
                if tag.startswith(("gray", "order")):
                    for other, ref in [("fixed", reference), ("confidence", base)]:
                        if ref is None or other == method:
                            continue
                        pooled.setdefault((tag[:-2], k, method, other), []).append(
                            np.stack(
                                [s.ok[j].astype(int) - s.ok[ref], s.t[j] - s.t[ref]],
                                axis=0,
                            )
                        )
                if tag.startswith("gray"):
                    gray_reference[(tag[-2:], k, method)] = (s.ok[j], s.t[j])
                if tag.startswith("order"):
                    ok, t = gray_reference[(tag[-2:], k, method)]
                    pooled.setdefault(
                        ("order", k, method, "gray_" + method), []
                    ).append(np.stack([s.ok[j].astype(int) - ok, s.t[j] - t]))
                if tag == "gray42":
                    print(
                        tag,
                        k,
                        method,
                        round(q, 6),
                        round(row["accuracy"], 5),
                        round(row["tau"], 4),
                    )
                if method in ["stable", "value"]:
                    delta = s.ok[j].astype(int) - s.ok[base]
                    lower, upper = ci(delta)
                    pairs.append(
                        dict(
                            model=tag,
                            k=k,
                            vs_confidence=method,
                            delta_acc=delta.mean(),
                            lo=lower,
                            hi=upper,
                            delta_tau=(s.t[j] - s.t[base]).mean(),
                        )
                    )
                if tag == "gray42" and k == 3:
                    for i, r in enumerate(j):
                        decisions.append(
                            dict(
                                id=z["ids"][s.ids[i]],
                                policy=method,
                                label=z["names"][s.y[i]],
                                prediction=z["names"][s.pred[r]],
                                confidence=s.conf[r],
                                tau=s.t[r],
                                length=s.n[i],
                                final=z["names"][s.pred[s.end[i]]],
                            )
                        )
        if tag == "gray42":
            for k in [1, 2, 3, 5, "full"]:
                j = s.end if k == "full" else s.stop("fixed", k)
                cm = np.zeros((15, 15), int)
                np.add.at(cm, (s.y, s.pred[j]), 1)
                np.savetxt(
                    root / f"cm_{k}.csv",
                    cm,
                    delimiter=",",
                    fmt="%d",
                    header=",".join(z["names"]),
                    comments="",
                )
                for c, name in enumerate(z["names"]):
                    errors = cm[c].copy()
                    errors[c] = 0
                    m = s.y == c
                    classes.append(
                        dict(
                            k=k,
                            label=name,
                            acc=s.ok[j[m]].mean(),
                            confident_correct=(
                                (s.conf[j[m]] >= 0.9) & s.ok[j[m]]
                            ).mean(),
                            confused_with=z["names"][errors.argmax()],
                            count=errors.max(),
                        )
                    )
    combined = []
    for (architecture, k, method, other), arrays in pooled.items():
        assert len(arrays) == 3
        accuracy, cost = np.mean(arrays, axis=0)
        lo, hi = ci(accuracy)
        c_lo, c_hi = ci(cost)
        combined.append(
            dict(
                k=k,
                policy=method,
                architecture=architecture,
                reference=other,
                delta_acc=accuracy.mean(),
                lo=lo,
                hi=hi,
                delta_tau=cost.mean(),
                cost_lo=c_lo,
                cost_hi=c_hi,
            )
        )
    save(root / "pooled.csv", combined)
    for name, rows in zip(
        ["curves", "matched", "classes", "decisions", "paired"],
        [curves, matches, classes, decisions, pairs],
    ):
        save(root / f"{name}.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
