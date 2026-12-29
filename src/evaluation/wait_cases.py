"""Deterministic examples of both directions of a changed decision, at k=3."""

import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.render import sketch
from src.evaluation.clean import save
from src.evaluation.confirm_plots import INK, RED, TEAL, finish
from src.evaluation.confirmation import records
from src.policies.replay import Stream


def cases(out):
    z = dict(np.load(out / "data.npz"))
    s = Stream(z, np.load(out / "order42_probs.npy"), 2)
    models = pickle.loads((out / "stops42.pkl").read_bytes())
    s.value = models["value"].predict(s.features())
    param = {
        a["method"]: float(a["threshold"])
        for a in records(out / "thresholds.csv")
        if a["seed"] == "42" and a["k"] == "3"
    }
    a, b = [s.stop(key, param[key]) for key in ("confidence", "value")]
    fig, axes = plt.subplots(3, 4, figsize=(11.4, 8))
    rows = []
    for q, (title, mask) in enumerate(
        [
            ("Same answer, less ink", (b < a) & s.ok[a] & s.ok[b]),
            ("Wait and correct", (b > a) & ~s.ok[a] & s.ok[b]),
            ("Stop too early", (b < a) & s.ok[a] & ~s.ok[b]),
        ]
    ):
        choices = np.flatnonzero(mask)
        if not len(choices):
            for ax in axes[q]:
                ax.axis("off")
            axes[q, 0].text(0, 0.5, "No such case")
            continue
        first = np.minimum(a, b)
        rank = np.argsort(s.conf[first[choices]], kind="stable")
        i = choices[rank[len(rank) // 2]]
        d = sketch(z, s.ids[i])
        pts = np.concatenate(d)
        center = (pts.min(0) + pts.max(0)) / 2
        span = max(1, np.ptp(pts, axis=0).max() * 0.6)
        ax = axes[q, 0]
        ax.axis("off")
        ax.text(0, 0.85, title, weight="bold", fontsize=11)
        ax.text(
            0,
            0.43,
            f"True class   {z['names'][s.y[i]]}\nID   {z['ids'][s.ids[i]]}\nGroup size   {len(choices)}",
            linespacing=1.7,
        )
        ax.text(
            0,
            0.15,
            f"First decision at t = {s.t[first[i]]}\ng = {s.value[first[i]]:+.4f}",
            fontsize=9,
        )
        for col, (name, j) in enumerate(
            [("Confidence", a[i]), ("Value", b[i]), ("Full", s.end[i])], 1
        ):
            ax = axes[q, col]
            colr = TEAL if s.ok[j] else RED
            ax.set_title(
                f"{name}   t = {s.t[j]}\n{z['names'][s.pred[j]]}   {s.conf[j]:.1%}",
                fontsize=10,
                color=colr,
            )
            for step, stroke in enumerate(d[: s.t[j]], 1):
                ax.plot(
                    *stroke.T,
                    lw=1.6,
                    c=colr if step == s.t[j] else INK,
                    marker="." if len(stroke) == 1 else None,
                )
            ax.set(
                xlim=center[0] + np.array([-1, 1]) * span,
                ylim=center[1] + np.array([1, -1]) * span,
                aspect="equal",
            )
            ax.axis("off")
            rows.append(
                dict(
                    group=title,
                    total=len(choices),
                    id=z["ids"][s.ids[i]],
                    label=z["names"][s.y[i]],
                    policy=name,
                    tau=s.t[j],
                    prediction=z["names"][s.pred[j]],
                    confidence=s.conf[j],
                    g=s.value[j],
                    forced=s.end[i] == j,
                )
            )
    save(out / "wait_cases.csv", rows)
    finish(
        fig,
        out,
        "wait_cases",
        "Same drawing, different stopping decisions  /  Order CNN, seed 42",
        f"New proxy set  ·  Median first-decision confidence in each group  ·  Thresholds p ≥ {param['confidence']:.4f} or g ≤ {-param['value']:.4f}  ·  Full bounds for display only",
    )


if __name__ == "__main__":
    cases(Path(sys.argv[1]))
