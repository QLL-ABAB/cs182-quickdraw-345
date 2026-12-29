"""Diagnostic plots for experiment review (English labels for portability)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.render import sketch
from src.evaluation.clean import streams
from src.evaluation.perturb import edit

INK = "#172E46"
TEAL = "#00786B"
RED = "#C74832"
GOLD = "#AA6B00"
BLUE = "#3564BB"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B8C3CA",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
    }
)


def finish(fig, root, name, title):
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.03, ha="left")
    fig.text(
        0.03,
        0.012,
        root.name.upper()
        + "   /   Held-out drawings   ·   CS182 experiment diagnostics",
        fontsize=9,
        color="#51687A",
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.97), pad=1.3, w_pad=2.3)
    fig.savefig(root / (name + ".png"), dpi=175, facecolor="white")
    plt.close(fig)


def clean(root):
    curves = pd.read_csv(root / "curves.csv")
    matched = pd.read_csv(root / "matched.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylabel("Accuracy (%)")
    ax = axes[0]
    for tag, name, color in zip(
        ["geometry", "gray42", "order42", "aug42"],
        ["Geometry LR", "Gray CNN", "Stroke order", "Perturbation training"],
        [GOLD, INK, TEAL, RED],
    ):
        r = curves.query("model==@tag and policy=='fixed' and param<=15")
        ax.plot(r.param, 100 * r.accuracy, ".-", label=name, color=color)
    ax.set(
        xlabel="Maximum strokes (k)",
        xticks=[1, 3, 5, 7, 9, 11, 13, 15],
        title="Fixed budgets",
    )
    ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    for method, label, color in zip(
        ["fixed", "confidence", "stable", "value"],
        ["Fixed", "Confidence", "Two agree", "One-step value"],
        [INK, TEAL, RED, BLUE],
    ):
        if method == "fixed":
            r = curves.query("model=='gray42' and policy=='fixed' and 2<=param<=8")
            x = r.strokes
        else:
            r = matched.query("model=='gray42' and policy==@method")
            x = r.tau
        ax.plot(x, r.accuracy * 100, "o-", ms=5, label=label, color=color)
    ax.set(
        xlabel="Mean strokes actually observed",
        title="Gray CNN  /  validation-matched costs",
    )
    ax.legend(frameon=False, loc="lower right")
    finish(fig, root, "clean", "Recognition by stroke budget   ·   Seed 42")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for k, ax in zip([1, 3], axes):
        cm = pd.read_csv(root / f"cm_{k}.csv")
        a = cm.to_numpy() / cm.to_numpy().sum(1, keepdims=True)
        ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(15), cm.columns, rotation=65, ha="right", fontsize=8)
        ax.set_yticks(range(15), cm.columns, fontsize=8)
        ax.set_title(f"At most {k} stroke" + ("s" if k > 1 else ""))
        for i, j in zip(*np.where(a >= 0.05)):
            ax.text(
                j,
                i,
                f"{a[i, j] * 100:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if a[i, j] > 0.55 else INK,
            )
    finish(
        fig,
        root,
        "confusion",
        "Gray CNN   /   True class by prediction   ·   Row percentages ≥ 5",
    )


def draw(ax, d, n, tint=INK):
    allpts = np.concatenate(d)
    center = (allpts.max(0) + allpts.min(0)) / 2
    radius = max(1, np.ptp(allpts, axis=0).max() * 0.58)
    for j, line in enumerate(d[:n]):
        ax.plot(
            *line.T,
            lw=1.8,
            color=tint if j == n - 1 else INK,
            solid_capstyle="round",
            marker="." if len(line) == 1 else None,
        )
    ax.set(
        xlim=center[0] + np.array([-1, 1]) * radius,
        ylim=center[1] + np.array([1, -1]) * radius,
        aspect="equal",
    )
    ax.axis("off")


def cases(root):
    z = dict(np.load(root / "data.npz"))
    v, s = streams(root, z, "gray42")
    stop = s.stop("confidence", v.match("confidence", v.t[v.stop("fixed", 3)].mean()))
    correct = s.ok[stop]
    early = correct & (s.t[stop] <= 2) & (s.n >= 5)
    mistake = (~correct) & (s.t[stop] < s.n) & s.ok[s.end]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.7))

    def title(ax, j, label):
        ax.set_title(
            f"{label}  ·  t={s.t[j]}\n{z['names'][s.pred[j]]}  {s.conf[j]:.1%}",
            fontsize=10,
        )

    for row, mask in enumerate([early, mistake]):
        ids = np.flatnonzero(mask)
        # Pick a typical confidence within the subset, avoid extreme trajectories.
        ids = ids[s.n[ids] <= 12]
        i = ids[np.argsort(s.conf[stop[ids]])[len(ids) // 2]]
        d = sketch(z, s.ids[i])
        j = stop[i]
        for col, (r, label) in enumerate(
            [(j, "Stopped"), (j + 1, "Next"), (s.end[i], "Full")]
        ):
            ax = axes[row, col + 1]
            draw(ax, d, s.t[r], TEAL if s.ok[r] else RED)
            title(ax, r, label)
        ax = axes[row, 0]
        ax.axis("off")
        ax.text(
            0,
            0.55,
            ("Useful early stop" if row == 0 else "Premature error")
            + f"\n\nTrue: {z['names'][s.y[i]]}\nID {z['ids'][s.ids[i]]}",
            va="center",
            fontsize=11,
        )
    c = pd.read_csv(root / "attack_cases.csv", dtype={"id": str})
    c = c.query("position=='first' and tau<=8").sort_values("confidence")
    r = c.iloc[len(c) // 2]
    d = sketch(z, int(r["index"]))
    adv = edit(d, int(r["index"]), r.stroke - 1, r.points, r.eps, r.candidate)
    i = np.flatnonzero(s.ids == r["index"])[0]
    ax = axes[2, 0]
    ax.axis("off")
    ax.text(
        0,
        0.55,
        f"Earlier after edit\n\nTrue: {r.label}\nID {r.id}\n{r.points} points  ·  ε = {r.eps}",
        va="center",
        fontsize=11,
    )
    draw(axes[2, 1], d, r.new_tau)
    title(axes[2, 1], s.start[i] + r.new_tau - 1, "Clean, waiting")
    draw(axes[2, 2], adv, r.new_tau, RED)
    axes[2, 2].set_title(
        f"Edited stop  ·  t={r.new_tau}\n{r.wrong}  {r.confidence:.1%}", fontsize=10
    )
    draw(axes[2, 3], d, r.tau, TEAL)
    title(axes[2, 3], stop[i], "Clean stop")
    finish(
        fig,
        root,
        "cases",
        "Confidence decisions   /   Gray CNN   ·   Full drawing bounds for display only",
    )


def robust(root):
    r = pd.read_csv(root / "robust.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric, title in zip(
        axes,
        ["accuracy", "early_rate"],
        ["Accuracy (%)", "Earlier and wrong / clean correct (%)"],
    ):
        for offset, (condition, color) in enumerate(
            zip(["clean", "random", "search"], [INK, TEAL, RED])
        ):
            sub = r.query(
                "eps==8 and condition==@condition and model.str.startswith('gray') and policy=='confidence'",
                engine="python",
            )
            grouped = sub.groupby("position")[metric]
            order = ["first", "critical", "last"]
            x = np.arange(3) + 0.25 * (offset - 1)
            y = 100 * grouped.mean()[order].to_numpy()
            ax.bar(x, y, 0.24, color=color, label=condition.capitalize())
            for a, b in zip(x, y):
                ax.text(
                    a,
                    b + max(y.max() * 0.02, 0.06),
                    f"{b:.1f}",
                    ha="center",
                    fontsize=9,
                )
        ax.set_xticks(range(3), ["First", "Largest update", "Last"])
        ax.set_title(title)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    axes[0].legend(ncol=3, loc="upper center", frameon=False)
    finish(
        fig,
        root,
        "robust",
        "Raw-coordinate edits   /   ε = 8   ·   Confidence policy, mean of three seeds",
    )


def paired(root):
    r = pd.read_csv(root / "pooled.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, reference, title in zip(
        axes,
        ["fixed", "confidence"],
        ["Compared with fixed budgets", "Compared with confidence"],
    ):
        ax.axhline(0, color="#8896A1", lw=0.9)
        for model, label, color, off in [
            ("gray", "Gray", INK, -0.065),
            ("order", "Stroke order", TEAL, 0.065),
        ]:
            d = r[
                (r.policy == "value")
                & (r.reference == reference)
                & (r.architecture == model)
            ].sort_values("k")
            errors = np.stack([d.delta_acc - d.lo, d.hi - d.delta_acc]) * 100
            ax.errorbar(
                d.k + off,
                d.delta_acc * 100,
                yerr=errors,
                fmt="o-",
                color=color,
                label=label,
                capsize=5,
                lw=2,
            )
        ax.set_xticks([3, 4, 5])
        ax.set(
            title=title,
            xlabel="Validation budget matched to k",
            ylabel="Accuracy difference (percentage points)",
        )
        ax.set_xlim(2.7, 5.3)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, loc="upper right")
    finish(
        fig,
        root,
        "paired",
        "One-step value   /   Mean of three seeds with paired 95% intervals",
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    paired(root)
    clean(root)
    robust(root)
    cases(root)
