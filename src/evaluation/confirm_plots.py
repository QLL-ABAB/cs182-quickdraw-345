"""Technical diagnostics for reproducibility. All data read from stored experiment outputs."""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1a3852"
TEAL = "#08776e"
RED = "#c54930"
GOLD = "#946516"
BLUE = "#3459b5"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#adbec6",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 13,
    }
)


def read(root, name):
    with (root / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def get(rows, key, **conditions):
    v = [
        float(r[key])
        for r in rows
        if all(r[k] == str(a) for k, a in conditions.items())
    ]
    if not v:
        raise ValueError(conditions)
    return np.mean(v)


def finish(fig, out, name, title, note):
    fig.suptitle(title, x=0.025, ha="left", weight="bold", fontsize=15)
    fig.text(0.025, 0.018, note, fontsize=9, color="#4f6474")
    fig.tight_layout(rect=(0, 0.052, 1, 0.958), w_pad=2.6, pad=1.5)
    fig.savefig(out / (name + ".png"), dpi=160)
    plt.close(fig)


def early(out):
    data = read(out, "classical")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    for f, k, label, col in [
        ("hog", "rbf", "HOG / RBF", TEAL),
        ("hog", "linear", "HOG / linear", INK),
        ("geometry", "rbf", "Geometry / RBF", BLUE),
        ("geometry", "linear", "Geometry / linear", GOLD),
    ]:
        y = [
            100 * get(data, "accuracy", feature=f, kernel=k, n_per_class=n)
            for n in (140, 420, 1400)
        ]
        ax.plot([10, 30, 100], y, "o-", lw=2, color=col, label=label)
        ax.text(105, y[-1], f"{y[-1]:.1f}%", color=col, va="center")
    ax.set(
        xticks=[10, 30, 100],
        xlim=(4, 126),
        ylim=(42, 85),
        title="More training drawings",
        xlabel="Subset of original training data (%)",
        ylabel="New-set accuracy (%)",
    )
    ax.grid(axis="y", alpha=0.24)
    ax.legend(
        loc="lower center",
        frameon=False,
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.47, -0.01),
    )
    sets = [
        ("geometry", "linear"),
        ("geometry", "rbf"),
        ("hog", "linear"),
        ("hog", "rbf"),
    ]
    for i, (f, k) in enumerate(sets):
        for j, (key, col) in enumerate(
            [("train_acc", RED), ("val_acc", INK), ("accuracy", TEAL)]
        ):
            vals = [
                get(data, key, feature=f, kernel=k, n_per_class=n) * 100
                for n in (140, 1400)
            ]
            x = 2.45 * i + np.array([0, 1])
            bx.bar(
                x + (j - 1) * 0.24,
                vals,
                width=0.235,
                color=col,
                label=["Train", "Validation", "New set"][j] if i == 0 else None,
            )
    bx.set(
        ylim=(0, 103),
        xticks=[2.45 * i + j for i in range(4) for j in (0, 1)],
        xticklabels=["10%", "100%"] * 4,
        title="Training versus held-out accuracy",
        ylabel="Accuracy (%)",
    )
    for i, title in enumerate(["Geom. linear", "Geom. RBF", "HOG linear", "HOG RBF"]):
        bx.text(2.45 * i + 0.5, -16, title, ha="center", fontsize=9)
    bx.legend(loc="upper left", ncol=3, frameon=False, fontsize=9)
    finish(
        fig,
        out,
        "classical",
        "Feature and kernel controls  /  At most three strokes",
        "Google Quick, Draw! proxy  ·  9,000 additional drawings  ·  512 landmarks for RBF  ·  Regularization and bandwidth selected on original validation set",
    )
    sweep = read(out, "search_sweep")
    pairs = read(out, "position_pairs")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    for mode, eps, label, col in [
        ("gray", 8, "Gray, 8", RED),
        ("gray", 4, "Gray, 4", GOLD),
        ("aug", 8, "Augmented, 8", TEAL),
        ("aug", 4, "Augmented, 4", INK),
    ]:
        a = [1, 2, 4, 8, 12]
        y = [
            get(
                sweep, "search_rate", mode=mode, eps=eps, location="first", candidates=k
            )
            * 100
            for k in a
        ]
        ax.plot(a, y, "o-", color=col, label=label)
        offset = (
            0.24
            if mode == "gray" and eps == 4
            else (-0.25 if mode == "aug" and eps == 8 else 0)
        )
        ax.text(
            12.4, y[-1] + offset, f"{y[-1]:.2f}%", color=col, va="center", fontsize=9
        )
    ax.set(
        title="First stroke / Candidate search",
        xticks=a,
        xlim=(0.5, 14.4),
        ylim=(0, 13),
        xlabel="Number of candidates",
        ylabel="Earlier errors among originally correct (%)",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for i, mode in enumerate(["gray", "aug"]):
        for j, seed in enumerate([42, 43, 44]):
            cond = dict(mode=mode, seed=seed, eps=8)
            d, lo, hi = [get(pairs, k, **cond) * 100 for k in ["delta", "lo", "hi"]]
            bx.errorbar(
                d,
                5 - 3 * i - j,
                xerr=[[d - lo], [hi - d]],
                fmt="o",
                capsize=4,
                color=RED if not i else TEAL,
            )
    bx.axvline(0, color=INK, lw=1)
    bx.set(
        title="First minus critical / Both could stop early",
        yticks=range(6),
        yticklabels=["Aug 44", "Aug 43", "Aug 42", "Gray 44", "Gray 43", "Gray 42"],
        xlabel="Paired difference (percentage points), ε = 8",
        ylim=(-0.6, 5.6),
        xlim=(-1, 17),
    )
    bx.grid(axis="x", alpha=0.2)
    finish(
        fig,
        out,
        "search",
        "Perturbation diagnostics  /  Search effort and timing",
        "Original proxy test  ·  4,500 drawings  ·  Confidence policy  ·  Right panel uses distinct, pre-stop positions in the same drawing and 95% paired intervals",
    )


def late(out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 4.9))
    channel = read(out, "channels")
    for mode, label, col in [
        ("order", "Order", TEAL),
        ("gray", "Gray", INK),
        ("shuffle", "Shuffled", RED),
        ("duplicate", "Copied ink", GOLD),
    ]:
        ks = [1, 2, 3, 4, 5, 15]
        vals = [get(channel, "accuracy", mode=mode, k=k) * 100 for k in ks]
        ax.plot(range(len(ks)), vals, "o-", label=label, color=col)
    ax.set(
        title="Changing the second input channel",
        xticks=range(6),
        xticklabels=ks,
        xlabel="Maximum strokes",
        ylabel="Accuracy (%)",
    )
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    cal = read(out, "calibration")
    for offset, kind, label, col in [
        (-0.18, "raw", "Raw", INK),
        (0.18, "scaled", "Temperature scaled", TEAL),
    ]:
        vals = [get(cal, "ece", kind=kind, k=k) * 100 for k in ks]
        bx.bar(np.arange(6) + offset, vals, width=0.36, label=label, color=col)
    bx.set(
        title="Probability calibration / Order CNN",
        xticks=range(6),
        xticklabels=ks,
        xlabel="Maximum strokes",
        ylabel="Expected calibration error (%)",
    )
    bx.legend(frameon=False, fontsize=9)
    finish(
        fig,
        out,
        "channels",
        "Order and calibration  /  Frozen classifiers",
        "New proxy set  ·  Three seeds  ·  Shuffled and copied channels are inference interventions  ·  Temperature fitted per budget on original validation data",
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 5.2))
    paired = read(out, "paired")
    names = [
        "fixed",
        "ridge",
        "margin",
        "entropy",
        "confidence",
        "time_conf",
        "no_history",
        "two_step",
    ]
    for j, m in enumerate(names):
        cond = dict(k=3, method=m, reference="value")
        d, lo, hi = [get(paired, k, **cond) * 100 for k in ["delta_acc", "lo", "hi"]]
        ax.errorbar(
            d,
            j,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=TEAL if d > 0 else INK,
            capsize=3,
        )
    ax.axvline(0, color="#818a95", ls="--", lw=1)
    ax.set(
        yticks=range(len(names)),
        yticklabels=[
            "Fixed",
            "Ridge",
            "Margin",
            "Entropy",
            "Confidence",
            "Step + confidence",
            "No history",
            "Two steps",
        ],
        title="At the three-stroke cost target",
        xlabel="Accuracy minus one-step value (pp)",
    )
    alloc = read(out, "allocation")
    x = np.arange(3)
    for j, (group, label, col) in enumerate(
        [("earlier", "Value stops earlier", TEAL), ("later", "Value stops later", RED)]
    ):
        y = [get(alloc, "net_accuracy", group=group, k=k) * 100 for k in [3, 4, 5]]
        bx.bar(x + (j - 0.5) * 0.35, y, width=0.35, label=label, color=col)
    bx.axhline(0, color=INK, lw=1)
    bx.set(
        xticks=x,
        xticklabels=["k = 3", "k = 4", "k = 5"],
        title="Value versus confidence / Net corrections",
        xlabel="Validation cost target",
        ylabel="Contribution to accuracy difference (pp)",
    )
    bx.margins(y=0.28)
    bx.legend(loc="upper right", frameon=False, fontsize=9)
    finish(
        fig,
        out,
        "stopping",
        "Stopping policies  /  What changes when a drawing gets more time?",
        "New proxy set  ·  9,000 drawings  ·  Paired 95% intervals on the left  ·  Earlier and later contributions on the right sum to the overall gain",
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    early(dest)
    if (dest / "policies.csv").exists():
        late(dest)
