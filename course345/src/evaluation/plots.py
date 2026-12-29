"""Headless benchmark plots from saved metrics and per-drawing traces."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ..data.transforms import rasterize_prefix
from .benchmark import case_policy, decode_sample, read_json

COLORS = ("#10766e", "#c35521", "#4264ac", "#855798")
FIXED_POINT = re.compile(r"fixed(?:\((\d+)\)|:(\d+))")


def fixed_points(results):
    """Read current fixed(k) results and earlier fixed:k experiments."""
    points = []
    for key, stats in results.items():
        match = FIXED_POINT.fullmatch(key)
        if match:
            budget = int(match[1] or match[2])
            points.append((budget, stats["average_strokes"], stats["top1_accuracy"]))
    return sorted(points)


def save(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_comparison(directories, output):
    """Overlay previously completed runs. No classifier or raw archive is required."""
    budget_fig, budget_axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    cost_fig, cost_axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for index, directory in enumerate(directories):
        directory = Path(directory)
        config = read_json(directory / "config.json")
        results = read_json(directory / "metrics.json")
        options = config["options"]
        label = f"{index + 1}. {options['model']} · {options['split']} · {config['sample_count']:,}"
        color = COLORS[index % len(COLORS)]
        points = fixed_points(results)
        if points:
            budgets, strokes, accuracy = zip(*points)
            style = dict(color=color, linestyle="-" if index == 0 else "--", marker="o", markersize=5)
            budget_axis.plot(budgets, accuracy, label=label, **style)
            cost_axis.plot(strokes, accuracy, label=f"{label} · fixed", **style)
        for name, stats in results.items():
            if FIXED_POINT.fullmatch(name):
                continue
            detail = name.removeprefix("dynamic:")
            if detail == "confidence":
                comparison = config.get("confidence_operator", "≥")
                detail = f"confidence {comparison} {options['threshold']:g}"
            elif detail == "stability":
                detail = f"stability × {options['patience']}"
            cost_axis.scatter(
                stats["average_strokes"], stats["top1_accuracy"], color=color, s=80,
                edgecolors="white", marker="s" if name in ("full", "wait") else "D", zorder=4,
                label=f"{label} · {detail}",
            )
    for axis, title, xlabel in (
        (budget_axis, "Accuracy by stroke budget", "Allowed strokes"),
        (cost_axis, "Accuracy and observation cost", "Mean strokes actually observed"),
    ):
        axis.set_title(title, loc="left", pad=14, fontweight="bold")
        axis.set(xlabel=xlabel, ylabel="Top-1 accuracy")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        upper = max(axis.get_ylim()[1], 0.001)
        axis.set_ylim(bottom=-0.025 * upper, top=upper)
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        if axis.has_data():
            axis.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    if budget_axis.has_data():
        save(budget_fig, output / "accuracy_budget.png")
    else:
        plt.close(budget_fig)
    save(cost_fig, output / "accuracy_cost.png")


def class_plots(directory, results, categories, name):
    stats = results[name]
    rates = np.array([stats["per_class_accuracy"][category] for category in categories], dtype=float)
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    axes[0].set_title(f"Per-class accuracy  /  {name}", loc="left", fontweight="bold")
    axes[0].scatter(np.arange(len(rates)), rates, color=COLORS[0], s=12, alpha=0.75)
    axes[0].axhline(stats["top1_accuracy"], color=COLORS[1], label="Overall", linestyle="--")
    axes[0].legend(frameon=False)
    axes[0].set_xlabel("Class index in categories.txt")
    best = np.argsort(-rates, kind="stable")[:10][::-1]
    axes[1].barh([categories[index] for index in best], rates[best], color=COLORS[0])
    axes[1].set_xlabel("Top-1 accuracy · highest 10 classes")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(-0.03, 1.04)
    axes[1].set_xlim(0, max(0.01, float(np.nanmax(rates)) * 1.05))
    save(figure, directory / "per_class.png")

    with np.load(directory / "confusion.npz") as matrices:
        matrix = matrices[name]
    figure, axis = plt.subplots(figsize=(7.6, 6.6), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest", vmin=0)
    axis.set_title(f"Confusion matrix  /  {name}", loc="left", fontweight="bold")
    axis.set(xlabel="Predicted class index", ylabel="True class index")
    figure.colorbar(image, ax=axis, shrink=0.8, label="Drawings")
    save(figure, directory / "confusion.png")


def plot_case(directory, sketch, categories, policy):
    with closing(sqlite3.connect(directory / "run.sqlite3")) as database:
        decisions, timeline = database.execute(
            "SELECT decisions,timeline FROM drawings WHERE id=?", (sketch.drawing_id,)
        ).fetchone()
    steps = json.loads(timeline)
    decision = json.loads(decisions).get(policy)
    stop = decision[0] if decision else None
    if len(steps) != sketch.num_strokes:
        raise ValueError("A full timeline requires --case-id, --case-filter or --cache")
    for start in range(0, len(steps), 12):
        page = steps[start:start + 12]
        columns = min(len(page), 4)
        rows = (len(page) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3 * columns, 3 * rows + 0.8))
        title = f"{sketch.category}  /  {sketch.drawing_id}"
        if decision:
            title += f"  /  {policy.removeprefix('dynamic:')}"
        figure.suptitle(title, fontweight="bold", fontsize=11)
        for axis in axes.flat:
            axis.axis("off")
        for step, (axis, (label, probability)) in enumerate(zip(axes.flat, page), start + 1):
            status, color = "observe", COLORS[2]
            if stop is not None:
                if step == stop:
                    status, color = "STOP" if step < len(steps) else "END", COLORS[1]
                elif step > stop:
                    status, color = "post-stop", "#667485"
                else:
                    status = "wait"
            if categories[label] == sketch.category:
                status += " · correct"
                color = COLORS[0]
            image = rasterize_prefix(sketch.strokes[:step], size=160, mode="fixed")
            axis.imshow(image, cmap="gray_r", vmin=0, vmax=1)
            axis.set_title(
                f"{step}  ·  {status}\n{categories[label]}   {probability:.2%}",
                color=color, fontsize=10, fontweight="bold" if step == stop else "normal",
            )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        suffix = f"_{start // 12 + 1}" if len(steps) > 12 else ""
        save(figure, directory / f"case_{sketch.drawing_id}{suffix}.png")


def plot_run(directory, config, samples, results, cases, log):
    options = config["options"]
    plot_comparison([directory, *options["compare"]], directory)
    selected = case_policy(options)
    summary = "full" if "full" in results else selected
    if summary not in results:
        summary = max(results, key=lambda key: results[key]["average_strokes"])
    class_plots(directory, results, config["categories"], summary)
    choice = options["case_filter"]
    keys = cases[choice] if choice else [options["case_id"] or next(iter(samples))]
    if keys:
        plot_case(directory, decode_sample(samples, keys[0]), config["categories"], selected)
        log(f"Plotted drawing {keys[0]}")
    else:
        log(f"No matching drawing for {choice}")
