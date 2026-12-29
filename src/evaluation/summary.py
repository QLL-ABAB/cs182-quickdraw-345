"""Report seed means separately from paired intervals on a shared test set."""

import sys
from pathlib import Path

import pandas as pd


def summarize(root):
    for name, keys, metrics in [
        (
            "matched",
            ["k", "policy"],
            ["accuracy", "tau", "val_tau", "delta_acc", "delta_tau"],
        ),
        (
            "robust",
            ["eps", "position", "policy", "condition"],
            [
                "accuracy",
                "tau",
                "shift",
                "early_rate",
                "exposed",
                "flip_exposed",
                "opportunity",
                "early_conditional",
            ],
        ),
        ("curves", ["policy", "param"], ["accuracy", "strokes"]),
    ]:
        df = pd.read_csv(root / f"{name}.csv")
        df["architecture"] = df.model.str.replace(r"\d+$", "", regex=True)
        grouped = df.groupby(["architecture"] + keys)
        means = grouped[metrics].mean()
        means["seeds"] = grouped.size()
        for metric in ["accuracy", "tau", "early_rate"]:
            if metric in metrics:
                means[metric + "_sd"] = grouped[metric].std()
        means.to_csv(root / f"{name}_mean.csv")
        if name == "matched":
            print(means.reset_index().query("k==3").round(5).to_string(index=False))
        if name == "curves":
            full = df.param.max()
            print(
                means.reset_index()
                .query(f"policy=='fixed' and param in [1,3,{full}]")
                .round(5)
                .to_string(index=False)
            )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
