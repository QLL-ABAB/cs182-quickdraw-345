"""Paired offline evaluation of the stored candidate trajectories."""

import sys
from pathlib import Path

import numpy as np

from src.evaluation.clean import save, streams
from src.evaluation.perturb import POSITIONS, choose


def rate(x, mask):
    return x[mask].mean() if mask.any() else np.nan


def contrast(x):
    # Paired bootstrap of ternary differences via sufficient counts.
    x = x.astype(int)
    n = len(x)
    if not n:
        return np.nan, np.nan, np.nan
    counts = np.bincount(x + 1, minlength=3)
    draws = np.random.default_rng(42).multinomial(n, counts / n, size=5000)
    return x.mean(), *np.quantile((draws[:, 2] - draws[:, 0]) / n, [0.025, 0.975])


def analyze(root):
    z = dict(np.load(root / "data.npz"))
    results = []
    comparisons = []
    defenses = []
    cases = []
    for eps in [8, 4]:
        for loc in POSITIONS:
            data = dict(np.load(root / f"attack_{eps}_{loc}.npz"))
            for seed in [42, 43, 44]:
                base = None
                for mode in ["gray", "aug"]:
                    tag = f"{mode}{seed}"
                    v, s = streams(root, z, tag)
                    np.testing.assert_equal(data["ids"], s.ids)
                    for method in ["confidence", "stable"]:
                        q = v.match(method, v.t[v.stop("fixed", 3)].mean())
                        clean = s.stop(method, q)
                        t0 = s.t[clean]
                        y = s.y
                        pred0 = s.pred[clean]
                        ok = pred0 == y
                        pos = data["pos"] + 1
                        exposed = pos <= t0
                        earlier = pos < t0
                        a = data[f"{tag}_{method}"]
                        assert np.isfinite(a).all()
                        assert (a[:, :, 0] >= 1).all() and (
                            a[:, :, 0] <= s.n[:, None]
                        ).all()
                        assert (a[~exposed, :, 0] == t0[~exposed, None]).all()
                        assert (a[~exposed, :, 1] == pred0[~exposed, None]).all()
                        best = np.array(
                            [
                                choose(r[:, 0], r[:, 1], r[:, 3], yy, t)
                                for r, yy, t in zip(a, y, t0)
                            ]
                        )
                        if base is None:
                            transfer = best
                        trials = dict(
                            clean=np.column_stack(
                                [t0, pred0, s.conf[clean], s.p[clean, y]]
                            ),
                            random=a[:, 0],
                            search=a[np.arange(len(a)), best],
                            transfer=a[np.arange(len(a)), transfer],
                        )
                        meta = dict(eps=eps, position=loc, model=tag, policy=method)
                        for name, r in trials.items():
                            t, pred = r[:, :2].astype(int).T
                            wrong = pred != y
                            early = wrong & (t < t0)
                            assert not (early & ~earlier).any()
                            if loc == "last":
                                assert not early.any() and (t == t0).all()
                            if name == "random":
                                random_error = wrong
                                random_early = early
                            if name == "search":
                                assert (wrong >= random_error).all() and (
                                    early >= random_early
                                ).all()
                                for metric, delta, mask in [
                                    (
                                        "error_search_minus_random",
                                        wrong.astype(int) - random_error,
                                        np.ones_like(ok),
                                    ),
                                    (
                                        "early_search_minus_random",
                                        early.astype(int) - random_early,
                                        ok,
                                    ),
                                ]:
                                    diff, lower, upper = contrast(delta[mask])
                                    comparisons.append(
                                        dict(
                                            **meta,
                                            metric=metric,
                                            n=mask.sum(),
                                            diff=diff,
                                            lo=lower,
                                            hi=upper,
                                        )
                                    )
                                if base is None:
                                    base = (wrong, early, ok, earlier)
                                elif mode == "aug" or method == "stable":
                                    w0, e0, c0, b0 = base
                                    for metric, delta, mask in [
                                        (
                                            "error",
                                            wrong.astype(int) - w0,
                                            np.ones_like(ok),
                                        ),
                                        (
                                            "early_common_correct",
                                            early.astype(int) - e0,
                                            ok & c0,
                                        ),
                                        (
                                            "early_common_opportunity",
                                            early.astype(int) - e0,
                                            ok & c0 & earlier & b0,
                                        ),
                                    ]:
                                        diff, lower, upper = contrast(delta[mask])
                                        defenses.append(
                                            dict(
                                                **meta,
                                                metric=metric,
                                                n=mask.sum(),
                                                diff=diff,
                                                lo=lower,
                                                hi=upper,
                                            )
                                        )
                                if (
                                    tag == "gray42"
                                    and method == "confidence"
                                    and eps == 8
                                ):
                                    for i in np.flatnonzero(ok & early):
                                        cases.append(
                                            dict(
                                                **meta,
                                                id=z["ids"][s.ids[i]],
                                                index=s.ids[i],
                                                stroke=pos[i],
                                                points=data["m"][i],
                                                candidate=best[i],
                                                label=z["names"][y[i]],
                                                wrong=z["names"][pred[i]],
                                                tau=t0[i],
                                                new_tau=t[i],
                                                confidence=r[i, 2],
                                            )
                                        )
                            results.append(
                                dict(
                                    **meta,
                                    condition=name,
                                    n=len(ok),
                                    accuracy=1 - wrong.mean(),
                                    tau=t.mean(),
                                    shift=(t - t0).mean(),
                                    earlier=(t < t0).mean(),
                                    later=(t > t0).mean(),
                                    clean_correct=ok.sum(),
                                    early_errors=(early & ok).sum(),
                                    early_rate=rate(early, ok),
                                    exposed=exposed.sum(),
                                    exposed_correct=(exposed & ok).sum(),
                                    flip_exposed=rate(wrong, exposed & ok),
                                    opportunity=(earlier & ok).sum(),
                                    early_conditional=rate(early, earlier & ok),
                                    mean_points=data["m"].mean(),
                                )
                            )
    for filename, rows in zip(
        ["robust", "search_delta", "defense_delta"], [results, comparisons, defenses]
    ):
        save(root / f"{filename}.csv", rows)
    if cases:
        save(root / "attack_cases.csv", cases)
    print(
        len(results),
        "conditions verified,",
        len(cases),
        "premature examples (may repeat across positions)",
    )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
