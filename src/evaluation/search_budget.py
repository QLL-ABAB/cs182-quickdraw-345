"""Separate candidate selection, edit position, and whether an earlier stop is possible."""

import sys
from pathlib import Path

import numpy as np

from src.evaluation.clean import save, streams
from src.evaluation.perturb import POSITIONS
from src.evaluation.robust import contrast, rate


def sweep(root, out):
    z = dict(np.load(root / "data.npz"))
    rows = []
    shared = []
    scales = []
    for eps in [4, 8]:
        attacks = {
            loc: dict(np.load(root / f"attack_{eps}_{loc}.npz")) for loc in POSITIONS
        }
        ids = attacks["first"]["ids"]
        begin = z["b"][ids]

        def span(i, last):
            points = z["xy"][z["p"][i] : z["p"][last + 1]]
            return max(1.0, np.ptp(points, axis=0).max())

        ratio = np.array(
            [
                span(i, i) / span(i, i + j)
                for i, j in zip(begin, attacks["critical"]["pos"])
            ]
        )
        assert (ratio <= 1).all()
        for mode in ["gray", "aug"]:
            for seed in [42, 43, 44]:
                tag = f"{mode}{seed}"
                v, s = streams(root, z, tag)
                q = v.match("confidence", v.t[v.stop("fixed", 3)].mean())
                stop = s.stop("confidence", q)
                clean = s.ok[stop]
                t = s.t[stop]
                opportunities = {}
                successes = {}
                for loc, a in attacks.items():
                    assert np.array_equal(a["ids"], s.ids)
                    assert np.array_equal(a["m"], attacks["first"]["m"])
                    trial = a[tag + "_confidence"]
                    wrong = trial[:, :, 1] != s.y[:, None]
                    early = wrong & (trial[:, :, 0] < t[:, None])
                    opp = clean & (a["pos"] + 1 < t)
                    assert not early[clean & ~opp].any()
                    successes[loc] = early.any(1)
                    opportunities[loc] = opp
                    for budget in [1, 2, 4, 8, 12]:
                        # Any premature error beats a later error. No tie-break affects this metric.
                        hit = early[:, :budget].any(1)
                        rows.append(
                            dict(
                                seed=seed,
                                mode=mode,
                                eps=eps,
                                location=loc,
                                candidates=budget,
                                n_correct=clean.sum(),
                                n_opportunity=opp.sum(),
                                random_mean=early[clean].mean(),
                                random_conditional=rate(early.mean(1), opp),
                                search_rate=rate(hit, clean),
                                search_conditional=rate(hit, opp),
                                search_wrong_rate=wrong[:, :budget].any(1).mean(),
                            )
                        )
                mask = (
                    opportunities["first"]
                    & opportunities["critical"]
                    & (attacks["critical"]["pos"] > 0)
                )
                f, c = successes["first"], successes["critical"]
                for title, binmask in [
                    ("below_half", ratio < 0.5),
                    ("intermediate", (ratio >= 0.5) & (ratio < 0.9)),
                    ("near_equal", ratio >= 0.9),
                ]:
                    match = mask & binmask
                    d, lo, hi = contrast((f.astype(int) - c)[match])
                    scales.append(
                        dict(
                            mode=mode,
                            eps=eps,
                            seed=seed,
                            span_ratio=title,
                            n=match.sum(),
                            first=rate(f, match),
                            critical=rate(c, match),
                            delta=d,
                            lo=lo,
                            hi=hi,
                        )
                    )
                d, lo, hi = contrast((f.astype(int) - c)[mask])
                shared.append(
                    dict(
                        mode=mode,
                        eps=eps,
                        seed=seed,
                        n=mask.sum(),
                        first=rate(f, mask),
                        critical=rate(c, mask),
                        delta=d,
                        lo=lo,
                        hi=hi,
                    )
                )
    save(out / "scale_pairs.csv", scales)
    save(out / "search_sweep.csv", rows)
    save(out / "position_pairs.csv", shared)
    print(len(rows), "conditions and", len(shared), "matched-position contrasts")


if __name__ == "__main__":
    sweep(*map(Path, sys.argv[1:]))
