"""Ragged prefix streams. Stop indices are local to the flattened stream."""

import numpy as np


class Stream:
    def __init__(self, z, p, part):
        self.ids = np.flatnonzero(z["split"] == part)
        self.y = z["y"][self.ids]
        self.n = np.diff(z["b"])[self.ids]
        self.end = np.cumsum(self.n) - 1
        self.start = self.end - self.n + 1
        self.owner = np.repeat(np.arange(len(self.ids)), self.n)
        self.t = np.arange(len(self.owner)) - self.start[self.owner] + 1
        self.rows = z["b"][self.ids[self.owner]] + self.t - 1
        self.p = p[self.rows]
        assert np.allclose(self.p.sum(1), 1)
        self.pred = self.p.argmax(1)
        self.conf = self.p.max(1)
        self.ok = self.pred == self.y[self.owner]
        self.stable = (self.t > 1) & (self.pred == np.roll(self.pred, 1))

    def score(self, method):
        if method == "confidence":
            return self.conf
        if method == "stable":
            return np.where(self.stable, self.conf, -np.inf)
        if method == "value":
            return -self.value
        raise ValueError(method)

    def stop(self, method, param):
        if method == "fixed":
            return np.minimum(self.start + int(param) - 1, self.end)
        hit = self.score(method) >= param
        hit[self.end] = True
        return np.minimum.reduceat(
            np.where(hit, np.arange(len(hit)), len(hit)), self.start
        )

    def match(self, method, budget):
        # Accuracy is deliberately absent from the search.
        lo, hi = -2.0, 2.0
        for _ in range(32):
            mid = (lo + hi) / 2
            if self.t[self.stop(method, mid)].mean() < budget:
                lo = mid
            else:
                hi = mid
        return min(
            [lo, hi], key=lambda q: abs(self.t[self.stop(method, q)].mean() - budget)
        )

    def features(self):
        p = self.p
        top = np.sort(p, axis=1)
        prev = np.roll(p, 1, axis=0)
        prev[self.start] = 1 / p.shape[1]
        return np.column_stack(
            [
                self.t,
                self.conf,
                top[:, -1] - top[:, -2],
                -(p * np.log(p.clip(1e-12))).sum(1),
                self.stable,
                self.conf - prev.max(1),
                abs(p - prev).sum(1),
                p,
            ]
        )


def learn_value(root, z, tag="gray42"):
    from sklearn.ensemble import HistGradientBoostingRegressor

    p = sum(np.load(root / f"{tag}_fold{i}_probs.npy") for i in range(3))
    s = Stream(z, p, 0)
    idx = np.flatnonzero(s.t < s.n[s.owner])
    gain = s.ok[idx + 1].astype(float) - s.ok[idx]
    model = HistGradientBoostingRegressor(
        max_iter=120,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        learning_rate=0.07,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )
    model.fit(s.features()[idx], gain)
    print("OOF wait transitions (-1,0,1)", np.bincount(gain.astype(int) + 1))
    return model
