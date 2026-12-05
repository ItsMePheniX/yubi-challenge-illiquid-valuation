"""Split conformal calibration (spec §6.6): CQR scores, per-liquidity-bucket (Mondrian) quantiles with a pooled
fallback, nested levels, and Adaptive Conformal Inference (Gibbs & Candes, 2021) for online evaluation."""

from __future__ import annotations

import math

import numpy as np


def finite_sample_quantile(scores, level: float) -> tuple[float, bool]:
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    if n == 0:
        raise ValueError("no calibration scores")
    k = math.ceil((n + 1) * level - 1e-9)
    if k <= n:
        return float(s[max(k, 1) - 1]), True
    top = float(s[-1])
    return top + max(abs(top), 1.0), False


class ConformalCalibrator:
    def __init__(self, levels, min_samples: int = 50) -> None:
        self.levels = tuple(float(x) for x in levels)
        self.min_samples = int(min_samples)
        self._pooled: np.ndarray | None = None
        self._by_bucket: dict[int, np.ndarray] = {}

    def fit(self, lo, hi, y, buckets) -> "ConformalCalibrator":
        lo, hi, y = (np.asarray(a, dtype=float) for a in (lo, hi, y))
        b = np.asarray(buckets, dtype=np.int64)
        scores = np.maximum(lo - y, y - hi)
        ok = np.isfinite(scores)
        scores, b = scores[ok], b[ok]
        if scores.size == 0:
            raise ValueError("no finite calibration samples")
        self._pooled = np.sort(scores)
        self._by_bucket = {int(k): np.sort(scores[b == k]) for k in np.unique(b)}
        return self

    def _scores_for(self, bucket: int) -> tuple[np.ndarray, bool]:
        if self._pooled is None:
            raise RuntimeError("calibrator is not fitted")
        s = self._by_bucket.get(int(bucket))
        if s is None or s.size < self.min_samples:
            return self._pooled, True
        return s, False

    def adjustment(self, bucket: int, level: float) -> float:
        return finite_sample_quantile(self._scores_for(bucket)[0], level)[0]

    def intervals_at(self, levels, lo, hi, point, buckets) -> tuple[np.ndarray, np.ndarray]:
        levels = [float(x) for x in levels]
        lo, hi, point = (np.asarray(a, dtype=float) for a in (lo, hi, point))
        b = np.asarray(buckets, dtype=np.int64)
        Q = np.empty((b.size, len(levels)))
        for k in np.unique(b):
            Q[b == k] = [self.adjustment(int(k), lv) for lv in levels]
        if levels == sorted(levels):
            Q = np.maximum.accumulate(Q, axis=1)
        lower = np.minimum(lo[:, None] - Q, point[:, None])
        upper = np.maximum(hi[:, None] + Q, point[:, None])
        return lower, upper

    def intervals(self, lo, hi, point, buckets) -> tuple[np.ndarray, np.ndarray]:
        return self.intervals_at(self.levels, lo, hi, point, buckets)

    def summary(self) -> list[dict]:
        """Per bucket: `n` = that bucket's own calibration scores; `n_used` = scores actually used for its
        quantiles (the pooled n when the bucket falls back to pooled scores)."""
        rows = []
        for k in sorted(self._by_bucket) + ["pooled"]:
            scores, pooled = (self._pooled, True) if k == "pooled" else self._scores_for(k)
            entry = {"bucket": k, "n": int(self._by_bucket[k].size) if k != "pooled" else int(scores.size),
                     "n_used": int(scores.size), "uses_pooled": bool(pooled and k != "pooled")}
            for lv in self.levels:
                q, ok = finite_sample_quantile(scores, lv)
                entry[f"q_{round(lv * 100)}"] = q
                entry[f"guaranteed_{round(lv * 100)}"] = ok
            rows.append(entry)
        return rows

    def all_guaranteed(self) -> bool:
        """True when every bucket's (or the pooled) score set is large enough for every level's finite-sample
        rank, i.e. no level fell back to the inflated max-score bound. Unseen buckets use the pooled scores."""
        return all(e[f"guaranteed_{round(lv * 100)}"] for e in self.summary() for lv in self.levels)


class AdaptiveAlpha:
    def __init__(self, target_alpha: float, gamma: float) -> None:
        self.target = float(target_alpha)
        self.gamma = float(gamma)
        self.alpha_t = float(target_alpha)

    def level(self, lo: float = 0.5, hi: float = 0.999) -> float:
        return float(np.clip(1.0 - self.alpha_t, lo, hi))

    def update(self, err: float) -> None:
        self.alpha_t += self.gamma * (self.target - float(err))
