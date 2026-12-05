"""Level tables used by anchors and fallbacks (spec §6.3).

Both tables are indexed by target business day: the value for day b uses observations with bd < b only.
Rows are made non-decreasing across rating ordinals (worse rating => wider spread), which keeps the anchor
monotone in rating (I12).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid.data.schemas import RATINGS
from illiquid.engine.config import EngineConfig
from illiquid.features.common import window_median

N_RATINGS = len(RATINGS)


def _fill_and_cummax(rows: np.ndarray) -> np.ndarray:
    """Per row: interpolate missing ratings (constant at the ends), then running max across ratings."""
    out = rows.copy()
    grid = np.arange(rows.shape[1], dtype=float)
    for i in range(rows.shape[0]):
        ok = np.isfinite(rows[i])
        if ok.any():
            out[i] = np.maximum.accumulate(np.interp(grid, grid[ok], rows[i, ok]))
    return out


def _expanding_rating_medians(obs: pd.DataFrame, bd_lo: int, n_bd: int) -> np.ndarray:
    out = np.full((n_bd, N_RATINGS), np.nan)
    targets = bd_lo + np.arange(n_bd)
    for r in range(N_RATINGS):
        sel = obs[obs["rating_ord"] == r].sort_values("bd", kind="stable")
        if sel.empty:
            continue
        bds, vals = sel["bd"].to_numpy(np.int64), sel["spread_bp"].to_numpy(float)
        ks = np.searchsorted(bds, targets, side="left")  # observations strictly before target
        cache: dict[int, float] = {}
        for i, k in enumerate(ks):
            if k:
                if k not in cache:
                    cache[k] = float(np.median(vals[:k]))
                out[i, r] = cache[k]
    return _fill_and_cummax(out)


@dataclass
class LevelTables:
    bd_lo: int
    rating: np.ndarray    # (n_bd, n_ratings)
    peer: np.ndarray      # (n_tenor, n_bd, n_ratings), filled + isotonic
    observed: np.ndarray  # (n_tenor, n_bd, n_ratings) bool

    @classmethod
    def build(cls, obs: pd.DataFrame, cfg: EngineConfig, horizon_bd: int | None = None) -> "LevelTables":
        if obs.empty:
            raise ValueError("LevelTables needs at least one observation")
        n_t = len(cfg.tenor_edges_y) + 1
        bd_lo = int(obs["bd"].min()) + 1
        bd_hi = max(int(obs["bd"].max()) + 1, int(horizon_bd) if horizon_bd is not None else bd_lo)
        n_bd = bd_hi - bd_lo + 1
        rating = _expanding_rating_medians(obs, bd_lo, n_bd)

        win = window_median(obs, ["tenor_b", "rating_ord"], "spread_bp", range(1, cfg.peer_window_bd + 1))
        win = win[(win["bd"] >= bd_lo) & (win["bd"] <= bd_hi)]
        raw = np.full((n_t, n_bd, N_RATINGS), np.nan)
        raw[win["tenor_b"].to_numpy(np.int64), win["bd"].to_numpy(np.int64) - bd_lo,
            win["rating_ord"].to_numpy(np.int64)] = win["med"].to_numpy(float)
        peer = np.empty_like(raw)
        observed = np.zeros(raw.shape, dtype=bool)
        for t in range(n_t):
            carried = pd.DataFrame(raw[t]).ffill(limit=cfg.peer_carry_bd).to_numpy()
            observed[t] = np.isfinite(carried)
            filled = np.where(observed[t], carried, rating)
            peer[t] = np.fmax.accumulate(filled, axis=1)
        return cls(bd_lo=bd_lo, rating=rating, peer=peer, observed=observed)

    def _index(self, bd) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(bd, dtype=np.int64) - self.bd_lo
        valid = idx >= 0
        return np.clip(idx, 0, self.rating.shape[0] - 1), valid

    def rating_level(self, rating_ord, bd) -> np.ndarray:
        idx, valid = self._index(bd)
        out = self.rating[idx, np.asarray(rating_ord, dtype=np.int64)]
        return np.where(valid, out, np.nan)

    def peer_level(self, rating_ord, tenor_b, bd) -> tuple[np.ndarray, np.ndarray]:
        idx, valid = self._index(bd)
        r, t = np.asarray(rating_ord, dtype=np.int64), np.asarray(tenor_b, dtype=np.int64)
        return np.where(valid, self.peer[t, idx, r], np.nan), valid & self.observed[t, idx, r]
