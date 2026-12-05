"""Approach C: matrix pricing from recent peer spreads (spec §6.5)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from illiquid.features.builder import FeatureContext
from illiquid.features.common import window_median

_FINE = ["rating_ord", "tenor_b", "sector"]
_COARSE = ["rating_ord", "tenor_b"]


class MatrixBaseline:
    def __init__(self, ctx: FeatureContext) -> None:
        cfg = ctx.cfg
        offsets = range(1, cfg.baseline_window_bd + 1)
        fine = window_median(ctx.obs, _FINE, "spread_bp", offsets)
        self._fine = fine[fine["cnt"] >= cfg.baseline_min_peers][_FINE + ["bd", "med"]]
        self._coarse = window_median(ctx.obs, _COARSE, "spread_bp", offsets)[_COARSE + ["bd", "med"]]
        self._ctx = ctx

    def with_context(self, ctx: FeatureContext) -> "MatrixBaseline":
        """Same fitted tables, static lookups from ctx (used when ad-hoc term sheets extend the static table)."""
        other = copy.copy(self)
        other._ctx = ctx
        return other

    @staticmethod
    def _merge(q: pd.DataFrame, table: pd.DataFrame, keys: list[str]) -> np.ndarray:
        if table.empty:
            return np.full(len(q), np.nan)
        t = table.astype({"rating_ord": np.int64, "tenor_b": np.int64, "bd": np.int64})
        return q[keys + ["bd"]].merge(t, on=keys + ["bd"], how="left")["med"].to_numpy(dtype=float)

    def point(self, feats: pd.DataFrame) -> np.ndarray:
        q = pd.DataFrame({
            "rating_ord": feats["rating_ord"].to_numpy(np.int64),
            "tenor_b": feats["tenor_b"].to_numpy(np.int64),
            "sector": self._ctx.static.loc[feats["bond_id"].to_numpy(), "sector"].to_numpy(),
            "bd": feats["bd"].to_numpy(np.int64),
        })
        fine = self._merge(q, self._fine, _FINE)
        coarse = self._merge(q, self._coarse, _COARSE)
        rating = self._ctx.levels.rating_level(q["rating_ord"].to_numpy(), q["bd"].to_numpy())
        return np.where(np.isfinite(fine), fine, np.where(np.isfinite(coarse), coarse, rating))
