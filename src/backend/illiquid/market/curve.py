"""G-sec yield curve: Nelson–Siegel with a fixed lambda grid, PCHIP fallback, per-date book."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from illiquid.util.dates import to_ordinal

LAMBDA_GRID = np.round(np.linspace(0.25, 8.0, 63), 6)


def ns_loadings(tau, lam: float) -> np.ndarray:
    t = np.atleast_1d(np.asarray(tau, dtype=float))
    x = np.maximum(t, 1e-8) / lam
    f1 = -np.expm1(-x) / x
    f2 = f1 - np.exp(-x)
    return np.column_stack([np.ones_like(x), f1, f2])


@dataclass(frozen=True)
class NelsonSiegelCurve:
    b0: float
    b1: float
    b2: float
    lam: float
    rmse_bp: float
    method: str = "nelson_siegel"

    def yield_at(self, tau) -> np.ndarray:
        return ns_loadings(tau, self.lam) @ np.array([self.b0, self.b1, self.b2])


@dataclass(frozen=True)
class FlatCurve:
    level: float
    rmse_bp: float = 0.0
    method: str = "flat"

    def yield_at(self, tau) -> np.ndarray:
        return np.full(np.atleast_1d(np.asarray(tau, dtype=float)).shape, self.level)


@dataclass(frozen=True)
class PchipCurve:
    tenors: tuple[float, ...]
    yields: tuple[float, ...]
    rmse_bp: float = 0.0
    method: str = "pchip"
    _interp: PchipInterpolator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_interp", PchipInterpolator(np.array(self.tenors), np.array(self.yields), extrapolate=False))

    def yield_at(self, tau) -> np.ndarray:
        t = np.clip(np.atleast_1d(np.asarray(tau, dtype=float)), self.tenors[0], self.tenors[-1])
        return self._interp(t)


Curve = NelsonSiegelCurve | PchipCurve | FlatCurve


def fit_curve(tenors, yields, max_rmse_bp: float = 10.0) -> Curve:
    t = np.asarray(tenors, dtype=float)
    y = np.asarray(yields, dtype=float)
    ut, inv = np.unique(t, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    if ut.size == 1:
        return FlatCurve(float(uy[0]))
    if ut.size >= 3:
        best = None
        for lam in LAMBDA_GRID:
            x = ns_loadings(ut, lam)
            beta, *_ = np.linalg.lstsq(x, uy, rcond=None)
            rmse = float(np.sqrt(np.mean((x @ beta - uy) ** 2)) * 1e4)
            if best is None or rmse < best[0] - 1e-12:
                best = (rmse, float(lam), beta)
        if best[0] <= max_rmse_bp:
            rmse, lam, beta = best
            return NelsonSiegelCurve(float(beta[0]), float(beta[1]), float(beta[2]), lam, rmse)
    return PchipCurve(tuple(ut.tolist()), tuple(uy.tolist()))


class CurveBook:
    """Curves fitted per date; lookups carry the latest curve on or before the requested date."""

    def __init__(self, curve_df: pd.DataFrame, max_rmse_bp: float = 10.0) -> None:
        ords = to_ordinal(curve_df["date"])
        frame = pd.DataFrame({"ord": ords, "tenor": curve_df["tenor_years"].to_numpy(float), "y": curve_df["yield"].to_numpy(float)})
        frame = frame.sort_values(["ord", "tenor"], kind="stable")
        self._ords: list[int] = []
        self._curves: list[Curve] = []
        for d, g in frame.groupby("ord", sort=True):
            self._ords.append(int(d))
            self._curves.append(fit_curve(g["tenor"].to_numpy(), g["y"].to_numpy(), max_rmse_bp))
        self.dates_ord = np.array(self._ords, dtype=np.int64)

    def _index(self, date_ords) -> np.ndarray:
        d = np.atleast_1d(np.asarray(date_ords, dtype=np.int64))
        idx = np.searchsorted(self.dates_ord, d, side="right") - 1
        if np.any(idx < 0):
            raise KeyError("no G-sec curve on or before requested date")
        return idx

    def curve_on(self, date_ord) -> Curve:
        return self._curves[int(self._index(date_ord)[0])]

    def date_used(self, date_ord) -> int:
        """Ordinal of the curve that lookups on date_ord use (latest on or before it)."""
        return int(self.dates_ord[int(self._index(date_ord)[0])])

    def yields(self, date_ords, taus) -> np.ndarray:
        d, tau = np.broadcast_arrays(
            np.atleast_1d(np.asarray(date_ords, dtype=np.int64)), np.atleast_1d(np.asarray(taus, dtype=float))
        )
        idx = self._index(d)
        out = np.empty(idx.shape, dtype=float)
        for u in np.unique(idx):
            m = idx == u
            out[m] = self._curves[u].yield_at(tau[m])
        return out

    def level_slope(self, date_ords) -> tuple[np.ndarray, np.ndarray]:
        d = np.atleast_1d(np.asarray(date_ords, dtype=np.int64))
        y10 = self.yields(d, 10.0)
        y1 = self.yields(d, 1.0)
        return y10, y10 - y1
