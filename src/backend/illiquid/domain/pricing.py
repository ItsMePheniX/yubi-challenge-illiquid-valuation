"""Vectorised bond pricing and a safeguarded Newton yield solver.

Discounting convention: dirty = sum(CF_k / (1 + y/f) ** t_k) where t_k = w + k is measured in
coupon periods and w is the actual-day fraction of the current period still to run. Zero-coupon
bonds use annual compounding with t in ACT/365F years.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount, days_30_360
from illiquid.domain.schedule import BondSchedule, build_schedule


@dataclass(frozen=True)
class CashflowBatch:
    times: np.ndarray    # (n, K) discount exponents; 0 where padded
    amounts: np.ndarray  # (n, K) cash flows per 100 face; 0 where padded
    freq: np.ndarray     # (n,) compounding frequency
    accrued: np.ndarray  # (n,) accrued interest per 100 face


@dataclass(frozen=True)
class PriceResult:
    clean: float
    dirty: float
    accrued: float


def _accrual_ratio(dc: DayCount, start: np.ndarray, settle: np.ndarray, end: np.ndarray) -> np.ndarray:
    if dc is DayCount.THIRTY_360:
        num = np.array(
            [days_30_360(date.fromordinal(int(a)), date.fromordinal(int(b))) for a, b in zip(start, settle)],
            dtype=float,
        )
        den = np.array(
            [days_30_360(date.fromordinal(int(a)), date.fromordinal(int(b))) for a, b in zip(start, end)],
            dtype=float,
        )
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return (settle - start) / (end - start)


def cashflow_batch(schedule: BondSchedule, settle_ords: np.ndarray) -> CashflowBatch:
    settle = np.atleast_1d(np.asarray(settle_ords, dtype=np.int64))
    n = settle.size
    if np.any(settle < schedule.issue_ord) or np.any(settle >= schedule.maturity_ord):
        raise ValueError("settlement date outside bond life [issue, maturity)")

    if schedule.is_zero:
        times = ((schedule.maturity_ord - settle) / 365.0)[:, None]
        return CashflowBatch(times, np.full((n, 1), 100.0), np.ones(n), np.zeros(n))

    m = schedule.ends.size
    idx = np.searchsorted(schedule.ends, settle, side="right")  # first payment strictly after settle
    end_i = schedule.ends[idx]
    ref_i = schedule.ref_starts[idx]
    acc_i = schedule.accrual_starts[idx]
    w = (end_i - settle) / (end_i - ref_i)
    offset = np.arange(m)[None, :] - idx[:, None]
    alive = offset >= 0
    times = np.where(alive, w[:, None] + offset, 0.0)
    amounts = np.where(alive, (schedule.coupons + schedule.principal)[None, :], 0.0)
    accrued = schedule.coupons[idx] * _accrual_ratio(schedule.day_count, acc_i, settle, end_i)
    return CashflowBatch(times, amounts, np.full(n, float(schedule.freq)), accrued)


def concat_batches(batches: list[CashflowBatch]) -> CashflowBatch:
    k = max(b.times.shape[1] for b in batches)

    def pad(a: np.ndarray) -> np.ndarray:
        return np.pad(a, ((0, 0), (0, k - a.shape[1])))

    return CashflowBatch(
        times=np.vstack([pad(b.times) for b in batches]),
        amounts=np.vstack([pad(b.amounts) for b in batches]),
        freq=np.concatenate([b.freq for b in batches]),
        accrued=np.concatenate([b.accrued for b in batches]),
    )


def _base(batch: CashflowBatch, ytm) -> np.ndarray:
    y = np.broadcast_to(np.asarray(ytm, dtype=float), batch.freq.shape)
    base = 1.0 + y / batch.freq
    if np.any(base <= 0):
        raise ValueError("yield must be greater than -frequency")
    return base


def dirty_price(batch: CashflowBatch, ytm) -> np.ndarray:
    base = _base(batch, ytm)
    return (batch.amounts * base[:, None] ** (-batch.times)).sum(axis=1)


def clean_price(batch: CashflowBatch, ytm) -> np.ndarray:
    return dirty_price(batch, ytm) - batch.accrued


def _dirty_and_derivative(batch: CashflowBatch, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    base = 1.0 + y / batch.freq
    disc = base[:, None] ** (-batch.times)
    price = (batch.amounts * disc).sum(axis=1)
    deriv = -(batch.amounts * batch.times * disc / base[:, None]).sum(axis=1) / batch.freq
    return price, deriv


def yield_from_clean(batch: CashflowBatch, clean, tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    target = np.asarray(clean, dtype=float) + batch.accrued
    n = target.size
    lo = -0.99 * batch.freq
    hi = np.ones(n)
    for _ in range(12):  # expand the upper bracket for very low prices
        p_hi, _ = _dirty_and_derivative(batch, hi)
        need = p_hi > target
        if not need.any():
            break
        hi = np.where(need, hi * 2.0, hi)
    p_lo, _ = _dirty_and_derivative(batch, lo)
    p_hi, _ = _dirty_and_derivative(batch, hi)
    solvable = (target > 0) & (p_lo >= target) & (p_hi <= target)

    y = np.clip(np.full(n, 0.08), lo + 1e-9, hi)
    converged = np.zeros(n, dtype=bool)
    prev_abs_f = np.full(n, np.inf)
    for _ in range(max_iter):
        active = ~converged
        p, dp = _dirty_and_derivative(batch, y)
        f = p - target
        abs_f = np.abs(f)
        lo = np.where(active & (f > 0), y, lo)
        hi = np.where(active & (f < 0), y, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = y - f / dp
        # bisect when Newton leaves the bracket, is non-finite, or fails to at least halve |f| (crawling)
        slow = abs_f > 0.5 * prev_abs_f
        outside = (y_new <= lo) | (y_new >= hi) | ~np.isfinite(y_new) | slow
        y_new = np.where(outside, 0.5 * (lo + hi), y_new)
        converged = converged | (active & (np.abs(y_new - y) < tol))
        y = np.where(active, y_new, y)  # latch: converged elements are frozen
        prev_abs_f = np.where(active, abs_f, prev_abs_f)
        if converged[solvable].all():
            break
    return np.where(solvable & converged, y, np.nan)


def price_from_yield(bond: Bond, settle: date, ytm: float) -> PriceResult:
    batch = cashflow_batch(build_schedule(bond), np.array([settle.toordinal()]))
    dirty = float(dirty_price(batch, ytm)[0])
    accrued = float(batch.accrued[0])
    return PriceResult(clean=dirty - accrued, dirty=dirty, accrued=accrued)


def yield_from_price(bond: Bond, settle: date, clean: float) -> float:
    batch = cashflow_batch(build_schedule(bond), np.array([settle.toordinal()]))
    y = float(yield_from_clean(batch, np.array([clean]))[0])
    if np.isnan(y):
        raise ValueError(f"{bond.bond_id}: no yield solves clean price {clean}")
    return y
