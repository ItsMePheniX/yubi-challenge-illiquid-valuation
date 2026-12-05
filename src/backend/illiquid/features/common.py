"""Shared helpers for the point-in-time pipeline: business-day numbers, buckets, windowed statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPOCH_ORD = 719163  # date(1970, 1, 1).toordinal()
_BD_ORIGIN = np.datetime64("1970-01-05", "D")  # a Monday
BUCKET_LABELS = {1: "L1", 2: "L2", 3: "L3", 4: "L4"}


def ords_to_datetime64(ords) -> np.ndarray:
    return (np.asarray(ords, dtype=np.int64) - _EPOCH_ORD).astype("datetime64[D]")


def bday_number(ords) -> np.ndarray:
    """Mon-Fri business-day number. Weekend dates share the following Monday's number."""
    d = ords_to_datetime64(np.atleast_1d(np.asarray(ords, dtype=np.int64)))
    return np.busday_count(_BD_ORIGIN, d).astype(np.int64)


def bday_to_ord(bds) -> np.ndarray:
    """Inverse of bday_number on business days: the Mon-Fri date ordinal carrying each business-day number."""
    d = np.busday_offset(_BD_ORIGIN, np.atleast_1d(np.asarray(bds, dtype=np.int64)), roll="forward")
    return d.astype(np.int64) + _EPOCH_ORD


def next_bday_ord(ord_: int) -> int:
    nxt = np.busday_offset(ords_to_datetime64([int(ord_) + 1])[0], 0, roll="forward")
    return int(nxt.astype(np.int64)) + _EPOCH_ORD


def tenor_bucket(tau_years, edges) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=float), np.asarray(tau_years, dtype=float), side="right").astype(np.int64)


def liquidity_bucket(days_since, edges=(5, 30, 90)) -> np.ndarray:
    d = np.asarray(days_since, dtype=float)
    out = np.full(d.shape, 4, dtype=np.int64)
    with np.errstate(invalid="ignore"):
        out[d <= edges[2]] = 3
        out[d <= edges[1]] = 2
        out[d <= edges[0]] = 1
    return out


class WindowSum:
    """Sum of `values` per non-negative integer key over business-day windows [lo, hi).

    The running sum restarts at 0 for every key, so a window's value depends only on that key's rows up to
    `hi` (bit-for-bit). A single cumulative sum across all keys would let later rows of lower keys shift the
    float rounding of earlier windows, which breaks exact point-in-time reproducibility.
    """

    def __init__(self, keys, bds, values) -> None:
        k = np.asarray(keys, dtype=np.int64)
        b = np.asarray(bds, dtype=np.int64)
        if k.size and (k.min() < 0 or b.min() < 0):
            raise ValueError("keys and business days must be non-negative")
        ck = (k << 32) + b
        order = np.argsort(ck, kind="stable")
        self._ck = ck[order]
        self._key = k[order]
        v = np.asarray(values, dtype=float)[order]
        # inclusive per-key running sum; groupby.cumsum accumulates each group sequentially from 0
        self._cs = pd.Series(v).groupby(self._key, sort=False).cumsum().to_numpy(dtype=float)

    def _prefix(self, key: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Sum of `key`'s rows strictly before sorted position `pos` (0 if none)."""
        prev = pos - 1
        safe = np.maximum(prev, 0)
        same = (prev >= 0) & (self._key[safe] == key) if self._key.size else np.zeros(pos.shape, dtype=bool)
        return np.where(same, self._cs[safe] if self._cs.size else 0.0, 0.0)

    def sum(self, keys, lo, hi) -> np.ndarray:
        key = np.asarray(keys, dtype=np.int64)
        k = key << 32
        lo = np.maximum(np.asarray(lo, dtype=np.int64), 0)
        hi = np.maximum(np.asarray(hi, dtype=np.int64), lo)
        a = np.searchsorted(self._ck, k + lo, side="left")
        b = np.searchsorted(self._ck, k + hi, side="left")
        return self._prefix(key, b) - self._prefix(key, a)


def window_median(frame: pd.DataFrame, key_cols: list[str], value_col: str, offsets) -> pd.DataFrame:
    """For each (keys, target bd): median and count of rows whose bd + offset == target bd."""
    offs = np.asarray(list(offsets), dtype=np.int64)
    cols = list(key_cols) + ["bd", "med", "cnt"]
    if frame.empty or offs.size == 0:
        return pd.DataFrame(columns=cols)
    data = {c: np.repeat(frame[c].to_numpy(), offs.size) for c in key_cols}
    data["bd"] = (frame["bd"].to_numpy(np.int64)[:, None] + offs[None, :]).ravel()
    data["v"] = np.repeat(frame[value_col].to_numpy(float), offs.size)
    ex = pd.DataFrame(data)
    ex = ex[np.isfinite(ex["v"])]
    out = ex.groupby(list(key_cols) + ["bd"], sort=True)["v"].agg(med="median", cnt="size").reset_index()
    return out[cols]
