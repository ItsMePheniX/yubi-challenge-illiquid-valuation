"""Conversions between dates and integer day ordinals (date.toordinal())."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()  # 719163


def to_ordinal(values) -> np.ndarray:
    """Convert dates / datetimes / ISO strings (scalar or array-like) to int64 ordinals."""
    dt = pd.to_datetime(pd.Series(np.atleast_1d(np.asarray(values, dtype=object))))
    days = dt.to_numpy().astype("datetime64[D]").astype(np.int64)
    return days + _EPOCH_ORDINAL


def from_ordinal(ords) -> pd.DatetimeIndex:
    """Convert int ordinals back to a normalized DatetimeIndex."""
    arr = np.atleast_1d(np.asarray(ords, dtype=np.int64)) - _EPOCH_ORDINAL
    return pd.DatetimeIndex(arr.astype("datetime64[D]"))
