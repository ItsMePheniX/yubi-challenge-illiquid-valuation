"""Backtest point-in-time check (I13 positive control for eval.backtest.prepare_rows).

Every backtest row only uses data strictly before its own date, so the rows built from the full history and from
history truncated at T must agree bit for bit on every row dated <= T: labels, features, anchors and outlier flags.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquid.data.loaders import read_table
from illiquid.data.validation import validate_inputs
from illiquid.engine.config import EngineConfig
from illiquid.eval.backtest import prepare_rows

CFG = EngineConfig(grid_max_configs=1, num_threads=2)


@pytest.fixture(scope="module")
def tables(small_market_dir):
    return tuple(read_table(Path(small_market_dir) / f) for f in ("bonds.csv", "trades.csv", "gsec_curve.csv"))


@pytest.fixture(scope="module")
def full(tables):
    return prepare_rows(validate_inputs(*tables), CFG)


@pytest.mark.parametrize("frac", [0.4, 0.6])
def test_backtest_rows_are_identical_under_truncation(tables, full, frac):
    bonds, trades, curve = tables
    full_rows, full_labels = full
    td, cd = pd.to_datetime(trades["trade_date"]), pd.to_datetime(curve["date"])
    dates = np.sort(td.unique())
    t = pd.Timestamp(dates[int(frac * len(dates))])
    trunc_rows, trunc_labels = prepare_rows(validate_inputs(bonds, trades[td <= t], curve[cd <= t]), CFG)

    expect = full_rows[full_rows["ord"] <= t.toordinal()].reset_index(drop=True)
    got = trunc_rows.reset_index(drop=True)
    assert len(got) > 500
    pd.testing.assert_frame_equal(got, expect[got.columns], check_exact=True)

    flags = full_labels.prints[["trade_id", "outlier"]].merge(
        trunc_labels.prints[["trade_id", "outlier"]], on="trade_id", suffixes=("_full", "_trunc"))
    assert len(flags) == len(trunc_labels.prints)
    assert (flags["outlier_full"] == flags["outlier_trunc"]).all()
