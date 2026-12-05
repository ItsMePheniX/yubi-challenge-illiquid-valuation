from datetime import date

import numpy as np
import pandas as pd
import pytest

from illiquid.engine.config import EngineConfig
from illiquid.features.common import (
    WindowSum, bday_number, liquidity_bucket, next_bday_ord, tenor_bucket, window_median,
)


def o(s: str) -> int:
    return date.fromisoformat(s).toordinal()


def test_bday_number_weekend_maps_to_following_monday():
    b = bday_number([o("2025-04-25"), o("2025-04-26"), o("2025-04-27"), o("2025-04-28")])
    assert b[1] == b[2] == b[3] == b[0] + 1


def test_next_bday_ord():
    assert next_bday_ord(o("2025-04-25")) == o("2025-04-28")  # Fri -> Mon
    assert next_bday_ord(o("2025-04-26")) == o("2025-04-28")  # Sat -> Mon
    assert next_bday_ord(o("2025-04-28")) == o("2025-04-29")  # Mon -> Tue


def test_tenor_bucket_edges():
    got = tenor_bucket([0.5, 1.0, 2.9, 3.0, 7.0, 10.0, 25.0], (1.0, 3.0, 5.0, 10.0))
    assert got.tolist() == [0, 1, 1, 2, 3, 4, 4]


def test_liquidity_bucket_including_never_traded():
    assert liquidity_bucket([0, 5, 6, 30, 31, 90, 91, np.nan]).tolist() == [1, 1, 2, 2, 3, 3, 4, 4]


def test_window_sum_matches_brute_force():
    rng = np.random.default_rng(0)
    keys, bds, vals = rng.integers(0, 5, 300), rng.integers(10, 60, 300), rng.normal(size=300)
    ws = WindowSum(keys, bds, vals)
    qk, lo = rng.integers(0, 6, 50), rng.integers(0, 70, 50)
    hi = lo + rng.integers(0, 30, 50)
    want = [vals[(keys == k) & (bds >= a) & (bds < b)].sum() for k, a, b in zip(qk, lo, hi)]
    np.testing.assert_allclose(ws.sum(qk, lo, hi), want, atol=1e-9)


def test_window_median_uses_only_offsets_before_target():
    f = pd.DataFrame({"g": [0, 0, 0], "bd": [10, 11, 12], "v": [1.0, 2.0, 30.0]})
    t = window_median(f, ["g"], "v", range(1, 3))  # target bd sees rows at bd-1 and bd-2
    row = t[t["bd"] == 12].iloc[0]
    assert row["med"] == 1.5 and row["cnt"] == 2
    assert 10 not in t["bd"].tolist()


def test_engine_config_validation_and_hash():
    assert EngineConfig().config_hash() == EngineConfig().config_hash()
    assert EngineConfig().config_hash() != EngineConfig(seed=1).config_hash()
    with pytest.raises(ValueError):
        EngineConfig(levels=(0.9, 0.8))
    with pytest.raises(ValueError):
        EngineConfig(grid_max_configs=13)
    with pytest.raises(ValueError):
        EngineConfig(quantiles=(0.1, 0.4, 0.9))
