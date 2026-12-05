from datetime import date, timedelta

import numpy as np
import pytest

from illiquid.engine.config import EngineConfig
from illiquid.engine.outputs import output_columns
from illiquid.engine.valuation import ValuationEngine, default_valuation_date
from illiquid.util.dates import to_ordinal

CFG = EngineConfig(grid_max_configs=1, num_threads=2)


@pytest.fixture(scope="module")
def engine(small_inputs):
    return ValuationEngine(small_inputs, CFG).fit(default_valuation_date(small_inputs))


def live_ids(inputs, v: date) -> set[str]:
    b = inputs.bonds
    ok = (to_ordinal(b["issue_date"]) <= v.toordinal()) & (to_ordinal(b["maturity_date"]) > v.toordinal())
    return set(b.loc[ok, "bond_id"])


def test_default_valuation_date_is_next_business_day(small_inputs):
    last = small_inputs.trades["trade_date"].max().date()
    v = default_valuation_date(small_inputs)
    assert v > last and v.weekday() < 5 and (v - last).days <= 3


@pytest.mark.parametrize("model", ["A", "C"])
def test_values_every_live_bond_with_finite_numbers(engine, small_inputs, model):
    out = engine.value(model=model)
    assert list(out.columns) == output_columns(CFG.levels)
    assert set(out["bond_id"]) == live_ids(small_inputs, engine.as_of)
    numeric = out.select_dtypes("number").drop(columns=["days_since_trade"])
    assert np.isfinite(numeric.to_numpy()).all()
    assert (out["spread_lo_90"] <= out["point_spread_bp"]).all() and (out["point_spread_bp"] <= out["spread_hi_90"]).all()
    assert set(out["liquidity_bucket"]) <= {"L1", "L2", "L3", "L4"}


def test_subset_and_errors(engine, small_inputs):
    some = sorted(live_ids(small_inputs, engine.as_of))[:3]
    assert engine.value(bond_ids=some)["bond_id"].tolist() == some
    with pytest.raises(KeyError):
        engine.value(bond_ids=["NOT_A_BOND"])
    with pytest.raises(ValueError):
        engine.value(as_of=engine.as_of + timedelta(days=1))
    with pytest.raises(RuntimeError):
        ValuationEngine(small_inputs, CFG).value()


def test_fit_errors(small_inputs):
    first_trade = small_inputs.trades["trade_date"].min().date()
    with pytest.raises(ValueError, match="no usable trades"):
        ValuationEngine(small_inputs, CFG).fit(first_trade)
    with pytest.raises(ValueError, match="no G-sec curve"):
        ValuationEngine(small_inputs, CFG).fit(date(2000, 1, 3))


def test_report_fields(engine):
    r = engine.report
    for key in ("as_of", "curve_date_used", "curve_staleness_bd", "n_trades_used", "n_prints", "n_outliers",
                "n_dropped", "n_obs", "n_train", "n_calib", "split", "gbm_params", "gbm_param_search", "gbm_fitted",
                "conformal", "config", "config_hash", "warnings", "fit_seconds"):
        assert key in r, key
    assert r["split"] == "window" and r["gbm_fitted"]
    assert r["gbm_param_search"] == "single_config"  # CFG.grid_max_configs == 1
    assert not any("guarantee" in w or "calibration rows" in w or "search skipped" in w for w in r["warnings"])
    for m in ("A", "C"):
        assert all({"n", "n_used", "uses_pooled"} <= set(e) for e in r["conformal"][m])
