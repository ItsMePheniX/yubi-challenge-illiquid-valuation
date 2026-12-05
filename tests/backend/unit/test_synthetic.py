import numpy as np
import pandas as pd
import pytest

from illiquid.data.loaders import load_inputs
from illiquid.data.synthetic.config import Scenario, SyntheticConfig
from illiquid.data.synthetic.generator import generate
from illiquid.data.validation import validate_inputs

SMALL = dict(n_issuers=60, n_days=300)


@pytest.fixture(scope="module")
def base_market():
    return generate(SyntheticConfig(seed=7, **SMALL))


def test_same_seed_is_identical():
    a = generate(SyntheticConfig(seed=3, n_issuers=20, n_days=120))
    b = generate(SyntheticConfig(seed=3, n_issuers=20, n_days=120))
    for name in ("bonds", "trades", "curve", "truth"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))
    assert a.metadata == b.metadata


def test_different_seed_differs():
    a = generate(SyntheticConfig(seed=3, n_issuers=20, n_days=120))
    b = generate(SyntheticConfig(seed=4, n_issuers=20, n_days=120))
    assert not a.bonds.equals(b.bonds)


def test_output_passes_validation_without_rejects(base_market):
    v = validate_inputs(base_market.bonds, base_market.trades, base_market.curve)
    assert v.rejects.empty
    assert len(v.bonds) == len(base_market.bonds)
    assert len(v.trades) == len(base_market.trades) > 0


def test_universe_shape(base_market):
    b = base_market.bonds
    assert 60 <= len(b) <= 60 * 8
    assert (b["coupon_rate"] == 0).any()
    assert set(b["day_count"]) <= {"ACT/ACT", "ACT/365F", "30/360"}
    assert b["bond_id"].is_unique


def test_liquidity_is_heavy_tailed(base_market):
    t = base_market.trades
    truth = base_market.truth
    alive_days = truth.groupby("bond_id").size()
    trades_per_bond = t.groupby("bond_id").size().reindex(alive_days.index, fill_value=0)
    monthly_rate = trades_per_bond / alive_days * 21
    assert (monthly_rate < 1).mean() >= 0.5      # most bonds trade less than monthly
    assert (monthly_rate >= 4).any()              # some bonds trade weekly or more


def test_truth_only_alive_cells(base_market):
    truth = base_market.truth.merge(base_market.bonds[["bond_id", "issue_date", "maturity_date"]], on="bond_id")
    d = pd.to_datetime(truth["date"])
    assert ((d >= pd.to_datetime(truth["issue_date"])) & (d < pd.to_datetime(truth["maturity_date"]))).all()
    assert truth["true_spread_bp"].notna().all()


def test_both_quote_types_present(base_market):
    t = base_market.trades
    assert t["clean_price"].notna().any() and t["yield"].notna().any()
    assert (t["clean_price"].notna() ^ t["yield"].notna()).all()


def test_rate_shock_lifts_curve():
    m = generate(SyntheticConfig(seed=11, scenario=Scenario.RATE_SHOCK, **SMALL))
    c = m.curve[m.curve["tenor_years"] == 10].reset_index(drop=True)
    shock = m.metadata["shock_day"]
    assert c["yield"].iloc[shock:].mean() - c["yield"].iloc[:shock].mean() > 0.01


def test_credit_stress_widens_low_ratings():
    m = generate(SyntheticConfig(seed=11, scenario=Scenario.CREDIT_STRESS, **SMALL))
    shock_date = pd.Timestamp(m.metadata["shock_date"])
    low = m.bonds.loc[m.bonds["rating"].isin(["A", "A-", "BBB+", "BBB", "BBB-"]), "bond_id"]
    t = m.truth[m.truth["bond_id"].isin(low)]
    d = pd.to_datetime(t["date"])
    before = t.loc[d < shock_date, "true_spread_bp"].mean()
    after = t.loc[d > shock_date + pd.Timedelta(days=21), "true_spread_bp"].mean()
    assert after / before > 1.5


def test_downgrades_change_ratings():
    m = generate(SyntheticConfig(seed=11, scenario=Scenario.DOWNGRADES, **SMALL))
    initial = m.metadata["initial_rating"]
    changed = sum(1 for r in m.bonds.itertuples() if r.rating != initial[r.issuer_id])
    assert changed > 0


def test_sparse_silences_most_bonds():
    m = generate(SyntheticConfig(seed=11, scenario=Scenario.SPARSE, **SMALL))
    last_days = sorted(m.curve["date"].unique())[-60:]
    recent = m.trades[m.trades["trade_date"].isin(last_days)]["bond_id"].nunique()
    assert recent <= 0.15 * len(m.bonds)


def test_write_round_trip(tmp_path, base_market):
    base_market.write(tmp_path)
    for name in ("bonds.csv", "trades.csv", "gsec_curve.csv", "truth.parquet", "metadata.json"):
        assert (tmp_path / name).exists()
    v = load_inputs(tmp_path)
    assert v.rejects.empty and len(v.trades) == len(base_market.trades)


def test_world_params_vary_by_seed():
    a = generate(SyntheticConfig(seed=1, n_issuers=10, n_days=60)).metadata["world"]
    b = generate(SyntheticConfig(seed=2, n_issuers=10, n_days=60)).metadata["world"]
    assert a["base_spread_scale"] != b["base_spread_scale"]
    assert np.isfinite(a["trade_rate_median"])


def test_truth_has_true_yield_and_price_columns(base_market):
    t = base_market.truth
    assert list(t.columns[:3]) == ["date", "bond_id", "true_spread_bp"]
    for c in ("true_gsec_yield", "true_ytm", "true_clean_price"):
        assert c in t.columns
        assert np.isfinite(t[c]).all()
    np.testing.assert_allclose(t["true_ytm"], t["true_gsec_yield"] + t["true_spread_bp"] / 1e4, atol=1e-12)
    assert (t["true_clean_price"] > 0).all()


def test_trade_yields_match_truth_within_noise(base_market):
    tr = base_market.trades
    tr = tr[tr["yield"].notna()]
    m = tr.merge(base_market.truth, left_on=["trade_date", "bond_id"], right_on=["date", "bond_id"], how="left")
    assert m["true_ytm"].notna().all()
    assert len(m) > 100
    diff_bp = (m["yield"] - m["true_ytm"]).abs() * 1e4
    assert (diff_bp < 50).mean() >= 0.99
