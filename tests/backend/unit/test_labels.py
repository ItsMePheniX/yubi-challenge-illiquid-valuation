from datetime import date

import numpy as np
import pandas as pd
import pytest

from builders import bond_row, flat_curve, synthetic_inputs, tiny_inputs
from illiquid.data.validation import bonds_from_frame
from illiquid.domain.pricing import price_from_yield
from illiquid.engine.config import EngineConfig
from illiquid.features.labels import build_labels, daily_obs, flag_outliers, trade_spreads
from illiquid.market.curve import CurveBook
from illiquid.util.dates import to_ordinal

CFG = EngineConfig()
DATES = ["2025-03-03", "2025-03-04", "2025-03-05"]


def _clean(inputs, bond_id: str, d: str, y: float) -> float:
    return price_from_yield(bonds_from_frame(inputs.bonds)[bond_id], date.fromisoformat(d), y).clean


def _trade(tid, bid, d, price=None, y=None, qty=5.0):
    return {"trade_id": tid, "bond_id": bid, "trade_date": d, "clean_price": price, "yield": y, "quantity_cr": qty}


def test_price_and_yield_quoted_trades_give_the_same_spread():
    bonds, curve = [bond_row("B1")], flat_curve(DATES)
    clean = _clean(tiny_inputs(bonds, [], curve), "B1", "2025-03-04", 0.08)
    inputs = tiny_inputs(bonds, [_trade("T1", "B1", "2025-03-04", price=clean), _trade("T2", "B1", "2025-03-04", y=0.08)], curve)
    prints, dropped = trade_spreads(inputs.bonds, inputs.trades, CurveBook(inputs.curve), CFG)
    assert dropped.empty
    np.testing.assert_allclose(prints["spread_bp"].to_numpy(), [100.0, 100.0], atol=1e-6)
    assert prints["tenor_b"].tolist() == [2, 2]  # ~4.9y remaining -> bucket [3, 5), index 2 of edges (1, 3, 5, 10)


def test_trade_before_first_curve_date_is_dropped():
    inputs = tiny_inputs([bond_row("B1")], [_trade("T1", "B1", "2025-02-28", y=0.08)], flat_curve(DATES))
    prints, dropped = trade_spreads(inputs.bonds, inputs.trades, CurveBook(inputs.curve), CFG)
    assert prints.empty
    assert dropped["reason"].tolist() == ["NO_CURVE"]


def test_daily_obs_is_volume_weighted_median():
    inputs = tiny_inputs([bond_row("B1")], [
        _trade("T1", "B1", "2025-03-04", y=0.080, qty=1.0),
        _trade("T2", "B1", "2025-03-04", y=0.081, qty=5.0),
        _trade("T3", "B1", "2025-03-04", y=0.100, qty=1.0),
    ], flat_curve(DATES))
    prints, _ = trade_spreads(inputs.bonds, inputs.trades, CurveBook(inputs.curve), CFG)
    obs = daily_obs(prints, inputs.bonds, CFG)
    assert len(obs) == 1
    row = obs.iloc[0]
    assert abs(row["spread_bp"] - 110.0) < 1e-6
    assert row["n_prints"] == 3 and row["volume_cr"] == 7.0
    assert row["issuer_id"] == "ISS1" and row["rating_ord"] == 2


@pytest.fixture(scope="module", params=[3, 5])
def market_seed(request):
    return request.param


@pytest.fixture(scope="module")
def clean_market(market_seed, tmp_path_factory):
    inputs = synthetic_inputs(tmp_path_factory.mktemp(f"clean{market_seed}"), seed=market_seed, n_issuers=60, n_days=200, outlier_rate=0.0)
    curves = CurveBook(inputs.curve)
    return inputs, curves, build_labels(inputs.bonds, inputs.trades, curves, CFG)


def test_clean_market_has_few_false_outliers(clean_market):
    _, _, labels = clean_market
    assert labels.prints["outlier"].mean() < 0.01
    assert labels.obs["spread_bp"].notna().all()
    assert not labels.obs.duplicated(["bond_id", "ord"]).any()


def _recall(clean_market, factor: float, max_life_y: float = 99.0) -> float:
    """Share of price-quoted trades, scaled by `factor`, that are flagged (trades within 30 days of maturity excluded)."""
    inputs, curves, _ = clean_market
    trades = inputs.trades.copy()
    maturity = trades["bond_id"].map(inputs.bonds.set_index("bond_id")["maturity_date"])
    life_d = to_ordinal(maturity) - to_ordinal(trades["trade_date"])
    cand = trades[trades["clean_price"].notna() & (life_d > 30) & (life_d <= max_life_y * 365)]
    hit = cand.sample(60, random_state=2).index
    trades.loc[hit, "clean_price"] *= factor
    prints = build_labels(inputs.bonds, trades, curves, CFG).prints.set_index("trade_id")
    ids = trades.loc[hit, "trade_id"]
    assert ids.isin(prints.index).all()  # nothing but the unsolvable is dropped, and a +-8% shock stays solvable
    return float(prints.loc[ids, "outlier"].mean())


def test_fat_finger_prints_are_flagged(clean_market):
    # misses are 8% shocks the 6 x MAD rule cannot see: 25y bonds (~60 bp) and first prints of bonds with no history
    for factor in (0.92, 1.08):
        assert _recall(clean_market, factor) >= 0.85


def test_five_percent_shocks_are_mostly_flagged(clean_market):
    for factor in (0.95, 1.05):
        assert _recall(clean_market, factor) >= 0.70


def test_short_bonds_are_flagged_too(clean_market):
    for factor in (0.92, 1.08):
        assert _recall(clean_market, factor, max_life_y=3.0) >= 0.9


# first prints that the 6 x MAD peer test cannot catch: they must not drag the bond's later good prints into breach
_SHOCKED_FIRSTS = {3: ["T0000154"], 5: ["T0000020", "T0000126"]}


@pytest.mark.parametrize("factor", [0.92, 1.08])
def test_unflagged_bad_first_print_does_not_poison_later_good_prints(clean_market, market_seed, factor):
    inputs, curves, base = clean_market
    ids = [t for t in _SHOCKED_FIRSTS[market_seed]]
    trades = inputs.trades.copy()
    trades.loc[trades["trade_id"].isin(ids), "clean_price"] *= factor
    prints = build_labels(inputs.bonds, trades, curves, CFG).prints
    bad_bonds = set(prints.loc[prints["trade_id"].isin(ids), "bond_id"])
    after = prints[prints["bond_id"].isin(bad_bonds) & ~prints["trade_id"].isin(ids)].set_index("trade_id")["outlier"]
    before = base.prints.set_index("trade_id")["outlier"].reindex(after.index)
    assert (after & ~before).sum() == 0  # no good print is newly flagged


def test_shocked_first_print_with_peer_yardstick_is_flagged(tmp_path_factory):
    inputs = synthetic_inputs(tmp_path_factory.mktemp("first5"), seed=5, n_issuers=60, n_days=200, outlier_rate=0.0)
    trades = inputs.trades.copy()
    trades.loc[trades["trade_id"] == "T0000126", "clean_price"] *= 0.92
    prints = build_labels(inputs.bonds, trades, CurveBook(inputs.curve), CFG).prints.set_index("trade_id")
    assert bool(prints.loc["T0000126", "outlier"])


def test_late_first_print_gets_a_yardstick():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-03-03", periods=32)]
    peers = [f"P{i}" for i in range(6)]
    bonds = [bond_row(b) for b in peers + ["LATE"]]
    trades = [_trade(f"T{i}-{d}", b, d, y=0.08) for i, b in enumerate(peers) for d in days[:2] + days[26:31]]
    trades += [_trade("TL", "LATE", days[30], y=0.20)]
    inputs = tiny_inputs(bonds, trades, flat_curve(days))
    prints, _ = trade_spreads(inputs.bonds, inputs.trades, CurveBook(inputs.curve), CFG)
    flags = flag_outliers(prints, CFG)
    # the peers' own first prints, 28 business days earlier, are the only no-history observations: the yardstick
    # must reach back that far (a 20 bd window would leave the late newcomer unjudged)
    assert bool(flags[(prints["trade_id"] == "TL").to_numpy()][0])
    assert not flags[(prints["trade_id"] != "TL").to_numpy()].any()
