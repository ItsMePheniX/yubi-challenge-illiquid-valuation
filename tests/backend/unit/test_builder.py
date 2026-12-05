from datetime import date

import numpy as np
import pandas as pd
import pytest

from builders import bond_row, flat_curve, tiny_inputs
from illiquid.engine.config import EngineConfig
from illiquid.features.builder import build_context, build_features, peer_bonds
from illiquid.features.common import bday_number
from illiquid.features.labels import build_labels
from illiquid.market.curve import CurveBook

CFG = EngineConfig()
BDAYS = [d.date().isoformat() for d in pd.bdate_range("2025-03-03", "2025-04-30")]


def o(s: str) -> int:
    return date.fromisoformat(s).toordinal()


@pytest.fixture(scope="module")
def ctx():
    bonds = [bond_row("B1"), bond_row("B2"), bond_row("B3", issuer_id="ISS2", rating="A")]
    bonds += [bond_row(f"P{i}", issuer_id=f"ISSP{i}") for i in range(4)]
    curve = pd.concat([flat_curve([d for d in BDAYS if d <= "2025-04-15"], 0.07),
                       flat_curve([d for d in BDAYS if d > "2025-04-15"], 0.075)])
    trades = [{"trade_id": f"T{k}", "bond_id": b, "trade_date": d, "clean_price": None, "yield": 0.08, "quantity_cr": 5}
              for k, (b, d) in enumerate([("B1", "2025-03-10"), ("B1", "2025-03-17"), ("B1", "2025-03-24")])]
    trades += [{"trade_id": f"P{i}-{d}", "bond_id": f"P{i}", "trade_date": d, "clean_price": None,
                "yield": 0.08 if d <= "2025-04-15" else 0.085, "quantity_cr": 5} for i in range(4) for d in BDAYS]
    inputs = tiny_inputs(bonds, trades, curve)
    curves = CurveBook(inputs.curve)
    labels = build_labels(inputs.bonds, inputs.trades, curves, CFG)
    return build_context(inputs.bonds, labels.obs, curves, CFG, horizon_bd=int(bday_number([o("2025-05-02")])[0]))


def feats_for(ctx, pairs):
    return build_features(ctx, pd.DataFrame({"bond_id": [b for b, _ in pairs], "ord": [o(d) for _, d in pairs]}))


def test_own_anchor_days_since_and_bucket(ctx):
    f = feats_for(ctx, [("B1", "2025-03-26")]).iloc[0]
    assert f["anchor_source"] == 0 and f["days_since"] == 2 and f["bucket"] == 1
    assert abs(f["last_spread"] - 100.0) < 1e-6 and abs(f["anchor"] - 100.0) < 1e-6


def test_lookup_is_strictly_before_query_date(ctx):
    f = feats_for(ctx, [("B1", "2025-03-24")]).iloc[0]
    assert f["days_since"] == 5 and f["n30"] == 2


def test_issuer_anchor_for_untraded_bond_of_traded_issuer(ctx):
    f = feats_for(ctx, [("B2", "2025-03-26")]).iloc[0]
    assert f["anchor_source"] == 1 and abs(f["anchor"] - 100.0) < 1e-6
    assert np.isnan(f["days_since"]) and f["bucket"] == 4


def test_never_traded_new_issuer_unseen_rating_is_finite_and_monotone(ctx):
    f = feats_for(ctx, [("B3", "2025-03-26")]).iloc[0]
    assert f["anchor_source"] == 3 and np.isfinite(f["anchor"]) and f["anchor"] >= 100.0 - 1e-9


def test_curve_move_since_last_trade(ctx):
    f = feats_for(ctx, [("B1", "2025-04-22")]).iloc[0]
    assert abs(f["curve_move_bp"] - 50.0) < 1e-6


def test_peer_bonds_exclude_self(ctx):
    feats = feats_for(ctx, [("B1", "2025-03-26")])
    peers = peer_bonds(ctx, feats)[0].split(";")
    assert "B1" not in peers and 1 <= len(peers) <= 5 and set(peers) <= {"P0", "P1", "P2", "P3"}


def test_unknown_bond_raises(ctx):
    with pytest.raises(KeyError):
        feats_for(ctx, [("NOPE", "2025-03-26")])


def test_features_do_not_depend_on_future_observations(small_inputs):
    curves = CurveBook(small_inputs.curve)
    obs = build_labels(small_inputs.bonds, small_inputs.trades, curves, CFG).obs
    t_bd = int(obs["bd"].quantile(0.7))
    t_ord = int(obs.loc[obs["bd"] >= t_bd, "ord"].min())
    horizon = int(obs["bd"].max()) + 1
    full = build_context(small_inputs.bonds, obs, curves, CFG, horizon_bd=horizon)
    past = build_context(small_inputs.bonds, obs[obs["ord"] < t_ord], curves, CFG, horizon_bd=horizon)
    live = small_inputs.bonds[(small_inputs.bonds["issue_date"] <= pd.Timestamp.fromordinal(t_ord))
                              & (small_inputs.bonds["maturity_date"] > pd.Timestamp.fromordinal(t_ord))]
    q = pd.DataFrame({"bond_id": live["bond_id"].to_numpy(), "ord": t_ord})
    pd.testing.assert_frame_equal(build_features(full, q), build_features(past, q), check_exact=False, rtol=1e-9)


def test_issuer_residual_shrinks_toward_sector_mean_with_weight_n_over_n_plus_k():
    """issuer_resid = n/(n+k) * m_issuer + k/(n+k) * m_sector, k = issuer_shrink_k = 5, where the target is the
    SECTOR mean residual over all ratings (a rating-keyed target would break I12, spec §14)."""
    days = [d for d in BDAYS if d <= "2025-04-15"]
    bonds = [bond_row("B1"), bond_row("B2"),  # ISS1: B1 trades, B2 never trades
             bond_row("X1", issuer_id="ISS3"), bond_row("Y1", issuer_id="ISS4", rating="A"),
             bond_row("Y2", issuer_id="ISS6", rating="A"), bond_row("Z1", issuer_id="ISS5", sector="PSU")]
    plan = {"B1": (0.085, days[::7]), "X1": (0.080, days), "Y1": (0.095, days), "Y2": (0.100, days[::2]),
            "Z1": (0.090, days)}
    trades = [{"trade_id": f"{b}-{d}", "bond_id": b, "trade_date": d, "clean_price": None,
               "yield": y + 0.0004 * (k % 3), "quantity_cr": 5}
              for b, (y, ds) in plan.items() for k, d in enumerate(ds)]
    inputs = tiny_inputs(bonds, trades, flat_curve(BDAYS, 0.07))
    curves = CurveBook(inputs.curve)
    labels = build_labels(inputs.bonds, inputs.trades, curves, CFG)
    q_date = "2025-04-16"
    ctx = build_context(inputs.bonds, labels.obs, curves, CFG, horizon_bd=int(bday_number([o(q_date)])[0]))
    f = feats_for(ctx, [("B2", q_date)]).iloc[0]

    bd = int(bday_number([o(q_date)])[0])
    win = ctx.obs[(ctx.obs["bd"] >= bd - CFG.issuer_window_bd) & (ctx.obs["bd"] < bd) & np.isfinite(ctx.obs["resid"])]
    sector = win["bond_id"].map(ctx.static["sector"])
    issuer = win["bond_id"].map(ctx.static["issuer_id"])
    rating = win["bond_id"].map(ctx.static["rating_ord"])
    n, m_i = int((issuer == "ISS1").sum()), win.loc[issuer == "ISS1", "resid"].mean()
    m_sector = win.loc[sector == "NBFC", "resid"].mean()
    m_rating_sector = win.loc[(sector == "NBFC") & (rating == ctx.static.loc["B1", "rating_ord"]), "resid"].mean()
    k = CFG.issuer_shrink_k
    expected = n / (n + k) * m_i + k / (n + k) * m_sector
    assert n >= 3 and f["issuer_n"] == n and f["anchor_source"] == 1
    assert abs(f["issuer_resid"] - expected) < 1e-9
    assert abs(f["anchor"] - (f["peer_level"] + expected)) < 1e-9
    # discriminating: the old rating x sector target would give a visibly different value
    assert abs(m_sector - m_rating_sector) > 0.5
