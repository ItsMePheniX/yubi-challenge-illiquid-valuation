from datetime import date

import numpy as np
import pandas as pd

from builders import bond_row, flat_curve, tiny_inputs
from illiquid.engine.config import EngineConfig
from illiquid.features.builder import build_context, build_features
from illiquid.features.common import bday_number
from illiquid.features.labels import build_labels
from illiquid.market.curve import CurveBook
from illiquid.models.baseline import MatrixBaseline

CFG = EngineConfig()
BDAYS = [d.date().isoformat() for d in pd.bdate_range("2025-03-03", "2025-04-30")]


def o(s):
    return date.fromisoformat(s).toordinal()


def _setup():
    spreads = {"S0": 100, "S1": 110, "S2": 120, "S3": 130, "S4": 140, "S5": 150, "U0": 200, "U1": 200}
    bonds = [bond_row(b, issuer_id=f"I{b}", sector="PSU" if b.startswith("U") else "NBFC") for b in spreads]
    bonds += [bond_row("QN", issuer_id="IQN"), bond_row("QP", issuer_id="IQP", sector="PSU")]
    trades = [{"trade_id": f"T{b}", "bond_id": b, "trade_date": "2025-03-10", "clean_price": None,
               "yield": 0.07 + s / 1e4, "quantity_cr": 5} for b, s in spreads.items()]
    inputs = tiny_inputs(bonds, trades, flat_curve(BDAYS))
    curves = CurveBook(inputs.curve)
    obs = build_labels(inputs.bonds, inputs.trades, curves, CFG).obs
    ctx = build_context(inputs.bonds, obs, curves, CFG, horizon_bd=int(bday_number([o("2025-04-30")])[0]))
    return ctx, MatrixBaseline(ctx)


def test_sector_level_when_enough_peers_else_coarser():
    ctx, base = _setup()
    feats = build_features(ctx, pd.DataFrame({"bond_id": ["QN", "QP"], "ord": [o("2025-03-11")] * 2}))
    np.testing.assert_allclose(base.point(feats), [125.0, 135.0], atol=1e-6)


def test_falls_back_to_rating_level_after_window():
    ctx, base = _setup()
    feats = build_features(ctx, pd.DataFrame({"bond_id": ["QN"], "ord": [o("2025-04-30")]}))
    expected = ctx.levels.rating_level(feats["rating_ord"].to_numpy(), feats["bd"].to_numpy())
    np.testing.assert_allclose(base.point(feats), expected)
    assert abs(expected[0] - 135.0) < 1e-6
