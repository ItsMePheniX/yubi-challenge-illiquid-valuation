from datetime import date

import numpy as np
import pandas as pd

from builders import bond_row, flat_curve, tiny_inputs
from illiquid.data.validation import bonds_from_frame
from illiquid.domain.pricing import price_from_yield
from illiquid.engine.outputs import assemble_output, output_columns
from illiquid.market.curve import CurveBook

LEVELS = (0.8, 0.9, 0.95)


def test_prices_follow_exact_bond_maths_and_bounds_swap():
    inputs = tiny_inputs([bond_row("B1"), bond_row("Z1", coupon_rate=0.0)], [], flat_curve(["2025-03-03"]))
    v = date(2025, 3, 5)
    feats = pd.DataFrame({"bond_id": ["B1", "Z1"], "bucket": [1, 4], "days_since": [2.0, np.nan], "anchor_source": [0, 3]})
    point = np.array([100.0, 150.0])
    lower = point[:, None] - np.array([[10.0, 20.0, 30.0]] * 2)
    upper = point[:, None] + np.array([[10.0, 20.0, 30.0]] * 2)
    out = assemble_output(bonds=inputs.bonds, feats=feats, v_ord=v.toordinal(), curves=CurveBook(inputs.curve),
                          point=point, lower=lower, upper=upper, levels=LEVELS, model="A",
                          drivers=["", ""], peers=["", ""])
    assert list(out.columns) == output_columns(LEVELS)
    bonds = bonds_from_frame(inputs.bonds)
    for i, bid in enumerate(["B1", "Z1"]):
        ref = price_from_yield(bonds[bid], v, 0.07 + point[i] / 1e4)
        assert abs(out.loc[i, "clean_price"] - ref.clean) < 1e-9
        assert abs(out.loc[i, "dirty_price"] - ref.dirty) < 1e-9
        hi = price_from_yield(bonds[bid], v, 0.07 + upper[i, 1] / 1e4).clean
        assert abs(out.loc[i, "price_lo_90"] - hi) < 1e-9
    assert (out["price_lo_95"] < out["price_lo_80"]).all() and (out["price_hi_80"] < out["price_hi_95"]).all()
    assert out["liquidity_bucket"].tolist() == ["L1", "L4"] and out["anchor_source"].tolist() == ["own", "rating"]
    assert out["valuation_date"].tolist() == ["2025-03-05"] * 2
