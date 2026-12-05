import numpy as np
import pandas as pd
import pytest

from illiquid.eval.metrics import calibration_table, coverage, coverage_at, pinball, rolling_coverage, summarize, winkler


def test_scalar_metrics():
    y = np.array([0.0, 1.0, 5.0])
    lo, hi = np.zeros(3), np.full(3, 2.0)
    assert coverage(y, lo, hi) == 2 / 3
    # widths 2 each; third point misses by 3 -> penalty 2/0.1*3 = 60
    assert winkler(y, lo, hi, 0.1) == (2 + 2 + 2 + 60) / 3
    assert pinball(np.array([1.0]), np.array([0.0]), 0.9) == 0.9
    assert pinball(np.array([0.0]), np.array([1.0]), 0.9) == pytest.approx(0.1)


def _preds():
    rows = []
    for m, shift in (("A", 0.0), ("C", 5.0)):
        for bd in range(10):
            for b in (1, 4):
                rows.append({"model": m, "bd": bd, "bucket": b, "y": 0.0, "point": shift,
                             "lo_90": -1.0, "hi_90": 1.0 + shift, "aci_lo_90": -2.0, "aci_hi_90": 2.0 + shift,
                             "cov_curve_50": True, "cov_curve_90": bd % 2 == 0})
    return pd.DataFrame(rows)


def test_summarize_shapes_and_values():
    s = summarize(_preds(), (0.9,))
    assert set(s["bucket"]) == {"L1", "L4", "ALL"}
    a = s[(s["model"] == "A") & (s["bucket"] == "ALL")].iloc[0]
    assert a["n"] == 20 and a["mae"] == 0.0 and a["cov_90"] == 1.0 and a["width_90"] == 2.0
    c = s[(s["model"] == "C") & (s["bucket"] == "ALL")].iloc[0]
    assert c["mae"] == 5.0


def test_calibration_and_rolling():
    cal = calibration_table(_preds(), (0.5, 0.9))
    assert set(cal["nominal"]) == {0.5, 0.9}
    assert cal[(cal["model"] == "A") & (cal["nominal"] == 0.9)]["empirical"].iloc[0] == 0.5
    roll = rolling_coverage(_preds(), 0.9, window_bd=3)
    assert (roll["static"] == 1.0).all() and (roll["aci"] == 1.0).all()
    assert coverage_at(roll, "A", 99, "static") == 1.0
