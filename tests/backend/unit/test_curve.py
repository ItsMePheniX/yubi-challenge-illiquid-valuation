from datetime import date

import numpy as np
import pandas as pd
import pytest

from illiquid.market.curve import CurveBook, FlatCurve, NelsonSiegelCurve, PchipCurve, fit_curve, ns_loadings

TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])


def test_ns_recovers_exact_parameters():
    beta = np.array([0.072, -0.012, 0.006])
    y = ns_loadings(TENORS, 1.5) @ beta
    curve = fit_curve(TENORS, y)
    assert isinstance(curve, NelsonSiegelCurve)
    assert curve.rmse_bp < 0.05
    np.testing.assert_allclose(curve.yield_at(TENORS), y, atol=5e-6)


def test_short_end_limit_is_finite():
    curve = fit_curve(TENORS, ns_loadings(TENORS, 2.0) @ np.array([0.07, -0.01, 0.0]))
    assert np.isfinite(curve.yield_at(np.array([0.0]))).all()


def test_pchip_fallback_for_non_ns_shape():
    zigzag = 0.07 + 0.01 * np.array([0, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
    curve = fit_curve(TENORS, zigzag)
    assert isinstance(curve, PchipCurve)
    np.testing.assert_allclose(curve.yield_at(TENORS), zigzag, atol=1e-12)
    assert curve.yield_at(np.array([50.0]))[0] == pytest.approx(zigzag[-1])  # flat extrapolation


def test_single_point_gives_flat_curve():
    curve = fit_curve(np.array([10.0]), np.array([0.07]))
    assert isinstance(curve, FlatCurve)
    assert curve.yield_at(np.array([1.0, 30.0])).tolist() == [0.07, 0.07]


def test_fit_is_deterministic():
    y = ns_loadings(TENORS, 1.7) @ np.array([0.07, -0.01, 0.004]) + np.linspace(-1e-4, 1e-4, TENORS.size)
    a, b = fit_curve(TENORS, y), fit_curve(TENORS, y)
    assert a == b


def _book():
    rows = []
    for d, lvl in [(date(2024, 1, 1), 0.07), (date(2024, 1, 3), 0.08)]:
        for t in TENORS:
            rows.append({"date": pd.Timestamp(d), "tenor_years": t, "yield": lvl})
    return CurveBook(pd.DataFrame(rows))


def test_curvebook_carries_forward_and_rejects_early_dates():
    book = _book()
    d2 = date(2024, 1, 2).toordinal()
    d4 = date(2024, 1, 4).toordinal()
    out = book.yields(np.array([d2, d4]), np.array([5.0, 5.0]))
    np.testing.assert_allclose(out, [0.07, 0.08], atol=1e-9)
    with pytest.raises(KeyError):
        book.curve_on(date(2023, 12, 31).toordinal())


def test_level_slope():
    level, slope = _book().level_slope(np.array([date(2024, 1, 1).toordinal()]))
    assert level[0] == pytest.approx(0.07, abs=1e-9)
    assert slope[0] == pytest.approx(0.0, abs=1e-9)


def _book_two_dates():
    rows = []
    for d, lvl in (("2024-06-03", 0.07), ("2024-06-04", 0.075)):
        for t in (1.0, 5.0, 10.0):
            rows.append({"date": d, "tenor_years": t, "yield": lvl})
    return CurveBook(pd.DataFrame(rows).assign(date=lambda x: pd.to_datetime(x["date"])))


def test_yields_scalar_date_array_taus():
    book = _book_two_dates()
    d = date(2024, 6, 4).toordinal()
    out = book.yields(d, np.array([1.0, 5.0, 10.0]))
    assert out.shape == (3,)
    np.testing.assert_allclose(out, 0.075)


def test_yields_array_dates_scalar_tau():
    book = _book_two_dates()
    ds = np.array([date(2024, 6, 3).toordinal(), date(2024, 6, 4).toordinal()])
    out = book.yields(ds, 5.0)
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [0.07, 0.075])


def test_yields_equal_length_arrays():
    book = _book_two_dates()
    ds = np.array([date(2024, 6, 3).toordinal(), date(2024, 6, 4).toordinal(), date(2024, 6, 4).toordinal()])
    out = book.yields(ds, np.array([1.0, 5.0, 10.0]))
    np.testing.assert_allclose(out, [0.07, 0.075, 0.075])
    lvl, slope = book.level_slope(ds)
    np.testing.assert_allclose(lvl, [0.07, 0.075, 0.075])
    np.testing.assert_allclose(slope, 0.0, atol=1e-12)
