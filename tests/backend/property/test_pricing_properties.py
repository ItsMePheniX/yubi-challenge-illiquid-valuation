from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import bond_and_settle

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount
from illiquid.domain.pricing import (
    cashflow_batch,
    clean_price,
    concat_batches,
    dirty_price,
    price_from_yield,
    yield_from_clean,
    yield_from_price,
)
from illiquid.domain.schedule import build_schedule

SETTINGS = settings(max_examples=300, deadline=None)


@SETTINGS
@given(bond_and_settle(), st.floats(-0.02, 0.40), st.floats(1e-4, 0.05))
def test_i1_price_strictly_decreasing_in_yield(bs, y, dy):
    bond, settle = bs
    p1 = price_from_yield(bond, settle, y).clean
    p2 = price_from_yield(bond, settle, y + dy).clean
    assert p1 > p2


@SETTINGS
@given(bond_and_settle(), st.floats(-0.01, 0.30))
def test_i2_round_trips(bs, y):
    bond, settle = bs
    clean = price_from_yield(bond, settle, y).clean
    y_back = yield_from_price(bond, settle, clean)
    assert y_back == pytest.approx(y, abs=1e-10)
    assert price_from_yield(bond, settle, y_back).clean == pytest.approx(clean, abs=1e-8)


@SETTINGS
@given(bond_and_settle(), st.floats(0.0, 0.30))
def test_i4_dirty_equals_clean_plus_accrued_and_accrued_bounds(bs, y):
    bond, settle = bs
    r = price_from_yield(bond, settle, y)
    assert r.dirty == pytest.approx(r.clean + r.accrued, abs=1e-12)
    sched = build_schedule(bond)
    idx = int(np.searchsorted(sched.ends, settle.toordinal(), side="right"))
    assert 0.0 <= r.accrued <= sched.coupons[idx] + 1e-12
    if settle.toordinal() == sched.accrual_starts[idx]:
        assert r.accrued == 0.0


def test_i3_zero_coupon_closed_form():
    bond = Bond("Z", date(2024, 1, 1), date(2031, 1, 1), 0.0, 1, DayCount.ACT_365F)
    settle = date(2026, 3, 17)
    t = (bond.maturity_date - settle).days / 365.0
    assert price_from_yield(bond, settle, 0.075).clean == pytest.approx(100.0 / 1.075**t, abs=1e-12)


@pytest.mark.parametrize("dc", [DayCount.ACT_ACT, DayCount.THIRTY_360])
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_i3_par_bond_on_coupon_date(dc, freq):
    bond = Bond("P", date(2024, 1, 15), date(2034, 1, 15), 0.0815, freq, dc)
    settle = date(2026, 1, 15)
    assert price_from_yield(bond, settle, 0.0815).clean == pytest.approx(100.0, abs=1e-10)


def test_i3_pv_matches_manual_sum():
    bond = Bond("M", date(2024, 3, 10), date(2027, 3, 10), 0.09, 2, DayCount.ACT_ACT)
    settle = date(2025, 5, 1)
    y = 0.081
    prev, nxt = date(2025, 3, 10), date(2025, 9, 10)
    w = (nxt - settle).days / (nxt - prev).days
    manual = sum(4.5 / (1 + y / 2) ** (w + k) for k in range(4)) + 100 / (1 + y / 2) ** (w + 3)
    assert price_from_yield(bond, settle, y).dirty == pytest.approx(manual, abs=1e-12)


def test_batch_matches_scalar_and_concat_pads():
    b1 = Bond("A", date(2024, 1, 15), date(2030, 1, 15), 0.08, 2, DayCount.ACT_ACT)
    b2 = Bond("B", date(2024, 1, 1), date(2026, 1, 1), 0.0, 1, DayCount.ACT_365F)
    s1 = np.array([date(2025, 2, 3).toordinal(), date(2026, 8, 1).toordinal()])
    s2 = np.array([date(2025, 2, 3).toordinal()])
    batch = concat_batches([cashflow_batch(build_schedule(b1), s1), cashflow_batch(build_schedule(b2), s2)])
    assert batch.times.shape[0] == 3
    y = np.array([0.08, 0.075, 0.07])
    clean = clean_price(batch, y)
    expected = [
        price_from_yield(b1, date(2025, 2, 3), 0.08).clean,
        price_from_yield(b1, date(2026, 8, 1), 0.075).clean,
        price_from_yield(b2, date(2025, 2, 3), 0.07).clean,
    ]
    np.testing.assert_allclose(clean, expected, atol=1e-12)
    np.testing.assert_allclose(yield_from_clean(batch, clean), y, atol=1e-10)
    np.testing.assert_allclose(dirty_price(batch, y) - batch.accrued, clean, atol=1e-12)


def test_settlement_outside_life_raises():
    b = Bond("A", date(2024, 1, 15), date(2030, 1, 15), 0.08, 2, DayCount.ACT_ACT)
    with pytest.raises(ValueError):
        cashflow_batch(build_schedule(b), np.array([date(2030, 1, 15).toordinal()]))
    with pytest.raises(ValueError):
        cashflow_batch(build_schedule(b), np.array([date(2024, 1, 14).toordinal()]))


def test_unsolvable_price_returns_nan():
    b = Bond("A", date(2024, 1, 15), date(2030, 1, 15), 0.08, 2, DayCount.ACT_ACT)
    batch = cashflow_batch(build_schedule(b), np.array([date(2025, 1, 15).toordinal()]))
    assert np.isnan(yield_from_clean(batch, np.array([-5.0]))[0])


def _regression_bond():
    return Bond(
        bond_id="REG", issue_date=date(2023, 9, 5), maturity_date=date(2073, 9, 5), coupon_rate=0.1958,
        coupon_freq=2, day_count=DayCount.ACT_ACT,
    )


def test_solver_roundtrip_extreme_regression_bond():
    bond, y0 = _regression_bond(), -0.0499
    p = price_from_yield(bond, bond.issue_date, y0).clean
    y = yield_from_price(bond, bond.issue_date, p)
    assert abs(y - y0) < 1e-10


def test_solver_mixed_batch_with_extreme_bond():
    from datetime import timedelta

    from illiquid.domain.daycount import add_months

    reg = _regression_bond()
    ordinary = [
        Bond(bond_id="O1", issue_date=date(2022, 1, 15), maturity_date=add_months(date(2022, 1, 15), 60), coupon_rate=0.08,
             coupon_freq=2, day_count=DayCount.ACT_ACT),
        Bond(bond_id="O2", issue_date=date(2021, 3, 1), maturity_date=add_months(date(2021, 3, 1), 36), coupon_rate=0.0,
             coupon_freq=1, day_count=DayCount.ACT_365F),
    ]
    items = [(reg, reg.issue_date, -0.0499)] + [(b, b.issue_date + timedelta(days=200), 0.09) for b in ordinary]
    batches, prices = [], []
    for b, s, y in items:
        batch = cashflow_batch(build_schedule(b), np.array([s.toordinal()]))
        batches.append(batch)
        prices.append(clean_price(batch, y)[0])
    solved = yield_from_clean(concat_batches(batches), np.array(prices))
    np.testing.assert_allclose(solved, [y for _, _, y in items], atol=1e-10)
