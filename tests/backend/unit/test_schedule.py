from datetime import date

import numpy as np
import pytest

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount
from illiquid.domain.schedule import build_schedule


def _bond(**kw):
    base = dict(
        bond_id="B1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.08,
        coupon_freq=2,
        day_count=DayCount.ACT_ACT,
    )
    base.update(kw)
    return Bond(**base)


def test_regular_icma_schedule():
    s = build_schedule(_bond())
    assert s.ends.size == 10
    assert s.ends[-1] == date(2029, 1, 15).toordinal()
    assert np.all(np.diff(s.ends) > 0)
    np.testing.assert_allclose(s.coupons, 4.0, atol=1e-12)
    assert s.principal.sum() == pytest.approx(100.0)
    assert s.principal[-1] == pytest.approx(100.0)
    assert s.accrual_starts[0] == date(2024, 1, 15).toordinal()
    assert s.freq == 2 and not s.is_zero


def test_short_first_stub():
    s = build_schedule(_bond(issue_date=date(2024, 4, 1)))
    # theoretical previous coupon date is 2024-01-15; first payment 2024-07-15
    assert s.ref_starts[0] == date(2024, 1, 15).toordinal()
    assert s.accrual_starts[0] == date(2024, 4, 1).toordinal()
    assert s.ends[0] == date(2024, 7, 15).toordinal()
    expected = 100 * 0.08 / 2 * (date(2024, 7, 15) - date(2024, 4, 1)).days / (date(2024, 7, 15) - date(2024, 1, 15)).days
    assert s.coupons[0] == pytest.approx(expected, abs=1e-12)


def test_zero_coupon_schedule():
    s = build_schedule(_bond(coupon_rate=0.0))
    assert s.is_zero and s.freq == 1
    assert s.ends.tolist() == [date(2029, 1, 15).toordinal()]
    assert s.coupons.tolist() == [0.0]
    assert s.principal.tolist() == [100.0]


def test_act365f_coupon_amount_uses_actual_days():
    s = build_schedule(_bond(day_count=DayCount.ACT_365F))
    first = 100 * 0.08 * (date(2024, 7, 15) - date(2024, 1, 15)).days / 365
    assert s.coupons[0] == pytest.approx(first, abs=1e-12)


@pytest.mark.parametrize(
    "kw",
    [
        dict(maturity_date=date(2024, 1, 15)),
        dict(coupon_freq=3),
        dict(coupon_rate=-0.01),
        dict(coupon_rate=0.31),
    ],
)
def test_invalid_bond_rejected(kw):
    with pytest.raises(ValueError):
        _bond(**kw)
