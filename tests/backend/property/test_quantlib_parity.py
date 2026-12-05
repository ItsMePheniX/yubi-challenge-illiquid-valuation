import QuantLib as ql
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import bond_and_settle

from illiquid.domain.daycount import DayCount
from illiquid.domain.pricing import price_from_yield

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly}


def _qd(d):
    return ql.Date(d.day, d.month, d.year)


def quantlib_clean(bond, settle, ytm):
    ql.Settings.instance().evaluationDate = _qd(settle)
    if bond.is_zero:
        qb = ql.ZeroCouponBond(0, ql.NullCalendar(), 100.0, _qd(bond.maturity_date), ql.Unadjusted, 100.0, _qd(bond.issue_date))
        return ql.BondFunctions.cleanPrice(qb, ytm, ql.Actual365Fixed(), ql.Compounded, ql.Annual, _qd(settle))
    schedule = ql.Schedule(
        _qd(bond.issue_date),
        _qd(bond.maturity_date),
        ql.Period(12 // bond.coupon_freq, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    dc = ql.ActualActual(ql.ActualActual.ISMA, schedule)
    qb = ql.FixedRateBond(0, 100.0, schedule, [bond.coupon_rate], dc)
    return ql.BondFunctions.cleanPrice(qb, ytm, dc, ql.Compounded, FREQ[bond.coupon_freq], _qd(settle))


@settings(max_examples=300, deadline=None)
@given(bond_and_settle(day_counts=(DayCount.ACT_ACT,), issue_on_schedule=True), st.floats(0.0, 0.25))
def test_i7_quantlib_parity(bs, ytm):
    bond, settle = bs
    ours = price_from_yield(bond, settle, ytm).clean
    assert ours == pytest.approx(quantlib_clean(bond, settle, ytm), abs=1e-8)
