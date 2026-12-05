"""Shared Hypothesis strategies for random bonds."""

from datetime import date, timedelta

from hypothesis import strategies as st

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount, add_months


@st.composite
def bonds(draw, day_counts=tuple(DayCount), allow_zero=True, issue_on_schedule=False):
    issue = draw(st.dates(date(2010, 1, 1), date(2025, 12, 31)))
    if issue_on_schedule:
        issue = issue.replace(day=min(issue.day, 28))
    freq = draw(st.sampled_from([1, 2, 4]))
    periods = draw(st.integers(1, 30 * freq))
    months = periods * (12 // freq) if issue_on_schedule else draw(st.integers(6, 360))
    zero = allow_zero and draw(st.integers(0, 9)) == 0
    coupon = 0.0 if zero else round(draw(st.floats(0.01, 0.15)), 4)
    dc = draw(st.sampled_from(day_counts))
    return Bond(
        bond_id="HYP",
        issue_date=issue,
        maturity_date=add_months(issue, months),
        coupon_rate=coupon,
        coupon_freq=freq,
        day_count=dc,
    )


@st.composite
def bond_and_settle(draw, **kw):
    b = draw(bonds(**kw))
    settle = draw(st.dates(b.issue_date, b.maturity_date - timedelta(days=1)))
    return b, settle
