from datetime import date

import pytest

from illiquid.domain.daycount import DayCount, accrual_fraction, add_months, days_30_360


def test_act_365f():
    f = accrual_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2024, 7, 1), date(2024, 1, 1), date(2024, 7, 1), 2)
    assert f == pytest.approx(182 / 365, abs=1e-15)


def test_act_act_icma_full_and_half_period():
    ref_s, ref_e = date(2024, 1, 15), date(2024, 7, 15)
    full = accrual_fraction(DayCount.ACT_ACT, ref_s, ref_e, ref_s, ref_e, 2)
    assert full == pytest.approx(0.5, abs=1e-15)
    mid = date.fromordinal(ref_s.toordinal() + (ref_e - ref_s).days // 2)
    half = accrual_fraction(DayCount.ACT_ACT, ref_s, mid, ref_s, ref_e, 2)
    assert half == pytest.approx(((mid - ref_s).days / (ref_e - ref_s).days) * 0.5, abs=1e-15)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (date(2024, 1, 15), date(2024, 7, 15), 180),
        (date(2024, 1, 31), date(2024, 3, 31), 60),  # d1 31->30, d2 31->30
        (date(2024, 1, 30), date(2024, 2, 29), 29),
        (date(2023, 12, 31), date(2024, 1, 31), 30),
        (date(2024, 2, 28), date(2024, 3, 31), 33),  # d1=28 so d2 stays 31
    ],
)
def test_30_360_reference_examples(start, end, expected):
    assert days_30_360(start, end) == expected


def test_string_day_count_is_accepted():
    f = accrual_fraction("ACT/365F", date(2024, 1, 1), date(2025, 1, 1), date(2024, 1, 1), date(2025, 1, 1), 1)
    assert f == pytest.approx(366 / 365)


@pytest.mark.parametrize(
    ("d", "months", "expected"),
    [
        (date(2024, 1, 31), 1, date(2024, 2, 29)),
        (date(2024, 3, 31), -6, date(2023, 9, 30)),
        (date(2024, 5, 15), -12, date(2023, 5, 15)),
        (date(2024, 11, 30), 3, date(2025, 2, 28)),
    ],
)
def test_add_months(d, months, expected):
    assert add_months(d, months) == expected
