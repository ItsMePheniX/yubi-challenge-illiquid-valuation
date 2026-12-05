"""Day-count conventions and month arithmetic."""

from __future__ import annotations

import calendar
from datetime import date
from enum import StrEnum


class DayCount(StrEnum):
    ACT_365F = "ACT/365F"
    ACT_ACT = "ACT/ACT"  # ICMA (ISMA) convention
    THIRTY_360 = "30/360"


def days_30_360(start: date, end: date) -> int:
    """30/360 (bond basis) day count between two dates."""
    d1 = min(start.day, 30)
    d2 = end.day
    if d1 == 30 and d2 == 31:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def accrual_fraction(dc, start: date, end: date, ref_start: date, ref_end: date, freq: int) -> float:
    """Year fraction accrued between `start` and `end` inside the coupon period [ref_start, ref_end]."""
    dc = DayCount(dc)
    if dc is DayCount.ACT_365F:
        return (end - start).days / 365.0
    if dc is DayCount.THIRTY_360:
        return days_30_360(start, end) / 360.0
    return (end - start).days / ((ref_end - ref_start).days * freq)


def add_months(d: date, months: int) -> date:
    """Shift a date by whole months, clamping the day to the end of the target month."""
    total = d.month - 1 + months
    year = d.year + total // 12
    month = total % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)
