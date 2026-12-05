"""Coupon schedule generation (backward from maturity, short first stub allowed)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount, accrual_fraction, add_months


@dataclass(frozen=True)
class BondSchedule:
    ends: np.ndarray            # payment dates (int64 ordinals), ascending
    ref_starts: np.ndarray      # theoretical regular period starts
    accrual_starts: np.ndarray  # actual accrual starts (issue date for the first period)
    coupons: np.ndarray         # coupon paid per 100 face at each payment
    principal: np.ndarray       # principal paid per 100 face at each payment
    freq: int                   # yield compounding frequency
    day_count: DayCount
    is_zero: bool
    issue_ord: int
    maturity_ord: int


def build_schedule(bond: Bond) -> BondSchedule:
    issue_ord = bond.issue_date.toordinal()
    maturity_ord = bond.maturity_date.toordinal()
    if bond.is_zero:
        one = np.array([maturity_ord], dtype=np.int64)
        return BondSchedule(
            ends=one,
            ref_starts=np.array([issue_ord], dtype=np.int64),
            accrual_starts=np.array([issue_ord], dtype=np.int64),
            coupons=np.zeros(1),
            principal=np.array([100.0]),
            freq=1,
            day_count=bond.day_count,
            is_zero=True,
            issue_ord=issue_ord,
            maturity_ord=maturity_ord,
        )

    step = 12 // bond.coupon_freq
    dates = []
    k = 0
    while True:
        d = add_months(bond.maturity_date, -k * step)
        dates.append(d)
        if d <= bond.issue_date:
            break
        k += 1
    dates.reverse()  # dates[0] <= issue < dates[1] < ... < dates[-1] == maturity

    ends, refs, accs, coupons = [], [], [], []
    for i in range(1, len(dates)):
        ref_start, end = dates[i - 1], dates[i]
        acc_start = max(ref_start, bond.issue_date)
        frac = accrual_fraction(bond.day_count, acc_start, end, ref_start, end, bond.coupon_freq)
        ends.append(end.toordinal())
        refs.append(ref_start.toordinal())
        accs.append(acc_start.toordinal())
        coupons.append(100.0 * bond.coupon_rate * frac)

    principal = np.zeros(len(ends))
    principal[-1] = 100.0
    return BondSchedule(
        ends=np.array(ends, dtype=np.int64),
        ref_starts=np.array(refs, dtype=np.int64),
        accrual_starts=np.array(accs, dtype=np.int64),
        coupons=np.array(coupons),
        principal=principal,
        freq=bond.coupon_freq,
        day_count=bond.day_count,
        is_zero=False,
        issue_ord=issue_ord,
        maturity_ord=maturity_ord,
    )
