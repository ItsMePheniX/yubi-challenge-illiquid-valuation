"""Immutable bond term sheet."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from illiquid.domain.daycount import DayCount


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    coupon_freq: int
    day_count: DayCount
    issuer_id: str = ""
    sector: str = ""
    rating: str = ""
    seniority: str = "secured"
    face_value: float = 100.0
    issue_size_cr: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "day_count", DayCount(self.day_count))
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity must be after issue date")
        if self.coupon_freq not in (1, 2, 4):
            raise ValueError(f"{self.bond_id}: coupon_freq must be 1, 2 or 4")
        if not 0.0 <= self.coupon_rate <= 0.30:
            raise ValueError(f"{self.bond_id}: coupon_rate must be within [0, 0.30]")

    @property
    def is_zero(self) -> bool:
        return self.coupon_rate == 0.0
