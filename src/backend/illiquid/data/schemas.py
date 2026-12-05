"""Input schema constants and the Pydantic term-sheet record."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, field_validator

from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount

RATINGS = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_ORD = {r: i for i, r in enumerate(RATINGS)}
SENIORITIES = ("secured", "unsecured")
DAY_COUNT_ALIASES = {
    "ACT/365F": "ACT/365F", "ACT/365": "ACT/365F", "ACT/365 FIXED": "ACT/365F",
    "ACT/ACT": "ACT/ACT", "ACT/ACT ICMA": "ACT/ACT", "ACT/ACT ISMA": "ACT/ACT",
    "30/360": "30/360", "30/360 BOND": "30/360",
}
BOND_COLUMNS = [
    "bond_id", "issuer_id", "sector", "rating", "seniority", "issue_date", "maturity_date",
    "coupon_rate", "coupon_freq", "day_count", "face_value", "issue_size_cr",
]
TRADE_REQUIRED = ["trade_id", "bond_id", "trade_date", "quantity_cr"]
CURVE_COLUMNS = ["date", "tenor_years", "yield"]


class SchemaError(ValueError):
    """Raised when an input file is structurally unusable (e.g. missing required columns)."""


def normalize_rating(value: str) -> str:
    return str(value).strip().upper().replace("−", "-")


class BondRecord(BaseModel):
    bond_id: str
    issuer_id: str
    sector: str
    rating: str
    seniority: str = "secured"
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=0.30)
    coupon_freq: int
    day_count: str
    face_value: float = Field(gt=0)
    issue_size_cr: float = Field(gt=0)

    @field_validator("rating")
    @classmethod
    def _rating(cls, v: str) -> str:
        r = normalize_rating(v)
        if r not in RATING_ORD:
            raise ValueError(f"unknown rating {v!r}")
        return r

    @field_validator("day_count")
    @classmethod
    def _day_count(cls, v: str) -> str:
        key = str(v).strip().upper()
        if key not in DAY_COUNT_ALIASES:
            raise ValueError(f"unknown day count {v!r}")
        return DAY_COUNT_ALIASES[key]

    @field_validator("coupon_freq")
    @classmethod
    def _freq(cls, v: int) -> int:
        if v not in (1, 2, 4):
            raise ValueError("coupon_freq must be 1, 2 or 4")
        return v

    @field_validator("seniority")
    @classmethod
    def _seniority(cls, v: str) -> str:
        s = str(v).strip().lower()
        if s not in SENIORITIES:
            raise ValueError(f"unknown seniority {v!r}")
        return s

    def to_bond(self) -> Bond:
        return Bond(
            bond_id=self.bond_id, issue_date=self.issue_date, maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate, coupon_freq=self.coupon_freq, day_count=DayCount(self.day_count),
            issuer_id=self.issuer_id, sector=self.sector, rating=self.rating, seniority=self.seniority,
            face_value=self.face_value, issue_size_cr=self.issue_size_cr,
        )
