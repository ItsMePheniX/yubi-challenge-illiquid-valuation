"""Synthetic market configuration and randomly drawn world parameters."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

SECTORS = ("NBFC", "Banking", "PSU", "Infrastructure", "Manufacturing", "Real Estate", "Power", "Telecom")
RATING_PROBS = (0.22, 0.14, 0.14, 0.11, 0.10, 0.09, 0.07, 0.06, 0.04, 0.03)
BASE_SPREAD_BP = np.array([55, 80, 105, 140, 185, 230, 285, 360, 440, 540], dtype=float)
GSEC_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
TENOR_CHOICES = (1, 2, 3, 5, 7, 10, 15, 20, 30)
TENOR_PROBS = (0.08, 0.14, 0.20, 0.22, 0.12, 0.12, 0.05, 0.04, 0.03)


class Scenario(StrEnum):
    BASE = "base"
    RATE_SHOCK = "rate_shock"
    CREDIT_STRESS = "credit_stress"
    DOWNGRADES = "downgrades"
    SPARSE = "sparse"


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 42
    scenario: Scenario = Scenario.BASE
    n_issuers: int = 300
    n_days: int = 500
    start_date: date = date(2024, 1, 1)
    zero_coupon_share: float = 0.10
    outlier_rate: float = 0.005
    yield_quote_share: float = 0.10

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario", Scenario(self.scenario))
        if isinstance(self.start_date, str):
            object.__setattr__(self, "start_date", date.fromisoformat(self.start_date))

    @classmethod
    def from_yaml(cls, path: Path) -> "SyntheticConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown synthetic config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return {f.name: (str(getattr(self, f.name)) if f.name in ("scenario", "start_date") else getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class WorldParams:
    base_spread_scale: float
    sector_premia_bp: dict[str, float]
    slope_bp: float
    issuer_sd_bp: float
    credit_sd_bp: float
    liquidity_bp: float
    unsecured_bp: float
    trade_rate_median: float
    trade_rate_sigma: float
    noise_floor_bp: float
    noise_size_bp: float
    ns_level: float
    ns_slope: float
    ns_curv: float
    ns_lambda: float


def draw_world(rng: np.random.Generator) -> WorldParams:
    premia = {s: float(rng.normal(0.0, 25.0)) for s in SECTORS}
    premia["PSU"] = float(-20.0 + rng.normal(0.0, 5.0))
    return WorldParams(
        base_spread_scale=float(rng.uniform(0.8, 1.25)),
        sector_premia_bp=premia,
        slope_bp=float(rng.uniform(5.0, 12.0)),
        issuer_sd_bp=float(rng.uniform(20.0, 40.0)),
        credit_sd_bp=float(rng.uniform(10.0, 20.0)),
        liquidity_bp=float(rng.uniform(8.0, 20.0)),
        unsecured_bp=float(rng.uniform(15.0, 35.0)),
        trade_rate_median=float(rng.uniform(0.012, 0.03)),
        trade_rate_sigma=float(rng.uniform(1.0, 1.6)),
        noise_floor_bp=float(rng.uniform(1.5, 4.0)),
        noise_size_bp=float(rng.uniform(4.0, 10.0)),
        ns_level=float(rng.uniform(0.065, 0.075)),
        ns_slope=float(rng.uniform(-0.02, -0.005)),
        ns_curv=float(rng.uniform(-0.01, 0.01)),
        ns_lambda=float(rng.uniform(1.0, 3.0)),
    )
