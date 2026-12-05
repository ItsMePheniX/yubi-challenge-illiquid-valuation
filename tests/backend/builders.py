"""Hand-built and synthetic inputs for engine-level tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from illiquid.data.loaders import load_inputs
from illiquid.data.synthetic.config import SyntheticConfig
from illiquid.data.synthetic.generator import generate
from illiquid.data.validation import ValidatedInputs, validate_inputs

TENORS = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30)
TRADE_COLUMNS = ["trade_id", "bond_id", "trade_date", "clean_price", "yield", "quantity_cr"]
BOND_DEFAULTS = {
    "issuer_id": "ISS1", "sector": "NBFC", "rating": "AA", "seniority": "secured",
    "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": 0.08,
    "coupon_freq": 1, "day_count": "ACT/365F", "face_value": 100, "issue_size_cr": 500,
}


def bond_row(bond_id: str, **kw) -> dict:
    return {"bond_id": bond_id, **BOND_DEFAULTS, **kw}


def flat_curve(dates, y: float = 0.07) -> pd.DataFrame:
    return pd.DataFrame([{"date": d, "tenor_years": t, "yield": y} for d in dates for t in TENORS])


def tiny_inputs(bonds: list[dict], trades: list[dict], curve: pd.DataFrame) -> ValidatedInputs:
    return validate_inputs(pd.DataFrame(bonds), pd.DataFrame(trades, columns=TRADE_COLUMNS), curve)


def synthetic_inputs(out_dir: Path, **cfg) -> ValidatedInputs:
    generate(SyntheticConfig(**cfg)).write(out_dir)
    return load_inputs(out_dir)
