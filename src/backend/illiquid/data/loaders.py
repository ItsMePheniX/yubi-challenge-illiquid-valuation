"""Read the three input tables (CSV or Parquet) and validate them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from illiquid.data.validation import ValidatedInputs, validate_inputs

INPUT_STEMS = ("bonds", "trades", "gsec_curve")


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _find(data_dir: Path, stem: str) -> Path:
    for ext in (".csv", ".parquet"):
        p = data_dir / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"missing {stem}.csv or {stem}.parquet in {data_dir}")


def load_inputs(data_dir: Path) -> ValidatedInputs:
    data_dir = Path(data_dir)
    bonds, trades, curve = (read_table(_find(data_dir, s)) for s in INPUT_STEMS)
    return validate_inputs(bonds, trades, curve)
