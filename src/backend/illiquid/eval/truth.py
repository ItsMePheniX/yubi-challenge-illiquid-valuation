"""The only module allowed to read synthetic ground truth (spec §2.4 truth firewall)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from illiquid.engine.outputs import level_tag
from illiquid.features.common import BUCKET_LABELS
from illiquid.util.dates import to_ordinal

TRUTH_FILE = "truth.parquet"


def load_truth(data_dir) -> pd.DataFrame | None:
    path = Path(data_dir) / TRUTH_FILE
    if not path.exists():
        return None
    return pd.read_parquet(path, columns=["date", "bond_id", "true_spread_bp"])


def attach_truth(preds: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({
        "bond_id": truth["bond_id"].to_numpy(),
        "ord": to_ordinal(pd.to_datetime(truth["date"])),
        "true_spread_bp": truth["true_spread_bp"].to_numpy(dtype=float),
    })
    return preds.merge(t, on=["bond_id", "ord"], how="left")


def truth_summary(preds: pd.DataFrame, levels) -> pd.DataFrame:
    p = preds[preds["true_spread_bp"].notna()]
    rows = []

    def row(g: pd.DataFrame) -> dict:
        err = g["point"].to_numpy() - g["true_spread_bp"].to_numpy()
        out = {"n": int(len(g)), "mae_truth": float(np.mean(np.abs(err))), "rmse_truth": float(np.sqrt(np.mean(err**2)))}
        for lv in levels:
            t = level_tag(lv)
            out[f"cov_truth_{t}"] = float(np.mean((g["true_spread_bp"] >= g[f"lo_{t}"]) & (g["true_spread_bp"] <= g[f"hi_{t}"])))
        return out

    for m, gm in p.groupby("model", sort=True):
        for b, gb in gm.groupby("bucket", sort=True):
            rows.append({"model": m, "bucket": BUCKET_LABELS[int(b)], **row(gb)})
        rows.append({"model": m, "bucket": "ALL", **row(gm)})
    return pd.DataFrame(rows)
