"""Spread intervals -> prices with exact bond maths, and the per-bond output frame (spec §6.8)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from illiquid.data.validation import bonds_from_frame
from illiquid.domain.pricing import CashflowBatch, cashflow_batch, clean_price, concat_batches
from illiquid.domain.schedule import build_schedule
from illiquid.features.builder import ANCHOR_SOURCES
from illiquid.features.common import BUCKET_LABELS
from illiquid.market.curve import CurveBook

_MIN_YIELD = -0.5  # guards (1 + y/f) > 0 for absurd lower spread bounds


def level_tag(level: float) -> str:
    return str(int(round(level * 100)))


def output_columns(levels) -> list[str]:
    tags = [level_tag(x) for x in levels]
    return (["bond_id", "valuation_date", "model", "point_spread_bp"]
            + [c for t in tags for c in (f"spread_lo_{t}", f"spread_hi_{t}")]
            + ["clean_price"]
            + [c for t in tags for c in (f"price_lo_{t}", f"price_hi_{t}")]
            + ["dirty_price", "accrued", "ytm", "gsec_yield", "liquidity_bucket", "days_since_trade",
               "anchor_source", "top_drivers", "peer_bonds"])


def valuation_batch(bonds: pd.DataFrame, bond_ids, v_ord: int) -> CashflowBatch:
    ids = list(bond_ids)
    bmap = bonds_from_frame(bonds[bonds["bond_id"].isin(ids)])
    return concat_batches([cashflow_batch(build_schedule(bmap[b]), np.array([v_ord])) for b in ids])


def spread_to_price(batch: CashflowBatch, gsec: np.ndarray, spread_bp) -> np.ndarray:
    """Clean price from a G-spread: yield = G-sec yield + spread, floored so (1 + y/f) stays positive."""
    return clean_price(batch, np.maximum(gsec + np.asarray(spread_bp, dtype=float) / 1e4, _MIN_YIELD))


def assemble_output(*, bonds, feats, v_ord, curves: CurveBook, point, lower, upper, levels, model, drivers, peers) -> pd.DataFrame:
    ids = feats["bond_id"].tolist()
    mat = bonds.set_index("bond_id").loc[ids, "maturity_date"]
    tau = (np.array([d.toordinal() for d in mat.dt.date]) - v_ord) / 365.0
    gsec = curves.yields(np.full(len(ids), v_ord), tau)
    batch = valuation_batch(bonds, ids, v_ord)

    def px(spread_bp: np.ndarray) -> np.ndarray:
        return spread_to_price(batch, gsec, spread_bp)

    cols: dict[str, object] = {
        "bond_id": ids, "valuation_date": date.fromordinal(int(v_ord)).isoformat(), "model": model,
        "point_spread_bp": point,
    }
    for j, lv in enumerate(levels):
        cols[f"spread_lo_{level_tag(lv)}"] = lower[:, j]
        cols[f"spread_hi_{level_tag(lv)}"] = upper[:, j]
    clean = px(point)
    cols["clean_price"] = clean
    for j, lv in enumerate(levels):
        cols[f"price_lo_{level_tag(lv)}"] = px(upper[:, j])
        cols[f"price_hi_{level_tag(lv)}"] = px(lower[:, j])
    cols["dirty_price"] = clean + batch.accrued
    cols["accrued"] = batch.accrued
    cols["ytm"] = gsec + point / 1e4
    cols["gsec_yield"] = gsec
    cols["liquidity_bucket"] = [BUCKET_LABELS[int(b)] for b in feats["bucket"]]
    cols["days_since_trade"] = feats["days_since"].to_numpy(dtype=float)
    cols["anchor_source"] = [ANCHOR_SOURCES[int(s)] for s in feats["anchor_source"]]
    cols["top_drivers"] = list(drivers)
    cols["peer_bonds"] = list(peers)
    out = pd.DataFrame(cols)
    return out[output_columns(levels)]
