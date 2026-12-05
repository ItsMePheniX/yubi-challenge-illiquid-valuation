"""Point and interval metrics (spec §10 benchmarks)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquid.engine.outputs import level_tag
from illiquid.features.common import BUCKET_LABELS


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def winkler(y, lo, hi, alpha: float) -> float:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    score = (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return float(np.mean(score))


def pinball(y, q, tau: float) -> float:
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def _row(g: pd.DataFrame, levels) -> dict:
    err = g["point"].to_numpy() - g["y"].to_numpy()
    out = {"n": int(len(g)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}
    y = g["y"].to_numpy()
    for lv in levels:
        t, a = level_tag(lv), 1.0 - lv
        lo, hi = g[f"lo_{t}"].to_numpy(), g[f"hi_{t}"].to_numpy()
        out[f"cov_{t}"] = coverage(y, lo, hi)
        if f"aci_lo_{t}" in g:
            out[f"aci_cov_{t}"] = coverage(y, g[f"aci_lo_{t}"], g[f"aci_hi_{t}"])
        out[f"width_{t}"] = float(np.mean(hi - lo))
        out[f"winkler_{t}"] = winkler(y, lo, hi, a)
        out[f"pinball_{t}"] = pinball(y, lo, a / 2) + pinball(y, hi, 1 - a / 2)
    return out


def summarize(preds: pd.DataFrame, levels) -> pd.DataFrame:
    rows = []
    for m, gm in preds.groupby("model", sort=True):
        for b, gb in gm.groupby("bucket", sort=True):
            rows.append({"model": m, "bucket": BUCKET_LABELS[int(b)], **_row(gb, levels)})
        rows.append({"model": m, "bucket": "ALL", **_row(gm, levels)})
    return pd.DataFrame(rows)


def calibration_table(preds: pd.DataFrame, curve_levels) -> pd.DataFrame:
    rows = []
    for m, g in preds.groupby("model", sort=True):
        for lv in curve_levels:
            col = f"cov_curve_{level_tag(lv)}"
            rows.append({"model": m, "nominal": float(lv), "empirical": float(g[col].mean()), "n": int(len(g))})
    return pd.DataFrame(rows)


def rolling_coverage(preds: pd.DataFrame, level: float, window_bd: int = 20) -> pd.DataFrame:
    t = level_tag(level)
    p = preds.assign(
        hit=(preds["y"] >= preds[f"lo_{t}"]) & (preds["y"] <= preds[f"hi_{t}"]),
        aci_hit=(preds["y"] >= preds[f"aci_lo_{t}"]) & (preds["y"] <= preds[f"aci_hi_{t}"]),
    )
    daily = p.groupby(["model", "bd"], sort=True).agg(hits=("hit", "sum"), aci_hits=("aci_hit", "sum"), n=("y", "size"))
    out = []
    for m, g in daily.groupby(level="model", sort=True):
        r = g.droplevel("model").rolling(window_bd, min_periods=1).sum()
        out.append(pd.DataFrame({"model": m, "bd": r.index.to_numpy(), "static": (r["hits"] / r["n"]).to_numpy(),
                                 "aci": (r["aci_hits"] / r["n"]).to_numpy(), "n": r["n"].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def coverage_at(rolling: pd.DataFrame, model: str, bd: int, column: str) -> float:
    g = rolling[(rolling["model"] == model) & (rolling["bd"] <= bd)]
    if g.empty:
        raise ValueError(f"no rolling coverage for {model} on or before bd {bd}")
    return float(g.sort_values("bd")[column].iloc[-1])
