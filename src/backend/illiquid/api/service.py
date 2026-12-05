"""Read-side queries for the API (spec §7): pure functions over a finished run's RunData, returning
JSON-ready dicts (NaN -> None, dates -> ISO strings)."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from illiquid.api.store import RunData
from illiquid.data.schemas import BOND_COLUMNS
from illiquid.data.validation import bonds_from_frame
from illiquid.domain.pricing import cashflow_batch
from illiquid.domain.schedule import build_schedule
from illiquid.engine.outputs import level_tag, spread_to_price
from illiquid.engine.valuation import MODELS
from illiquid.features.common import bday_to_ord

BLOTTER_SORTS = ("bond_id", "issuer_id", "rating", "sector", "maturity_date", "coupon_rate", "last_trade_date",
                 "days_since_trade", "liquidity_bucket", "point_spread_bp", "band_width_bp", "clean_price")
CURVE_GRID = np.round(np.arange(0.25, 30.0 + 1e-9, 0.25), 2)
MAX_REJECTS = 200
_VALUE_FIELDS = ("point_spread_bp", "clean_price", "dirty_price", "accrued", "ytm", "gsec_yield", "days_since_trade")


def clean(v: Any) -> Any:
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def records(df: pd.DataFrame | None) -> list[dict]:
    if df is None:
        return []
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _mid_level(rd: RunData) -> float:
    levels = rd.engine.config.levels
    return float(levels[len(levels) // 2])


def parse_drivers(text: Any) -> list[dict]:
    out = []
    for part in (text if isinstance(text, str) else "").split(";"):
        if ":" in part:
            name, val = part.rsplit(":", 1)
            out.append({"feature": name, "contribution_bp": float(val)})
    return out


def valuation_record(row: dict, levels) -> dict:
    bands = []
    for lv in levels:
        t = level_tag(lv)
        bands.append({"level": float(lv), "spread_lo": clean(row[f"spread_lo_{t}"]),
                      "spread_hi": clean(row[f"spread_hi_{t}"]), "price_lo": clean(row[f"price_lo_{t}"]),
                      "price_hi": clean(row[f"price_hi_{t}"])})
    peers = row.get("peer_bonds")
    rec = {"model": row["model"], "liquidity_bucket": row["liquidity_bucket"], "anchor_source": row["anchor_source"],
           "bands": bands, "drivers": parse_drivers(row.get("top_drivers")),
           "peer_ids": [p for p in peers.split(";") if p] if isinstance(peers, str) else []}
    rec.update({k: clean(row[k]) for k in _VALUE_FIELDS})
    return rec


# ---- blotter ------------------------------------------------------------------------------------------------
def _last_trade_dates(rd: RunData) -> pd.Series:
    """Last clean (non-outlier) bond-day, the same observations days_since_trade is counted from."""
    o = rd.engine.labels.obs
    if o.empty:
        return pd.Series(dtype=object)
    return o.groupby("bond_id")["ord"].max().map(lambda d: date.fromordinal(int(d)).isoformat())


def _blotter_frame(rd: RunData, model: str, level: float) -> pd.DataFrame:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    levels = rd.engine.config.levels
    match = [lv for lv in levels if abs(lv - level) < 1e-9]
    if not match:
        raise ValueError(f"level {level} is not one of the configured levels {list(levels)}")
    key = ("blotter", model, float(match[0]))
    if key in rd.cache:
        return rd.cache[key]
    t = level_tag(match[0])
    v = rd.valuations[model]
    ids = v["bond_id"].to_numpy()
    b = rd.engine.inputs.bonds.set_index("bond_id").loc[ids]
    f = pd.DataFrame({
        "bond_id": ids, "issuer_id": b["issuer_id"].to_numpy(), "sector": b["sector"].to_numpy(),
        "rating": b["rating"].to_numpy(), "rating_ord": b["rating_ord"].to_numpy(),
        "maturity_date": b["maturity_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "coupon_rate": b["coupon_rate"].to_numpy(dtype=float),
        "last_trade_date": _last_trade_dates(rd).reindex(ids).to_numpy(),
        "days_since_trade": v["days_since_trade"].to_numpy(),
        "liquidity_bucket": v["liquidity_bucket"].to_numpy(), "anchor_source": v["anchor_source"].to_numpy(),
        "point_spread_bp": v["point_spread_bp"].to_numpy(dtype=float),
        "spread_lo": v[f"spread_lo_{t}"].to_numpy(dtype=float), "spread_hi": v[f"spread_hi_{t}"].to_numpy(dtype=float),
        "clean_price": v["clean_price"].to_numpy(dtype=float),
        "price_lo": v[f"price_lo_{t}"].to_numpy(dtype=float), "price_hi": v[f"price_hi_{t}"].to_numpy(dtype=float),
    })
    f["band_width_bp"] = f["spread_hi"] - f["spread_lo"]
    rd.cache[key] = f
    return f


def blotter(rd: RunData, *, q: str | None = None, ratings=None, sectors=None, buckets=None, model: str = "A",
            level: float = 0.9, sort: str = "bond_id", desc: bool = False, page: int = 1,
            page_size: int = 100) -> dict:
    if sort not in BLOTTER_SORTS:
        raise ValueError(f"sort must be one of {BLOTTER_SORTS}")
    f = _blotter_frame(rd, model, level)
    m = np.ones(len(f), dtype=bool)
    if q:
        ql = q.strip().lower()
        m &= (f["bond_id"].str.lower().str.contains(ql, regex=False)
              | f["issuer_id"].str.lower().str.contains(ql, regex=False)).to_numpy()
    if ratings:
        m &= f["rating"].isin(list(ratings)).to_numpy()
    if sectors:
        m &= f["sector"].isin(list(sectors)).to_numpy()
    if buckets:
        m &= f["liquidity_bucket"].isin(list(buckets)).to_numpy()
    sort_col = "rating_ord" if sort == "rating" else sort
    keys = [sort_col] if sort_col == "bond_id" else [sort_col, "bond_id"]
    asc = [not desc] if sort_col == "bond_id" else [not desc, True]
    sel = f[m].sort_values(keys, ascending=asc, kind="stable", na_position="last")
    start = (page - 1) * page_size
    facets = {"ratings": list(f.sort_values("rating_ord")["rating"].unique()),
              "sectors": sorted(f["sector"].unique()), "buckets": sorted(f["liquidity_bucket"].unique())}
    return {"run_id": rd.run_id, "total": int(len(sel)), "page": page, "page_size": page_size, "model": model,
            "level": float(level), "facets": facets,
            "items": records(sel.iloc[start:start + page_size].drop(columns=["rating_ord"]))}


# ---- bond detail --------------------------------------------------------------------------------------------
def _trade_history(rd: RunData, bond_id: str) -> list[dict]:
    eng = rd.engine
    tr = eng.inputs.trades
    tr = tr[(tr["bond_id"] == bond_id) & (tr["trade_date"] < pd.Timestamp(eng.as_of))]
    p = eng.labels.prints
    p = p[p["bond_id"] == bond_id].set_index("trade_id")
    dr = eng.labels.dropped
    dr = dr[dr["bond_id"] == bond_id].set_index("trade_id")["reason"]
    out = []
    for r in tr.to_dict(orient="records"):
        tid = r["trade_id"]
        pr = p.loc[tid] if tid in p.index else None
        out.append({"trade_id": str(tid), "trade_date": clean(r["trade_date"]), "clean_price": clean(r["clean_price"]),
                    "quoted_yield": clean(r["yield"]), "quantity_cr": clean(r["quantity_cr"]),
                    "ytm": clean(pr["ytm"]) if pr is not None else None,
                    "spread_bp": clean(pr["spread_bp"]) if pr is not None else None,
                    "outlier": bool(pr["outlier"]) if pr is not None else False,
                    "dropped_reason": str(dr.loc[tid]) if tid in dr.index else None})
    return out


def _band_history(rd: RunData, bond_id: str) -> list[dict]:
    p = rd.predictions
    if p is None or p.empty:
        return []
    lv = _mid_level(rd)
    t = level_tag(lv)
    s = p[(p["model"] == "A") & (p["bond_id"] == bond_id)].sort_values("ord", kind="stable")
    if s.empty:
        return []
    # Spread -> yield -> clean price on each historical date, with the same curve lookup and bond maths as
    # engine.outputs.assemble_output (yield = G-sec(date, tau) + spread; price via spread_to_price).
    eng = rd.engine
    bonds = eng.inputs.bonds
    sched = build_schedule(bonds_from_frame(bonds[bonds["bond_id"] == bond_id])[bond_id])
    ords = s["ord"].to_numpy(dtype=np.int64)
    ok = (ords >= sched.issue_ord) & (ords < sched.maturity_ord) & (ords >= eng.curves.dates_ord[0])
    spreads = {"observed": "y", "point": "point", "lo": f"lo_{t}", "hi": f"hi_{t}"}
    ytm = {k: np.full(len(s), np.nan) for k in spreads}
    px = {k: np.full(len(s), np.nan) for k in spreads}
    gsec = np.full(len(s), np.nan)
    if ok.any():
        o = ords[ok]
        g = eng.curves.yields(o, (sched.maturity_ord - o) / 365.0)
        batch = cashflow_batch(sched, o)
        gsec[ok] = g
        for k, col in spreads.items():
            sp = s[col].to_numpy(dtype=float)[ok]
            ytm[k][ok] = g + sp / 1e4
            px[k][ok] = spread_to_price(batch, g, sp)
    out = []
    for i, r in enumerate(s.to_dict(orient="records")):
        out.append({"date": date.fromordinal(int(r["ord"])).isoformat(), "level": lv,
                    "observed_spread_bp": clean(r["y"]), "observed_ytm": clean(ytm["observed"][i]),
                    "observed_price": clean(px["observed"][i]),
                    "point_spread_bp": clean(r["point"]), "spread_lo": clean(r[f"lo_{t}"]),
                    "spread_hi": clean(r[f"hi_{t}"]), "gsec_yield": clean(gsec[i]),
                    "point_ytm": clean(ytm["point"][i]), "ytm_lo": clean(ytm["lo"][i]), "ytm_hi": clean(ytm["hi"][i]),
                    "point_price": clean(px["point"][i]),
                    "price_lo": clean(px["hi"][i]), "price_hi": clean(px["lo"][i])})  # prices fall as spreads rise
    return out


def bond_detail(rd: RunData, bond_id: str) -> dict:
    a = rd.valuations["A"]
    if bond_id not in set(a["bond_id"]):
        raise KeyError(bond_id)
    levels = rd.engine.config.levels
    bonds = rd.engine.inputs.bonds
    term = bonds[bonds["bond_id"] == bond_id].iloc[0]
    valuations = [valuation_record(rd.valuations[m][rd.valuations[m]["bond_id"] == bond_id].iloc[0].to_dict(), levels)
                  for m in MODELS]
    live = a.set_index("bond_id")
    info = bonds.set_index("bond_id")
    peers = []
    for pid in valuations[0]["peer_ids"]:
        if pid in live.index:
            r = live.loc[pid]
            peers.append({"bond_id": pid, "issuer_id": info.at[pid, "issuer_id"], "rating": info.at[pid, "rating"],
                          "maturity_date": clean(info.at[pid, "maturity_date"]),
                          "point_spread_bp": clean(r["point_spread_bp"]), "clean_price": clean(r["clean_price"]),
                          "days_since_trade": clean(r["days_since_trade"])})
    return {"run_id": rd.run_id, "as_of": rd.engine.as_of.isoformat(),
            "term_sheet": {k: clean(term[k]) for k in BOND_COLUMNS}, "valuations": valuations, "peers": peers,
            "trade_history": _trade_history(rd, bond_id), "band_history": _band_history(rd, bond_id)}


# ---- what-if ------------------------------------------------------------------------------------------------
def price_term_sheet(rd: RunData, term_sheet: dict) -> dict:
    row = {k: ("" if term_sheet.get(k) is None else str(term_sheet[k])) for k in BOND_COLUMNS}
    frame = pd.DataFrame([row])
    levels = rd.engine.config.levels
    vals = [valuation_record(rd.engine.value_adhoc(frame, model=m).iloc[0].to_dict(), levels) for m in MODELS]
    echo = {k: term_sheet.get(k) for k in BOND_COLUMNS}  # typed values, not the stringified validator row
    return {"run_id": rd.run_id, "as_of": rd.engine.as_of.isoformat(), "term_sheet": echo, "valuations": vals}


# ---- model health -------------------------------------------------------------------------------------------
def metrics(rd: RunData) -> dict:
    lv = _mid_level(rd)
    t = level_tag(lv)
    widths = {}
    for m in MODELS:
        v = rd.valuations[m]
        w = (v[f"spread_hi_{t}"] - v[f"spread_lo_{t}"]).to_numpy(dtype=float)
        widths[m] = w[np.isfinite(w)]
    allw = np.concatenate(list(widths.values())) if widths else np.zeros(0)
    edges = np.histogram_bin_edges(allw, bins=20) if allw.size else np.zeros(0)
    hist = [{"model": m, "edges": [float(e) for e in edges],
             "counts": [int(c) for c in np.histogram(w, bins=edges)[0]] if edges.size else []}
            for m, w in widths.items()]
    return {"run_id": rd.run_id, "level": lv, "summary": summary_rows(rd.summary),
            "calibration": calibration_rows(rd.calibration), "rolling": rolling_rows(rd.rolling),
            "truth": truth_rows(rd.truth), "width_histogram": hist}


def _tags(df: pd.DataFrame, prefix: str) -> list[str]:
    pat = re.compile(rf"{re.escape(prefix)}(\d+)")
    return sorted({m.group(1) for c in df.columns if (m := pat.fullmatch(str(c)))}, key=int)


def summary_rows(df: pd.DataFrame | None) -> list[dict]:
    """backtest_summary.csv (wide: cov_80, width_90, ...) -> one row per model x bucket with per-level stats."""
    if df is None:
        return []
    tags = _tags(df, "cov_")
    return [{"model": str(r["model"]), "bucket": str(r["bucket"]), "n": int(r["n"]), "mae": clean(r["mae"]),
             "rmse": clean(r["rmse"]),
             "levels": [{"level": int(t) / 100, "cov": clean(r[f"cov_{t}"]), "aci_cov": clean(r.get(f"aci_cov_{t}")),
                         "width": clean(r.get(f"width_{t}")), "winkler": clean(r.get(f"winkler_{t}")),
                         "pinball": clean(r.get(f"pinball_{t}"))} for t in tags]}
            for r in df.to_dict(orient="records")]


def truth_rows(df: pd.DataFrame | None) -> list[dict]:
    if df is None:
        return []
    tags = _tags(df, "cov_truth_")
    return [{"model": str(r["model"]), "bucket": str(r["bucket"]), "n": int(r["n"]),
             "mae_truth": clean(r["mae_truth"]), "rmse_truth": clean(r["rmse_truth"]),
             "levels": [{"level": int(t) / 100, "cov": clean(r[f"cov_truth_{t}"])} for t in tags]}
            for r in df.to_dict(orient="records")]


def calibration_rows(df: pd.DataFrame | None) -> list[dict]:
    if df is None:
        return []
    return [{"model": str(r["model"]), "nominal": float(r["nominal"]), "empirical": clean(r["empirical"]),
             "n": int(r["n"])} for r in df.to_dict(orient="records")]


def rolling_rows(df: pd.DataFrame | None) -> list[dict]:
    """Rolling coverage keyed by ISO date: the business-day index is mapped back through the engine calendar."""
    if df is None or df.empty:
        return []
    dates = [date.fromordinal(int(o)).isoformat() for o in bday_to_ord(df["bd"].to_numpy(dtype=np.int64))]
    return [{"model": str(r["model"]), "date": d, "static": clean(r["static"]), "aci": clean(r["aci"]),
             "n": int(r["n"])} for r, d in zip(df.to_dict(orient="records"), dates)]


# ---- curve --------------------------------------------------------------------------------------------------
def curve(rd: RunData, on: str | None = None) -> dict:
    eng = rd.engine
    book = eng.curves
    target = date.fromisoformat(on) if on else eng.as_of
    if target > eng.as_of:
        raise ValueError(f"date {target} is after the valuation date {eng.as_of}")
    try:
        used = book.date_used(target.toordinal())
    except KeyError:
        raise ValueError(f"no G-sec curve on or before {target}") from None
    c = book.curve_on(target.toordinal())
    raw = eng.inputs.curve
    raw = raw[raw["date"] == pd.Timestamp(date.fromordinal(used))].sort_values("tenor_years", kind="stable")
    return {"run_id": rd.run_id, "date": target.isoformat(), "curve_date": date.fromordinal(used).isoformat(),
            "kind": type(c).__name__, "available_dates": [date.fromordinal(int(o)).isoformat() for o in book.dates_ord],
            "fitted": [{"tenor_years": float(tn), "yield": clean(y)} for tn, y in zip(CURVE_GRID, c.yield_at(CURVE_GRID))],
            "points": [{"tenor_years": clean(r["tenor_years"]), "yield": clean(r["yield"])}
                       for r in raw.to_dict(orient="records")]}


# ---- run detail ---------------------------------------------------------------------------------------------
def validation_summary(r: pd.DataFrame) -> dict:
    return {"n_rejects": int(len(r)),
            "by_file": {str(k): int(v) for k, v in r["file"].value_counts().sort_index().items()},
            "by_reason": {str(k): int(v) for k, v in r["reason"].value_counts().sort_index().items()},
            "rejects": records(r.head(MAX_REJECTS))}


def headline(summary: pd.DataFrame | None) -> list[dict]:
    if summary is None:
        return []
    return summary_rows(summary[summary["bucket"] == "ALL"])
