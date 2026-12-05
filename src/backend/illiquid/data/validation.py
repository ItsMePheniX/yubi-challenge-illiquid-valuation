"""Row-level validation: bad rows go to rejects with a reason code; the run never crashes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid.data.schemas import (
    BOND_COLUMNS, CURVE_COLUMNS, DAY_COUNT_ALIASES, RATING_ORD, SENIORITIES, TRADE_REQUIRED,
    SchemaError, normalize_rating,
)
from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount

REJECT_COLUMNS = ["file", "row", "record_id", "reason"]


@dataclass
class ValidatedInputs:
    bonds: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    rejects: pd.DataFrame


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing required columns {missing}")


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "NaN", "None", "NaT"])


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.where(~_blank(s)), errors="coerce", format="ISO8601").astype("datetime64[ns]")


def _num(s: pd.Series) -> pd.Series:
    out = pd.to_numeric(s.where(~_blank(s)), errors="coerce").astype(float)
    return out.where(np.isfinite(out))  # +/-inf is not a usable number: treat as unparseable (BAD_NUMBER)


class _Flags:
    def __init__(self, index: pd.Index) -> None:
        self.reason = pd.Series("", index=index, dtype=object)

    def flag(self, mask: pd.Series, code: str) -> None:
        mask = mask.fillna(False).astype(bool)
        self.reason[(self.reason == "") & mask] = code

    @property
    def ok(self) -> pd.Series:
        return self.reason == ""

    def rejects(self, file: str, ids: pd.Series) -> pd.DataFrame:
        bad = ~self.ok
        return pd.DataFrame({"file": file, "row": self.reason.index[bad], "record_id": ids[bad].astype(str).to_numpy(), "reason": self.reason[bad].to_numpy()})


def _validate_bonds(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require(raw, BOND_COLUMNS, "bonds")
    df = raw.reset_index(drop=True)
    f = _Flags(df.index)
    for c in BOND_COLUMNS:
        f.flag(_blank(df[c]), f"MISSING_FIELD:{c}")
    issue, mat = _dates(df["issue_date"]), _dates(df["maturity_date"])
    f.flag(issue.isna() | mat.isna(), "BAD_DATE")
    coupon, freq = _num(df["coupon_rate"]), _num(df["coupon_freq"])
    face, size = _num(df["face_value"]), _num(df["issue_size_cr"])
    f.flag(coupon.isna() | freq.isna() | face.isna() | size.isna(), "BAD_NUMBER")
    f.flag(mat <= issue, "MATURITY_BEFORE_ISSUE")
    rating = df["rating"].map(normalize_rating)
    f.flag(~rating.isin(list(RATING_ORD)), "UNKNOWN_RATING")
    dc = df["day_count"].astype(str).str.strip().str.upper().map(DAY_COUNT_ALIASES)
    f.flag(dc.isna(), "UNKNOWN_DAY_COUNT")
    f.flag(~freq.isin([1, 2, 4]), "BAD_FREQUENCY")
    f.flag((coupon < 0) | (coupon > 0.30), "COUPON_OUT_OF_RANGE")
    f.flag(face <= 0, "NON_POSITIVE_FACE")
    f.flag(size <= 0, "NON_POSITIVE_SIZE")
    seniority = df["seniority"].astype(str).str.strip().str.lower()
    f.flag(~seniority.isin(SENIORITIES), "UNKNOWN_SENIORITY")
    bond_id = df["bond_id"].astype(str).str.strip()
    f.flag(bond_id.duplicated(keep="first"), "DUPLICATE_ID")

    ok = f.ok
    out = pd.DataFrame({
        "bond_id": bond_id[ok],
        "issuer_id": df["issuer_id"][ok].astype(str).str.strip(),
        "sector": df["sector"][ok].astype(str).str.strip(),
        "rating": rating[ok],
        "rating_ord": rating[ok].map(RATING_ORD).astype(np.int64),
        "seniority": seniority[ok],
        "issue_date": issue[ok],
        "maturity_date": mat[ok],
        "coupon_rate": coupon[ok].astype(float),
        "coupon_freq": freq[ok].astype(np.int64),
        "day_count": dc[ok],
        "face_value": face[ok].astype(float),
        "issue_size_cr": size[ok].astype(float),
    })
    out = out.sort_values("bond_id", kind="stable").reset_index(drop=True)
    return out, f.rejects("bonds", bond_id)


def validate_bonds_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate bond rows outside a full input set (used for ad-hoc term sheets in what-if pricing)."""
    return _validate_bonds(raw)


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({
        "trade_id": pd.Series(dtype=object), "bond_id": pd.Series(dtype=object),
        "trade_date": pd.Series(dtype="datetime64[ns]"), "clean_price": pd.Series(dtype=float),
        "yield": pd.Series(dtype=float), "quantity_cr": pd.Series(dtype=float),
    })


def _validate_trades(raw: pd.DataFrame, bonds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw.shape == (0, 0):  # no rows and no header: an empty trade table, not a malformed one
        return _empty_trades(), pd.DataFrame(columns=REJECT_COLUMNS)
    _require(raw, TRADE_REQUIRED, "trades")
    if "clean_price" not in raw.columns and "yield" not in raw.columns:
        raise SchemaError("trades: missing required columns ['clean_price' or 'yield']")
    df = raw.reset_index(drop=True).copy()
    for c in ("clean_price", "yield"):
        if c not in df.columns:
            df[c] = np.nan
    f = _Flags(df.index)
    for c in TRADE_REQUIRED:
        f.flag(_blank(df[c]), f"MISSING_FIELD:{c}")
    tdate = _dates(df["trade_date"])
    f.flag(tdate.isna(), "BAD_DATE")
    qty, price, yld = _num(df["quantity_cr"]), _num(df["clean_price"]), _num(df["yield"])
    f.flag(qty.isna() | (price.isna() & ~_blank(df["clean_price"])) | (yld.isna() & ~_blank(df["yield"])), "BAD_NUMBER")
    has_p, has_y = price.notna(), yld.notna()
    f.flag(has_p & has_y, "PRICE_AND_YIELD_BOTH")
    f.flag(~has_p & ~has_y, "PRICE_AND_YIELD_MISSING")
    f.flag(has_p & (price <= 0), "NON_POSITIVE_PRICE")
    f.flag(qty <= 0, "NON_POSITIVE_QUANTITY")
    f.flag(has_y & ((yld < -0.05) | (yld > 0.5)), "YIELD_OUT_OF_RANGE")
    trade_id = df["trade_id"].astype(str).str.strip()
    f.flag(trade_id.duplicated(keep="first"), "DUPLICATE_ID")
    bond_id = df["bond_id"].astype(str).str.strip()
    life = bonds.set_index("bond_id")[["issue_date", "maturity_date"]]
    f.flag(~bond_id.isin(life.index), "UNKNOWN_BOND")
    issue = bond_id.map(life["issue_date"])
    mat = bond_id.map(life["maturity_date"])
    f.flag((tdate < issue) | (tdate >= mat), "TRADE_OUTSIDE_LIFE")

    ok = f.ok
    out = pd.DataFrame({
        "trade_id": trade_id[ok],
        "bond_id": bond_id[ok],
        "trade_date": tdate[ok],
        "clean_price": price[ok].astype(float),
        "yield": yld[ok].astype(float),
        "quantity_cr": qty[ok].astype(float),
    })
    out = out.sort_values(["trade_date", "bond_id", "trade_id"], kind="stable").reset_index(drop=True)
    return out, f.rejects("trades", trade_id)


def _validate_curve(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require(raw, CURVE_COLUMNS, "curve")
    df = raw.reset_index(drop=True)
    f = _Flags(df.index)
    for c in CURVE_COLUMNS:
        f.flag(_blank(df[c]), f"MISSING_FIELD:{c}")
    d = _dates(df["date"])
    f.flag(d.isna(), "BAD_DATE")
    tenor, y = _num(df["tenor_years"]), _num(df["yield"])
    f.flag(tenor.isna() | y.isna(), "BAD_NUMBER")
    f.flag(tenor <= 0, "NON_POSITIVE_TENOR")
    f.flag((y < -0.05) | (y > 0.30), "CURVE_YIELD_OUT_OF_RANGE")
    ok = f.ok
    out = pd.DataFrame({"date": d[ok], "tenor_years": tenor[ok].astype(float), "yield": y[ok].astype(float)})
    out = out.sort_values(["date", "tenor_years", "yield"], kind="stable").reset_index(drop=True)
    ids = df["date"].astype(str) + "@" + df["tenor_years"].astype(str)
    return out, f.rejects("curve", ids)


def validate_inputs(bonds_raw: pd.DataFrame, trades_raw: pd.DataFrame, curve_raw: pd.DataFrame) -> ValidatedInputs:
    bonds, rb = _validate_bonds(bonds_raw)
    trades, rt = _validate_trades(trades_raw, bonds)
    curve, rc = _validate_curve(curve_raw)
    rejects = pd.concat([rb, rt, rc], ignore_index=True)
    if rejects.empty:
        rejects = pd.DataFrame(columns=REJECT_COLUMNS)
    return ValidatedInputs(bonds=bonds, trades=trades, curve=curve, rejects=rejects)


def bonds_from_frame(bonds: pd.DataFrame) -> dict[str, Bond]:
    out: dict[str, Bond] = {}
    for r in bonds.itertuples(index=False):
        out[r.bond_id] = Bond(
            bond_id=r.bond_id, issue_date=r.issue_date.date(), maturity_date=r.maturity_date.date(),
            coupon_rate=float(r.coupon_rate), coupon_freq=int(r.coupon_freq), day_count=DayCount(r.day_count),
            issuer_id=r.issuer_id, sector=r.sector, rating=r.rating, seniority=r.seniority,
            face_value=float(r.face_value), issue_size_cr=float(r.issue_size_cr),
        )
    return out
