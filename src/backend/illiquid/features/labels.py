"""Trades -> observed G-spreads (spec §6.2, refined per Plan 2 decision 5).

1. Each valid trade gives a yield (quoted or solved from the clean price) and a G-spread versus the fitted
   curve on the trade date at the bond's remaining maturity.
2. Outlier prints are flagged by how far they sit from the bond's own recent level, net of the day's market move.
   The reference is the bond's median clean spread over the previous 20 business days (else its last clean print);
   the day's move is the median of that deviation over the day's prints (per rating if >= 5 prints, else
   market-wide, else 0). A reference resting on fewer than 3 prints is weak (it may itself be the bad
   print), so a breach against it also needs the peer view to agree at half the threshold. A print with no own
   history is judged on its spread relative to the rating x tenor peer median (5 bd, widened to 20 bd, then rating,
   then market). The test is |deviation| > 6 x MAD (floor 10 bp), where the MAD is taken over PREVIOUS days only
   (a print never sets its own yardstick; no-history groups look back 60 bd, so late newcomers get one) by rating
   and reference kind. Two passes, so a bad print does not poison the next good one. Only the same and earlier
   days are used, so flags never change when later data arrives. Own history is used rather than a peer median
   alone because issuer effects (sd ~40 bp) dwarf the 6 x MAD scale. Known limits: a first print is only judged
   against peers (threshold several hundred bp), and no print can be judged before a yardstick exists (opening days).
3. Clean prints are combined per bond-day into a volume-weighted median.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid.data.validation import bonds_from_frame
from illiquid.domain.pricing import cashflow_batch, concat_batches, yield_from_clean
from illiquid.domain.schedule import build_schedule
from illiquid.engine.config import EngineConfig
from illiquid.features.common import bday_number, tenor_bucket, window_median
from illiquid.market.curve import CurveBook
from illiquid.util.dates import to_ordinal

PRINT_COLUMNS = ["trade_id", "bond_id", "ord", "bd", "ytm", "gsec", "spread_bp", "quantity_cr", "tau", "rating_ord", "tenor_b"]
OBS_COLUMNS = ["bond_id", "issuer_id", "sector", "rating_ord", "ord", "bd", "tau", "tenor_b", "spread_bp", "n_prints", "volume_cr"]
DROP_COLUMNS = ["trade_id", "bond_id", "reason"]
_SOLVE_CHUNK = 20_000  # trades per batched yield solve (bounds memory for long quarterly bonds)


@dataclass
class Labels:
    prints: pd.DataFrame
    obs: pd.DataFrame
    dropped: pd.DataFrame


def _solve_yields(bond_map: dict, bond_ids: np.ndarray, ords: np.ndarray, prices: np.ndarray) -> np.ndarray:
    out = np.full(ords.size, np.nan)
    order = np.argsort(bond_ids, kind="stable")
    uniq, starts = np.unique(bond_ids[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    batches: list = []
    rows_acc: list[np.ndarray] = []
    pending = 0
    for bid, s, e in zip(uniq, starts, ends):
        rows = order[s:e]
        batches.append(cashflow_batch(build_schedule(bond_map[bid]), ords[rows]))
        rows_acc.append(rows)
        pending += rows.size
        if pending >= _SOLVE_CHUNK:
            idx = np.concatenate(rows_acc)
            out[idx] = yield_from_clean(concat_batches(batches), prices[idx])
            batches, rows_acc, pending = [], [], 0
    if rows_acc:
        idx = np.concatenate(rows_acc)
        out[idx] = yield_from_clean(concat_batches(batches), prices[idx])
    return out


def trade_spreads(bonds: pd.DataFrame, trades: pd.DataFrame, curves: CurveBook, cfg: EngineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if trades.empty:
        return pd.DataFrame(columns=PRINT_COLUMNS), pd.DataFrame(columns=DROP_COLUMNS)
    info = bonds.set_index("bond_id")
    bid = trades["bond_id"].to_numpy(dtype=object)
    ords = to_ordinal(trades["trade_date"])
    mat = to_ordinal(info.loc[bid, "maturity_date"])
    reason = np.full(len(trades), "", dtype=object)
    reason[ords >= mat] = "AT_OR_AFTER_MATURITY"
    reason[(reason == "") & (ords < curves.dates_ord[0])] = "NO_CURVE"
    ok = reason == ""

    ytm = trades["yield"].to_numpy(dtype=float).copy()
    price = trades["clean_price"].to_numpy(dtype=float)
    need = ok & np.isnan(ytm)
    if need.any():
        rows = np.flatnonzero(need)
        ytm[rows] = _solve_yields(bonds_from_frame(bonds), bid[rows], ords[rows], price[rows])
    reason[ok & ~np.isfinite(ytm)] = "UNSOLVABLE_YIELD"
    ok = reason == ""

    tau = (mat - ords) / 365.0
    gsec = np.full(len(trades), np.nan)
    if ok.any():
        gsec[ok] = curves.yields(ords[ok], tau[ok])
    prints = pd.DataFrame({
        "trade_id": trades["trade_id"].to_numpy(dtype=object)[ok],
        "bond_id": bid[ok],
        "ord": ords[ok],
        "bd": bday_number(ords[ok]) if ok.any() else np.zeros(0, dtype=np.int64),
        "ytm": ytm[ok],
        "gsec": gsec[ok],
        "spread_bp": (ytm[ok] - gsec[ok]) * 1e4,
        "quantity_cr": trades["quantity_cr"].to_numpy(dtype=float)[ok],
        "tau": tau[ok],
        "rating_ord": info.loc[bid[ok], "rating_ord"].to_numpy(dtype=np.int64),
        "tenor_b": tenor_bucket(tau[ok], cfg.tenor_edges_y),
    })
    dropped = pd.DataFrame({
        "trade_id": trades["trade_id"].to_numpy(dtype=object)[~ok], "bond_id": bid[~ok], "reason": reason[~ok],
    })
    return prints.reset_index(drop=True), dropped.reset_index(drop=True)


def _lookup(left: pd.DataFrame, table: pd.DataFrame, keys: list[str]) -> np.ndarray:
    if table.empty:
        return np.full(len(left), np.nan)
    return left[keys].merge(table[keys + ["med"]], on=keys, how="left")["med"].to_numpy(dtype=float)


def flag_outliers(prints: pd.DataFrame, cfg: EngineConfig) -> np.ndarray:
    n = len(prints)
    if n == 0:
        return np.zeros(0, dtype=bool)
    p = prints[["bond_id", "bd", "rating_ord", "tenor_b", "spread_bp", "ord"]].reset_index(drop=True).copy()
    p["all"] = 0

    # peer reference for prints without own history: median of bond-day values (one vote per bond and day)
    bd_med = p.groupby(["rating_ord", "tenor_b", "bond_id", "bd"], sort=False, as_index=False)["spread_bp"].median()
    ref = np.full(n, np.nan)
    for keys, span in ((["rating_ord", "tenor_b"], cfg.peer_window_bd), (["rating_ord", "tenor_b"], 4 * cfg.peer_window_bd),
                       (["rating_ord"], 4 * cfg.peer_window_bd), (["all"], 4 * cfg.peer_window_bd)):
        tab = window_median(bd_med.assign(all=0), keys, "spread_bp", range(0, span))
        tab = tab[tab["cnt"] >= cfg.outlier_min_peers]
        ref = np.where(np.isnan(ref), _lookup(p, tab, keys + ["bd"]), ref)
    p["rel"] = p["spread_bp"].to_numpy() - ref

    flags = np.zeros(n, dtype=bool)
    for _ in range(2):  # pass 2 rebuilds references and market factors without pass-1 flags
        flags = _breaches(p, flags, cfg)
    return flags


_MIN_CONFIRMED_OWN_PRINTS = 3  # own reference needs this many clean prints to count as confirmed (not cfg.own_level_obs)
_WEAK_REF_PEER_FRAC = 0.5  # a weak own reference needs the peer view to breach at this fraction of 6 x MAD


def _own_reference(p: pd.DataFrame, flags: np.ndarray, cfg: EngineConfig) -> tuple[np.ndarray, np.ndarray]:
    """(reference, kind): the bond's median clean spread over the previous outlier_window_bd days, else its last
    clean print. kind is 2 when the reference rests on >= 3 prints, 1 when it rests on fewer (weak:
    a single unconfirmed print may itself be the bad one), 0 when there is none."""
    n, W = len(p), cfg.outlier_window_bd
    clean = p[~flags]
    tab = window_median(clean, ["bond_id"], "spread_bp", range(1, W + 1))
    own = _lookup(p, tab, ["bond_id", "bd"])
    cnt = p[["bond_id", "bd"]].merge(tab[["bond_id", "bd", "cnt"]], on=["bond_id", "bd"], how="left")["cnt"].to_numpy(dtype=float) if not tab.empty else np.full(n, np.nan)
    if clean.empty:
        last = np.full(n, np.nan)
    else:
        last = pd.merge_asof(
            p[["bd", "bond_id"]].assign(_i=np.arange(n)).sort_values("bd", kind="stable"),
            clean[["bd", "bond_id", "spread_bp"]].sort_values("bd", kind="stable"),
            on="bd", by="bond_id", allow_exact_matches=False, direction="backward",
        ).sort_values("_i")["spread_bp"].to_numpy(dtype=float)
    ref = np.where(np.isfinite(own), own, last)
    kind = np.where(np.isfinite(ref), np.where(np.nan_to_num(cnt) >= _MIN_CONFIRMED_OWN_PRINTS, 2, 1), 0)
    return ref, kind


def _breaches(p: pd.DataFrame, flags: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    n, W, m = len(p), cfg.outlier_window_bd, cfg.outlier_min_peers
    own_ref, kind = _own_reference(p, flags, cfg)
    has_ref = kind > 0
    e0 = p["spread_bp"].to_numpy() - own_ref  # move against the bond's own recent level (NaN without history)

    # market move on the day: median of the day's e0 (rating-wise if >= m prints, else market-wide, else 0).
    # Only the same day is used, so a print is never judged by a later one.
    ok = has_ref & ~flags
    d = pd.DataFrame({"rating_ord": p["rating_ord"].to_numpy()[ok], "bd": p["bd"].to_numpy()[ok], "e0": e0[ok]})
    d["all"] = 0
    move = np.zeros(n)
    for keys in (["all"], ["rating_ord"]):  # finer level overrides the coarser one where it has enough prints
        tab = window_median(d, keys, "e0", [0])
        tab = tab[tab["cnt"] >= m]
        got = _lookup(p.assign(all=0), tab, keys + ["bd"])
        move = np.where(np.isfinite(got), got, move)
    rel = p["rel"].to_numpy()
    e = np.where(has_ref, e0 - move, rel)  # no own history: fall back to the peer-relative spread

    sc = pd.DataFrame({"rating_ord": p["rating_ord"], "kind": kind, "bd": p["bd"], "abs_e": np.abs(e)})
    sc = sc[np.isfinite(sc["abs_e"])]
    # scale: median |e| of PREVIOUS days only (a print never sets its own yardstick); thin groups pool across ratings
    # and look further back, so a bond appearing late still gets a yardstick
    fine = window_median(sc, ["rating_ord", "kind"], "abs_e", range(1, W + 1))
    pooled = window_median(sc, ["kind"], "abs_e", range(1, 3 * W + 1))
    fine, pooled = fine[fine["cnt"] >= m], pooled[pooled["cnt"] >= m]

    def scale_of(kinds: np.ndarray) -> np.ndarray:
        left = pd.DataFrame({"rating_ord": p["rating_ord"], "kind": kinds, "bd": p["bd"]})
        mad = _lookup(left, fine, ["rating_ord", "kind", "bd"])
        mad = np.where(np.isnan(mad), _lookup(left, pooled, ["kind", "bd"]), mad)
        return np.maximum(mad, cfg.outlier_mad_floor_bp)  # NaN where no yardstick exists yet: nothing to judge against

    mult = cfg.outlier_mad_mult
    with np.errstate(invalid="ignore"):
        breach = np.isfinite(e) & (np.abs(e) > mult * scale_of(kind))
        # a weak (< _MIN_CONFIRMED_OWN_PRINTS prints) reference may itself be the bad print, so the peer view must agree
        peer = np.abs(rel) > _WEAK_REF_PEER_FRAC * mult * scale_of(np.zeros(n, dtype=kind.dtype))
        return np.where(kind == 1, breach & (peer | ~np.isfinite(rel)), breach)


def daily_obs(prints: pd.DataFrame, bonds: pd.DataFrame, cfg: EngineConfig) -> pd.DataFrame:
    if prints.empty:
        return pd.DataFrame(columns=OBS_COLUMNS)
    p = prints.sort_values(["bond_id", "ord", "spread_bp", "trade_id"], kind="stable").reset_index(drop=True)
    w = p["quantity_cr"].fillna(1.0).clip(lower=1e-9)
    g = w.groupby([p["bond_id"], p["ord"]], sort=False)
    hit = g.cumsum() >= 0.5 * g.transform("sum")
    picked = p[hit].groupby(["bond_id", "ord"], sort=False).head(1).set_index(["bond_id", "ord"])
    agg = p.assign(w=w).groupby(["bond_id", "ord"], sort=False).agg(n_prints=("trade_id", "size"), volume_cr=("w", "sum"))
    obs = picked[["bd", "tau", "tenor_b", "spread_bp", "rating_ord"]].join(agg).reset_index()
    static = bonds.set_index("bond_id")[["issuer_id", "sector"]]
    obs = obs.join(static, on="bond_id")
    obs["n_prints"] = obs["n_prints"].astype(np.int64)
    obs = obs.sort_values(["ord", "bond_id"], kind="stable").reset_index(drop=True)
    return obs[OBS_COLUMNS]


def build_labels(bonds: pd.DataFrame, trades: pd.DataFrame, curves: CurveBook, cfg: EngineConfig) -> Labels:
    prints, dropped = trade_spreads(bonds, trades, curves, cfg)
    if not prints.empty:
        prints["issuer_id"] = bonds.set_index("bond_id").loc[prints["bond_id"], "issuer_id"].to_numpy()
    prints["outlier"] = flag_outliers(prints, cfg)
    obs = daily_obs(prints[~prints["outlier"].astype(bool)], bonds, cfg)
    return Labels(prints=prints, obs=obs, dropped=dropped)
