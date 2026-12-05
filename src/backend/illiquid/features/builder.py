"""Point-in-time features, liquidity buckets and anchors (spec §6.3).

Every value for a query (bond, date t) uses observations strictly before t and the G-sec curve on t.
Anchor priority: own (median of last <= 3 peer-relative spreads + today's peer level) -> issuer
(peer level + issuer residual shrunk toward the sector mean residual) -> peer (rating x tenor-bucket level) -> rating (expanding median).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid.engine.config import EngineConfig
from illiquid.features.common import WindowSum, bday_number, liquidity_bucket, tenor_bucket
from illiquid.features.peers import LevelTables
from illiquid.market.curve import CurveBook
from illiquid.util.dates import to_ordinal

ANCHOR_SOURCES = ("own", "issuer", "peer", "rating")


def static_table(bonds: pd.DataFrame) -> pd.DataFrame:
    s = bonds.sort_values("bond_id", kind="stable").reset_index(drop=True)
    sectors = sorted(s["sector"].unique())
    issuers = sorted(s["issuer_id"].unique())
    coupon = s["coupon_rate"].astype(float)
    out = pd.DataFrame({
        "bond_id": s["bond_id"], "issuer_id": s["issuer_id"], "sector": s["sector"],
        "rating_ord": s["rating_ord"].astype(np.int64),
        "unsecured": (s["seniority"] == "unsecured").astype(float),
        "coupon": coupon, "log_size": np.log1p(s["issue_size_cr"].astype(float)),
        "is_zero": (coupon == 0.0).astype(float),
        "issue_ord": to_ordinal(s["issue_date"]), "mat_ord": to_ordinal(s["maturity_date"]),
    })
    out["sector_code"] = out["sector"].map({k: i for i, k in enumerate(sectors)}).astype(float)
    out["issuer_code"] = out["issuer_id"].map({k: i for i, k in enumerate(issuers)}).astype(np.int64)
    out["bond_code"] = np.arange(len(out), dtype=np.int64)
    return out.set_index(pd.Index(out["bond_id"].to_numpy(), name=None))


@dataclass
class FeatureContext:
    cfg: EngineConfig
    curves: CurveBook
    static: pd.DataFrame
    obs: pd.DataFrame
    levels: LevelTables
    bond_cnt: WindowSum
    issuer_sum: WindowSum
    issuer_cnt: WindowSum
    sector_sum: WindowSum
    sector_cnt: WindowSum


def build_context(bonds: pd.DataFrame, obs: pd.DataFrame, curves: CurveBook, cfg: EngineConfig,
                  horizon_bd: int | None = None) -> FeatureContext:
    if obs.empty:
        raise ValueError("no observations to build features from")
    static = static_table(bonds)
    levels = LevelTables.build(obs, cfg, horizon_bd)
    o = obs.sort_values(["bond_id", "ord"], kind="stable").reset_index(drop=True)
    lvl, _ = levels.peer_level(o["rating_ord"].to_numpy(), o["tenor_b"].to_numpy(), o["bd"].to_numpy())
    o["resid"] = o["spread_bp"].to_numpy(float) - lvl
    o["own_med"] = o.groupby("bond_id", sort=False)["resid"].transform(
        lambda s: s.rolling(cfg.own_level_obs, min_periods=1).median())
    st = static.loc[o["bond_id"].to_numpy()]
    bd = o["bd"].to_numpy(np.int64)
    res = o["resid"].to_numpy(float)
    fin = np.isfinite(res)
    ic, bc = st["issuer_code"].to_numpy(), st["bond_code"].to_numpy()
    sc = st["sector_code"].to_numpy().astype(np.int64)
    ones = np.ones(int(fin.sum()))
    return FeatureContext(
        cfg=cfg, curves=curves, static=static,
        obs=o.sort_values(["ord", "bond_id"], kind="stable").reset_index(drop=True), levels=levels,
        bond_cnt=WindowSum(bc, bd, np.ones(len(o))),
        issuer_sum=WindowSum(ic[fin], bd[fin], res[fin]), issuer_cnt=WindowSum(ic[fin], bd[fin], ones),
        sector_sum=WindowSum(sc[fin], bd[fin], res[fin]), sector_cnt=WindowSum(sc[fin], bd[fin], ones),
    )


def _last_obs(obs: pd.DataFrame, bond_ids: np.ndarray, ords: np.ndarray) -> pd.DataFrame:
    left = pd.DataFrame({"bond_id": bond_ids, "ord": ords, "_i": np.arange(len(ords))}).sort_values("ord", kind="stable")
    right = obs[["bond_id", "ord", "bd", "spread_bp", "own_med"]].rename(columns={"bd": "last_bd", "spread_bp": "last_spread"})
    right = right.assign(last_ord=right["ord"]).sort_values("ord", kind="stable")
    m = pd.merge_asof(left, right, on="ord", by="bond_id", allow_exact_matches=False, direction="backward")
    return m.sort_values("_i", kind="stable").reset_index(drop=True)


def build_features(ctx: FeatureContext, queries: pd.DataFrame) -> pd.DataFrame:
    cfg = ctx.cfg
    bond_ids = queries["bond_id"].to_numpy(dtype=object)
    ords = queries["ord"].to_numpy(dtype=np.int64)
    missing = ~pd.Index(bond_ids).isin(ctx.static.index)
    if missing.any():
        raise KeyError(f"unknown bond_id(s): {sorted(set(bond_ids[missing]))[:5]}")
    st = ctx.static.loc[bond_ids]
    bd = bday_number(ords) if len(ords) else np.zeros(0, dtype=np.int64)
    tau = (st["mat_ord"].to_numpy() - ords) / 365.0
    rating = st["rating_ord"].to_numpy(np.int64)
    tb = tenor_bucket(tau, cfg.tenor_edges_y)
    out = pd.DataFrame({"bond_id": bond_ids, "ord": ords, "bd": bd, "rating_ord": rating, "tenor_b": tb})
    for c in ("sector_code", "unsecured", "coupon", "log_size", "is_zero"):
        out[c] = st[c].to_numpy()
    out["tau"] = tau
    out["age"] = (ords - st["issue_ord"].to_numpy()) / 365.0
    level, slope = ctx.curves.level_slope(ords)
    out["curve_level_bp"], out["curve_slope_bp"] = level * 1e4, slope * 1e4

    last = _last_obs(ctx.obs, bond_ids, ords)
    has = last["last_ord"].notna().to_numpy()
    last_bd = last["last_bd"].to_numpy(dtype=float)
    out["last_spread"] = last["last_spread"].to_numpy(dtype=float)
    out["days_since"] = np.where(has, bd - last_bd, np.nan)
    move = np.full(len(out), np.nan)
    if has.any():
        lo = last["last_ord"].to_numpy(dtype=float)[has].astype(np.int64)
        move[has] = (ctx.curves.yields(ords[has], tau[has]) - ctx.curves.yields(lo, tau[has])) * 1e4
    out["curve_move_bp"] = move
    bc = st["bond_code"].to_numpy()
    out["n30"] = ctx.bond_cnt.sum(bc, bd - 30, bd)
    out["n90"] = ctx.bond_cnt.sum(bc, bd - 90, bd)

    # Issuer residual: issuer mean residual over the window, shrunk toward the SECTOR mean residual (not a
    # rating x sector mean). Residuals are already net of the rating x tenor peer level, so keying the
    # shrinkage target on rating would make a GBM feature and the issuer anchor depend on rating outside the
    # isotonic level tables and break I12 (spec §14).
    W, k = cfg.issuer_window_bd, cfg.issuer_shrink_k
    ic, sc = st["issuer_code"].to_numpy(), st["sector_code"].to_numpy().astype(np.int64)
    n_i, s_i = ctx.issuer_cnt.sum(ic, bd - W, bd), ctx.issuer_sum.sum(ic, bd - W, bd)
    n_s, s_s = ctx.sector_cnt.sum(sc, bd - W, bd), ctx.sector_sum.sum(sc, bd - W, bd)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_i = s_i / n_i
        m_s = np.where(n_s > 0, s_s / np.where(n_s > 0, n_s, 1.0), 0.0)
    w = n_i / (n_i + k)
    issuer_resid = np.where(n_i > 0, w * m_i + (1.0 - w) * m_s, np.nan)
    out["issuer_resid"], out["issuer_n"] = issuer_resid, n_i

    peer_now, observed = ctx.levels.peer_level(rating, tb, bd)
    peer_then = np.full(len(out), np.nan)
    if has.any():
        peer_then[has], _ = ctx.levels.peer_level(rating[has], tb[has], last_bd[has].astype(np.int64) + 1)
    peer_move = np.where(has, np.nan_to_num(peer_now - peer_then, nan=0.0), np.nan)
    out["peer_level"], out["peer_move"] = peer_now, peer_move
    out["rating_med"] = ctx.levels.rating_level(rating, bd)
    out["bucket"] = liquidity_bucket(out["days_since"].to_numpy(), cfg.bucket_edges_bd)

    own_med = last["own_med"].to_numpy(dtype=float)
    own_anchor = np.where(np.isfinite(own_med), own_med + peer_now, out["last_spread"].to_numpy() + peer_move)
    has_issuer = (n_i > 0) & np.isfinite(issuer_resid)
    out["anchor"] = np.where(has, own_anchor, np.where(has_issuer, peer_now + issuer_resid, peer_now))
    out["anchor_source"] = np.where(has, 0, np.where(has_issuer, 1, np.where(observed, 2, 3))).astype(np.int64)
    out["anchor_kind"] = np.minimum(out["anchor_source"].to_numpy(), 2)  # peer and rating are both level anchors
    return out


def peer_bonds(ctx: FeatureContext, feats: pd.DataFrame, n: int = 5) -> list[str]:
    W = ctx.cfg.baseline_window_bd
    res = [""] * len(feats)
    bds, r = feats["bd"].to_numpy(), feats["rating_ord"].to_numpy()
    t, b = feats["tenor_b"].to_numpy(), feats["bond_id"].to_numpy()
    for day in np.unique(bds):
        win = ctx.obs[(ctx.obs["bd"] >= day - W) & (ctx.obs["bd"] < day)]
        win = win.sort_values(["bd", "bond_id"], ascending=[False, True], kind="stable")
        groups = {key: list(dict.fromkeys(g["bond_id"])) for key, g in win.groupby(["rating_ord", "tenor_b"], sort=True)}
        for i in np.flatnonzero(bds == day):
            cand = [x for x in groups.get((int(r[i]), int(t[i])), []) if x != b[i]]
            res[i] = ";".join(cand[:n])
    return res
