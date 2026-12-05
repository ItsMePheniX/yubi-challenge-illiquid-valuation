"""Seeded synthetic Indian corporate bond market with known true spreads."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid.data.schemas import RATINGS
from illiquid.data.synthetic.config import (
    BASE_SPREAD_BP, GSEC_TENORS, RATING_PROBS, SECTORS, TENOR_CHOICES, TENOR_PROBS,
    Scenario, SyntheticConfig, WorldParams, draw_world,
)
from illiquid.domain.bond import Bond
from illiquid.domain.daycount import DayCount, add_months
from illiquid.domain.pricing import cashflow_batch, dirty_price
from illiquid.domain.schedule import build_schedule
from illiquid.market.curve import ns_loadings


@dataclass
class SyntheticMarket:
    bonds: pd.DataFrame
    trades: pd.DataFrame
    curve: pd.DataFrame
    truth: pd.DataFrame
    metadata: dict

    def write(self, out_dir: Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.bonds.to_csv(out / "bonds.csv", index=False)
        self.trades.to_csv(out / "trades.csv", index=False)
        self.curve.to_csv(out / "gsec_curve.csv", index=False)
        self.truth.to_parquet(out / "truth.parquet", index=False)
        (out / "metadata.json").write_text(json.dumps(self.metadata, indent=2, sort_keys=True))


def _ar1(rng: np.random.Generator, n_paths: int, n_steps: int, sd: float, phi: float) -> np.ndarray:
    """Stationary zero-mean AR(1) paths with marginal standard deviation `sd`."""
    x = np.empty((n_paths, n_steps))
    x[:, 0] = rng.normal(0.0, sd, n_paths)
    eps = rng.normal(0.0, sd * np.sqrt(1.0 - phi**2), (n_paths, n_steps))
    for t in range(1, n_steps):
        x[:, t] = phi * x[:, t - 1] + eps[:, t]
    return x


def generate(cfg: SyntheticConfig) -> SyntheticMarket:
    rng = np.random.default_rng(cfg.seed)
    world: WorldParams = draw_world(rng)
    T = cfg.n_days
    days = pd.bdate_range(cfg.start_date, periods=T)
    day_ords = np.array([d.toordinal() for d in days.date], dtype=np.int64)
    day_str = np.array([d.isoformat() for d in days.date])
    start_ord = int(day_ords[0])
    shock_day = int(rng.integers(int(0.6 * T), int(0.8 * T)))

    # --- G-sec curve: Nelson–Siegel factors as AR(1) processes -------------------------
    factors = np.column_stack([
        world.ns_level + _ar1(rng, 1, T, 0.004, 0.995)[0],
        world.ns_slope + _ar1(rng, 1, T, 0.004, 0.995)[0],
        world.ns_curv + _ar1(rng, 1, T, 0.004, 0.99)[0],
    ])
    if cfg.scenario is Scenario.RATE_SHOCK:
        factors[shock_day:, 0] += 0.015
    tenors = np.array(GSEC_TENORS)
    load = ns_loadings(tenors, world.ns_lambda)
    curve_y = factors @ load.T + rng.normal(0.0, 0.0002, (T, tenors.size))
    curve = pd.DataFrame({
        "date": np.repeat(day_str, tenors.size),
        "tenor_years": np.tile(tenors, T),
        "yield": np.round(curve_y.ravel(), 6),
    })

    # --- Issuers -----------------------------------------------------------------------
    n_iss = cfg.n_issuers
    initial_rating = rng.choice(len(RATINGS), n_iss, p=RATING_PROBS)
    issuer_sector = rng.choice(np.array(SECTORS), n_iss)
    issuer_sd = world.issuer_sd_bp * (1.0 + 0.15 * initial_rating)
    issuer_eff = _ar1(rng, n_iss, T, 1.0, 0.995) * issuer_sd[:, None]
    credit = _ar1(rng, 1, T, world.credit_sd_bp, 0.99)[0]
    rating_path = np.repeat(initial_rating[:, None], T, axis=1)
    if cfg.scenario is Scenario.DOWNGRADES:
        for i in np.flatnonzero(rng.random(n_iss) < 0.15):
            d = int(rng.integers(int(0.4 * T), int(0.8 * T)))
            rating_path[i, d:] = min(len(RATINGS) - 1, int(initial_rating[i]) + int(rng.integers(1, 4)))
    final_rating = rating_path[:, -1]

    # --- Bonds -------------------------------------------------------------------------
    rows, issuer_idx = [], []
    fwd = int(T * 7 / 5 * 0.8)
    for i in range(n_iss):
        nb = int(min(8, 1 + rng.poisson(3)))
        for k in range(nb):
            tenor = int(rng.choice(TENOR_CHOICES, p=TENOR_PROBS))
            back = min(6 * 365, tenor * 365 - 60)
            issue = date.fromordinal(start_ord + int(rng.integers(-back, fwd)))
            maturity = add_months(issue, 12 * tenor)
            zero = bool(rng.random() < cfg.zero_coupon_share)
            r0 = int(initial_rating[i])
            raw_coupon = world.ns_level + BASE_SPREAD_BP[r0] * world.base_spread_scale / 1e4 + rng.normal(0.0, 0.004)
            coupon = 0.0 if zero else float(np.clip(round(raw_coupon, 4), 0.04, 0.16))
            rows.append({
                "bond_id": f"SYN{i:04d}B{k}",
                "issuer_id": f"ISS{i:04d}",
                "sector": str(issuer_sector[i]),
                "rating": RATINGS[int(final_rating[i])],
                "seniority": "secured" if rng.random() < 0.7 else "unsecured",
                "issue_date": issue.isoformat(),
                "maturity_date": maturity.isoformat(),
                "coupon_rate": coupon,
                "coupon_freq": int(rng.choice([1, 2, 4], p=[0.6, 0.3, 0.1])),
                "day_count": str(rng.choice(["ACT/ACT", "ACT/365F", "30/360"], p=[0.5, 0.35, 0.15])),
                "face_value": 100.0,
                "issue_size_cr": float(np.clip(round(float(np.exp(rng.normal(np.log(250), 0.9))), 1), 10.0, 5000.0)),
            })
            issuer_idx.append(i)
    bonds = pd.DataFrame(rows)
    iss = np.array(issuer_idx)
    B = len(bonds)

    # --- True spreads (bp), shape (B, T) ------------------------------------------------
    issue_ords = np.array([date.fromisoformat(s).toordinal() for s in bonds["issue_date"]], dtype=np.int64)
    mat_ords = np.array([date.fromisoformat(s).toordinal() for s in bonds["maturity_date"]], dtype=np.int64)
    dd = day_ords[None, :]
    alive = (dd >= issue_ords[:, None]) & (dd < mat_ords[:, None])
    tau = np.maximum((mat_ords[:, None] - dd) / 365.25, 0.0)
    age = np.maximum((dd - issue_ords[:, None]) / 365.25, 0.0)
    ordm = rating_path[iss]
    base = BASE_SPREAD_BP[ordm] * world.base_spread_scale
    sector_prem = np.array([world.sector_premia_bp[s] for s in bonds["sector"]])[:, None]
    log_size = np.log(bonds["issue_size_cr"].to_numpy())
    z_size = (log_size - log_size.mean()) / (log_size.std() + 1e-12)
    unsecured = (bonds["seniority"].to_numpy() == "unsecured")[:, None] * world.unsecured_bp
    static = rng.normal(0.0, 8.0, B)[:, None]
    spread = (
        base + sector_prem + world.slope_bp * (1.0 + 0.3 * ordm) * np.log1p(tau)
        + issuer_eff[iss] + credit[None, :] * (1.0 + 0.25 * ordm)
        - world.liquidity_bp * z_size[:, None] + 0.5 * age + static + unsecured
    )
    if cfg.scenario is Scenario.CREDIT_STRESS:
        ramp = np.clip((np.arange(T) - shock_day) / 10.0, 0.0, 1.0)[None, :]
        spread = spread + base * ramp * (ordm >= 4)

    # --- Trades --------------------------------------------------------------------------
    sizes = bonds["issue_size_cr"].to_numpy()
    lam = np.exp(rng.normal(np.log(world.trade_rate_median), world.trade_rate_sigma, B)) * np.sqrt(sizes / 250.0)
    lam_bt = np.minimum(lam[:, None] * np.where(age < 1.0, 1.5, 1.0) * alive, 2.0)
    if cfg.scenario is Scenario.SPARSE:
        silent = rng.random(B) < 0.9
        lam_bt[silent, max(0, T - 70):] = 0.0
    counts = rng.poisson(lam_bt)
    b_idx, t_idx = np.nonzero(counts)
    reps = counts[b_idx, t_idx]
    b_idx, t_idx = np.repeat(b_idx, reps), np.repeat(t_idx, reps)
    n_tr = b_idx.size
    qty = np.clip(np.round(np.exp(rng.normal(np.log(5.0), 1.0, n_tr)), 2), 0.1, None)
    noise_sd = world.noise_floor_bp + world.noise_size_bp / np.sqrt(qty)
    eps = rng.normal(0.0, 1.0, n_tr) * noise_sd
    outlier = rng.random(n_tr) < cfg.outlier_rate
    eps = eps + outlier * rng.choice([-1.0, 1.0], n_tr) * rng.uniform(50.0, 200.0, n_tr)
    trade_spread = spread[b_idx, t_idx] + eps
    taus = tau[b_idx, t_idx]
    gsec = (ns_loadings(taus, world.ns_lambda) * factors[t_idx]).sum(axis=1)
    ytm = gsec + trade_spread / 1e4
    yield_quoted = rng.random(n_tr) < cfg.yield_quote_share

    schedules = {}

    def schedule_of(b: int):
        if b not in schedules:
            r = bonds.iloc[b]
            schedules[b] = build_schedule(Bond(
                bond_id=r["bond_id"], issue_date=date.fromisoformat(r["issue_date"]),
                maturity_date=date.fromisoformat(r["maturity_date"]), coupon_rate=float(r["coupon_rate"]),
                coupon_freq=int(r["coupon_freq"]), day_count=DayCount(r["day_count"]),
            ))
        return schedules[b]

    clean = np.empty(n_tr)
    for b in np.unique(b_idx):
        m = b_idx == b
        batch = cashflow_batch(schedule_of(int(b)), day_ords[t_idx[m]])
        clean[m] = dirty_price(batch, ytm[m]) - batch.accrued

    trades = pd.DataFrame({
        "bond_id": bonds["bond_id"].to_numpy()[b_idx],
        "trade_date": day_str[t_idx],
        "clean_price": np.where(yield_quoted, np.nan, np.round(clean, 4)),
        "yield": np.where(yield_quoted, np.round(ytm, 6), np.nan),
        "quantity_cr": qty,
    })
    trades = trades.sort_values(["trade_date", "bond_id"], kind="stable").reset_index(drop=True)
    trades.insert(0, "trade_id", [f"T{n:07d}" for n in range(len(trades))])

    # --- Ground truth (never read by the engine) ---------------------------------------
    tb, tt = np.nonzero(alive)
    true_spread = spread[tb, tt]
    true_gsec = (ns_loadings(tau[tb, tt], world.ns_lambda) * factors[tt]).sum(axis=1)  # noise-free curve
    true_ytm = true_gsec + true_spread / 1e4
    true_clean = np.empty(tb.size)
    starts = np.searchsorted(tb, np.arange(B + 1))  # tb is sorted by bond
    for b in range(B):
        lo_i, hi_i = starts[b], starts[b + 1]
        if hi_i > lo_i:
            batch = cashflow_batch(schedule_of(b), day_ords[tt[lo_i:hi_i]])
            true_clean[lo_i:hi_i] = dirty_price(batch, true_ytm[lo_i:hi_i]) - batch.accrued
    truth = pd.DataFrame({
        "date": day_str[tt],
        "bond_id": bonds["bond_id"].to_numpy()[tb],
        "true_spread_bp": true_spread,
        "true_gsec_yield": true_gsec,
        "true_ytm": true_ytm,
        "true_clean_price": true_clean,
    }).sort_values(["date", "bond_id"], kind="stable").reset_index(drop=True)

    metadata = {
        "config": cfg.to_dict(),
        "world": asdict(world),
        "shock_day": shock_day,
        "shock_date": str(day_str[shock_day]),
        "initial_rating": {f"ISS{i:04d}": RATINGS[int(initial_rating[i])] for i in range(n_iss)},
    }
    return SyntheticMarket(bonds=bonds, trades=trades, curve=curve, truth=truth, metadata=metadata)
