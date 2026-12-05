"""Walk-forward backtest of A and C (spec §6.7): warm-up, refit every 21 bd, train < r - 60,
calibrate [r - 60, r), test [r, r + 21). Static CQR intervals plus online ACI intervals per level."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid.data.validation import ValidatedInputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.outputs import level_tag
from illiquid.engine.valuation import MODELS, model_quantiles
from illiquid.features.builder import build_context, build_features
from illiquid.features.labels import Labels, build_labels
from illiquid.market.curve import CurveBook
from illiquid.models.baseline import MatrixBaseline
from illiquid.models.conformal import AdaptiveAlpha, ConformalCalibrator
from illiquid.models.quantile_gbm import GbmParams, QuantileGBM, select_params


@dataclass(frozen=True)
class BacktestConfig:
    warmup_bd: int = 250
    refit_every_bd: int = 21
    # Each ACI update uses a whole test day's pooled miss rate across many bonds (not one observation),
    # so a larger step than the single-stream 0.005 of Gibbs & Candes is appropriate (see spec §14).
    aci_gamma: float = 0.05
    curve_levels: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    refits: pd.DataFrame
    params: GbmParams
    labels: Labels


def prepare_rows(inputs: ValidatedInputs, cfg: EngineConfig) -> tuple[pd.DataFrame, Labels]:
    """Features for every labelled bond-day. Each row only uses data strictly before its own date."""
    curves = CurveBook(inputs.curve)
    labels = build_labels(inputs.bonds, inputs.trades, curves, cfg)
    if labels.obs.empty:
        raise ValueError("no usable trades for a backtest")
    ctx = build_context(inputs.bonds, labels.obs, curves, cfg)
    feats = build_features(ctx, labels.obs[["bond_id", "ord"]])
    feats["y"] = labels.obs["spread_bp"].to_numpy(dtype=float)
    feats["base_point"] = MatrixBaseline(ctx).point(feats)
    ok = np.isfinite(feats["anchor"]) & np.isfinite(feats["base_point"])
    return feats[ok].reset_index(drop=True), labels


def run_backtest(inputs: ValidatedInputs, cfg: EngineConfig | None = None, bt: BacktestConfig | None = None) -> BacktestResult:
    cfg, bt = cfg or EngineConfig(), bt or BacktestConfig()
    rows, labels = prepare_rows(inputs, cfg)
    b0, b_last = int(rows["bd"].min()), int(rows["bd"].max())
    refit_bds = np.arange(b0 + bt.warmup_bd, b_last + 1, bt.refit_every_bd)
    if refit_bds.size == 0:
        raise ValueError(f"history ({b_last - b0} bd) is shorter than the warm-up ({bt.warmup_bd} bd)")
    W = cfg.calib_window_bd
    aci = {(m, lv): AdaptiveAlpha(1.0 - lv, bt.aci_gamma) for m in MODELS for lv in cfg.levels}
    params: GbmParams | None = None
    frames, log = [], []
    for r in refit_bds:
        r = int(r)
        train = rows[rows["bd"] < r - W]
        calib = rows[(rows["bd"] >= r - W) & (rows["bd"] < r)]
        test = rows[(rows["bd"] >= r) & (rows["bd"] < r + bt.refit_every_bd)]
        if test.empty or len(calib) < cfg.min_calib_rows:
            continue
        if params is None:
            params = select_params(train, cfg)
        gbm = QuantileGBM(params, cfg).fit(train, (train["y"] - train["anchor"]).to_numpy())
        log.append({"refit_bd": r, "n_train": len(train), "n_calib": len(calib), "n_test": len(test),
                    "train_max_bd": int(train["bd"].max()) if len(train) else -1,
                    "calib_min_bd": int(calib["bd"].min()), "gbm_fitted": gbm.fitted})
        b, y, days = test["bucket"].to_numpy(), test["y"].to_numpy(), test["bd"].to_numpy()
        for m in MODELS:
            lo_c, _, hi_c = model_quantiles(m, gbm, calib)
            conf = ConformalCalibrator(cfg.levels, cfg.min_bucket_samples).fit(
                lo_c, hi_c, calib["y"].to_numpy(), calib["bucket"].to_numpy())
            lo, pt, hi = model_quantiles(m, gbm, test)
            lower, upper = conf.intervals(lo, hi, pt, b)
            cl, cu = conf.intervals_at(bt.curve_levels, lo, hi, pt, b)
            aci_lo, aci_hi = np.empty_like(lower), np.empty_like(upper)
            for day in np.unique(days):
                sel = days == day
                for j, lv in enumerate(cfg.levels):
                    a = aci[(m, lv)]
                    l_, u_ = conf.intervals_at([a.level()], lo[sel], hi[sel], pt[sel], b[sel])
                    aci_lo[sel, j], aci_hi[sel, j] = l_[:, 0], u_[:, 0]
                    a.update(float(np.mean((y[sel] < l_[:, 0]) | (y[sel] > u_[:, 0]))))
            frame = {"model": m, "refit_bd": r, "bond_id": test["bond_id"].to_numpy(), "ord": test["ord"].to_numpy(),
                     "bd": days, "bucket": b, "y": y, "point": pt}
            for j, lv in enumerate(cfg.levels):
                t = level_tag(lv)
                frame[f"lo_{t}"], frame[f"hi_{t}"] = lower[:, j], upper[:, j]
                frame[f"aci_lo_{t}"], frame[f"aci_hi_{t}"] = aci_lo[:, j], aci_hi[:, j]
            for j, lv in enumerate(bt.curve_levels):
                frame[f"cov_curve_{level_tag(lv)}"] = (y >= cl[:, j]) & (y <= cu[:, j])
            frames.append(pd.DataFrame(frame))
    if not frames:
        raise ValueError("backtest produced no test windows")
    return BacktestResult(pd.concat(frames, ignore_index=True), pd.DataFrame(log), params, labels)
