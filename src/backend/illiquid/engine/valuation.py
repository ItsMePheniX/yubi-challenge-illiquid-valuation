"""ValuationEngine: the single entry point used by the CLI, API and tests (spec §2.4, §6).

fit(as_of) first truncates inputs to trades strictly before as_of and curve points on or before as_of, so
nothing downstream can see the future (I13 holds by construction).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

from illiquid.data.validation import ValidatedInputs, validate_bonds_frame
from illiquid.engine.config import EngineConfig
from illiquid.engine.outputs import assemble_output, output_columns
from illiquid.features.builder import FeatureContext, build_context, build_features, peer_bonds, static_table
from illiquid.features.common import bday_number, next_bday_ord
from illiquid.features.labels import Labels, build_labels
from illiquid.market.curve import CurveBook
from illiquid.models.baseline import MatrixBaseline
from illiquid.models.conformal import ConformalCalibrator
from illiquid.models.quantile_gbm import QuantileGBM, select_params_with_status
from illiquid.util.dates import to_ordinal

MODELS = ("A", "C")


def default_valuation_date(inputs: ValidatedInputs) -> date:
    if len(inputs.trades):
        return date.fromordinal(next_bday_ord(int(to_ordinal(inputs.trades["trade_date"]).max())))
    if len(inputs.curve):
        return date.fromordinal(int(to_ordinal(inputs.curve["date"]).max()))
    raise ValueError("inputs contain neither trades nor curve points")


def model_quantiles(model: str, gbm: QuantileGBM, feats: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if model == "A":
        q = gbm.predict(feats) + feats["anchor"].to_numpy(dtype=float)[:, None]
        return q[:, 0], q[:, 1], q[:, 2]
    if model == "C":
        p = feats["base_point"].to_numpy(dtype=float)
        return p, p, p
    raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")


def split_train_calib(rows: pd.DataFrame, v_bd: int, cfg: EngineConfig) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    W = cfg.calib_window_bd
    calib = rows[(rows["bd"] >= v_bd - W) & (rows["bd"] < v_bd)]
    train = rows[rows["bd"] < v_bd - W]
    if len(train) >= cfg.min_train_rows and len(calib) >= cfg.min_calib_rows:
        return train, calib, "window"
    bds = np.sort(rows["bd"].unique())
    if bds.size < 2:
        raise ValueError("not enough labelled history to fit and calibrate (need trades on >= 2 business days)")
    cut = bds[int(0.75 * bds.size)]
    return rows[rows["bd"] < cut], rows[rows["bd"] >= cut], "fallback_75_25"


def _extend_context(ctx: FeatureContext, bonds_new: pd.DataFrame) -> FeatureContext:
    """Append ad-hoc bonds to the static table with fresh codes, keeping every existing code unchanged."""
    s = static_table(bonds_new)
    old = ctx.static
    sector_map = dict(zip(old["sector"], old["sector_code"]))
    next_sector = float(old["sector_code"].max()) + 1.0
    for sec in sorted(set(s["sector"]) - set(sector_map)):
        sector_map[sec] = next_sector
        next_sector += 1.0
    issuer_map = dict(zip(old["issuer_id"], old["issuer_code"]))
    next_issuer = int(old["issuer_code"].max()) + 1
    for iss in sorted(set(s["issuer_id"]) - set(issuer_map)):
        issuer_map[iss] = next_issuer
        next_issuer += 1
    s["sector_code"] = s["sector"].map(sector_map).astype(float)
    s["issuer_code"] = s["issuer_id"].map(issuer_map).astype(np.int64)
    s["bond_code"] = np.arange(len(s), dtype=np.int64) + int(old["bond_code"].max()) + 1
    return dataclasses.replace(ctx, static=pd.concat([old, s]))


@dataclass
class _Fitted:
    as_of: date
    v_ord: int
    curves: CurveBook
    labels: Labels
    ctx: FeatureContext
    baseline: MatrixBaseline
    gbm: QuantileGBM
    conformal: dict
    report: dict


class ValuationEngine:
    def __init__(self, inputs: ValidatedInputs, config: EngineConfig | None = None) -> None:
        self.inputs = inputs
        self.config = config or EngineConfig()
        self._fit: _Fitted | None = None

    def fit(self, as_of: date) -> "ValuationEngine":
        cfg = self.config
        t0 = time.perf_counter()
        v_ord = as_of.toordinal()
        v_bd = int(bday_number([v_ord])[0])
        trades = self.inputs.trades
        if len(trades):
            trades = trades[to_ordinal(trades["trade_date"]) < v_ord]
        curve = self.inputs.curve
        if len(curve):
            curve = curve[to_ordinal(curve["date"]) <= v_ord]
        if curve.empty:
            raise ValueError(f"no G-sec curve on or before {as_of}")
        curves = CurveBook(curve)
        labels = build_labels(self.inputs.bonds, trades, curves, cfg)
        if labels.obs.empty:
            raise ValueError(f"no usable trades before {as_of}")
        ctx = build_context(self.inputs.bonds, labels.obs, curves, cfg, horizon_bd=v_bd)
        baseline = MatrixBaseline(ctx)
        feats = build_features(ctx, labels.obs[["bond_id", "ord"]])
        feats["y"] = labels.obs["spread_bp"].to_numpy(dtype=float)
        feats["base_point"] = baseline.point(feats)
        rows = feats[np.isfinite(feats["anchor"]) & np.isfinite(feats["base_point"])].reset_index(drop=True)
        train, calib, split = split_train_calib(rows, v_bd, cfg)
        params, param_search = select_params_with_status(train, cfg)
        gbm = QuantileGBM(params, cfg).fit(train, (train["y"] - train["anchor"]).to_numpy())
        conformal = {}
        for m in MODELS:
            lo, _, hi = model_quantiles(m, gbm, calib)
            conformal[m] = ConformalCalibrator(cfg.levels, cfg.min_bucket_samples).fit(
                lo, hi, calib["y"].to_numpy(), calib["bucket"].to_numpy())

        curve_ord = int(curves.dates_ord[-1])
        staleness = int(v_bd - bday_number([curve_ord])[0])
        warnings = []
        if staleness > 5:
            warnings.append(f"G-sec curve is {staleness} business days stale (last curve {date.fromordinal(curve_ord)})")
        if split != "window":
            warnings.append("short history: train/calibration split by the 75/25 time quantile")
        if not gbm.fitted:
            warnings.append(f"fewer than {cfg.min_train_rows} training rows: model A uses the anchor only")
        if param_search.startswith("fallback"):
            warnings.append(f"hyperparameter search skipped ({param_search}): using the default GBM params")
        if len(calib) < cfg.min_calib_rows:
            warnings.append(f"only {len(calib)} calibration rows (< {cfg.min_calib_rows}): intervals weakly calibrated")
        weak = [m for m, c in conformal.items() if not c.all_guaranteed()]
        if weak:
            warnings.append(f"conformal finite-sample guarantee not met for model(s) {', '.join(weak)}: too few "
                            "calibration scores for some level/bucket, bound inflated beyond the max score")
        prints = labels.prints
        report = {
            "as_of": as_of.isoformat(), "curve_date_used": date.fromordinal(curve_ord).isoformat(),
            "curve_staleness_bd": staleness, "n_trades_used": int(len(trades)), "n_prints": int(len(prints)),
            "n_outliers": int(prints["outlier"].sum()) if len(prints) else 0, "n_dropped": int(len(labels.dropped)),
            "n_obs": int(len(labels.obs)), "n_train": int(len(train)), "n_calib": int(len(calib)), "split": split,
            "gbm_params": asdict(params), "gbm_param_search": param_search, "gbm_fitted": gbm.fitted,
            "conformal": {m: c.summary() for m, c in conformal.items()},
            "config": cfg.to_dict(), "config_hash": cfg.config_hash(), "warnings": warnings,
            "fit_seconds": round(time.perf_counter() - t0, 3),
        }
        self._fit = _Fitted(as_of, v_ord, curves, labels, ctx, baseline, gbm, conformal, report)
        return self

    def _require(self, as_of: date | None) -> _Fitted:
        if self._fit is None:
            raise RuntimeError("call fit(as_of) before value()")
        if as_of is not None and as_of != self._fit.as_of:
            raise ValueError(f"engine was fitted for {self._fit.as_of}, not {as_of}; refit first")
        return self._fit

    @property
    def report(self) -> dict:
        return self._require(None).report

    @property
    def labels(self) -> Labels:
        return self._require(None).labels

    @property
    def as_of(self) -> date:
        return self._require(None).as_of

    def value(self, as_of: date | None = None, bond_ids=None, model: str = "A") -> pd.DataFrame:
        st = self._require(as_of)
        cfg = self.config
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
        bonds = self.inputs.bonds
        live = bonds[(to_ordinal(bonds["issue_date"]) <= st.v_ord) & (to_ordinal(bonds["maturity_date"]) > st.v_ord)]
        if bond_ids is not None:
            req = list(dict.fromkeys(bond_ids))
            bad = sorted(set(req) - set(live["bond_id"]))
            if bad:
                raise KeyError(f"bonds unknown or not live on {st.as_of}: {bad[:5]}")
            live = live.set_index("bond_id", drop=False).loc[req].reset_index(drop=True)
        if live.empty:
            return pd.DataFrame(columns=output_columns(cfg.levels))
        q = pd.DataFrame({"bond_id": live["bond_id"].to_numpy(), "ord": st.v_ord})
        feats = build_features(st.ctx, q)
        feats["base_point"] = st.baseline.point(feats)
        lo, pt, hi = model_quantiles(model, st.gbm, feats)
        lower, upper = st.conformal[model].intervals(lo, hi, pt, feats["bucket"].to_numpy())
        drivers = st.gbm.top_drivers(feats) if model == "A" else [""] * len(feats)
        return assemble_output(bonds=bonds, feats=feats, v_ord=st.v_ord, curves=st.curves, point=pt, lower=lower,
                               upper=upper, levels=cfg.levels, model=model, drivers=drivers,
                               peers=peer_bonds(st.ctx, feats))

    @property
    def curves(self) -> CurveBook:
        return self._require(None).curves

    @property
    def v_ord(self) -> int:
        return self._require(None).v_ord

    def value_adhoc(self, term_sheets: pd.DataFrame, model: str = "A") -> pd.DataFrame:
        """What-if valuation of term sheets that are not in the bond master, with the fitted models (no refit).

        A term sheet has no trade history of its own; if its issuer_id is in the master, the issuer's history
        feeds the issuer anchor and issuer_resid. Unseen issuers/sectors get fresh codes with no history (same
        treatment as a never-traded bond). Codes are appended to the existing static table, never re-numbered:
        the windowed sums are keyed on those codes, so re-numbering would corrupt them. Raises ValueError for
        invalid rows, ids already in the master, or term sheets not live on the valuation date.
        """
        st = self._require(None)
        cfg = self.config
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
        raw = term_sheets.astype(str).reset_index(drop=True)
        bonds_new, rejects = validate_bonds_frame(raw)
        if len(rejects):
            reasons = "; ".join(f"{r.record_id}: {r.reason}" for r in rejects.itertuples())
            raise ValueError(f"invalid term sheet: {reasons}")
        clash = sorted(set(bonds_new["bond_id"]) & set(self.inputs.bonds["bond_id"]))
        if clash:
            raise ValueError(f"term sheet bond_id already in the bond master: {clash[:5]}")
        live = (to_ordinal(bonds_new["issue_date"]) <= st.v_ord) & (to_ordinal(bonds_new["maturity_date"]) > st.v_ord)
        if not bool(np.all(live)):
            raise ValueError(f"term sheet must satisfy issue_date <= {st.as_of} < maturity_date")
        ctx = _extend_context(st.ctx, bonds_new)
        order = list(raw["bond_id"].str.strip())
        q = pd.DataFrame({"bond_id": order, "ord": st.v_ord})
        feats = build_features(ctx, q)
        feats["base_point"] = st.baseline.with_context(ctx).point(feats)
        lo, pt, hi = model_quantiles(model, st.gbm, feats)
        lower, upper = st.conformal[model].intervals(lo, hi, pt, feats["bucket"].to_numpy())
        drivers = st.gbm.top_drivers(feats) if model == "A" else [""] * len(feats)
        return assemble_output(bonds=pd.concat([self.inputs.bonds, bonds_new], ignore_index=True), feats=feats,
                               v_ord=st.v_ord, curves=st.curves, point=pt, lower=lower, upper=upper,
                               levels=cfg.levels, model=model, drivers=drivers, peers=peer_bonds(ctx, feats))
