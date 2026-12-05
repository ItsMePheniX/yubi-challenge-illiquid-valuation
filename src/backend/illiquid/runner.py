"""Orchestration shared by the CLI and (Plan 3) the API: value, backtest and full runs that write artifacts."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

from illiquid.data.loaders import load_inputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.valuation import ValuationEngine, default_valuation_date
from illiquid.eval.backtest import BacktestConfig, run_backtest
from illiquid.eval.metrics import calibration_table, rolling_coverage, summarize
from illiquid.eval.report import environment, format_summary, input_hashes
from illiquid.eval.truth import attach_truth, load_truth, truth_summary


def fit_engine(data_dir, cfg: EngineConfig, valuation_date: date | None = None) -> ValuationEngine:
    inputs = load_inputs(Path(data_dir))
    return ValuationEngine(inputs, cfg).fit(valuation_date or default_valuation_date(inputs))


def value_outputs(data_dir, out_dir, cfg: EngineConfig, valuation_date: date | None = None,
                  engine: ValuationEngine | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    eng = engine if engine is not None else fit_engine(data_dir, cfg, valuation_date)
    inputs = eng.inputs
    va, vc = eng.value(model="A"), eng.value(model="C")
    va.to_csv(out / "valuations.csv", index=False)
    vc.to_csv(out / "valuations_baseline.csv", index=False)
    inputs.rejects.to_csv(out / "rejects.csv", index=False)
    eng.labels.dropped.to_csv(out / "dropped_trades.csv", index=False)
    prints = eng.labels.prints
    prints[prints["outlier"].astype(bool)].to_csv(out / "outlier_prints.csv", index=False)
    return {
        "valuation": eng.report, "n_valued": int(len(va)), "n_rejects": int(len(inputs.rejects)),
        "inputs": input_hashes(data_dir), "environment": environment(), "config_hash": cfg.config_hash(),
        "value_seconds": round(time.perf_counter() - t0, 3),
    }


def backtest_outputs(data_dir, out_dir, cfg: EngineConfig, bt: BacktestConfig) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    inputs = load_inputs(Path(data_dir))
    res = run_backtest(inputs, cfg, bt)
    preds = res.predictions
    summary = summarize(preds, cfg.levels)
    calib = calibration_table(preds, bt.curve_levels)
    mid = cfg.levels[len(cfg.levels) // 2]
    rolling = rolling_coverage(preds, mid)
    preds.to_parquet(out / "backtest_predictions.parquet", index=False)
    summary.to_csv(out / "backtest_summary.csv", index=False)
    calib.to_csv(out / "calibration.csv", index=False)
    rolling.to_csv(out / "rolling_coverage.csv", index=False)
    res.refits.to_csv(out / "backtest_refits.csv", index=False)
    truth_df = None
    truth = load_truth(data_dir)
    if truth is not None:
        truth_df = truth_summary(attach_truth(preds, truth), cfg.levels)
        truth_df.to_csv(out / "truth_summary.csv", index=False)
    return {
        "backtest": {"summary": summary, "calibration": calib, "truth": truth_df, "refits": res.refits,
                     "gbm_params": res.params.__dict__ if res.params else None,
                     "backtest_config": bt.__dict__},
        "summary_text": format_summary(summary, truth_df, cfg.levels),
        "inputs": input_hashes(data_dir), "environment": environment(), "config_hash": cfg.config_hash(),
        "backtest_seconds": round(time.perf_counter() - t0, 3),
    }
