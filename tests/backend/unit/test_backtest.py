import numpy as np

from illiquid.engine.config import EngineConfig
from illiquid.eval.backtest import BacktestConfig, run_backtest
from illiquid.eval.truth import attach_truth, load_truth, truth_summary

CFG = EngineConfig(grid_max_configs=1, num_threads=2)
BT = BacktestConfig(warmup_bd=150)


def test_walk_forward_windows_and_outputs(small_inputs, small_market_dir):
    res = run_backtest(small_inputs, CFG, BT)
    p, r = res.predictions, res.refits
    assert set(p["model"]) == {"A", "C"} and len(r) >= 3
    assert (r["train_max_bd"] < r["refit_bd"] - CFG.calib_window_bd).all()
    assert (r["calib_min_bd"] >= r["refit_bd"] - CFG.calib_window_bd).all()
    assert (p["bd"] >= p["refit_bd"]).all() and (p["bd"] < p["refit_bd"] + BT.refit_every_bd).all()
    for t in ("80", "90", "95"):
        assert (p[f"lo_{t}"] <= p["point"]).all() and (p["point"] <= p[f"hi_{t}"]).all()
        assert np.isfinite(p[[f"aci_lo_{t}", f"aci_hi_{t}"]].to_numpy()).all()
    assert not p.duplicated(["model", "bond_id", "ord"]).any()

    truth = load_truth(small_market_dir)
    joined = attach_truth(p, truth)
    assert joined["true_spread_bp"].notna().mean() > 0.99
    ts = truth_summary(joined, CFG.levels)
    assert {"mae_truth", "cov_truth_90"} <= set(ts.columns)
