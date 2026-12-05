"""I10: coverage per liquidity bucket >= binomial 99% lower bound around nominal, base scenario, 3 seeds.
I11: mean interval width L1 < L2 < L3 < L4."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from builders import synthetic_inputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.outputs import level_tag
from illiquid.eval.backtest import BacktestConfig, run_backtest

pytestmark = pytest.mark.slow

SEEDS = (11, 12, 13)


@pytest.fixture(scope="module")
def preds(tmp_path_factory):
    frames = []
    for s in SEEDS:
        inputs = synthetic_inputs(tmp_path_factory.mktemp(f"cov{s}"), seed=s, n_issuers=150, n_days=420)
        res = run_backtest(inputs, EngineConfig(grid_max_configs=1), BacktestConfig(warmup_bd=200))
        frames.append(res.predictions.assign(seed=s))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("model", ["A", "C"])
@pytest.mark.parametrize("level", [0.80, 0.90, 0.95])
def test_i10_coverage_per_bucket_meets_binomial_bound(preds, model, level):
    t = level_tag(level)
    p = preds[preds["model"] == model]
    for b, g in p.groupby("bucket"):
        n = len(g)
        hits = int(((g["y"] >= g[f"lo_{t}"]) & (g["y"] <= g[f"hi_{t}"])).sum())
        bound = binom.ppf(0.01, n, level)
        assert hits >= bound, f"{model} L{b} @ {level}: {hits}/{n} below 99% bound {bound}"


def test_i11_width_increases_with_illiquidity(preds):
    p = preds[preds["model"] == "A"]
    width = (p["hi_90"] - p["lo_90"]).groupby(p["bucket"]).mean()
    assert list(width.index) == [1, 2, 3, 4]
    assert (np.diff(width.to_numpy()) > 0).all(), width.to_dict()
