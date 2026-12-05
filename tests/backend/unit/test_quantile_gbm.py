import numpy as np
import pandas as pd

from illiquid.engine.config import EngineConfig
from illiquid.models.quantile_gbm import (GBM_FEATURES, PARAM_GRID, GbmParams, QuantileGBM, select_params,
    select_params_with_status)

CFG = EngineConfig(num_threads=2)
FAST = GbmParams(num_boost_round=80)


def make(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f: rng.normal(size=n) for f in GBM_FEATURES})
    X["rating_ord"] = rng.integers(0, 10, n).astype(float)  # not a GBM feature; carried along only
    X["sector_code"] = rng.integers(0, 8, n).astype(float)
    y = 8.0 * X["issuer_resid"] + 5.0 * X["tau"] + rng.normal(0, 3, n)
    return X, y.to_numpy()


def test_predictions_sorted_and_roughly_calibrated():
    X, y = make(3000, 0)
    Xt, yt = make(2000, 1)
    p = QuantileGBM(FAST, CFG).fit(X, y).predict(Xt)
    assert p.shape == (2000, 3) and (np.diff(p, axis=1) >= 0).all()
    cov = np.mean((yt >= p[:, 0]) & (yt <= p[:, 2]))
    assert 0.8 < cov < 0.97


def test_rating_is_not_a_gbm_feature_and_does_not_move_predictions():
    assert "rating_ord" not in GBM_FEATURES
    X, y = make(3000, 0)
    m = QuantileGBM(FAST, CFG).fit(X, y)
    base = make(50, 2)[0]
    preds = []
    for r in range(10):
        Z = base.copy()
        Z["rating_ord"] = float(r)
        preds.append(m.predict(Z))
    stacked = np.stack(preds, axis=1)  # (50, 10, 3)
    assert np.array_equal(stacked, np.repeat(stacked[:, :1], 10, axis=1))


def test_deterministic_fits():
    X, y = make(2000, 0)
    a = QuantileGBM(FAST, CFG).fit(X, y).predict(X)
    b = QuantileGBM(FAST, CFG).fit(X, y).predict(X)
    assert np.array_equal(a, b)


def test_too_few_rows_gives_zero_model():
    X, y = make(50, 0)
    m = QuantileGBM(FAST, CFG).fit(X, y)
    assert not m.fitted
    assert np.array_equal(m.predict(X), np.zeros((50, 3)))
    assert np.array_equal(m.contributions(X), np.zeros((50, len(GBM_FEATURES) + 1)))


def test_contributions_sum_to_median_model_output():
    X, y = make(2000, 0)
    m = QuantileGBM(FAST, CFG).fit(X, y)
    np.testing.assert_allclose(m.contributions(X[:20]).sum(axis=1), m.predict_raw(X[:20])[:, 1], atol=1e-6)
    drivers = m.top_drivers(X[:3])
    assert len(drivers) == 3 and all(len(d.split(";")) == 3 for d in drivers)


def test_grid_and_selection():
    assert len(PARAM_GRID) == 12 and PARAM_GRID[0] == GbmParams()
    X, y = make(3000, 0)
    train = X.assign(bd=np.repeat(np.arange(300), 10), y=y, anchor=0.0)
    chosen = select_params(train, EngineConfig(num_threads=2, grid_max_configs=3))
    assert chosen in PARAM_GRID[:3]
    assert select_params(train, EngineConfig(num_threads=2, grid_max_configs=1)) == PARAM_GRID[0]


def test_select_params_reports_whether_the_search_ran():
    X, y = make(3000, 0)
    train = X.assign(bd=np.repeat(np.arange(300), 10), y=y, anchor=0.0)
    cfg3 = EngineConfig(num_threads=2, grid_max_configs=3)
    p, status = select_params_with_status(train, cfg3)
    assert status == "searched" and p == select_params(train, cfg3)
    one = EngineConfig(num_threads=2, grid_max_configs=1)
    assert select_params_with_status(train, one) == (PARAM_GRID[0], "single_config")
    few_days = train[train["bd"] < 5]
    assert select_params_with_status(few_days, cfg3) == (PARAM_GRID[0], "fallback_few_days")
    few_rows = train[train["bd"] % 30 == 0]  # 10 days x 10 rows: fit part < min_train_rows
    assert select_params_with_status(few_rows, cfg3) == (PARAM_GRID[0], "fallback_few_rows")
