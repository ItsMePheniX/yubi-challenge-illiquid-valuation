import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid.models.conformal import AdaptiveAlpha, ConformalCalibrator, finite_sample_quantile


def test_finite_sample_rank_is_exact_despite_float_rounding():
    s = np.arange(1, 100, dtype=float)  # n = 99, (n+1)*0.9 = 90.00000000000001
    q, ok = finite_sample_quantile(s, 0.9)
    assert q == 90.0 and ok


def test_small_sample_is_inflated_and_not_guaranteed():
    q, ok = finite_sample_quantile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.95)
    assert not ok and q > 5.0


def test_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cal = rng.standard_t(4, 2000)
    test = rng.standard_t(4, 20000)
    c = ConformalCalibrator((0.8, 0.9, 0.95)).fit(np.zeros(2000), np.zeros(2000), cal, np.ones(2000, int))
    lo, hi = c.intervals(np.zeros(20000), np.zeros(20000), np.zeros(20000), np.ones(20000, int))
    for j, lvl in enumerate((0.8, 0.9, 0.95)):
        cov = np.mean((test >= lo[:, j]) & (test <= hi[:, j]))
        assert lvl - 0.015 <= cov <= lvl + 0.035


def test_sparse_bucket_uses_pooled_scores():
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(0, 1, 200), rng.normal(0, 50, 10)])
    b = np.array([1] * 200 + [4] * 10)
    c = ConformalCalibrator((0.9,), min_samples=50).fit(np.zeros(210), np.zeros(210), y, b)
    pooled_q, _ = finite_sample_quantile(np.abs(y), 0.9)
    assert c.adjustment(4, 0.9) == pooled_q
    assert c.adjustment(3, 0.9) == pooled_q  # unseen bucket
    rows = {e["bucket"]: e for e in c.summary()}
    assert rows[4]["n"] == 10 and rows[4]["n_used"] == 210 and rows[4]["uses_pooled"]
    assert rows[1]["n"] == rows[1]["n_used"] == 200 and not rows[1]["uses_pooled"]
    assert rows["pooled"]["n"] == rows["pooled"]["n_used"] == 210
    assert c.all_guaranteed()


def test_all_guaranteed_false_when_pooled_scores_are_too_few_for_a_level():
    c = ConformalCalibrator((0.8, 0.9, 0.95), min_samples=50).fit(np.zeros(12), np.zeros(12), np.arange(12.0),
                                                                   np.ones(12, int))
    assert not c.all_guaranteed()  # n = 12 < 19 needed for the 95% rank
    assert c.summary()[0]["n_used"] == 12


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(-50, 50), min_size=60, max_size=200), st.floats(-20, 20), st.floats(0, 30))
def test_intervals_contain_point_and_nest(ys, lo0, width):
    y = np.array(ys)
    n = y.size
    lo, hi = np.full(n, lo0), np.full(n, lo0 + width)
    c = ConformalCalibrator((0.8, 0.9, 0.95)).fit(lo, hi, y, np.ones(n, int))
    point = np.full(5, lo0 + width / 2)
    L, U = c.intervals(lo[:5], hi[:5], point, np.ones(5, int))
    assert (L <= point[:, None]).all() and (U >= point[:, None]).all()
    assert (np.diff(L, axis=1) <= 1e-12).all() and (np.diff(U, axis=1) >= -1e-12).all()


def test_aci_widens_after_misses_and_narrows_after_hits():
    a = AdaptiveAlpha(0.1, 0.05)
    for _ in range(5):
        a.update(1.0)
    assert a.level() > 0.9
    b = AdaptiveAlpha(0.1, 0.05)
    for _ in range(5):
        b.update(0.0)
    assert b.level() < 0.9
