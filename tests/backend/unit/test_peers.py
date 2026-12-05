import numpy as np
import pandas as pd

from illiquid.engine.config import EngineConfig
from illiquid.features.peers import LevelTables

CFG = EngineConfig()


def obs_frame(rows):
    return pd.DataFrame(rows, columns=["bd", "rating_ord", "tenor_b", "spread_bp"])


def test_rating_level_is_expanding_and_strictly_before():
    t = LevelTables.build(obs_frame([(10, 0, 2, 50.0), (11, 0, 2, 70.0)]), CFG)
    assert np.isnan(t.rating_level(np.array([0]), np.array([10]))[0])
    assert t.rating_level(np.array([0]), np.array([11]))[0] == 50.0
    assert t.rating_level(np.array([0]), np.array([12]))[0] == 60.0


def test_unobserved_ratings_are_interpolated_and_monotone():
    t = LevelTables.build(obs_frame([(10, 0, 2, 50.0), (10, 4, 2, 150.0)]), CFG)
    got = t.rating_level(np.arange(10), np.full(10, 11))
    np.testing.assert_allclose(got[:5], [50, 75, 100, 125, 150])
    assert (np.diff(got) >= 0).all() and np.allclose(got[5:], 150)


def test_peer_level_is_isotonic_across_ratings():
    t = LevelTables.build(obs_frame([(10, 3, 2, 200.0), (10, 4, 2, 150.0)]), CFG)
    lvl, observed = t.peer_level(np.array([3, 4]), np.array([2, 2]), np.array([11, 11]))
    assert lvl[0] == 200.0 and lvl[1] >= 200.0 and observed.all()


def test_peer_level_carry_forward_is_limited():
    t = LevelTables.build(obs_frame([(10, 2, 1, 120.0)]), CFG, horizon_bd=200)
    last_window_day = 10 + CFG.peer_window_bd
    _, obs_ok = t.peer_level(np.array([2]), np.array([1]), np.array([last_window_day + CFG.peer_carry_bd]))
    _, obs_gone = t.peer_level(np.array([2]), np.array([1]), np.array([last_window_day + CFG.peer_carry_bd + 1]))
    assert obs_ok[0] and not obs_gone[0]
    lvl, _ = t.peer_level(np.array([2]), np.array([1]), np.array([150]))
    assert lvl[0] == 120.0  # falls back to the rating median


def test_queries_before_first_observation_are_nan():
    t = LevelTables.build(obs_frame([(10, 2, 1, 120.0)]), CFG)
    lvl, observed = t.peer_level(np.array([2]), np.array([1]), np.array([5]))
    assert np.isnan(lvl[0]) and not observed[0]
