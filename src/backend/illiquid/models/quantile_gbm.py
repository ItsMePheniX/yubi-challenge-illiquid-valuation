"""Approach A: LightGBM quantile models on the residual (observed spread - anchor) (spec §6.4).

Level-type columns (anchor, peer level, rating median) are deliberately *not* features (Plan 2 decision 7).
Rating is also excluded from the residual model: LightGBM 4.7 rejects monotone constraints with the quantile
objective, so a monotone GBM in rating cannot be enforced. Rating monotonicity of model A therefore comes from
the isotonic rating x tenor level tables alone. It is exact for bonds without their own trades because no GBM
feature and no anchor component depends on rating except through those tables: `issuer_resid` (a feature and part
of the issuer anchor) is net of the rating x tenor peer level and is shrunk toward a sector-only mean (spec §14).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from illiquid.engine.config import EngineConfig

GBM_FEATURES = [
    "sector_code", "unsecured", "tau", "coupon", "log_size", "age", "is_zero",
    "curve_level_bp", "curve_slope_bp", "last_spread", "days_since", "n30", "n90", "curve_move_bp",
    "peer_move", "issuer_resid", "issuer_n", "anchor_kind",
]
CATEGORICAL = ["sector_code"]


@dataclass(frozen=True)
class GbmParams:
    # Regularised default: halves refit variance versus (31 leaves, 40 rows, lr 0.05, L2 1)
    # with slightly lower backtest MAE.
    num_leaves: int = 15
    min_data_in_leaf: int = 100
    learning_rate: float = 0.02
    num_boost_round: int = 300
    lambda_l2: float = 5.0


PARAM_GRID: tuple[GbmParams, ...] = tuple(
    GbmParams(num_leaves=nl, min_data_in_leaf=md, learning_rate=lr, num_boost_round=nr)
    for lr, nr in ((0.02, 300), (0.05, 150), (0.01, 600))
    for nl in (15, 7)
    for md in (100, 200)
)


def _lgb_params(p: GbmParams, alpha: float, cfg: EngineConfig) -> dict:
    return {
        "objective": "quantile", "alpha": alpha, "learning_rate": p.learning_rate,
        "num_leaves": p.num_leaves, "min_data_in_leaf": p.min_data_in_leaf, "lambda_l2": p.lambda_l2,
        "deterministic": True, "force_row_wise": True, "num_threads": cfg.num_threads,
        "seed": cfg.seed, "verbose": -1,
    }


def _matrix(X: pd.DataFrame) -> np.ndarray:
    return X[GBM_FEATURES].to_numpy(dtype=float)


def _dataset(X: pd.DataFrame, y: np.ndarray) -> lgb.Dataset:
    return lgb.Dataset(_matrix(X), label=np.asarray(y, dtype=float), feature_name=GBM_FEATURES,
                       categorical_feature=CATEGORICAL, free_raw_data=False, params={"verbose": -1})


class QuantileGBM:
    def __init__(self, params: GbmParams, cfg: EngineConfig) -> None:
        self.params, self.cfg = params, cfg
        self._boosters: list[lgb.Booster] | None = None

    @property
    def fitted(self) -> bool:
        return self._boosters is not None

    def fit(self, X: pd.DataFrame, residual) -> "QuantileGBM":
        y = np.asarray(residual, dtype=float)
        if y.size < self.cfg.min_train_rows:
            self._boosters = None
            return self
        self._boosters = [
            lgb.train(_lgb_params(self.params, q, self.cfg), _dataset(X, y), num_boost_round=self.params.num_boost_round)
            for q in self.cfg.quantiles
        ]
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        if self._boosters is None:
            return np.zeros((len(X), 3))
        m = _matrix(X)
        return np.column_stack([b.predict(m) for b in self._boosters])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.sort(self.predict_raw(X), axis=1)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        if self._boosters is None:
            return np.zeros((len(X), len(GBM_FEATURES) + 1))
        return np.asarray(self._boosters[1].predict(_matrix(X), pred_contrib=True))

    def top_drivers(self, X: pd.DataFrame, k: int = 3) -> list[str]:
        if self._boosters is None:
            return [""] * len(X)
        c = self.contributions(X)[:, :-1]
        order = np.argsort(-np.abs(c), axis=1, kind="stable")[:, :k]
        return [";".join(f"{GBM_FEATURES[j]}:{c[i, j]:+.1f}" for j in order[i]) for i in range(len(X))]


PARAM_SEARCH_STATUSES = ("searched", "single_config", "fallback_few_days", "fallback_few_rows")


def select_params_with_status(train: pd.DataFrame, cfg: EngineConfig) -> tuple[GbmParams, str]:
    """Time-split search over at most `grid_max_configs` configs on median pinball loss (spec §6.4).

    Returns the chosen params and how they were chosen: "searched" (the search ran), "single_config"
    (grid_max_configs == 1, nothing to search) or a fallback to PARAM_GRID[0] because the training history is
    too short ("fallback_few_days": < 10 business days; "fallback_few_rows": too few fit or validation rows).
    """
    grid = PARAM_GRID[: cfg.grid_max_configs]
    if len(grid) == 1:
        return grid[0], "single_config"
    bds = np.sort(train["bd"].unique())
    if bds.size < 10:
        return grid[0], "fallback_few_days"
    cut = bds[int(0.8 * bds.size)]
    fit_rows, val_rows = train[train["bd"] < cut], train[train["bd"] >= cut]
    if len(fit_rows) < cfg.min_train_rows or len(val_rows) < 50:
        return grid[0], "fallback_few_rows"
    y_fit = (fit_rows["y"] - fit_rows["anchor"]).to_numpy()
    y_val = (val_rows["y"] - val_rows["anchor"]).to_numpy()
    best, best_loss = grid[0], np.inf
    for p in grid:
        booster = lgb.train(_lgb_params(p, 0.5, cfg), _dataset(fit_rows, y_fit), num_boost_round=p.num_boost_round)
        loss = float(np.mean(np.abs(y_val - booster.predict(_matrix(val_rows)))))
        if loss < best_loss - 1e-12:
            best, best_loss = p, loss
    return best, "searched"


def select_params(train: pd.DataFrame, cfg: EngineConfig) -> GbmParams:
    """Chosen params only (see select_params_with_status for how they were chosen)."""
    return select_params_with_status(train, cfg)[0]
