"""All tunable engine values in one frozen, hashable config (spec §6)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EngineConfig:
    seed: int = 42
    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95)
    calib_window_bd: int = 60
    min_calib_rows: int = 30
    min_train_rows: int = 200
    peer_window_bd: int = 5
    peer_carry_bd: int = 60
    baseline_window_bd: int = 20
    baseline_min_peers: int = 5
    issuer_window_bd: int = 60
    issuer_shrink_k: float = 5.0
    own_level_obs: int = 3
    outlier_mad_mult: float = 6.0
    outlier_mad_floor_bp: float = 10.0
    outlier_window_bd: int = 20
    outlier_min_peers: int = 5
    min_bucket_samples: int = 50
    bucket_edges_bd: tuple[int, int, int] = (5, 30, 90)
    tenor_edges_y: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0)
    num_threads: int = 4
    grid_max_configs: int = 12

    def __post_init__(self) -> None:
        lv = tuple(float(x) for x in self.levels)
        if not lv or any(not 0.0 < x < 1.0 for x in lv) or any(b <= a for a, b in zip(lv, lv[1:])):
            raise ValueError(f"levels must be strictly increasing in (0, 1): {self.levels}")
        q = self.quantiles
        if len(q) != 3 or q[1] != 0.5 or not 0.0 < q[0] < 0.5 < q[2] < 1.0:
            raise ValueError(f"quantiles must be (lo, 0.5, hi) with 0 < lo < 0.5 < hi < 1: {q}")
        if not 1 <= self.grid_max_configs <= 12:
            raise ValueError("grid_max_configs must be in [1, 12] (spec §6.4)")
        e = self.bucket_edges_bd
        if len(e) != 3 or not 0 < e[0] < e[1] < e[2]:
            raise ValueError(f"bucket_edges_bd must be 3 increasing positive ints: {e}")
        for name in ("calib_window_bd", "peer_window_bd", "baseline_window_bd", "issuer_window_bd",
                     "outlier_window_bd", "own_level_obs", "num_threads", "min_bucket_samples"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
