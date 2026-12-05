"""File-based run store (spec §7): each run lives in <root>/<run_id>/ with inputs/, outputs/, status.json and
model_card.json.

Runs execute one at a time on a background worker thread and reuse runner.value_outputs/backtest_outputs.
A finished run's fitted engine is cached in memory (LRU); after a restart it is refitted deterministically
from the run's inputs on first use. Runs that were queued or running when the server stopped are marked failed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from illiquid.data.loaders import INPUT_STEMS
from illiquid.data.synthetic.config import Scenario, SyntheticConfig
from illiquid.data.synthetic.generator import generate
from illiquid.engine.config import EngineConfig
from illiquid.engine.valuation import MODELS, ValuationEngine
from illiquid.eval.backtest import BacktestConfig
from illiquid.eval.report import write_json
from illiquid.runner import backtest_outputs, fit_engine, value_outputs

INPUT_SUFFIXES = (".csv", ".parquet")
_ACTIVE = ("queued", "running")
SEED_MAX = 2**32 - 1
MAX_ISSUERS = 2000
MAX_DAYS = 2000

log = logging.getLogger("illiquid.api.store")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RunSpec:
    source: str = "synthetic"
    scenario: str = "base"
    seed: int = 42
    n_issuers: int | None = None
    n_days: int | None = None
    valuation_date: str | None = None
    backtest: bool = True

    def validate(self) -> None:
        if self.source not in ("synthetic", "upload"):
            raise ValueError(f"unknown source {self.source!r}; expected 'synthetic' or 'upload'")
        Scenario(self.scenario)  # ValueError for an unknown scenario
        if self.valuation_date is not None:
            date.fromisoformat(self.valuation_date)  # ValueError for a malformed date
        if not 0 <= self.seed <= SEED_MAX:
            raise ValueError(f"seed must be in [0, {SEED_MAX}]")
        for name, cap in (("n_issuers", MAX_ISSUERS), ("n_days", MAX_DAYS)):
            v = getattr(self, name)
            if v is not None and not 0 < v <= cap:
                raise ValueError(f"{name} must be in [1, {cap}]")


def _blank_status(run_id: str, spec: dict | None = None) -> dict:
    return {"run_id": run_id, "state": "queued", "spec": {**asdict(RunSpec()), **(spec or {})},
            "created_at": None, "started_at": None, "finished_at": None, "error": None, "as_of": None,
            "n_valued": None, "n_rejects": None, "warnings": [], "timings": {}}


@dataclass
class RunArtifacts:
    """Run-detail data read straight from outputs/, with no engine refit."""
    rejects: pd.DataFrame | None
    summary: pd.DataFrame | None


@dataclass
class RunData:
    run_id: str
    engine: ValuationEngine
    valuations: dict[str, pd.DataFrame]
    predictions: pd.DataFrame | None
    summary: pd.DataFrame | None
    calibration: pd.DataFrame | None
    rolling: pd.DataFrame | None
    truth: pd.DataFrame | None
    cache: dict = field(default_factory=dict)

    @property
    def rejects(self) -> pd.DataFrame:
        return self.engine.inputs.rejects


class RunStore:
    def __init__(self, root, engine_config: EngineConfig | None = None,
                 backtest_config: BacktestConfig | None = None, cache_size: int = 3) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine_config = engine_config or EngineConfig()
        self.backtest_config = backtest_config or BacktestConfig()
        self._lock = threading.Lock()
        self._status: dict[str, dict] = {}
        self._data: OrderedDict[str, RunData] = OrderedDict()
        self._cache_size = cache_size
        self._futures: dict[str, Future] = {}
        self._loading: dict[str, Future] = {}  # in-flight refits, one per run, shared by concurrent callers
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="illiquid-run")
        self._load_existing()

    # ---- persistence -------------------------------------------------------------------------------------
    def _dir(self, run_id: str) -> Path:
        return self.root / run_id

    def _save(self, st: dict) -> None:
        path = self._dir(st["run_id"]) / "status.json"
        tmp = path.with_name("status.json.tmp")
        write_json(st, tmp)
        tmp.replace(path)
        with self._lock:
            self._status[st["run_id"]] = json.loads(json.dumps(st))

    def _load_existing(self) -> None:
        for p in sorted(self.root.glob("*/status.json")):
            try:
                loaded = json.loads(p.read_text())
                if not isinstance(loaded, dict):
                    raise ValueError("status.json is not an object")
            except (OSError, ValueError) as exc:
                log.warning("skipping run %s: unreadable status.json (%s)", p.parent.name, exc)
                continue
            st = {**_blank_status(p.parent.name, loaded.get("spec")), **{k: v for k, v in loaded.items() if k != "spec"}}
            st["run_id"] = p.parent.name
            if st["state"] in _ACTIVE:
                st.update(state="failed", error="interrupted: the server stopped before the run finished",
                          finished_at=_now())
                self._save(st)
            else:
                with self._lock:
                    self._status[st["run_id"]] = st

    # ---- lifecycle ---------------------------------------------------------------------------------------
    def create(self, spec: RunSpec, uploads: dict[str, tuple[str, bytes]] | None = None) -> str:
        spec.validate()
        if spec.source == "upload":
            if not uploads or set(uploads) != set(INPUT_STEMS):
                raise ValueError(f"upload runs need exactly these files: {', '.join(INPUT_STEMS)}")
            for stem, (name, _) in uploads.items():
                if Path(name).suffix.lower() not in INPUT_SUFFIXES:
                    raise ValueError(f"{stem}: expected a .csv or .parquet file, got {name!r}")
        elif uploads:
            raise ValueError("synthetic runs take no uploaded files")
        # microseconds in the id keep run_id order == creation order, even for runs created in the same second
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}-{uuid.uuid4().hex[:6]}"
        inputs = self._dir(run_id) / "inputs"
        inputs.mkdir(parents=True)
        for stem, (name, content) in (uploads or {}).items():
            (inputs / f"{stem}{Path(name).suffix.lower()}").write_bytes(content)
        st = _blank_status(run_id, asdict(spec))
        st["created_at"] = _now()
        self._save(st)
        self._futures[run_id] = self._pool.submit(self._execute, run_id)
        return run_id

    def _execute(self, run_id: str) -> None:
        st = self.status(run_id)
        st.update(state="running", started_at=_now())
        self._save(st)
        spec = RunSpec(**st["spec"])
        d = self._dir(run_id)
        inputs, outputs = d / "inputs", d / "outputs"
        try:
            t0 = time.perf_counter()
            if spec.source == "synthetic":
                kw = {"seed": spec.seed, "scenario": Scenario(spec.scenario)}
                if spec.n_issuers is not None:
                    kw["n_issuers"] = spec.n_issuers
                if spec.n_days is not None:
                    kw["n_days"] = spec.n_days
                generate(SyntheticConfig(**kw)).write(inputs)
            t1 = time.perf_counter()
            vdate = date.fromisoformat(spec.valuation_date) if spec.valuation_date else None
            eng = fit_engine(inputs, self.engine_config, vdate)
            val = value_outputs(inputs, outputs, self.engine_config, engine=eng)
            t2 = time.perf_counter()
            card = {"run_id": run_id, "spec": asdict(spec), "valuation": val["valuation"], "inputs": val["inputs"],
                    "environment": val["environment"], "config_hash": val["config_hash"]}
            if spec.backtest:
                bt = backtest_outputs(inputs, outputs, self.engine_config, self.backtest_config)
                bt.pop("summary_text")
                card["backtest"] = bt["backtest"]
            t3 = time.perf_counter()
            write_json(card, d / "model_card.json")
            self._remember(run_id, self._build_data(run_id, eng))
            st.update(state="done", as_of=eng.as_of.isoformat(), n_valued=val["n_valued"],
                      n_rejects=val["n_rejects"], warnings=list(eng.report["warnings"]),
                      timings={"generate_s": round(t1 - t0, 3), "value_s": round(t2 - t1, 3),
                               "backtest_s": round(t3 - t2, 3) if spec.backtest else 0.0,
                               "total_s": round(t3 - t0, 3)})
        except Exception as exc:  # a failed run must never take the server down
            st.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        st["finished_at"] = _now()
        self._save(st)

    def _build_data(self, run_id: str, eng: ValuationEngine) -> RunData:
        out = self._dir(run_id) / "outputs"

        def opt(name: str, reader):
            p = out / name
            return reader(p) if p.exists() else None

        return RunData(run_id=run_id, engine=eng, valuations={m: eng.value(model=m) for m in MODELS},
                       predictions=opt("backtest_predictions.parquet", pd.read_parquet),
                       summary=opt("backtest_summary.csv", pd.read_csv),
                       calibration=opt("calibration.csv", pd.read_csv),
                       rolling=opt("rolling_coverage.csv", pd.read_csv),
                       truth=opt("truth_summary.csv", pd.read_csv))

    def _remember(self, run_id: str, rd: RunData) -> None:
        with self._lock:
            self._data[run_id] = rd
            self._data.move_to_end(run_id)
            while len(self._data) > self._cache_size:
                self._data.popitem(last=False)

    # ---- queries -----------------------------------------------------------------------------------------
    def status(self, run_id: str) -> dict:
        with self._lock:
            if run_id not in self._status:
                raise KeyError(run_id)
            return json.loads(json.dumps(self._status[run_id]))

    def list(self) -> list[dict]:
        with self._lock:
            ids = sorted(self._status, reverse=True)
        return [self.status(i) for i in ids]

    def latest_done(self) -> str | None:
        for st in self.list():
            if st["state"] == "done":
                return st["run_id"]
        return None

    def active(self) -> dict | None:
        """The newest queued or running run, if any."""
        for st in self.list():
            if st["state"] in _ACTIVE:
                return st
        return None

    def artifacts(self, run_id: str) -> RunArtifacts:
        out = self._dir(run_id) / "outputs"
        rej, summ = out / "rejects.csv", out / "backtest_summary.csv"
        rejects = (pd.read_csv(rej, dtype={"file": str, "record_id": str, "reason": str}, keep_default_na=False)
                   if rej.exists() else None)
        return RunArtifacts(rejects=rejects, summary=pd.read_csv(summ) if summ.exists() else None)

    def data(self, run_id: str) -> RunData:
        st = self.status(run_id)
        if st["state"] != "done":
            raise RuntimeError(f"run {run_id} is {st['state']}")
        with self._lock:
            if run_id in self._data:
                self._data.move_to_end(run_id)
                return self._data[run_id]
            fut = self._loading.get(run_id)
            owner = fut is None
            if owner:
                fut = self._loading[run_id] = Future()
        if not owner:
            return fut.result()
        try:
            eng = fit_engine(self._dir(run_id) / "inputs", self.engine_config, date.fromisoformat(st["as_of"]))
            rd = self._build_data(run_id, eng)
            self._remember(run_id, rd)
        except BaseException as exc:
            fut.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._loading.pop(run_id, None)
        fut.set_result(rd)
        return rd

    def wait(self, run_id: str, timeout: float = 600.0) -> dict:
        fut = self._futures.get(run_id)
        if fut is not None:
            fut.result(timeout=timeout)
        return self.status(run_id)

    def close(self) -> None:
        # Queued runs are cancelled rather than drained; they stay "queued" on disk and are marked failed
        # (interrupted) on the next start.
        self._pool.shutdown(wait=True, cancel_futures=True)
