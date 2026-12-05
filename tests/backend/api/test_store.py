import json
import shutil

import pandas as pd
import pytest

from illiquid.api.store import RunSpec, RunStore
from illiquid.data.loaders import INPUT_STEMS


def _uploads(d):
    return {s: (f"{s}.csv", (d / f"{s}.csv").read_bytes()) for s in INPUT_STEMS}


def test_synthetic_run_writes_artifacts_and_caches_the_engine(store, done_run):
    st = store.status(done_run)
    d = store.root / done_run
    for f in ("status.json", "model_card.json", "inputs/bonds.csv", "outputs/valuations.csv",
              "outputs/backtest_summary.csv", "outputs/backtest_predictions.parquet"):
        assert (d / f).exists(), f
    rd = store.data(done_run)
    assert len(rd.valuations["A"]) == len(rd.valuations["C"]) == st["n_valued"] > 0
    assert rd.summary is not None and rd.predictions is not None and rd.truth is not None
    assert st["as_of"] == rd.engine.as_of.isoformat()
    assert set(st["timings"]) == {"generate_s", "value_s", "backtest_s", "total_s"}
    card = json.loads((d / "model_card.json").read_text())
    assert card["config_hash"] and card["inputs"] and card["environment"]


def test_upload_run_uses_the_uploaded_files(store, small_market_dir):
    up = _uploads(small_market_dir)
    rid = store.create(RunSpec(source="upload", backtest=False), up)
    st = store.wait(rid)
    assert st["state"] == "done", st
    assert (store.root / rid / "inputs" / "trades.csv").read_bytes() == up["trades"][1]
    assert not (store.root / rid / "outputs" / "backtest_summary.csv").exists()
    rd = store.data(rid)
    assert rd.summary is None and rd.predictions is None and rd.truth is None
    assert st["timings"]["backtest_s"] == 0.0


def test_bad_specs_are_rejected_before_queueing(store):
    before = len(store.list())
    with pytest.raises(ValueError):
        store.create(RunSpec(scenario="nope"))
    with pytest.raises(ValueError):
        store.create(RunSpec(valuation_date="2025-13-40"))
    with pytest.raises(ValueError):
        store.create(RunSpec(source="upload"), {"bonds": ("bonds.csv", b"")})
    with pytest.raises(ValueError):
        store.create(RunSpec(source="upload"), {s: (f"{s}.txt", b"") for s in INPUT_STEMS})
    with pytest.raises(ValueError):
        store.create(RunSpec(), {s: (f"{s}.csv", b"") for s in INPUT_STEMS})
    assert len(store.list()) == before


def test_a_failing_run_is_marked_failed_not_raised(store):
    up = {"bonds": ("bonds.csv", b"bond_id\nX\n"), "trades": ("trades.csv", b"trade_id\n"),
          "gsec_curve": ("gsec_curve.csv", b"date\n")}
    rid = store.create(RunSpec(source="upload"), up)
    st = store.wait(rid)
    assert st["state"] == "failed" and "SchemaError" in st["error"]
    with pytest.raises(RuntimeError):
        store.data(rid)
    with pytest.raises(KeyError):
        store.status("missing-run")


def test_restart_reloads_finished_runs_and_fails_interrupted_ones(store, done_run, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(store.root / done_run, root / done_run)
    ghost = root / "20000101T000000-ghost0"
    ghost.mkdir()
    (ghost / "status.json").write_text(json.dumps({"run_id": ghost.name, "state": "running", "spec": {}}))
    s2 = RunStore(root, backtest_config=store.backtest_config)
    try:
        g = s2.status(ghost.name)
        assert g["state"] == "failed" and "interrupted" in g["error"]
        assert g["spec"]["scenario"] == "base"  # missing fields are filled with defaults
        assert s2.latest_done() == done_run
        pd.testing.assert_frame_equal(s2.data(done_run).valuations["A"], store.data(done_run).valuations["A"])
    finally:
        s2.close()


def _restarted(store, done_run, root):
    shutil.copytree(store.root / done_run, root / done_run)
    return RunStore(root, backtest_config=store.backtest_config)


def test_concurrent_cold_loads_refit_once(store, done_run, tmp_path, monkeypatch):
    import threading
    import time

    import illiquid.api.store as store_mod

    calls = []
    real = store_mod.fit_engine

    def counting(*a, **kw):
        calls.append(1)
        time.sleep(0.3)  # widen the window so every caller arrives while the first refit is in flight
        return real(*a, **kw)

    monkeypatch.setattr(store_mod, "fit_engine", counting)
    s2 = _restarted(store, done_run, tmp_path / "runs")
    try:
        barrier = threading.Barrier(4)
        got, errs = [], []

        def worker():
            barrier.wait()
            try:
                got.append(s2.data(done_run))
            except Exception as exc:  # pragma: no cover - surfaced by the assert below
                errs.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs and len(got) == 4
        assert len(calls) == 1 and all(rd is got[0] for rd in got)
    finally:
        s2.close()


def test_failed_refit_propagates_to_waiters_and_is_retried(store, done_run, tmp_path, monkeypatch):
    import illiquid.api.store as store_mod

    s2 = _restarted(store, done_run, tmp_path / "runs")
    try:
        monkeypatch.setattr(store_mod, "fit_engine", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk")))
        with pytest.raises(OSError):
            s2.data(done_run)
        monkeypatch.undo()
        assert s2.data(done_run).run_id == done_run  # the failed load did not wedge the run
    finally:
        s2.close()


def test_run_spec_bounds():
    for bad in (RunSpec(seed=-1), RunSpec(seed=2**32), RunSpec(n_issuers=0), RunSpec(n_issuers=2001),
                RunSpec(n_days=2001)):
        with pytest.raises(ValueError):
            bad.validate()
    RunSpec(seed=0, n_issuers=2000, n_days=2000).validate()


def test_corrupt_status_file_is_skipped(store, done_run, tmp_path):
    root = tmp_path / "runs"
    bad = root / "20000101T000000-broken"
    bad.mkdir(parents=True)
    (bad / "status.json").write_text("{not json")
    s2 = _restarted(store, done_run, root)
    try:
        assert [st["run_id"] for st in s2.list()] == [done_run]
    finally:
        s2.close()


def test_close_cancels_queued_runs_and_ids_follow_creation_order(tmp_path):
    import threading
    import time

    gate = threading.Event()
    s = RunStore(tmp_path / "runs")
    s._execute = lambda run_id: gate.wait(5)  # hold the single worker on the first run
    ids = [s.create(RunSpec(backtest=False)) for _ in range(3)]
    assert [st["run_id"] for st in s.list()] == ids[::-1]  # same-second runs still sort newest first
    t0 = time.perf_counter()
    threading.Timer(0.2, gate.set).start()
    s.close()
    assert time.perf_counter() - t0 < 3.0
    assert s._futures[ids[1]].cancelled() and s._futures[ids[2]].cancelled()
    s2 = RunStore(tmp_path / "runs")
    try:
        assert all(s2.status(i)["state"] == "failed" for i in ids)  # left queued on disk -> interrupted
    finally:
        s2.close()
