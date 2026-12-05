import pytest
from fastapi.testclient import TestClient

from illiquid.api.app import create_app
from illiquid.api.store import RunSpec, RunStore


@pytest.fixture(scope="module")
def client(store, done_run):
    return TestClient(create_app(store), raise_server_exceptions=False)


@pytest.fixture(scope="module")
def sheet(store, done_run):
    b = store.data(done_run).engine.inputs.bonds.iloc[0]
    return {"bond_id": "WHATIF_1", "issuer_id": b["issuer_id"], "sector": b["sector"], "rating": b["rating"],
            "seniority": b["seniority"], "issue_date": "2023-01-02", "maturity_date": "2029-06-29",
            "coupon_rate": 0.08, "coupon_freq": 2, "day_count": "ACT/365F", "face_value": 100, "issue_size_cr": 500}


def test_blotter_route_matches_service(client, done_run):
    r = client.get("/api/bonds", params={"run_id": done_run, "page_size": 7, "sort": "band_width_bp", "desc": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["run_id"] == done_run and len(body["items"]) == 7 and body["total"] >= 7
    w = [x["band_width_bp"] for x in body["items"]]
    assert w == sorted(w, reverse=True)
    r2 = client.get("/api/bonds", params=[("run_id", done_run), ("bucket", "L1"), ("bucket", "L2")])
    assert all(x["liquidity_bucket"] in ("L1", "L2") for x in r2.json()["items"])
    assert client.get("/api/bonds", params={"run_id": done_run, "sort": "nope"}).json()["code"] == "BAD_INPUT"
    assert client.get("/api/bonds", params={"page_size": 0}).status_code == 422


def test_bond_detail_route(client, done_run):
    bid = client.get("/api/bonds", params={"run_id": done_run, "page_size": 1}).json()["items"][0]["bond_id"]
    d = client.get(f"/api/bonds/{bid}", params={"run_id": done_run}).json()
    assert d["term_sheet"]["bond_id"] == bid and len(d["valuations"]) == 2
    r = client.get("/api/bonds/NOT_A_BOND", params={"run_id": done_run})
    assert r.status_code == 404 and r.json()["code"] == "BOND_NOT_FOUND"


def test_price_route(client, done_run, sheet):
    r = client.post("/api/price", params={"run_id": done_run}, json=sheet)
    assert r.status_code == 200, r.text
    body = r.json()
    assert [v["model"] for v in body["valuations"]] == ["A", "C"]
    for v in body["valuations"]:
        b90 = next(b for b in v["bands"] if b["level"] == 0.9)
        assert b90["price_lo"] <= v["clean_price"] <= b90["price_hi"]
    bad = client.post("/api/price", params={"run_id": done_run}, json=dict(sheet, rating="ZZZ"))
    assert bad.status_code == 400 and bad.json()["code"] == "BAD_INPUT"
    dead = client.post("/api/price", params={"run_id": done_run},
                       json=dict(sheet, issue_date="2019-01-01", maturity_date="2020-01-01"))
    assert dead.status_code == 400
    schema = client.post("/api/price", params={"run_id": done_run}, json=dict(sheet, coupon_rate=0.9))
    assert schema.status_code == 422 and schema.json()["code"] == "VALIDATION_ERROR"


def test_metrics_and_curve_routes(client, done_run):
    m = client.get("/api/metrics", params={"run_id": done_run}).json()
    assert m["summary"] and len(m["width_histogram"]) == 2
    c = client.get("/api/curve", params={"run_id": done_run}).json()
    assert c["fitted"] and c["curve_date"] == c["available_dates"][-1]
    assert client.get("/api/curve", params={"run_id": done_run, "date": "2999-01-01"}).json()["code"] == "BAD_INPUT"
    assert client.get("/api/curve", params={"run_id": done_run, "date": "garbage"}).json()["code"] == "BAD_INPUT"


def test_run_resolution_errors(client, store, tmp_path):
    up = {"bonds": ("bonds.csv", b"bond_id\nX\n", "text/csv"), "trades": ("trades.csv", b"trade_id\n", "text/csv"),
          "gsec_curve": ("gsec_curve.csv", b"date\n", "text/csv")}
    rid = client.post("/api/runs", files=up).json()["run_id"]
    store.wait(rid)
    r = client.get("/api/bonds", params={"run_id": rid})
    assert r.status_code == 409 and r.json()["code"] == "RUN_NOT_READY" and r.json()["details"]["state"] == "failed"
    assert client.get("/api/metrics", params={"run_id": "nope"}).json()["code"] == "RUN_NOT_FOUND"
    empty = RunStore(tmp_path / "empty")
    try:
        r = TestClient(create_app(empty), raise_server_exceptions=False).get("/api/bonds")
        assert r.status_code == 404 and r.json()["code"] == "NO_RUNS"
    finally:
        empty.close()


def test_curve_serialises_yield_alias(client, done_run):
    c = client.get("/api/curve", params={"run_id": done_run}).json()
    assert "yield" in c["fitted"][0] and "yield_" not in c["fitted"][0]


def test_truth_firewall_at_runtime(store, done_run, sheet, tmp_path, monkeypatch):
    """After a restart (refit path), no API call may read truth.parquet or call the truth helpers; the only
    truth-derived data served is outputs/truth_summary.csv."""
    import shutil
    from pathlib import Path

    import pandas as pd

    import illiquid.eval.truth as truth_mod
    import illiquid.runner as runner_mod
    from illiquid.api import service

    def banned(*a, **kw):
        raise AssertionError("truth helper called by the API")

    real_read_parquet = pd.read_parquet

    def guarded_read_parquet(path, *a, **kw):
        if Path(str(path)).name.startswith("truth"):
            raise AssertionError(f"API read {path}")
        return real_read_parquet(path, *a, **kw)

    for mod in (truth_mod, runner_mod):
        monkeypatch.setattr(mod, "load_truth", banned)
        monkeypatch.setattr(mod, "attach_truth", banned)
    monkeypatch.setattr(pd, "read_parquet", guarded_read_parquet)

    root = tmp_path / "runs"
    shutil.copytree(store.root / done_run, root / done_run)
    assert (root / done_run / "inputs" / "truth.parquet").exists()  # the file is there, just never read
    s2 = RunStore(root, backtest_config=store.backtest_config)
    try:
        c = TestClient(create_app(s2), raise_server_exceptions=False)
        bid = c.get("/api/bonds").json()["items"][0]["bond_id"]
        for path in ("/api/runs", f"/api/runs/{done_run}", "/api/bonds", f"/api/bonds/{bid}", "/api/metrics",
                     "/api/curve"):
            r = c.get(path)
            assert r.status_code == 200, (path, r.text)
        assert c.post("/api/price", json=sheet).status_code == 200
        served = c.get("/api/metrics").json()["truth"]
        expected = service.truth_rows(pd.read_csv(root / done_run / "outputs" / "truth_summary.csv"))
        assert served and served == expected
    finally:
        s2.close()


def test_typed_term_sheets_round_trip(client, done_run, sheet):
    bid = client.get("/api/bonds", params={"run_id": done_run, "page_size": 1}).json()["items"][0]["bond_id"]
    ts = client.get(f"/api/bonds/{bid}", params={"run_id": done_run}).json()["term_sheet"]
    assert isinstance(ts["coupon_freq"], int) and isinstance(ts["coupon_rate"], float)
    echo = client.post("/api/price", params={"run_id": done_run}, json=dict(ts, bond_id="WHATIF_RT")).json()
    assert {k: v for k, v in echo["term_sheet"].items() if k != "bond_id"} == \
        {k: v for k, v in ts.items() if k != "bond_id"}


def test_band_history_route_has_price_and_yield(client, store, done_run):
    rd = store.data(done_run)
    p = rd.predictions[rd.predictions["model"] == "A"]
    bid = p[p["bond_id"].isin(set(rd.valuations["A"]["bond_id"]))]["bond_id"].value_counts().index[0]
    hist = client.get(f"/api/bonds/{bid}", params={"run_id": done_run}).json()["band_history"]
    assert hist and all(b["price_lo"] <= b["point_price"] <= b["price_hi"] for b in hist)


def test_market_routes_while_a_run_is_in_progress(tmp_path):
    import threading

    gate = threading.Event()
    s = RunStore(tmp_path / "runs")
    s._execute = lambda run_id: gate.wait(10)
    try:
        rid = s.create(RunSpec(backtest=False))
        c = TestClient(create_app(s), raise_server_exceptions=False)
        r = c.get("/api/bonds")  # no finished run, but one is queued (the bootstrap case)
        assert r.status_code == 409 and r.json()["code"] == "RUN_NOT_READY"
        assert r.json()["details"]["run_id"] == rid and r.json()["details"]["state"] == "queued"
        r = c.get("/api/metrics", params={"run_id": rid})
        assert r.status_code == 409 and r.json()["details"] == {"run_id": rid, "state": "queued", "error": None}
    finally:
        gate.set()
        s.close()


def test_market_routes_without_store_return_503():
    c = TestClient(create_app(None), raise_server_exceptions=False)
    for path in ("/api/bonds", "/api/metrics", "/api/curve", "/api/bonds/X"):
        r = c.get(path)
        assert r.status_code == 503 and r.json()["code"] == "NO_STORE", path
