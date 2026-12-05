import pytest
from fastapi.testclient import TestClient

from illiquid.api.app import create_app
from illiquid.data.loaders import INPUT_STEMS


@pytest.fixture(scope="module")
def client(store):
    return TestClient(create_app(store), raise_server_exceptions=False)


def test_list_and_detail_of_a_finished_run(client, done_run):
    runs = client.get("/api/runs").json()
    assert done_run in [r["run_id"] for r in runs]
    ids = [r["run_id"] for r in runs]
    assert ids == sorted(ids, reverse=True)
    d = client.get(f"/api/runs/{done_run}").json()
    assert d["state"] == "done" and d["spec"]["seed"] == 7
    assert d["validation"]["n_rejects"] == d["n_rejects"]
    assert {h["model"] for h in d["headline"]} == {"A", "C"}
    assert all(isinstance(h["levels"], list) and h["levels"][0]["level"] == 0.8 for h in d["headline"])


def test_run_detail_after_restart_never_refits(store, done_run, tmp_path, monkeypatch):
    import shutil

    import illiquid.api.store as store_mod
    from illiquid.api.store import RunStore

    shutil.copytree(store.root / done_run, tmp_path / "runs" / done_run)
    s2 = RunStore(tmp_path / "runs", backtest_config=store.backtest_config)
    monkeypatch.setattr(store_mod, "fit_engine", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("refit")))
    try:
        c = TestClient(create_app(s2), raise_server_exceptions=False)
        r = c.get(f"/api/runs/{done_run}")
        assert r.status_code == 200, r.text
        fresh = r.json()
        orig = TestClient(create_app(store)).get(f"/api/runs/{done_run}").json()
        assert fresh["validation"] == orig["validation"] and fresh["headline"] == orig["headline"]
    finally:
        s2.close()


def test_run_form_bounds_are_validated(client):
    for data in ({"seed": "-1"}, {"n_issuers": "5000"}, {"n_days": "0"}):
        r = client.post("/api/runs", data=data)
        assert r.status_code == 422 and r.json()["code"] == "VALIDATION_ERROR", data


def test_upload_run_via_multipart(client, store, small_market_dir):
    files = {s: (f"{s}.csv", (small_market_dir / f"{s}.csv").read_bytes(), "text/csv") for s in INPUT_STEMS}
    r = client.post("/api/runs", data={"backtest": "false"}, files=files)
    assert r.status_code == 202, r.text
    rid = r.json()["run_id"]
    assert store.wait(rid)["state"] == "done"
    d = client.get(f"/api/runs/{rid}").json()
    assert d["spec"]["source"] == "upload" and d["spec"]["backtest"] is False and d["headline"] == []


def test_bad_run_requests_are_structured_errors(client):
    r = client.post("/api/runs", data={"scenario": "nope"})
    assert r.status_code == 400 and r.json()["code"] == "BAD_INPUT"
    r = client.post("/api/runs", files={"bonds": ("bonds.csv", b"x", "text/csv")})
    assert r.status_code == 400 and "bonds, trades, gsec_curve" in r.json()["message"]
    r = client.get("/api/runs/does-not-exist")
    assert r.status_code == 404 and r.json()["code"] == "RUN_NOT_FOUND"


def test_failed_run_detail_shows_the_error(client, store):
    up = {"bonds": ("bonds.csv", b"bond_id\nX\n", "text/csv"), "trades": ("trades.csv", b"trade_id\n", "text/csv"),
          "gsec_curve": ("gsec_curve.csv", b"date\n", "text/csv")}
    rid = client.post("/api/runs", files=up).json()["run_id"]
    store.wait(rid)
    d = client.get(f"/api/runs/{rid}").json()
    assert d["state"] == "failed" and "SchemaError" in d["error"] and d["validation"] is None


def test_api_without_store_returns_503():
    c = TestClient(create_app(None), raise_server_exceptions=False)
    r = c.get("/api/runs")
    assert r.status_code == 503 and r.json()["code"] == "NO_STORE"
