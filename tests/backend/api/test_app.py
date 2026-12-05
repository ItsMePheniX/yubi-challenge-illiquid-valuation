from fastapi.testclient import TestClient

from illiquid.api.app import create_app
from illiquid.api.errors import ApiError


def _client(app=None):
    return TestClient(app or create_app(None), raise_server_exceptions=False)


def test_health_reports_ok_and_version():
    r = _client().get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["version"]


def test_api_error_becomes_structured_json():
    app = create_app(None)

    @app.get("/api/_boom")
    def boom():
        raise ApiError(409, "RUN_NOT_READY", "run x is running", {"state": "running"})

    r = _client(app).get("/api/_boom")
    assert r.status_code == 409
    assert r.json() == {"code": "RUN_NOT_READY", "message": "run x is running", "details": {"state": "running"}}


def test_unknown_route_and_unhandled_errors_are_structured():
    app = create_app(None)

    @app.get("/api/_crash")
    def crash():
        raise RuntimeError("secret internals")

    c = _client(app)
    r404 = c.get("/api/nope")
    assert r404.status_code == 404 and r404.json()["code"] == "NOT_FOUND"
    r500 = c.get("/api/_crash")
    assert r500.status_code == 500
    assert r500.json() == {"code": "INTERNAL", "message": "internal server error", "details": {}}


def test_request_validation_errors_are_structured():
    app = create_app(None)

    @app.get("/api/_typed")
    def typed(n: int):
        return {"n": n}

    r = _client(app).get("/api/_typed", params={"n": "abc"})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "VALIDATION_ERROR" and body["details"]["errors"]
