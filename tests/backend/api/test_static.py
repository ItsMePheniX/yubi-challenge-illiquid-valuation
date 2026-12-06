"""Web app serving (spec §8: the API and the web app share localhost:8000) and the frontend contract snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from illiquid.api.app import create_app
from illiquid.cli import main

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "src" / "frontend" / "openapi.json"


@pytest.fixture
def web(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text('<!doctype html><div id="root"></div>')
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    return tmp_path


def test_static_bundle_is_served_beside_the_api(web: Path):
    client = TestClient(create_app(None, static_dir=web))
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"] and 'id="root"' in page.text
    assert client.get("/assets/app.js").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"


def test_unknown_paths_keep_the_structured_404(web: Path):
    for app in (create_app(None), create_app(None, static_dir=web)):
        r = TestClient(app).get("/api/no-such-route")
        assert r.status_code == 404
        assert r.json()["code"] == "NOT_FOUND"


def test_static_dir_without_index_is_rejected(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        create_app(None, static_dir=tmp_path)


def test_serve_refuses_a_static_dir_without_index(tmp_path: Path, capsys):
    assert main(["serve", "--runs-dir", str(tmp_path / "runs"), "--static-dir", str(tmp_path)]) == 2
    assert "index.html" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()  # refused before the run store was created


def test_frontend_openapi_snapshot_matches_the_server():
    """The web app's TypeScript types are generated from src/frontend/openapi.json. A stale snapshot means the
    frontend contract no longer matches the API: regenerate it with `make gen-api`."""
    assert json.loads(SNAPSHOT.read_text()) == create_app(None).openapi()
