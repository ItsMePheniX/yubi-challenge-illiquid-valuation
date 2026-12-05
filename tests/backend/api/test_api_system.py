import json
from pathlib import Path

from illiquid.api import service
from illiquid.api.store import RunSpec, RunStore
from illiquid.cli import build_parser, main
from illiquid.eval.backtest import BacktestConfig

API_DIR = Path(__file__).resolve().parents[3] / "src" / "backend" / "illiquid" / "api"


def test_openapi_command_writes_every_endpoint(tmp_path):
    out = tmp_path / "openapi.json"
    assert main(["openapi", "--out", str(out)]) == 0
    spec = json.loads(out.read_text())
    paths = set(spec["paths"])
    assert {"/api/health", "/api/runs", "/api/runs/{run_id}", "/api/bonds", "/api/bonds/{bond_id}", "/api/price",
            "/api/metrics", "/api/curve"} <= paths
    schemas = spec["components"]["schemas"]
    assert "BlotterPage" in schemas and "ErrorBody" in schemas
    assert "HTTPValidationError" not in schemas and "ValidationError" not in schemas
    assert set(schemas["ErrorBody"]["required"]) == {"code", "message"}
    ref = {"$ref": "#/components/schemas/ErrorBody"}
    bonds = spec["paths"]["/api/bonds"]["get"]["responses"]
    for code in ("400", "404", "409", "422", "503"):
        assert bonds[code]["content"]["application/json"]["schema"] == ref, code
    ops = {(m, p): o["operationId"] for p, item in spec["paths"].items() for m, o in item.items()}
    assert ops[("get", "/api/bonds")] == "list_bonds" and ops[("get", "/api/bonds/{bond_id}")] == "bond_detail"
    assert ops[("post", "/api/price")] == "price" and ops[("get", "/api/runs/{run_id}")] == "run_detail"
    assert len(set(ops.values())) == len(ops) and all("_api_" not in o for o in ops.values())
    detail = schemas["BondDetail"]["properties"]
    assert detail["term_sheet"] == {"$ref": "#/components/schemas/TermSheetOut"}
    assert schemas["MetricsOut"]["properties"]["rolling"]["items"] == {"$ref": "#/components/schemas/RollingRow"}
    assert {"point_price", "price_lo", "price_hi", "point_ytm", "ytm_lo", "ytm_hi"} <= set(schemas["BandPoint"]["properties"])


def test_serve_command_parses():
    args = build_parser().parse_args(["serve", "--port", "8123", "--runs-dir", "/tmp/x", "--bootstrap"])
    assert args.port == 8123 and str(args.runs_dir) == "/tmp/x" and args.bootstrap is True


def test_same_spec_gives_identical_api_valuations(tmp_path):
    spec = RunSpec(seed=11, n_issuers=40, n_days=300, backtest=False)
    pages = []
    for name in ("a", "b"):
        s = RunStore(tmp_path / name, backtest_config=BacktestConfig(warmup_bd=150))
        try:
            rid = s.create(spec)
            assert s.wait(rid)["state"] == "done"
            page = service.blotter(s.data(rid), page_size=1000)
            page.pop("run_id")
            pages.append(page)
        finally:
            s.close()
    assert pages[0] == pages[1]


def test_api_package_never_touches_the_truth_file():
    for f in API_DIR.glob("*.py"):
        text = f.read_text()
        for banned in ("truth.parquet", "load_truth", "attach_truth"):
            assert banned not in text, (f.name, banned)
