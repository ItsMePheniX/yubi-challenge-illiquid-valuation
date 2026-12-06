"""Command-line entry point: `illiquid <command>`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

from illiquid.data.schemas import SchemaError
from illiquid.data.synthetic.config import Scenario, SyntheticConfig
from illiquid.data.synthetic.generator import generate
from illiquid.engine.config import EngineConfig
from illiquid.eval.backtest import BacktestConfig
from illiquid.eval.report import write_json
from illiquid.runner import backtest_outputs, value_outputs


def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = SyntheticConfig.from_yaml(args.config) if args.config else SyntheticConfig()
    overrides = {k: v for k, v in {
        "seed": args.seed, "scenario": args.scenario, "n_issuers": args.n_issuers, "n_days": args.n_days,
    }.items() if v is not None}
    cfg = replace(cfg, **overrides)
    market = generate(cfg)
    market.write(args.out)
    print(
        f"generated scenario={cfg.scenario} seed={cfg.seed}: "
        f"{len(market.bonds)} bonds, {len(market.trades)} trades, "
        f"{market.curve['date'].nunique()} curve dates -> {args.out}"
    )
    return 0


def _default_runs_dir() -> Path:
    return Path(os.environ.get("ILLIQUID_RUNS_DIR", str(Path.home() / ".illiquid" / "runs")))


def _default_static_dir() -> Path | None:
    value = os.environ.get("ILLIQUID_STATIC_DIR")
    return Path(value) if value else None


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from illiquid.api.app import create_app
    from illiquid.api.store import RunSpec, RunStore

    if args.static_dir is not None and not (args.static_dir / "index.html").is_file():
        print(f"error: --static-dir {args.static_dir} has no index.html; build the web app first (make web-build)",
              file=sys.stderr)
        return 2
    store = RunStore(args.runs_dir)
    try:
        app = create_app(store, static_dir=args.static_dir)
        if args.bootstrap and not store.list():
            store.create(RunSpec(seed=42, scenario="base"))
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        store.close()
    return 0


def _cmd_openapi(args: argparse.Namespace) -> int:
    from illiquid.api.app import create_app

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(create_app(None).openapi(), indent=2, sort_keys=True) + "\n")
    return 0


def _engine_config(args: argparse.Namespace) -> EngineConfig:
    kw: dict = {}
    if getattr(args, "seed", None) is not None:
        kw["seed"] = args.seed
    if getattr(args, "coverage", None):
        kw["levels"] = tuple(sorted(args.coverage))
    return EngineConfig(**kw)


def _bt_config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(warmup_bd=args.warmup_bd, refit_every_bd=args.refit_every_bd)


def _cmd_value(args: argparse.Namespace) -> int:
    v = date.fromisoformat(args.valuation_date) if args.valuation_date else None
    rep = value_outputs(args.data, args.out, _engine_config(args), v)
    write_json(rep, Path(args.out) / "report.json")
    print(f"valued {rep['n_valued']} bonds as of {rep['valuation']['as_of']} -> {args.out}")
    for w in rep["valuation"]["warnings"]:
        print(f"warning: {w}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    rep = backtest_outputs(args.data, args.out, _engine_config(args), _bt_config(args))
    print(rep.pop("summary_text"))
    write_json(rep, Path(args.out) / "report.json")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    t0 = time.perf_counter()
    data = Path(args.data) if args.data else out / "data"
    if not args.data:
        cfg_kw = {"seed": args.seed, "scenario": args.scenario}
        if args.n_issuers is not None:
            cfg_kw["n_issuers"] = args.n_issuers
        if args.n_days is not None:
            cfg_kw["n_days"] = args.n_days
        generate(SyntheticConfig(**cfg_kw)).write(data)
    t_gen = time.perf_counter()
    cfg = _engine_config(args)
    val = value_outputs(data, out, cfg, date.fromisoformat(args.valuation_date) if args.valuation_date else None)
    t_val = time.perf_counter()
    bt = backtest_outputs(data, out, cfg, _bt_config(args))
    t_bt = time.perf_counter()
    summary_text = bt.pop("summary_text")
    notes = []
    if args.scenario == "downgrades" and not args.data:
        notes.append("downgrades scenario: bonds.csv carries final ratings, so pre-migration metrics are optimistic")
    report = {
        "scenario": None if args.data else args.scenario, "seed": args.seed, "data_dir": str(data),
        "valuation": val["valuation"], "n_valued": val["n_valued"], "backtest": bt["backtest"],
        "inputs": val["inputs"], "environment": val["environment"], "config_hash": val["config_hash"],
        "notes": notes,
        "timings": {"generate_s": round(t_gen - t0, 3), "value_s": round(t_val - t_gen, 3),
                    "backtest_s": round(t_bt - t_val, 3), "total_s": round(t_bt - t0, 3)},
    }
    write_json(report, out / "report.json")
    print(f"valued {val['n_valued']} bonds as of {val['valuation']['as_of']}; backtest summary (spreads in bp):")
    print(summary_text)
    print(f"total {report['timings']['total_s']:.1f}s -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="illiquid", description="Illiquid bond valuation engine")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate a synthetic market")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--config", type=Path, default=None, help="YAML file with SyntheticConfig fields")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--scenario", choices=[s.value for s in Scenario], default=None)
    g.add_argument("--n-issuers", type=int, default=None)
    g.add_argument("--n-days", type=int, default=None)
    g.set_defaults(func=_cmd_generate)
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--coverage", type=float, nargs="+", default=None, help="nominal levels, e.g. 0.8 0.9 0.95")

    v = sub.add_parser("value", help="fit as of the valuation date and value every live bond")
    v.add_argument("--data", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--valuation-date", default=None, help="YYYY-MM-DD; default: business day after the last trade")
    common(v)
    v.set_defaults(func=_cmd_value)

    b = sub.add_parser("backtest", help="walk-forward backtest of models A and C")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--warmup-bd", type=int, default=250)
    b.add_argument("--refit-every-bd", type=int, default=21)
    common(b)
    b.set_defaults(func=_cmd_backtest)

    r = sub.add_parser("run", help="generate (or read) data, value, backtest, write outputs/ and a summary")
    r.add_argument("--out", type=Path, default=Path("outputs"))
    r.add_argument("--data", type=Path, default=None, help="use existing inputs instead of generating")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--scenario", choices=[s.value for s in Scenario], default="base")
    r.add_argument("--n-issuers", type=int, default=None)
    r.add_argument("--n-days", type=int, default=None)
    r.add_argument("--warmup-bd", type=int, default=250)
    r.add_argument("--refit-every-bd", type=int, default=21)
    r.add_argument("--valuation-date", default=None)
    r.add_argument("--coverage", type=float, nargs="+", default=None)
    r.set_defaults(func=_cmd_run)
    s = sub.add_parser("serve", help="run the HTTP API (spec §7)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    s.add_argument("--bootstrap", action="store_true", help="start a base demo run if the store has no runs")
    s.add_argument("--static-dir", type=Path, default=_default_static_dir(),
                   help="serve the built web app from this directory (default: $ILLIQUID_STATIC_DIR)")
    s.set_defaults(func=_cmd_serve)

    o = sub.add_parser("openapi", help="write the API's OpenAPI document")
    o.add_argument("--out", type=Path, required=True)
    o.set_defaults(func=_cmd_openapi)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (SchemaError, FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
