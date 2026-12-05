import json

import pandas as pd

from illiquid.cli import main


def test_value_command(small_market_dir, tmp_path):
    assert main(["value", "--data", str(small_market_dir), "--out", str(tmp_path)]) == 0
    v = pd.read_csv(tmp_path / "valuations.csv")
    assert len(v) > 100 and v["clean_price"].notna().all()
    for f in ("valuations_baseline.csv", "rejects.csv", "dropped_trades.csv", "outlier_prints.csv", "report.json"):
        assert (tmp_path / f).exists(), f
    rep = json.loads((tmp_path / "report.json").read_text())
    assert {"valuation", "inputs", "environment", "config_hash"} <= set(rep)


def test_backtest_command_reads_truth_when_present(small_market_dir, tmp_path):
    assert main(["backtest", "--data", str(small_market_dir), "--out", str(tmp_path), "--warmup-bd", "150"]) == 0
    for f in ("backtest_predictions.parquet", "backtest_summary.csv", "calibration.csv", "rolling_coverage.csv",
              "backtest_refits.csv", "truth_summary.csv", "report.json"):
        assert (tmp_path / f).exists(), f


def test_run_command_end_to_end(tmp_path, capsys):
    code = main(["run", "--out", str(tmp_path), "--seed", "5", "--n-issuers", "60", "--n-days", "330", "--warmup-bd", "150"])
    assert code == 0
    assert (tmp_path / "data" / "bonds.csv").exists() and (tmp_path / "valuations.csv").exists()
    rep = json.loads((tmp_path / "report.json").read_text())
    assert {"valuation", "backtest", "timings", "scenario", "seed"} <= set(rep)
    assert "model" in capsys.readouterr().out


def test_bad_input_returns_exit_code_2(tmp_path, capsys):
    (tmp_path / "bonds.csv").write_text("bond_id\nB1\n")
    (tmp_path / "trades.csv").write_text("")
    (tmp_path / "gsec_curve.csv").write_text("date,tenor_years,yield\n")
    assert main(["value", "--data", str(tmp_path), "--out", str(tmp_path / "o")]) == 2
    assert "error:" in capsys.readouterr().err
