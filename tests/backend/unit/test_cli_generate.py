import json

from illiquid.cli import main
from illiquid.data.loaders import load_inputs


def test_generate_writes_valid_market(tmp_path, capsys):
    code = main(["generate", "--out", str(tmp_path), "--seed", "5", "--n-issuers", "25", "--n-days", "120", "--scenario", "sparse"])
    assert code == 0
    v = load_inputs(tmp_path)
    assert v.rejects.empty and len(v.bonds) > 0
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["config"]["scenario"] == "sparse" and meta["config"]["seed"] == 5
    assert "bonds" in capsys.readouterr().out


def test_generate_from_yaml(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed: 9\nn_issuers: 15\nn_days: 80\nscenario: rate_shock\n")
    out = tmp_path / "out"
    assert main(["generate", "--out", str(out), "--config", str(cfg)]) == 0
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["config"]["seed"] == 9 and meta["config"]["scenario"] == "rate_shock"
