"""System invariants (spec §9.2): I8, I9, I12, I13, I14, I15, I16, I17."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import illiquid
from illiquid.cli import main
from illiquid.data.loaders import load_inputs, read_table
from illiquid.data.schemas import RATINGS
from illiquid.data.validation import validate_inputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.valuation import ValuationEngine, default_valuation_date
from illiquid.runner import value_outputs
from illiquid.util.dates import to_ordinal

CFG = EngineConfig(grid_max_configs=1, num_threads=2)
TAGS = ("80", "90", "95")


def raw_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(read_table(Path(data_dir) / f) for f in ("bonds.csv", "trades.csv", "gsec_curve.csv"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def outputs(small_inputs):
    eng = ValuationEngine(small_inputs, CFG).fit(default_valuation_date(small_inputs))
    return {m: eng.value(model=m) for m in ("A", "C")}


def test_i8_point_inside_bounds_and_price_band_consistent(outputs):
    for out in outputs.values():
        for t in TAGS:
            assert (out[f"spread_lo_{t}"] <= out["point_spread_bp"]).all()
            assert (out["point_spread_bp"] <= out[f"spread_hi_{t}"]).all()
            assert (out[f"price_lo_{t}"] <= out["clean_price"] + 1e-9).all()
            assert (out["clean_price"] <= out[f"price_hi_{t}"] + 1e-9).all()
        assert np.allclose(out["dirty_price"], out["clean_price"] + out["accrued"])


def test_i9_levels_nest(outputs):
    for out in outputs.values():
        assert (out["spread_lo_95"] <= out["spread_lo_90"]).all() and (out["spread_lo_90"] <= out["spread_lo_80"]).all()
        assert (out["spread_hi_80"] <= out["spread_hi_90"]).all() and (out["spread_hi_90"] <= out["spread_hi_95"]).all()


def test_i12_rating_monotone_for_otherwise_identical_bonds(small_market_dir):
    bonds, trades, curve = raw_tables(small_market_dir)
    template = bonds.iloc[0].to_dict()
    hyp = [dict(template, bond_id=f"HYP_{i}", issuer_id="HYP_ISSUER", rating=r, issue_date="2023-01-02",
                maturity_date="2029-06-29", coupon_rate="0.08", coupon_freq="2", day_count="ACT/365F",
                issue_size_cr="500") for i, r in enumerate(RATINGS)]
    inputs = validate_inputs(pd.concat([bonds, pd.DataFrame(hyp)], ignore_index=True), trades, curve)
    ids = [h["bond_id"] for h in hyp]
    eng = ValuationEngine(inputs, CFG).fit(default_valuation_date(inputs))
    out = eng.value(bond_ids=ids, model="A").set_index("bond_id").loc[ids]  # I12 is a model-A guarantee
    for col in ["point_spread_bp"] + [f"spread_{s}_{t}" for s in ("lo", "hi") for t in TAGS]:
        assert (np.diff(out[col].to_numpy()) >= -1e-9).all(), col


def test_i12_rating_monotone_under_traded_issuers(small_market_dir):
    """The same 10 rated bonds placed under issuers that DO trade: the issuer anchor and the issuer-residual GBM
    feature are in play, and neither may depend on rating outside the isotonic level tables."""
    bonds, trades, curve = raw_tables(small_market_dir)
    v = default_valuation_date(validate_inputs(bonds, trades, curve))
    t = trades.merge(bonds[["bond_id", "issuer_id"]], on="bond_id")
    t = t[pd.to_datetime(t["trade_date"]) > pd.Timestamp(v) - pd.Timedelta(days=80)]
    issuers = list(t.groupby("issuer_id").size().sort_values(kind="stable").index[-8:])
    hyp, groups = [], []
    for j, issuer in enumerate(issuers):
        template = bonds[bonds["issuer_id"] == issuer].iloc[0].to_dict()
        rows = [dict(template, bond_id=f"HYP_{j}_{i}", rating=r, issue_date="2023-01-02", maturity_date="2029-06-29",
                     coupon_rate="0.08", coupon_freq="2", day_count="ACT/365F", issue_size_cr="500")
                for i, r in enumerate(RATINGS)]
        hyp += rows
        groups.append([r["bond_id"] for r in rows])
    inputs = validate_inputs(pd.concat([bonds, pd.DataFrame(hyp)], ignore_index=True), trades, curve)
    eng = ValuationEngine(inputs, CFG).fit(v)
    out = eng.value(bond_ids=[b for g in groups for b in g], model="A").set_index("bond_id")
    assert (out["anchor_source"] == "issuer").all()  # the case under test: untraded bond, traded issuer
    for ids in groups:
        o = out.loc[ids]
        for col in ["point_spread_bp"] + [f"spread_{s}_{t}" for s in ("lo", "hi") for t in TAGS]:
            assert (np.diff(o[col].to_numpy()) >= -1e-9).all(), (ids[0], col)


def test_i13_future_data_cannot_change_valuations(small_market_dir):
    bonds, trades, curve = raw_tables(small_market_dir)
    base = validate_inputs(bonds, trades, curve)
    dates = base.trades["trade_date"].sort_values().unique()
    t = pd.Timestamp(dates[int(0.75 * len(dates))]).date()
    td, cd = pd.to_datetime(trades["trade_date"]), pd.to_datetime(curve["date"])
    deleted = validate_inputs(bonds, trades[td < pd.Timestamp(t)], curve[cd <= pd.Timestamp(t)])
    fut = trades[td >= pd.Timestamp(t)].copy()
    perm = np.random.default_rng(0).permutation(len(fut))
    fut[["clean_price", "yield"]] = fut[["clean_price", "yield"]].to_numpy()[perm]
    curve_f = curve.copy()
    bump = cd > pd.Timestamp(t)
    curve_f.loc[bump, "yield"] = (curve_f.loc[bump, "yield"].astype(float) + 0.01).astype(str)
    permuted = validate_inputs(bonds, pd.concat([trades[td < pd.Timestamp(t)], fut]), curve_f)
    outs = [ValuationEngine(x, CFG).fit(t).value() for x in (base, deleted, permuted)]
    pd.testing.assert_frame_equal(outs[0], outs[1], check_exact=True)
    pd.testing.assert_frame_equal(outs[0], outs[2], check_exact=True)


_OPENED: list[str] = []
_WATCH = {"on": False}


def _audit(event, args):
    if _WATCH["on"] and event == "open" and args and "truth" in str(args[0]):
        _OPENED.append(str(args[0]))


sys.addaudithook(_audit)


def test_i14_engine_never_opens_ground_truth(small_market_dir, tmp_path):
    d = tmp_path / "market"
    shutil.copytree(small_market_dir, d)
    truth = d / "truth.parquet"
    assert truth.exists()
    if os.geteuid() != 0:
        truth.chmod(0)  # any read attempt by C extensions (pyarrow) now fails loudly
    _OPENED.clear()
    _WATCH["on"] = True
    try:
        inputs = load_inputs(d)
        ValuationEngine(inputs, CFG).fit(default_valuation_date(inputs)).value()
        value_outputs(d, tmp_path / "out", CFG)
    finally:
        _WATCH["on"] = False
        truth.chmod(0o644)
    assert _OPENED == []


def test_i14_engine_packages_never_reference_truth():
    root = Path(illiquid.__file__).parent
    offenders = []
    for pkg in ("data", "domain", "market", "features", "models", "engine"):
        for f in (root / pkg).rglob("*.py"):
            if "synthetic" in f.parts:  # the generator writes truth; it never reads it
                continue
            if "truth" in f.read_text().lower():
                offenders.append(str(f))
    assert offenders == []


def test_i15_identical_inputs_give_byte_identical_outputs(small_market_dir, tmp_path):
    hashes = []
    for i in range(2):
        assert main(["value", "--data", str(small_market_dir), "--out", str(tmp_path / f"r{i}")]) == 0
        hashes.append((sha(tmp_path / f"r{i}" / "valuations.csv"), sha(tmp_path / f"r{i}" / "valuations_baseline.csv")))
    env = {**os.environ, "PYTHONHASHSEED": "123"}
    subprocess.run([sys.executable, "-m", "illiquid.cli", "value", "--data", str(small_market_dir),
                    "--out", str(tmp_path / "r2")], check=True, env=env)
    hashes.append((sha(tmp_path / "r2" / "valuations.csv"), sha(tmp_path / "r2" / "valuations_baseline.csv")))
    assert len(set(hashes)) == 1


def test_i16_row_order_of_inputs_does_not_matter(small_market_dir):
    tables = raw_tables(small_market_dir)
    shuffled = [t.sample(frac=1.0, random_state=k).reset_index(drop=True) for k, t in enumerate(tables)]
    a, b = validate_inputs(*tables), validate_inputs(*shuffled)
    v = default_valuation_date(a)
    pd.testing.assert_frame_equal(ValuationEngine(a, CFG).fit(v).value(), ValuationEngine(b, CFG).fit(v).value(),
                                  check_exact=True)


def test_duplicate_ids_keep_first_occurrence(small_market_dir):
    bonds, trades, curve = raw_tables(small_market_dir)
    dup = bonds.iloc[[0]].copy()
    dup["coupon_rate"] = "0.2"
    out = validate_inputs(pd.concat([bonds, dup], ignore_index=True), trades, curve)
    kept = out.bonds.set_index("bond_id").loc[bonds.iloc[0]["bond_id"], "coupon_rate"]
    assert float(kept) == float(bonds.iloc[0]["coupon_rate"])
    assert "DUPLICATE_ID" in set(out.rejects["reason"])


def test_i17_every_requested_bond_gets_finite_outputs(small_market_dir):
    bonds, trades, curve = raw_tables(small_market_dir)
    template = bonds.iloc[0].to_dict()
    extra = [
        dict(template, bond_id="NEW_SECTOR", issuer_id="NEW_ISS", sector="Shipping", rating="BBB-",
             issue_date="2024-06-03", maturity_date="2031-06-03"),
        dict(template, bond_id="NEW_ZERO", issuer_id="NEW_ISS2", coupon_rate="0.0",
             issue_date="2024-06-03", maturity_date="2026-06-03"),
    ]
    unseen = set(bonds.loc[bonds["rating"] == "BBB-", "bond_id"])  # make BBB- an unseen rating in training
    inputs = validate_inputs(pd.concat([bonds, pd.DataFrame(extra)], ignore_index=True),
                             trades[~trades["bond_id"].isin(unseen)], curve)
    v = default_valuation_date(inputs)
    eng = ValuationEngine(inputs, CFG).fit(v)
    b = inputs.bonds
    live = set(b.loc[(to_ordinal(b["issue_date"]) <= v.toordinal()) & (to_ordinal(b["maturity_date"]) > v.toordinal()), "bond_id"])
    assert {"NEW_SECTOR", "NEW_ZERO"} <= live
    for m in ("A", "C"):
        out = eng.value(model=m)
        assert set(out["bond_id"]) == live
        numeric = out.select_dtypes("number").drop(columns=["days_since_trade"])
        assert np.isfinite(numeric.to_numpy()).all(), m
        assert out.set_index("bond_id").loc["NEW_SECTOR", "liquidity_bucket"] == "L4"
