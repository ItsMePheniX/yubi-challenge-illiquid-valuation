"""Spec §9.3 edge cases at engine level."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from builders import bond_row, flat_curve, tiny_inputs
from illiquid.cli import main
from illiquid.data.loaders import read_table
from illiquid.data.validation import validate_inputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.valuation import ValuationEngine, default_valuation_date

CFG = EngineConfig(grid_max_configs=1, num_threads=2)


@pytest.fixture(scope="module")
def raw(small_market_dir):
    return tuple(read_table(small_market_dir / f) for f in ("bonds.csv", "trades.csv", "gsec_curve.csv"))


def _fit(bonds, trades, curve, v=None):
    inputs = validate_inputs(bonds, trades, curve)
    v = v or default_valuation_date(inputs)
    return ValuationEngine(inputs, CFG).fit(v), v


def _finite(out):
    num = out.select_dtypes("number").drop(columns=["days_since_trade"])
    return bool(np.isfinite(num.to_numpy()).all())


def test_maturity_tomorrow_30y_bond_and_coupon_date(raw):
    bonds, trades, curve = raw
    v = default_valuation_date(validate_inputs(bonds, trades, curve))
    t = bonds.iloc[0].to_dict()
    extra = pd.DataFrame([
        dict(t, bond_id="MAT_TOMORROW", issue_date="2023-01-02", maturity_date=(v + timedelta(days=1)).isoformat()),
        dict(t, bond_id="LONG_30Y", issue_date="2024-01-02", maturity_date=v.replace(year=v.year + 30).isoformat()),
        dict(t, bond_id="ON_COUPON", issue_date=v.replace(year=v.year - 2).isoformat(),
             maturity_date=v.replace(year=v.year + 3).isoformat(), coupon_freq="1", coupon_rate="0.08"),
    ])
    eng, _ = _fit(pd.concat([bonds, extra], ignore_index=True), trades, curve, v)
    out = eng.value(bond_ids=["MAT_TOMORROW", "LONG_30Y", "ON_COUPON"]).set_index("bond_id")
    assert _finite(out.reset_index())
    assert out.loc["ON_COUPON", "accrued"] == 0.0
    assert (out["clean_price"] > 0).all()


def test_valuation_on_a_weekend(raw):
    bonds, trades, curve = raw
    v = default_valuation_date(validate_inputs(bonds, trades, curve))
    sat = v + timedelta(days=(5 - v.weekday()) % 7)
    assert sat.weekday() == 5
    eng, _ = _fit(bonds, trades, curve, sat)
    out = eng.value()
    assert _finite(out) and (out["valuation_date"] == sat.isoformat()).all()


def test_missing_curve_dates_carry_forward_and_report_staleness(raw):
    bonds, trades, curve = raw
    v = default_valuation_date(validate_inputs(bonds, trades, curve))
    cutoff = pd.Timestamp(v) - pd.offsets.BDay(8)
    eng, _ = _fit(bonds, trades, curve[pd.to_datetime(curve["date"]) <= cutoff], v)
    assert eng.report["curve_staleness_bd"] >= 8
    assert any("stale" in w for w in eng.report["warnings"])
    assert _finite(eng.value())


def test_slightly_negative_spreads_are_supported():
    days = [d.date().isoformat() for d in pd.bdate_range("2025-01-01", "2025-03-31")]
    bonds = [bond_row(f"N{i}", issuer_id=f"I{i}") for i in range(3)]
    trades = [{"trade_id": f"T{i}-{d}", "bond_id": f"N{i}", "trade_date": d, "clean_price": None,
               "yield": 0.068, "quantity_cr": 5} for i in range(3) for d in days]
    inputs = tiny_inputs(bonds, trades, flat_curve(days, 0.07))
    eng = ValuationEngine(inputs, CFG).fit(date(2025, 4, 1))
    out = eng.value()
    assert _finite(out) and (out["point_spread_bp"] < 0).all()
    assert eng.report["split"] == "fallback_75_25" and not eng.report["gbm_fitted"]


def test_malformed_rows_are_rejected_and_run_continues(small_market_dir, tmp_path):
    import shutil
    d = tmp_path / "m"
    shutil.copytree(small_market_dir, d)
    with open(d / "trades.csv", "a") as fh:
        fh.write("BADROW,SYN_UNKNOWN,not-a-date,100,,1\n")
    assert main(["value", "--data", str(d), "--out", str(tmp_path / "o")]) == 0
    rejects = pd.read_csv(tmp_path / "o" / "rejects.csv")
    assert "BADROW" in set(rejects["record_id"])


def test_broken_file_fails_fast_with_clear_error(small_market_dir, tmp_path, capsys):
    import shutil
    d = tmp_path / "m"
    shutil.copytree(small_market_dir, d)
    (d / "gsec_curve.csv").write_text("date,tenor\n2025-01-01,1\n")
    assert main(["value", "--data", str(d), "--out", str(tmp_path / "o")]) == 2
    assert "missing required columns" in capsys.readouterr().err


def test_fat_finger_prints_are_about_as_harmless_as_deleting_them(raw):
    """1% of priced prints get a 5-10% price shock; valuations should move little versus deleting those prints.

    Control: the same trades with the hit rows removed entirely ("deleted"). A fat-finger print that is
    detected is dropped, so the best case is that a bad print is as harmless as if it had never been there.
    effect = |deleted - bad| on point_spread_bp, per bond. Comparing against deletion (not the clean data)
    isolates corruption leakage from the information lost when prints are removed and from GBM refit noise.

    Protected bonds have >= own_level_obs (3) priced trades strictly before the valuation date in the deleted
    data: their own anchor is a median of >= 3 prints, so a bad print must not move them by more than 15 bp.
    Unprotected bonds (fewer prior prints) are not bounded; they only must be a minority of all bonds.
    Known limitation: an unflagged bad print on a bond with fewer than 3 prints moves its valuation.
    """
    bonds, trades, curve = raw
    v = default_valuation_date(validate_inputs(bonds, trades, curve))
    rng = np.random.default_rng(42)
    mat = bonds.set_index("bond_id")["maturity_date"].map(pd.Timestamp)
    days_to_mat = trades["bond_id"].map(mat) - pd.to_datetime(trades["trade_date"])
    # a bond within 30 days of maturity has an unsolvable yield, so a fat finger there is not a meaningful test
    has_price = trades["clean_price"].astype(str).str.strip() != ""
    priced = trades.index[has_price & (days_to_mat > pd.Timedelta(days=30))]
    hit = rng.choice(priced, size=max(1, int(0.01 * len(trades))), replace=False)
    factor = 1.0 + rng.choice([-1.0, 1.0], hit.size) * rng.uniform(0.05, 0.10, hit.size)
    bad_trades = trades.copy()
    bad_trades.loc[hit, "clean_price"] = (bad_trades.loc[hit, "clean_price"].astype(float) * factor).round(4).astype(str)
    deleted_trades = trades.drop(index=hit)

    deleted, _ = _fit(bonds, deleted_trades, curve, v)
    bad, _ = _fit(bonds, bad_trades, curve, v)
    pd_ = deleted.value().set_index("bond_id")["point_spread_bp"]
    effect = (pd_ - bad.value().set_index("bond_id")["point_spread_bp"].loc[pd_.index]).abs()

    prior = deleted_trades[
        (deleted_trades["clean_price"].astype(str).str.strip() != "")
        & (pd.to_datetime(deleted_trades["trade_date"]) < pd.Timestamp(v))
    ]
    n_prior = prior.groupby("bond_id").size().reindex(pd_.index).fillna(0).astype(int)
    protected = n_prior >= CFG.own_level_obs
    flagged_ids = set(bad._fit.labels.prints.loc[bad._fit.labels.prints["outlier"].astype(bool), "trade_id"])
    hit_rows = trades.loc[hit]
    hit_flagged = hit_rows.assign(f=hit_rows["trade_id"].isin(flagged_ids)).groupby("bond_id")["f"].any()
    last_date = prior.groupby("bond_id")["trade_date"].max()
    hit_last = hit_rows.assign(l=hit_rows["trade_date"] >= hit_rows["bond_id"].map(last_date)).groupby("bond_id")["l"].any()
    info = pd.DataFrame({"n_prior": n_prior, "effect": effect,
                         "hit_flagged": hit_flagged.reindex(pd_.index), "hit_last": hit_last.reindex(pd_.index)})

    assert effect.median() <= 2.0, effect.describe()
    assert effect[protected].max() <= 15.0, info[protected].sort_values("effect").tail(10)
    assert (~protected).mean() < 0.5, (
        f"unprotected {int((~protected).sum())}/{len(pd_)}, max effect {effect[~protected].max():.1f} bp\n"
        f"{info[~protected].sort_values('effect').tail(10)}"
    )


def test_short_history_flags_conformal_and_param_search_fallbacks():
    """Early valuation date: 75/25 fallback split, a handful of calibration rows, no hyperparameter search.
    Every one of these must surface in report["warnings"] rather than pass silently."""
    days = [d.date().isoformat() for d in pd.bdate_range("2025-01-01", "2025-01-14")]
    bonds = [bond_row(f"S{i}", issuer_id=f"I{i}") for i in range(3)]
    trades = [{"trade_id": f"T{i}-{d}", "bond_id": f"S{i}", "trade_date": d, "clean_price": None,
               "yield": 0.08 + 0.001 * i, "quantity_cr": 5} for i in range(3) for d in days]
    inputs = tiny_inputs(bonds, trades, flat_curve(days + ["2025-01-15"], 0.07))
    eng = ValuationEngine(inputs, EngineConfig(num_threads=2)).fit(date(2025, 1, 15))  # full 12-config grid
    r = eng.report
    assert r["split"] == "fallback_75_25" and r["n_calib"] < EngineConfig().min_calib_rows
    assert r["gbm_param_search"] == "fallback_few_days"
    w = " | ".join(r["warnings"])
    assert "short history" in w and "calibration rows" in w and "search skipped" in w
    assert "guarantee not met for model(s) A, C" in w
    assert all(not e["guaranteed_95"] for e in r["conformal"]["A"])
    assert _finite(eng.value())
