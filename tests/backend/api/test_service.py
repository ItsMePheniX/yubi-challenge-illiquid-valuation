import math

import numpy as np
import pandas as pd
import pytest

from illiquid.api import service


@pytest.fixture(scope="module")
def rd(store, done_run):
    return store.data(done_run)


def _traded_bond(rd):
    p = rd.predictions[rd.predictions["model"] == "A"]
    live = set(rd.valuations["A"]["bond_id"])
    counts = p[p["bond_id"].isin(live)]["bond_id"].value_counts()
    return str(counts.index[0])


def test_clean_maps_nan_numpy_and_dates():
    import datetime as dt
    import pandas as pd
    assert service.clean(float("nan")) is None and service.clean(np.float64(np.inf)) is None
    assert service.clean(np.int64(3)) == 3 and service.clean(np.bool_(True)) is True
    assert service.clean(pd.Timestamp("2025-01-02")) == "2025-01-02" and service.clean(dt.date(2025, 1, 3)) == "2025-01-03"
    assert service.clean(pd.NaT) is None


def test_blotter_pages_filters_and_sorts(rd):
    full = service.blotter(rd, page_size=1000)
    assert full["total"] == len(rd.valuations["A"]) == len(full["items"])
    assert set(full["facets"]) == {"ratings", "sectors", "buckets"}
    item = full["items"][0]
    assert item["band_width_bp"] == pytest.approx(item["spread_hi"] - item["spread_lo"])
    assert item["price_lo"] <= item["clean_price"] <= item["price_hi"]
    r = full["facets"]["ratings"][0]
    sub = service.blotter(rd, ratings=[r], page_size=1000)
    assert 0 < sub["total"] < full["total"] or sub["total"] == full["total"]
    assert all(x["rating"] == r for x in sub["items"])
    page2 = service.blotter(rd, page=2, page_size=5)
    assert page2["items"] == full["items"][5:10]
    srt = service.blotter(rd, sort="point_spread_bp", desc=True, page_size=1000)["items"]
    vals = [x["point_spread_bp"] for x in srt if x["point_spread_bp"] is not None]
    assert vals == sorted(vals, reverse=True)
    q = full["items"][3]["bond_id"]
    assert [x["bond_id"] for x in service.blotter(rd, q=q.lower())["items"]] == [q]
    with pytest.raises(ValueError):
        service.blotter(rd, sort="nope")
    with pytest.raises(ValueError):
        service.blotter(rd, level=0.5)
    with pytest.raises(ValueError):
        service.blotter(rd, model="Z")


def test_bond_detail_has_both_models_history_and_bands(rd):
    bid = _traded_bond(rd)
    d = service.bond_detail(rd, bid)
    assert d["term_sheet"]["bond_id"] == bid and d["as_of"] == rd.engine.as_of.isoformat()
    assert [v["model"] for v in d["valuations"]] == ["A", "C"]
    for v in d["valuations"]:
        lows = [b["spread_lo"] for b in v["bands"]]
        highs = [b["spread_hi"] for b in v["bands"]]
        assert lows == sorted(lows, reverse=True) and highs == sorted(highs)  # nested levels
    tr = rd.engine.inputs.trades
    n_before = int(((tr["bond_id"] == bid) & (tr["trade_date"] < np.datetime64(rd.engine.as_of))).sum())
    assert len(d["trade_history"]) == n_before > 0
    dates = [t["trade_date"] for t in d["trade_history"]]
    assert dates == sorted(dates)
    assert d["band_history"] and all(b["spread_lo"] <= b["point_spread_bp"] <= b["spread_hi"] for b in d["band_history"])
    assert all(isinstance(x["contribution_bp"], float) for x in d["valuations"][0]["drivers"])
    with pytest.raises(KeyError):
        service.bond_detail(rd, "NOT_A_BOND")


def test_price_term_sheet_matches_engine_value_adhoc(rd):
    b = rd.engine.inputs.bonds.iloc[0]
    sheet = {"bond_id": "WHATIF_1", "issuer_id": b["issuer_id"], "sector": b["sector"], "rating": b["rating"],
             "seniority": b["seniority"], "issue_date": "2023-01-02", "maturity_date": "2029-06-29",
             "coupon_rate": 0.08, "coupon_freq": 2, "day_count": "ACT/365F", "face_value": 100.0, "issue_size_cr": 500.0}
    out = service.price_term_sheet(rd, sheet)
    assert [v["model"] for v in out["valuations"]] == ["A", "C"]
    import pandas as pd
    ref = rd.engine.value_adhoc(pd.DataFrame([sheet]), model="A").iloc[0]
    assert out["valuations"][0]["point_spread_bp"] == pytest.approx(float(ref["point_spread_bp"]), abs=0, rel=0)
    with pytest.raises(ValueError):
        service.price_term_sheet(rd, dict(sheet, maturity_date="2020-01-01", issue_date="2019-01-01"))


def test_metrics_and_curve(rd):
    m = service.metrics(rd)
    assert m["summary"] and m["calibration"] and m["rolling"]
    assert {h["model"] for h in m["width_histogram"]} == {"A", "C"}
    for h in m["width_histogram"]:
        assert len(h["edges"]) == len(h["counts"]) + 1 and sum(h["counts"]) > 0
    c = service.curve(rd)
    assert c["date"] == rd.engine.as_of.isoformat() and c["available_dates"][-1] == c["curve_date"]
    t = [p["tenor_years"] for p in c["fitted"]]
    y = rd.engine.curves.yields(rd.engine.v_ord, np.array(t))
    assert [p["yield"] for p in c["fitted"]] == pytest.approx(list(y))
    assert c["points"]
    early = service.curve(rd, c["available_dates"][0])
    assert early["curve_date"] == c["available_dates"][0]
    with pytest.raises(ValueError):
        service.curve(rd, "2999-01-01")
    with pytest.raises(ValueError):
        service.curve(rd, "1990-01-01")


def test_validation_summary_and_headline(rd, store, done_run):
    v = service.validation_summary(rd.rejects)
    assert v["n_rejects"] == len(rd.rejects) == sum(v["by_file"].values()) == sum(v["by_reason"].values())
    assert len(v["rejects"]) == min(200, len(rd.rejects))
    h = service.headline(rd.summary)
    assert {x["model"] for x in h} == {"A", "C"} and all(x["bucket"] == "ALL" for x in h)
    assert all(not (isinstance(x["mae"], float) and math.isnan(x["mae"])) for x in h)
    assert all([lv["level"] for lv in x["levels"]] == list(rd.engine.config.levels) for x in h)
    # the run-detail path reads outputs/ without an engine and must give the same answer
    art = store.artifacts(done_run)
    assert service.validation_summary(art.rejects) == v and service.headline(art.summary) == h


def test_metric_tables_are_long_form_and_dated(rd):
    from illiquid.features.common import bday_number
    from illiquid.util.dates import to_ordinal
    m = service.metrics(rd)
    levels = list(rd.engine.config.levels)
    t = {lv: str(int(round(lv * 100))) for lv in levels}
    for row, wide in zip(m["summary"], rd.summary.to_dict(orient="records")):
        assert [x["level"] for x in row["levels"]] == levels
        for x in row["levels"]:
            assert x["cov"] == pytest.approx(wide[f"cov_{t[x['level']]}"])
            assert x["width"] == pytest.approx(wide[f"width_{t[x['level']]}"])
    for row in m["truth"]:
        assert [x["level"] for x in row["levels"]] == levels and "mae_truth" in row
    assert {"model", "nominal", "empirical", "n"} == set(m["calibration"][0])
    roll = m["rolling"]
    assert len(roll) == len(rd.rolling) and "bd" not in roll[0]
    ords = to_ordinal([r["date"] for r in roll])
    assert list(bday_number(ords)) == list(rd.rolling["bd"])  # dates map back to the same business days
    assert all(pd.Timestamp(r["date"]).weekday() < 5 for r in roll)


def test_band_history_converts_spreads_with_the_bond_maths(rd):
    from datetime import date as _date
    from illiquid.data.validation import bonds_from_frame
    from illiquid.domain.pricing import price_from_yield
    bid = _traded_bond(rd)
    hist = service.bond_detail(rd, bid)["band_history"]
    assert hist
    for b in hist:
        assert b["price_lo"] <= b["point_price"] <= b["price_hi"]  # prices fall as spreads rise
        assert b["ytm_lo"] <= b["point_ytm"] <= b["ytm_hi"]
        assert b["point_ytm"] == pytest.approx(b["gsec_yield"] + b["point_spread_bp"] / 1e4)
    bond = bonds_from_frame(rd.engine.inputs.bonds[rd.engine.inputs.bonds["bond_id"] == bid])[bid]
    for b in (hist[0], hist[len(hist) // 2], hist[-1]):
        d = _date.fromisoformat(b["date"])
        tau = (bond.maturity_date.toordinal() - d.toordinal()) / 365.0
        g = float(rd.engine.curves.yields(d.toordinal(), tau)[0])
        assert b["gsec_yield"] == pytest.approx(g)
        for spread, ytm, price in (("point_spread_bp", "point_ytm", "point_price"),
                                   ("spread_lo", "ytm_lo", "price_hi"), ("spread_hi", "ytm_hi", "price_lo"),
                                   ("observed_spread_bp", "observed_ytm", "observed_price")):
            y = g + b[spread] / 1e4
            assert b[ytm] == pytest.approx(y)
            assert b[price] == pytest.approx(price_from_yield(bond, d, y).clean, abs=1e-9)


def test_last_trade_date_comes_from_clean_observations(rd):
    from datetime import date as _date
    obs = rd.engine.labels.obs.groupby("bond_id")["ord"].max()
    for x in service.blotter(rd, page_size=1000)["items"]:
        exp = _date.fromordinal(int(obs[x["bond_id"]])).isoformat() if x["bond_id"] in obs.index else None
        assert x["last_trade_date"] == exp


def test_price_echo_is_typed(rd):
    b = rd.engine.inputs.bonds.iloc[0]
    sheet = {"bond_id": "WHATIF_2", "issuer_id": b["issuer_id"], "sector": b["sector"], "rating": b["rating"],
             "seniority": b["seniority"], "issue_date": "2023-01-02", "maturity_date": "2029-06-29",
             "coupon_rate": 0.08, "coupon_freq": 4, "day_count": "ACT/365F", "face_value": 100.0, "issue_size_cr": 500.0}
    ts = service.price_term_sheet(rd, sheet)["term_sheet"]
    assert ts["coupon_freq"] == 4 and ts["coupon_rate"] == 0.08 and ts["face_value"] == 100.0
