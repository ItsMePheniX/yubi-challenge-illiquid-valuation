import pandas as pd
import pytest

from illiquid.data.loaders import load_inputs
from illiquid.data.schemas import BondRecord, SchemaError
from illiquid.data.validation import bonds_from_frame, validate_inputs

GOOD_BOND = dict(
    bond_id="B1", issuer_id="I1", sector="NBFC", rating="AA", seniority="secured",
    issue_date="2024-01-15", maturity_date="2029-01-15", coupon_rate="0.08", coupon_freq="2",
    day_count="ACT/ACT", face_value="100", issue_size_cr="500",
)


def _bonds(*overrides):
    return pd.DataFrame([{**GOOD_BOND, **o} for o in overrides])


def _trades(rows):
    base = dict(trade_id="T1", bond_id="B1", trade_date="2024-06-03", clean_price="99.5", yield_="", quantity_cr="5")
    out = []
    for r in rows:
        row = {**base, **r}
        row["yield"] = row.pop("yield_")
        out.append(row)
    return pd.DataFrame(out)


def _curve():
    return pd.DataFrame([{"date": "2024-06-03", "tenor_years": "5", "yield": "0.07"}])


def _reasons(v, file):
    r = v.rejects[v.rejects["file"] == file]
    return dict(zip(r["record_id"], r["reason"]))


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"maturity_date": "2023-01-01"}, "MATURITY_BEFORE_ISSUE"),
        ({"rating": "ZZZ"}, "UNKNOWN_RATING"),
        ({"day_count": "ACT/999"}, "UNKNOWN_DAY_COUNT"),
        ({"coupon_freq": "3"}, "BAD_FREQUENCY"),
        ({"coupon_rate": "0.5"}, "COUPON_OUT_OF_RANGE"),
        ({"face_value": "0"}, "NON_POSITIVE_FACE"),
        ({"issue_size_cr": "-1"}, "NON_POSITIVE_SIZE"),
        ({"seniority": "junior"}, "UNKNOWN_SENIORITY"),
        ({"issue_date": "not-a-date"}, "BAD_DATE"),
        ({"coupon_rate": "abc"}, "BAD_NUMBER"),
        ({"sector": ""}, "MISSING_FIELD:sector"),
    ],
)
def test_bad_bond_rows_rejected_with_reason(override, reason):
    v = validate_inputs(_bonds({"bond_id": "OK"}, {"bond_id": "BAD", **override}), _trades([]), _curve())
    assert v.bonds["bond_id"].tolist() == ["OK"]
    assert _reasons(v, "bonds") == {"BAD": reason}


def test_rating_normalisation_and_aliases():
    v = validate_inputs(_bonds({"rating": " aa- ", "day_count": "act/365"}), _trades([]), _curve())
    row = v.bonds.iloc[0]
    assert row["rating"] == "AA-" and row["rating_ord"] == 3 and row["day_count"] == "ACT/365F"


def test_duplicate_bond_keeps_first():
    v = validate_inputs(_bonds({}, {"coupon_rate": "0.09"}), _trades([]), _curve())
    assert len(v.bonds) == 1 and v.bonds.iloc[0]["coupon_rate"] == 0.08
    assert _reasons(v, "bonds") == {"B1": "DUPLICATE_ID"}


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"trade_id": "X", "bond_id": "NOPE"}, "UNKNOWN_BOND"),
        ({"trade_id": "X", "trade_date": "2030-01-01"}, "TRADE_OUTSIDE_LIFE"),
        ({"trade_id": "X", "trade_date": "2024-01-14"}, "TRADE_OUTSIDE_LIFE"),
        ({"trade_id": "X", "yield_": "0.08"}, "PRICE_AND_YIELD_BOTH"),
        ({"trade_id": "X", "clean_price": ""}, "PRICE_AND_YIELD_MISSING"),
        ({"trade_id": "X", "clean_price": "-1"}, "NON_POSITIVE_PRICE"),
        ({"trade_id": "X", "quantity_cr": "0"}, "NON_POSITIVE_QUANTITY"),
        ({"trade_id": "X", "clean_price": "", "yield_": "0.9"}, "YIELD_OUT_OF_RANGE"),
        ({"trade_id": "X", "clean_price": "abc"}, "BAD_NUMBER"),
    ],
)
def test_bad_trade_rows_rejected(row, reason):
    v = validate_inputs(_bonds({}), _trades([{"trade_id": "OK"}, row]), _curve())
    assert v.trades["trade_id"].tolist() == ["OK"]
    assert _reasons(v, "trades") == {"X": reason}


def test_yield_quoted_trade_kept():
    v = validate_inputs(_bonds({}), _trades([{"clean_price": "", "yield_": "0.081"}]), _curve())
    t = v.trades.iloc[0]
    assert pd.isna(t["clean_price"]) and t["yield"] == pytest.approx(0.081)


def test_duplicate_trade_id_rejected():
    v = validate_inputs(_bonds({}), _trades([{}, {"clean_price": "99.9"}]), _curve())
    assert len(v.trades) == 1 and _reasons(v, "trades") == {"T1": "DUPLICATE_ID"}


def test_curve_rules():
    curve = pd.DataFrame([
        {"date": "2024-06-03", "tenor_years": "5", "yield": "0.07"},
        {"date": "2024-06-03", "tenor_years": "0", "yield": "0.07"},
        {"date": "2024-06-03", "tenor_years": "10", "yield": "0.9"},
    ])
    v = validate_inputs(_bonds({}), _trades([]), curve)
    assert len(v.curve) == 1
    assert sorted(v.rejects[v.rejects.file == "curve"]["reason"]) == ["CURVE_YIELD_OUT_OF_RANGE", "NON_POSITIVE_TENOR"]


def test_missing_columns_raise_schema_error():
    with pytest.raises(SchemaError, match="issuer_id"):
        validate_inputs(_bonds({}).drop(columns=["issuer_id"]), _trades([]), _curve())
    with pytest.raises(SchemaError, match="clean_price"):
        validate_inputs(_bonds({}), _trades([{}]).drop(columns=["clean_price", "yield"]), _curve())


def test_row_order_does_not_matter():
    a = validate_inputs(_bonds({"bond_id": "B1"}, {"bond_id": "B2"}), _trades([{"trade_id": "T1"}, {"trade_id": "T2", "bond_id": "B2"}]), _curve())
    b = validate_inputs(_bonds({"bond_id": "B2"}, {"bond_id": "B1"}), _trades([{"trade_id": "T2", "bond_id": "B2"}, {"trade_id": "T1"}]), _curve())
    pd.testing.assert_frame_equal(a.bonds, b.bonds)
    pd.testing.assert_frame_equal(a.trades, b.trades)


def test_bonds_from_frame_and_bond_record():
    v = validate_inputs(_bonds({}), _trades([]), _curve())
    bond = bonds_from_frame(v.bonds)["B1"]
    assert bond.coupon_freq == 2 and bond.rating == "AA"
    rec = BondRecord(**{**GOOD_BOND, "coupon_rate": 0.08, "coupon_freq": 2, "face_value": 100, "issue_size_cr": 500})
    assert rec.to_bond() == bond


def test_load_inputs_from_csv(tmp_path):
    _bonds({}).to_csv(tmp_path / "bonds.csv", index=False)
    _trades([{}]).to_csv(tmp_path / "trades.csv", index=False)
    _curve().to_csv(tmp_path / "gsec_curve.csv", index=False)
    v = load_inputs(tmp_path)
    assert len(v.bonds) == 1 and len(v.trades) == 1 and len(v.curve) == 1 and v.rejects.empty


def test_load_inputs_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="bonds"):
        load_inputs(tmp_path)


@pytest.mark.parametrize("bad", ["inf", "-inf", "Infinity", float("inf"), float("-inf")])
@pytest.mark.parametrize("col", ["coupon_rate", "coupon_freq", "face_value", "issue_size_cr"])
def test_inf_bond_numbers_rejected(col, bad):
    v = validate_inputs(_bonds({col: bad}), _trades([]), _curve())
    assert len(v.bonds) == 0
    assert list(v.rejects["reason"]) == ["BAD_NUMBER"]


@pytest.mark.parametrize("bad", ["inf", "-inf", float("inf"), float("-inf")])
@pytest.mark.parametrize("col", ["clean_price", "yield_", "quantity_cr"])
def test_inf_trade_numbers_rejected(col, bad):
    row = {col: bad}
    if col == "yield_":
        row["clean_price"] = ""
    if col == "clean_price":
        row["yield_"] = ""
    v = validate_inputs(_bonds({}), _trades([row]), _curve())
    assert len(v.trades) == 0
    assert list(v.rejects["reason"]) == ["BAD_NUMBER"]


@pytest.mark.parametrize("bad", ["inf", "-inf", float("inf"), float("-inf")])
@pytest.mark.parametrize("col", ["tenor_years", "yield"])
def test_inf_curve_numbers_rejected(col, bad):
    curve = _curve()
    curve[col] = curve[col].astype(object)
    curve.loc[0, col] = bad
    v = validate_inputs(_bonds({}), _trades([]), curve)
    assert len(v.curve) == 0
    assert list(v.rejects["reason"]) == ["BAD_NUMBER"]


def test_validated_dates_are_datetime64_ns():
    v = validate_inputs(_bonds({}), _trades([{}]), _curve())
    empty = validate_inputs(_bonds({}), pd.DataFrame(), _curve())
    for frame, col in ((v.bonds, "issue_date"), (v.bonds, "maturity_date"), (v.trades, "trade_date"), (v.curve, "date"),
                       (empty.trades, "trade_date")):
        assert str(frame[col].dtype) == "datetime64[ns]", (col, frame[col].dtype)
    bad = validate_inputs(_bonds({"issue_date": "x"}), _trades([]), _curve())
    assert str(bad.bonds["issue_date"].dtype) == "datetime64[ns]"
