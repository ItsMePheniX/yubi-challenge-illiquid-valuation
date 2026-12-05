import numpy as np
import pandas as pd
import pytest

from illiquid.data.loaders import read_table
from illiquid.data.schemas import BOND_COLUMNS
from illiquid.data.validation import validate_bonds_frame, validate_inputs
from illiquid.engine.config import EngineConfig
from illiquid.engine.valuation import ValuationEngine, default_valuation_date

CFG = EngineConfig(grid_max_configs=1, num_threads=2)


@pytest.fixture(scope="module")
def engine_with_hyp(small_market_dir):
    bonds, trades, curve = (read_table(small_market_dir / f) for f in ("bonds.csv", "trades.csv", "gsec_curve.csv"))
    template = bonds.iloc[0].to_dict()
    hyp = dict(template, bond_id="HYP_A", issue_date="2023-01-02", maturity_date="2029-06-29",
               coupon_rate="0.08", coupon_freq="2", issue_size_cr="500")
    inputs = validate_inputs(pd.concat([bonds, pd.DataFrame([hyp])], ignore_index=True), trades, curve)
    eng = ValuationEngine(inputs, CFG).fit(default_valuation_date(inputs))
    return eng, hyp


def test_adhoc_term_sheet_values_exactly_like_the_same_untraded_bond_in_the_master(engine_with_hyp):
    eng, hyp = engine_with_hyp
    sheet = pd.DataFrame([dict(hyp, bond_id="HYP_B")])
    for model in ("A", "C"):
        ref = eng.value(bond_ids=["HYP_A"], model=model).drop(columns=["bond_id"]).reset_index(drop=True)
        got = eng.value_adhoc(sheet, model=model)
        assert list(got["bond_id"]) == ["HYP_B"]
        pd.testing.assert_frame_equal(got.drop(columns=["bond_id"]).reset_index(drop=True), ref, check_exact=True)


def test_adhoc_accepts_numbers_unseen_issuers_and_sectors(engine_with_hyp):
    eng, hyp = engine_with_hyp
    rows = [dict(hyp, bond_id="NEW_1", issuer_id="NEVER_SEEN", sector="NEW_SECTOR", coupon_rate=0.07, coupon_freq=4),
            dict(hyp, bond_id="NEW_2", rating="AAA")]
    out = eng.value_adhoc(pd.DataFrame(rows), model="A")
    assert list(out["bond_id"]) == ["NEW_1", "NEW_2"]
    num = out.select_dtypes("number").drop(columns=["days_since_trade"])
    assert np.isfinite(num.to_numpy()).all()
    assert out.loc[0, "anchor_source"] in ("peer", "rating")  # no issuer history -> level anchor


def test_adhoc_rejects_bad_clashing_and_non_live_term_sheets(engine_with_hyp):
    eng, hyp = engine_with_hyp
    with pytest.raises(ValueError, match="UNKNOWN_RATING"):
        eng.value_adhoc(pd.DataFrame([dict(hyp, bond_id="X1", rating="ZZZ")]))
    with pytest.raises(ValueError, match="already in the bond master"):
        eng.value_adhoc(pd.DataFrame([dict(hyp, bond_id="HYP_A")]))
    with pytest.raises(ValueError, match="issue_date"):
        eng.value_adhoc(pd.DataFrame([dict(hyp, bond_id="X2", maturity_date="2020-01-01", issue_date="2019-01-01")]))


def test_validate_bonds_frame_and_curve_date_used(engine_with_hyp):
    eng, hyp = engine_with_hyp
    ok, rej = validate_bonds_frame(pd.DataFrame([{k: hyp[k] for k in BOND_COLUMNS}]))
    assert len(ok) == 1 and rej.empty
    used = eng.curves.date_used(eng.v_ord)
    assert used <= eng.v_ord and used == eng.curves.dates_ord[-1]
    with pytest.raises(KeyError):
        eng.curves.date_used(int(eng.curves.dates_ord[0]) - 1)
