"""What these tests prove: a cell of a policy or asset file that cannot be right is refused, with its column, its row and what is in it;
one that can be right is read however it is written; and paid-up and ended policies are taken as what they are, in every product."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetSchema, coerce_assets
from amw.assumptions import build_basis
from amw.core import ModelPointSchema, coerce_model_points, duration_grid
from amw.core.limits import AMOUNT
from amw.core.table_files import read_dates, read_numbers
from amw.projection import CIProduct, LTCProduct, MygaProduct, ProjectionEngine, PrtProduct, WholeLifeProduct
from amw.runner.bscr_liability import LiabilityBlock, project_flows

POLICY = {"product": "ltc", "issue_age": 60, "gender": "Female", "issue_date": "2017-07-01", "valuation_date": "2026-12-31", "count": 10.0,
          "annual_premium": 2400.0, "benefit_monthly": 4500.0, "elimination_period_months": 3, "benefit_period_months": 36.0}
BOND = {"asset_class": "bond", "rating": "A", "par": 100.0, "coupon_rate": 0.05, "maturity_months": 60}


def _policies(*changes: dict) -> pd.DataFrame:
    return pd.DataFrame([{"model_point_id": f"p{i}", **POLICY, **change} for i, change in enumerate(changes)])


def _assets(*changes: dict) -> pd.DataFrame:
    return pd.DataFrame([{"asset_id": f"a{i}", **BOND, **change} for i, change in enumerate(changes)])


@pytest.mark.parametrize("cell, says", [
    ({"annual_premium": "2,400"}, "`annual_premium` must be an amount .* Row p1 has '2,400'"),
    ({"benefit_monthly": -4500.0}, "`benefit_monthly` must be an amount"),
    ({"count": "ten"}, "`count` must be an amount"),
    ({"issue_age": 600}, "`issue_age` must be an age in whole years. Row p1 has 600"),
    ({"issue_age": 55.5}, "`issue_age` must be an age in whole years. Row p1 has 55.5"),
    ({"inflation_rider": 3.0}, "`inflation_rider` must be a rate as a fraction, such as 0.045 for 4.5%"),
    ({"inflation_rider": "3%"}, "`inflation_rider` must be a rate as a fraction"),
    ({"elimination_period_months": 90}, "`elimination_period_months` must be a whole number of months, such as 3 for 90 days"),
    ({"premium_mode": 0}, "`premium_mode` must be 1, 2, 4 or 12"),
    ({"tax_qualified": "maybe"}, "`tax_qualified` must be 1 for yes or 0 for no"),
    ({"survivor_percentage": 50}, "`survivor_percentage` must be a share between 0 and 1"),
    ({"issue_date": 42917}, "`issue_date` must be a date such as 2017-07-01, or 7/1/2017 with the month first. Row p1 has 42917"),
    ({"issue_date": "31/12/2016"}, "`issue_date` must be a date"),
    ({"date_of_birth": "unknown"}, "`date_of_birth` must be a date"),
    ({"status": "disabled"}, "`status` must be one of active, claim, lapsed, dead, paid_up. Row p1 has 'disabled'"),
    ({"valuation_method": "crvm"}, "`valuation_method` must be one of"),
])
def test_a_policy_cell_that_cannot_be_right_is_refused(cell, says):
    with pytest.raises(ValueError, match=says):
        coerce_model_points(_policies({}, cell, {}))


@pytest.mark.parametrize("cell, says", [
    ({"par": None}, "`par` must be an amount .* Row a1 has a blank"),
    ({"par": -100.0}, "`par` must be an amount"),
    ({"coupon_rate": 5.0}, "`coupon_rate` must be a rate as a fraction, such as 0.045 for 4.5%. Row a1 has 5.0"),
    ({"coupon_rate": "5%"}, "`coupon_rate` must be a rate"),
    ({"spread_adjustment": 20}, "`spread_adjustment` must be a spread as a fraction, such as 0.002 for 20 basis points"),
    ({"book_value": "n/a"}, "`book_value` must be an amount"),
    ({"book_value": 98.5, "par": 1e6}, "`book_value` must be in dollars, and from 1% to 500% of `par`. Row a1 has 98.5"),
    ({"book_value": 1e4}, "`book_value` must be in dollars, and from 1% to 500% of `par`"),
    ({"months_to_next_coupon": 61}, "`months_to_next_coupon` must be no later than `maturity_months`. Row a1 has 61"),
    ({"maturity_months": 57.5}, "`maturity_months` must be a whole number of months, 1,200 at most. Row a1 has 57.5"),
    ({"maturity_months": 0}, "`maturity_months` must be more than 0"),
    ({"maturity_months": 20310630}, "`maturity_months` must be a whole number of months"),
    ({"coupon_interval_months": 0}, "`coupon_interval_months` must be the months from one coupon to the next"),
    ({"call_type": "fixed", "first_call_months": 24, "call_price": 102.0}, "`call_price` must be a price for \\$1 of par"),
    ({"asset_class": "mortgage_loan", "rating": None, "ltv": 65}, "`ltv` must be a loan to value as a fraction"),
    ({"asset_class": "mbs", "rating": None, "prepay_cpr": 1.0}, "`prepay_cpr` must be less than 1"),
    ({"sellable": "maybe"}, "`sellable` must be true or false. Row a1 has 'maybe'"),
    ({"naic_designation": "2"}, "`naic_designation` must be one of 1.a, .* exempt. Row a1 has '2'"),
    ({"sba_category": "junk"}, "`sba_category` must be one of acceptable"),
])
def test_an_asset_cell_that_cannot_be_right_is_refused(cell, says):
    with pytest.raises(ValueError, match=says):
        coerce_assets(_assets({}, cell, {}))


def test_the_message_names_the_first_row_and_counts_the_rest():
    with pytest.raises(ValueError, match="Row p1 has -1.0; 2 rows are wrong in all."):
        coerce_model_points(_policies({}, {"count": -1.0}, {}, {"count": -5.0}))


def test_numbers_are_read_however_they_are_written():
    table = pd.DataFrame({"id": list("abcd"), "x": ["1", " 2.5 ", "", None], "y": [1, 2, 3, 4]})
    found = read_numbers(table, {"x": AMOUNT, "y": AMOUNT, "z": AMOUNT}, "id")
    np.testing.assert_array_equal(found["x"], [1.0, 2.5, np.nan, np.nan])
    assert list(found) == ["id", "x", "y"] and found["y"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("cells", [
    ["2017-07-01", "20170701", "7/1/2017", "2017-07-01 00:00:00", None], [20170701, 20170701.0, "07/01/2017 0:00", dt.date(2017, 7, 1), ""],
    [pd.Timestamp("2017-07-01")] * 4 + [pd.NaT],
])
def test_dates_are_read_however_they_are_written(cells):
    found = read_dates(pd.DataFrame({"id": range(5), "when": cells}), ["when"], "id")["when"]
    assert (found[:4] == pd.Timestamp("2017-07-01")).all() and pd.isna(found[4])


def test_a_blank_takes_the_default_in_every_column_that_has_one():
    policies = _policies({}).assign(**{c: None for c in {**ModelPointSchema.NUMBERS, **ModelPointSchema.WORDS} if c not in POLICY},
                                    **{c: "" for c in ModelPointSchema.DATES if c not in POLICY})
    assert len(coerce_model_points(policies)) == 1
    needed = ("par", "maturity_months", "asset_class")
    assets = _assets({}).assign(**{c: None for c in {**AssetSchema.NUMBERS, **AssetSchema.WORDS} if c not in needed})
    held = coerce_assets(assets).iloc[0]
    assert (held["coupon_interval_months"], held["call_price"], held["book_value"], held["coupon_rate"]) == (6, 1.0, 100.0, 0.0)


def test_every_column_a_product_reads_says_what_it_can_hold():
    """Those left are labels: a rate table or the product refuses one it does not have."""
    labels = {"gender", "joint_gender", "smoker_status", "underwriting_class", "renewal", "valuation_plan_type", "member_status", "collar"}
    checked = {*ModelPointSchema.NUMBERS, *ModelPointSchema.DATES, *ModelPointSchema.WORDS}
    for product in (LTCProduct, CIProduct, WholeLifeProduct, MygaProduct, PrtProduct):
        assert set(product.policy_columns) - checked - labels == set(), product.name


def test_an_issue_age_is_needed_where_it_is_used():
    """A pension may give a date of birth instead, so the file is read without one."""
    points = coerce_model_points(_policies({}, {"issue_age": None}))
    with pytest.raises(ValueError, match="`issue_age` must be an age in whole years. Row p1 has a blank"):
        duration_grid(points, 1)


def test_a_paid_up_care_policy_pays_nothing_more_and_its_reserve_counts_no_premium():
    basis = build_basis("best_estimate")
    paid_up, ended, paying = ProjectionEngine(horizon_months=24).project(
        _policies({"status": "Paid_up"}, {"premium_paying_years": 9}, {}), basis).frame.groupby("model_point_id", sort=True)
    paid_up, ended, paying = paid_up[1], ended[1], paying[1]
    assert paid_up["premium"].sum() == 0.0 and paying["premium"].sum() > 0.0
    for column in ("inforce_active", "benefit", "active_life_reserve", "disabled_life_reserve"):
        np.testing.assert_allclose(paid_up[column], ended[column], rtol=1e-12)
    assert paid_up["active_life_reserve"].iloc[0] > 1.1 * paying["active_life_reserve"].iloc[0]


def test_a_block_holds_only_the_policies_in_force():
    """So that Bermuda capital, which is worked out by policy, lines up with the projection."""
    basis, points = build_basis("best_estimate"), _policies({}, {"status": "lapsed"}, {"issue_age": 70}, {"status": "dead"})
    with pytest.warns(UserWarning, match=r"Left out 2 model points .*\(1 lapsed, 1 dead\)"):
        block = LiabilityBlock(points, basis, LTCProduct(), ProjectionEngine(horizon_months=36))
    assert block.model_points["model_point_id"].tolist() == ["p0", "p2"]
    alone = LiabilityBlock(points.iloc[[0, 2]], basis, LTCProduct(), ProjectionEngine(horizon_months=36))
    np.testing.assert_allclose(project_flows(block).outgo, project_flows(alone).outgo)
