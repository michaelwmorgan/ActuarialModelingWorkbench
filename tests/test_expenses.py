"""
What these tests prove: each part of a policy expense (`PolicyExpense`, Steps 5 and P9) is
charged on what it says it is — dollars on every policy in force, grown from the year they are
quoted in; shares on premiums, claims paid, account values and future payments — and comes out
of the net cash flow once; a gross premium reserve counts all of them and a statutory reserve
none; and the shipped assumption sets bring the expenses their notes describe on the best
estimate basis and none on the statutory one.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import build_basis
from amw.core import MarketRates, PolicyExpense, ValuationMethod, read_valuation_run
from amw.projection import CIProduct, LTCProduct, MygaProduct, PrtProduct, ProjectionEngine, WholeLifeProduct

MONTHS = 60
VALUED = "2026-12-31"


def care_points(**more):
    row = {"model_point_id": "a", "product": "ltc", "issue_age": 66, "gender": "Female", "underwriting_class": "standard",
           "duration_months": 30, "annual_premium": 2_400.0, "benefit_monthly": 5_000.0, "elimination_period_months": 3,
           "benefit_period_months": 36, "count": 100.0, "valuation_date": VALUED, **more}
    return pd.DataFrame([row, {**row, "model_point_id": "b", "gender": "Male", "premium_mode": 4}])


def sample(name, rows=12):
    return read_valuation_run(f"examples/{name}/{VALUED}").model_points.iloc[:rows].reset_index(drop=True)


def run(points, basis, product, expense, months=MONTHS):
    """The projection without expenses, and with `expense`."""
    engine = ProjectionEngine(horizon_months=months)
    return [engine.project(points, dataclasses.replace(basis, policy_expense=e), product=product).frame for e in (None, expense)]


def assert_net_cash_flow_falls_by(plain, charged, cost):
    np.testing.assert_allclose(plain["net_cash_flow"] - charged["net_cash_flow"], cost, atol=1e-6)


def test_long_term_care_is_charged_on_lives_premiums_and_claims():
    basis = build_basis("best_estimate")
    plain, charged = run(care_points(), basis, LTCProduct(),
                         PolicyExpense(120.0, inflation=0.03, share_of_premium=0.07, share_of_claims=0.05))
    years = charged["month"].to_numpy() // 12
    lives = charged["inforce_active"] + charged["inforce_claim"]                       # on claim or not
    np.testing.assert_allclose(charged["maint_expense"], lives * 10.0 * 1.03 ** years, rtol=1e-12)
    np.testing.assert_allclose(charged["commission"], 0.07 * charged["premium"], rtol=1e-12)
    np.testing.assert_allclose(charged["claim_expense"], 0.05 * charged["benefit"], rtol=1e-12)
    assert (charged[["maint_expense", "commission", "claim_expense"]].sum() > 0).all()
    assert_net_cash_flow_falls_by(plain, charged, charged["maint_expense"] + charged["commission"] + charged["claim_expense"])
    pd.testing.assert_series_equal(plain["total_reserve"], charged["total_reserve"])    # statutory: no expenses in it


def test_expenses_quoted_in_another_year_are_grown_to_the_valuation_year():
    basis = build_basis("best_estimate")
    quoted = run(care_points(), basis, LTCProduct(), PolicyExpense(75.0, inflation=0.025, base_year=2015))[1]
    today = run(care_points(), basis, LTCProduct(), PolicyExpense(75.0 * 1.025 ** 11, inflation=0.025))[1]
    np.testing.assert_allclose(quoted["maint_expense"], today["maint_expense"], rtol=1e-12)
    with pytest.raises(ValueError, match="valuation_date.*dollars of 2015"):
        run(care_points().drop(columns="valuation_date"), basis, LTCProduct(), PolicyExpense(75.0, base_year=2015))


def test_a_gross_premium_reserve_counts_every_expense():
    points = care_points()
    best = dataclasses.replace(build_basis("best_estimate", locked_statutory_reserves=False), tax_reserves=None, rbc_exposures=False)
    expense = PolicyExpense(120.0, share_of_premium=0.07, share_of_claims=0.05)
    assert best.valuation_method is ValuationMethod.GROSS_PREMIUM
    engine = ProjectionEngine()                                                         # to the last policy's maturity age
    plain, charged = (engine.project(points, dataclasses.replace(best, policy_expense=e)).frame for e in (None, expense))
    cost = (charged["maint_expense"] + charged["commission"] + charged["claim_expense"]).to_numpy().reshape(2, -1)
    worth = (cost * 1.05 ** (-np.arange(cost.shape[1]) / 12)).sum(axis=1)
    more = (charged["total_reserve"] - plain["total_reserve"]).to_numpy().reshape(2, -1)[:, 0]
    np.testing.assert_allclose(more, worth, rtol=1e-9)


def test_critical_illness_is_charged_the_same_way():
    points = care_points(product="ci", benefit_lump_sum=50_000.0)
    plain, charged = run(points, build_basis("best_estimate"), CIProduct(), PolicyExpense(60.0, share_of_premium=0.1, share_of_claims=0.02))
    np.testing.assert_allclose(charged["maint_expense"], charged["inforce_active"] * 5.0 * 1.025 ** (charged["month"] // 12), rtol=1e-12)
    np.testing.assert_allclose(charged["claim_expense"], 0.02 * charged["benefit"], rtol=1e-12)
    assert_net_cash_flow_falls_by(plain, charged, charged["maint_expense"] + charged["commission"] + charged["claim_expense"])


def test_whole_life_pays_commission_on_its_premiums():
    plain, charged = run(sample("whole_life"), build_basis("best_estimate", assumption_set="life"), WholeLifeProduct(),
                         PolicyExpense(65.0, share_of_premium=0.05))
    np.testing.assert_allclose(charged["commission"], 0.05 * charged["premium"], rtol=1e-12)
    assert charged["commission"].sum() > 0
    assert_net_cash_flow_falls_by(plain, charged, charged["maint_expense"] + charged["commission"])
    pd.testing.assert_series_equal(plain["total_reserve"], charged["total_reserve"])


def test_a_deferred_annuity_is_charged_a_share_of_its_account_value():
    basis = dataclasses.replace(build_basis("best_estimate", assumption_set="annuity"), market=MarketRates.flat(0.045))
    plain, charged = run(sample("myga"), basis, MygaProduct(), PolicyExpense(75.0, base_year=2015, share_of_account_value=0.0007))
    by_hand = (charged["inforce_active"] * 75.0 * 1.025 ** (2026 - 2015 + charged["month"] // 12) + 0.0007 * charged["account_value"]) / 12
    np.testing.assert_allclose(charged["maint_expense"], by_hand, rtol=1e-12)
    assert_net_cash_flow_falls_by(plain, charged, charged["maint_expense"])


@pytest.mark.parametrize("assumption_set, expense", [
    ("illustrative", PolicyExpense(75.0, share_of_premium=0.07, share_of_claims=0.05)),
    ("life", PolicyExpense(65.0, share_of_premium=0.02)),
    ("annuity", PolicyExpense(75.0, base_year=2015, share_of_account_value=0.0007)),
    ("group_annuity", PolicyExpense(50.0, base_year=2015, share_of_future_benefits=0.0007)),
])
def test_the_shipped_sets_bring_best_estimate_expenses(assumption_set, expense):
    assert build_basis("best_estimate", assumption_set=assumption_set).policy_expense == expense
    assert build_basis("statutory", assumption_set=assumption_set).policy_expense is None


def test_a_payout_annuity_has_no_premium_to_pay_commission_on():
    basis = build_basis("best_estimate", assumption_set="group_annuity")
    frame = ProjectionEngine(horizon_months=24).project(sample("prt", 6), basis, product=PrtProduct()).frame
    assert "commission" not in frame and (frame["maint_expense"] > 0).all()
