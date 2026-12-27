"""
What these tests prove: a run with nothing switched off is a best estimate of what the owner
is left with. `project_alm` on a projection from `build_basis("best_estimate")` pays income
tax, limits a negative IMR and works out risk-based capital, for every product, taking the
valuation date and last year's premium from the projection itself; those are the same numbers
as when each is asked for by name; and last year's premium and claims are what the policies in
force paid and the first year projected.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetProjectionEngine, flat_economic_scenario
from amw.assumptions import build_basis
from amw.core import MarketRates, read_valuation_run
from amw.projection import LTCProduct, MygaProduct, PrtProduct, ProjectionEngine, WholeLifeProduct
from amw.projection.engine.rbc_items import premium_in_prior_year
from amw.runner import ImrLimits, IncomeTax, RbcRules, project_alm
from amw.runner.rbc import liability_exposures

VALUED = "2026-12-31"
FLAT = flat_economic_scenario(rate=0.045, spread=0.012, annual_default_rate=0.001, recovery_rate=0.4, name="flat")
ASSETS = pd.DataFrame([
    {"asset_id": "a", "asset_class": "bond", "par": 8e5, "coupon_rate": 0.055, "maturity_months": 120, "rating": "A-", "issuer": "one"},
    {"asset_id": "b", "asset_class": "bond", "par": 5e5, "coupon_rate": 0.06, "maturity_months": 84, "rating": "Baa1", "issuer": "two"},
    {"asset_id": "cash", "asset_class": "cash", "par": 5e4}])


def care():
    row = {"model_point_id": "a", "product": "ltc", "issue_age": 66, "gender": "F", "underwriting_class": "standard",
           "duration_months": 30, "annual_premium": 2_400.0, "benefit_monthly": 5_000.0, "elimination_period_months": 3,
           "benefit_period_months": 36, "count": 100.0, "valuation_date": VALUED}
    return pd.DataFrame([row, {**row, "model_point_id": "b", "gender": "M", "status": "claim", "claim_duration_months": 9}])


def sample(name, rows=8):
    return read_valuation_run(f"examples/{name}/{VALUED}").model_points.iloc[:rows].reset_index(drop=True)


BLOCKS = {
    "long-term care": (care, "illustrative", LTCProduct()),
    "whole life": (lambda: sample("whole_life"), "life", WholeLifeProduct()),
    "deferred annuities": (lambda: sample("myga"), "annuity", MygaProduct()),
    "pensions": (lambda: sample("prt"), "group_annuity", PrtProduct()),
}


@pytest.mark.parametrize("name", list(BLOCKS))
def test_a_run_with_nothing_switched_off_is_after_tax_with_capital(name):
    points, assumption_set, product = BLOCKS[name]
    basis = dataclasses.replace(build_basis("best_estimate", assumption_set=assumption_set), market=MarketRates.flat(0.045))
    liability = ProjectionEngine().project(points(), basis, product=product)
    assert liability.meta["valuation_date"] == VALUED
    engine = AssetProjectionEngine(horizon_months=37)
    run = project_alm(liability, ASSETS, FLAT, asset_engine=engine, size_to_reserve=1.08)
    f = run.scenario("flat")
    assert {"net_income", "admitted_deferred_tax", "nonadmitted_imr", "tax_reserve"} <= set(f)
    assert run.tax_returns["tax_year"].tolist() == [2027, 2028, 2029] and run.tax_returns["current_tax"].abs().sum() > 0
    assert run.rbc.frame["year"].tolist() == [2026, 2027, 2028, 2029] and (run.rbc.frame["authorized_control_level"] > 0).all()
    assert run.assets["flat"].frame["investment_expense"].sum() > 0
    by_name = project_alm(liability, ASSETS, FLAT, asset_engine=engine, size_to_reserve=1.08, valuation_date=VALUED,
                          income_tax=IncomeTax(), imr_limits=ImrLimits(), rbc=RbcRules(prior_year_premium=liability.meta["premium_in_prior_year"]))
    pd.testing.assert_frame_equal(run.frame, by_name.frame)
    pd.testing.assert_frame_equal(run.rbc.frame, by_name.rbc.frame)


def test_last_years_premium_is_what_the_policies_in_force_paid():
    points = pd.DataFrame({
        "model_point_id": list("abcdef"), "product": "x", "issue_age": 50, "count": [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        #                    a full year, half a year, new today, paid up 3 months ago, sold 5 months ago, sold 13 months ago
        "duration_months": [40, 6, 0, 123, 5, 13], "annual_premium": [1_200.0, 1_200.0, 1_200.0, 1_200.0, 0.0, 0.0],
        "premium_paying_years": [np.nan, np.nan, np.nan, 10.0, np.nan, np.nan], "single_premium": [0.0, 0.0, 0.0, 0.0, 9_000.0, 7_000.0]})
    assert premium_in_prior_year(points) == pytest.approx(2 * 1_200 + 600 + 0 + 900 + 9_000 + 0)


def test_last_years_claims_are_the_first_years_projected_unless_given():
    liability = ProjectionEngine().project(care(), build_basis("best_estimate"), product=LTCProduct())
    f = liability.total_by_month()
    incurred = f["benefit"].iloc[:12].sum() + f["disabled_life_reserve"].iloc[12] - f["disabled_life_reserve"].iloc[0]
    at = np.array([0, 12])
    assert liability_exposures(liability, at, RbcRules())["ltc_claims"].tolist() == pytest.approx([incurred, incurred])
    assert liability_exposures(liability, at, RbcRules(prior_year_claims=5.0))["ltc_claims"].tolist() == pytest.approx([5.0, incurred])
