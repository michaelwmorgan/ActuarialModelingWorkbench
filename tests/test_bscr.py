"""
What these tests prove: the factor, correlation and shock tables read as printed; the charge on
each asset and the ten largest counterparties come out as worked by hand; a policy expense and a
lapse stress do to a projection what they say, at the annual rate and before VM-22's formula, and
change nothing when they are off; each insurance charge is the one the rules give for a policy
worked by hand; the expense charge equals projecting the block again with higher expenses; policy
values add up to the SBA best estimate; valuing the assets again with no shock gives the ALM
run's own value; the requirement of a run is the one a separate calculation from the BMA's
printed factors gives; blocks added together give the formula on their sum; working it out
changes nothing in the ALM run.

Back-trace: `docs/formula-map.md` Steps B1-B8.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw import ProjectionEngine, build_basis
from amw.assets import (
    AssetProjectionEngine,
    AssetShock,
    PurchaseTemplate,
    ReinvestmentStrategy,
    bma_sba_scenarios,
    flat_economic_scenario,
)
from amw.assets.bscr import BANK, GOVERNMENT, bscr_assets
from amw.assumptions.bscr import FULLY_PHASED_IN, bscr_factors, interest_rate_shocks, phase_in
from amw.core import AssumptionType, LapseStress, MarketRates, PolicyExpense, TaxReserveRules, read_valuation_run
from amw.projection import CIProduct, LTCProduct, MygaProduct, PrtProduct, WholeLifeProduct
from amw.projection.engine.terms import DynamicLapse
from amw.runner import (
    BscrRules,
    IncomeTax,
    LiabilityBlock,
    combine_bscr,
    project_alm,
    project_bscr,
    project_liability_scenarios,
    sba_best_estimate,
)
from amw.runner.bscr import _Revaluation, insurance_charges, risk_margin
from amw.runner.bscr_liability import (
    discount_factors,
    insurance_by_year,
    lapse_losses,
    mass_lapse_floors,
    outlook,
    policy_values,
    project_flows,
)

from run_options import BEFORE_TAX, NO_EXPENSES

FACTORS = bscr_factors(2026)
VALUATION = "2026-12-31"
FLAT = flat_economic_scenario(rate=0.045, spread=0.012, annual_default_rate=0.001, recovery_rate=0.4, name="flat",
                             ratings=("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D", "AGENCY", "CM1", "CM2", "CM3", "CM4", "CM5"))


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

def test_the_tables_read_as_printed():
    assert [FACTORS.factor("bond", str(r)) for r in range(9)] == [0.0, 0.004, 0.008, 0.015, 0.03, 0.08, 0.15, 0.263, 0.35]
    assert 2e9 * FACTORS.average("amount_at_risk", 2e9, "not_adjustable") == pytest.approx(1e9 * 0.00397 + 1e9 * 0.0018)
    np.testing.assert_array_equal(FACTORS.band("longevity", [40, 55, 56, 70, 71, 95], "in_payment"), [0.02, 0.02, 0.03, 0.04, 0.05, 0.06])
    np.testing.assert_array_equal(FACTORS.band("longevity", [55, 60, 65, 70, 75, 76], "deferred"), [0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    for group in ("correlation_basic", "correlation_market", "correlation_long_term", "correlation_long_term_stressed", "correlation_old"):
        names = sorted({part for item in FACTORS.items(group) for part in item.split("|")})
        matrix = FACTORS.correlation(group, names)
        np.testing.assert_array_equal(matrix, matrix.T)
        assert (np.linalg.eigvalsh(matrix) > 0).all()                               # no mix of risks has less than none
    with pytest.raises(ValueError, match="2024 to 2026"):
        bscr_factors(2027)
    with pytest.raises(KeyError, match="expected one of"):
        FACTORS.factor("bond", "9")


def test_the_new_formula_comes_in_by_2028_and_its_lapse_and_expense_charges_by_2033():
    assert [phase_in(y).new_formula for y in range(2024, 2030)] == [0.6, 0.7, 0.8, 0.9, 1.0, 1.0]
    assert [phase_in(y).lapse_and_expense for y in (2024, 2026, 2032, 2033, 2050)] == [0.1, 0.3, 0.9, 1.0, 1.0]
    assert BscrRules(fully_phased_in=True).weights(2026) == FULLY_PHASED_IN
    with pytest.raises(ValueError, match="start at year-end 2024"):
        phase_in(2023)


def test_the_dollar_shocks_are_the_bmas():
    """BMA consultation paper of March 2018, Table A.1."""
    shocks = interest_rate_shocks("USD")
    at = np.array([1, 2, 5, 10, 20, 30, 60, 100]) - 1
    np.testing.assert_allclose(shocks.up[at], [0, 0.0059, 0.0145, 0.0185, 0.0205, 0.0209, 0.0175, 0.0125])
    np.testing.assert_allclose(shocks.down[at], [-0.0005, -0.0051, -0.0117, -0.0159, -0.0184, -0.0190, -0.0154, -0.0113])
    with pytest.raises(ValueError, match="No interest rate shocks for 'EUR'"):
        interest_rate_shocks("EUR")


# ---------------------------------------------------------------------------
# Step B1: assets
# ---------------------------------------------------------------------------

def _bond(asset_id, par, rating="A", maturity=120, **more):
    return {"asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": 0.055, "maturity_months": maturity, "rating": rating, **more}


def _strategy():
    return ReinvestmentStrategy(name="one", templates=(PurchaseTemplate("a_5y", rating="A", maturity_months=60),))


def test_each_asset_is_charged_its_factor_and_the_ten_largest_names_twice():
    inventory = pd.DataFrame([
        _bond("ust", 50e6, "AAA", sector="government"), _bond("ust2", 9e6, "AA", sector="treasury"),
        _bond("one a", 6e6, "A", issuer="one"), _bond("one b", 5e6, "BBB", issuer="one"), _bond("ccc", 1e6, "CCC"), _bond("junk", 1e6, "D"),
        *(_bond(f"small {i}", 2e6 + i, "AA") for i in range(9)),
        {"asset_id": "agency", "asset_class": "mbs", "par": 4e6, "coupon_rate": 0.05, "wac": 0.055, "maturity_months": 348, "age_months": 12},
        {"asset_id": "clo", "asset_class": "clo", "par": 3e6, "coupon_rate": 0.06, "maturity_months": 96, "rating": "AAA"},
        {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 8e6, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM1"},
        {"asset_id": "cash", "asset_class": "cash", "par": 5e6}])
    result = AssetProjectionEngine(horizon_months=13).project(inventory, FLAT, _strategy())
    sides = bscr_assets(result, inventory, _strategy().templates, [0, 12], FACTORS)
    value = result.frame.set_index(["asset_id", "month"])["market_value"]
    factor = {"ust": 0.0, "ust2": 0.0, "one a": 0.015, "one b": 0.03, "ccc": 0.263, "junk": 0.35, "agency": 0.012, "clo": 0.005, "loan": 0.05,
              "cash": 0.003, **{f"small {i}": 0.008 for i in range(9)}}
    for row, month in enumerate((0, 12)):
        bought = value.xs(month, level="month").drop(list(factor)).sum()
        by_hand = sum(f * value[(a, month)] for a, f in factor.items()) + 0.015 * bought
        assert sides.charges["fixed_income"].iloc[row] == pytest.approx(by_hand, rel=1e-12)
        assert sides.charges["market_value"].iloc[row] == pytest.approx(value.xs(month, level="month").sum(), rel=1e-12)
        assert sides.charges["rate_exposed_value"].iloc[row] == pytest.approx(value.xs(month, level="month").sum() - value[("cash", month)],
                                                                              rel=1e-12)
    assert bought > 0                                                                 # and purchases are charged too
    names = sides.exposures[sides.exposures["month"] == 0].set_index("counterparty")
    assert names.loc["one", "value"] == pytest.approx(value[("one a", 0)] + value[("one b", 0)])
    assert names.loc[GOVERNMENT, "charge"] == 0.0 and names.loc[BANK, "charge"] == pytest.approx(0.003 * 5e6)
    assert not any(str(n).startswith("buy") for n in names.index) and len(names) == 17


def test_cash_flow_just_paid_in_is_not_an_asset_yet_and_the_bank_has_a_rating():
    inventory = pd.DataFrame([_bond("a", 10e6), {"asset_id": "cash", "asset_class": "cash", "par": 5e6}])
    result = AssetProjectionEngine(horizon_months=3).project(inventory, FLAT, _strategy())
    before, after = (bscr_assets(result, inventory, _strategy().templates, [0], FACTORS, paid_in=p, cash_rating="BBB").charges.iloc[0]
                     for p in (np.zeros(1), np.array([1e6])))
    assert before["market_value"] - after["market_value"] == pytest.approx(1e6)
    assert before["fixed_income"] - after["fixed_income"] == pytest.approx(0.005 * 1e6)
    with pytest.raises(ValueError, match="detail='asset'"):
        bscr_assets(AssetProjectionEngine(horizon_months=3).project(inventory, FLAT, _strategy(), detail="rating"), inventory,
                    _strategy().templates, [0], FACTORS)


# ---------------------------------------------------------------------------
# Policy expenses and lapse stresses in the projection
# ---------------------------------------------------------------------------

def _basis(assumptions, **more):
    return dataclasses.replace(build_basis("best_estimate", assumption_set=assumptions), **more)


def _points(name, rows=slice(0, 12)):
    return read_valuation_run(f"examples/{name}/{VALUATION}").model_points.iloc[rows].reset_index(drop=True)


def _market(rate=0.045):
    return MarketRates.flat(rate)


def _frame(points, basis, product, horizon=180):
    return ProjectionEngine(horizon_months=horizon).project(points, basis, product=product).frame


def _grid(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(frame["model_point_id"].nunique(), -1)


def _lapse_rate(frame, month):
    """The month's lapse rate: `decrement_lapsed` counts all lapses to date."""
    lapses, lives = np.diff(_grid(frame, "decrement_lapsed"), axis=1)[:, month], _grid(frame, "inforce_active")[:, month]
    return np.divide(lapses, lives, out=np.zeros(len(lives)), where=lives > 0)


@pytest.mark.parametrize("name, assumptions, product", [("whole_life", "life", WholeLifeProduct()), ("myga", "annuity", MygaProduct())])
def test_a_policy_expense_grows_each_year_and_leaves_the_statutory_reserve_alone(name, assumptions, product):
    points, basis = _points(name), _basis(assumptions, market=_market(), policy_expense=None)
    before = _frame(points, basis, product)
    after = _frame(points, dataclasses.replace(basis, policy_expense=PolicyExpense(60.0, inflation=0.03)), product)
    expense, lives = _grid(after, "maint_expense") - _grid(before, "maint_expense"), _grid(after, "inforce_active")
    np.testing.assert_allclose(expense, lives * 5.0 * 1.03 ** (np.arange(180) // 12), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(before["net_cash_flow"] - after["net_cash_flow"], expense.ravel(), atol=1e-7)
    np.testing.assert_array_equal(after["total_reserve"], before["total_reserve"])


def test_a_lapse_stress_scales_the_annual_rate_from_its_first_month():
    points, basis = _points("whole_life"), _basis("life")
    base = _frame(points, basis, WholeLifeProduct())
    for multiple in (1.4, 0.6):
        stressed = _frame(points, dataclasses.replace(basis, lapse_stress=LapseStress(multiple, from_month=24)), WholeLifeProduct())
        lives, own = _grid(base, "inforce_active"), _grid(stressed, "inforce_active")
        np.testing.assert_array_equal(own[:, :25], lives[:, :25])
        annual = 1.0 - (1.0 - _lapse_rate(base, 24)) ** 12
        np.testing.assert_allclose(_lapse_rate(stressed, 24), 1.0 - (1.0 - multiple * annual) ** (1.0 / 12.0), rtol=1e-8)
    same = _frame(points, dataclasses.replace(basis, lapse_stress=LapseStress()), WholeLifeProduct())
    np.testing.assert_array_equal(same["net_cash_flow"], base["net_cash_flow"])
    huge = _frame(points, dataclasses.replace(basis, lapse_stress=LapseStress(1e6)), WholeLifeProduct())
    assert _grid(huge, "inforce_active")[:, 1].max() == 0.0                                                  # never above 100%
    with pytest.raises(ValueError, match="cannot be negative"):
        LapseStress(-0.1)


def test_a_mass_lapse_takes_its_rate_over_twelve_months_and_then_ends():
    points = _points("whole_life").assign(mass_lapse_floor=0.10)
    basis = _basis("life")
    base = _frame(points, basis, WholeLifeProduct())
    mass = _frame(points, dataclasses.replace(basis, lapse_stress=LapseStress(mass_multiple=3.0, from_month=12)), WholeLifeProduct())
    annual = np.maximum(3.0 * (1.0 - (1.0 - _lapse_rate(base, 12)) ** 12), 0.10)
    np.testing.assert_allclose(_lapse_rate(mass, 12), 1.0 - (1.0 - annual) ** (1.0 / 12.0), rtol=1e-8)
    assert (annual == 0.10).any() and (annual > 0.10).any()                                                  # both sides of the floor
    np.testing.assert_allclose(_lapse_rate(mass, 30), _lapse_rate(base, 30), rtol=1e-8)


def test_an_annuitys_stress_is_put_in_before_its_dynamic_lapse_formula():
    """VM-22's formula adds a rate that depends on the market to the base rate, so 40% on the
    base rate moves the total by less than 40%, and withdrawals of part of the account move too."""
    points, basis = _points("myga"), _basis("annuity", market=_market(0.065))
    base = _frame(points, basis, MygaProduct())
    up = _frame(points, dataclasses.replace(basis, lapse_stress=LapseStress(1.4)), MygaProduct())
    rate = lambda f: 1.0 - (1.0 - _lapse_rate(f, 6)) ** 12
    there = (_grid(base, "inforce_active")[:, 6] > 0) & (rate(base) > 0)     # some can leave only when a guarantee ends
    ratio = rate(up)[there] / rate(base)[there]
    assert (ratio > 1.0).all() and ratio.min() < 1.35 and ratio.max() <= 1.4 + 1e-9
    share = lambda f: _grid(f, "partial_withdrawal")[:, 0] / _grid(f, "account_value")[:, 0]
    moved = share(up) > share(base) * (1.0 + 1e-9)
    assert moved.any() and (share(up) >= share(base) * (1.0 - 1e-12)).all()                                    # a required distribution stays
    scaled = _frame(points, basis.stressed("half", {AssumptionType.LAPSE: 1.4}), MygaProduct())
    assert not np.allclose(rate(scaled)[there], rate(up)[there])
    kept = dataclasses.replace(basis, lapse_stress=LapseStress(1.4), policy_expense=PolicyExpense(75.0)).stressed("s", {})
    assert kept.lapse_stress == LapseStress(1.4) and kept.policy_expense == PolicyExpense(75.0)


def test_a_mass_lapse_does_not_move_with_interest_rates():
    class Simple(MygaProduct):
        policy_terms = dataclasses.replace(MygaProduct.policy_terms, dynamic_lapse=DynamicLapse())
    for product in (MygaProduct(), Simple()):
        stress = LapseStress(mass_multiple=3.0, from_month=12)
        low, high = (_frame(_points("myga"), _basis("annuity", market=_market(r), lapse_stress=stress), product) for r in (0.03, 0.07))
        assert not np.allclose(_lapse_rate(low, 6), _lapse_rate(high, 6))
        both = (_grid(low, "inforce_active")[:, 14] > 0) & (_grid(high, "inforce_active")[:, 14] > 0)
        np.testing.assert_allclose(_lapse_rate(low, 14)[both], _lapse_rate(high, 14)[both], rtol=1e-9)
        assert both.sum() > 5


# ---------------------------------------------------------------------------
# Steps B2, B4 and B5: the liability
# ---------------------------------------------------------------------------

def _ahead(block, month=0, adjustable=False, guarantee=1.0, rates=None):
    flows = project_flows(block, rates)
    n = flows.outgo.shape[1] - month
    discount = discount_factors(FLAT, month, n, 0.01)
    return flows, discount, insurance_by_year(block, flows, month, discount, adjustable, guarantee, FACTORS)


def test_a_policys_value_is_its_later_cash_flows_discounted():
    block = LiabilityBlock(_points("whole_life"), _basis("life", policy_expense=PolicyExpense(60.0)), WholeLifeProduct(),
                           ProjectionEngine(horizon_months=240))
    flows = project_flows(block)
    values = policy_values(flows, 24, discount_factors(FLAT, 24, 216, 0.01))
    v = 1.055 ** (-1.0 / 12.0)
    for ahead in (0, 3):
        start = 24 + 12 * ahead
        by_hand = (flows.outgo[:, start:] * v ** np.arange(240 - start)).sum(axis=1)
        np.testing.assert_allclose(values[:, ahead], by_hand, rtol=1e-10)
    full = ProjectionEngine(horizon_months=240).project(block.model_points, block.basis, product=block.product).frame
    # leaving the reserves out moves no cash
    np.testing.assert_array_equal(-flows.outgo.ravel(), full["net_cash_flow"])


def test_the_outlook_at_the_valuation_date_is_the_sba_base_scenario():
    curve = dataclasses.replace(FLAT, tenor_months=np.array([12.0, 60.0, 360.0]), spot_rates=np.array([[0.04, 0.045, 0.05], [0.05, 0.055, 0.06]]))
    base = bma_sba_scenarios(curve)["base"]
    np.testing.assert_array_equal(outlook(curve, 0, len(base.spot_rates)).spot_rates, base.spot_rates)
    # months 0 to 2 as they were, then forwards from month 3's curve
    later = outlook(curve, 3, 100)
    np.testing.assert_allclose(later.spot_rates[:4], [[0.04, 0.045, 0.05], *[[0.05, 0.055, 0.06]] * 3])
    assert len(later.spot_rates) == 100 and later.spot(3 + 48, 12) > 0.055
    moved = outlook(curve, 3, 100, np.array([0.0, 0.02]), np.array([12.0, 120.0]))
    np.testing.assert_allclose(moved.spot(3, [12, 66, 120, 360]), curve.spot(3, [12, 66, 120, 360]) + [0.0, 0.01, 0.02, 0.02])
    np.testing.assert_allclose(moved.spot(1, [12, 60, 360]), [0.05, 0.055, 0.06])


def test_whole_life_is_charged_on_its_net_amount_at_risk():
    points = _points("whole_life")
    block = LiabilityBlock(points, _basis("life"), WholeLifeProduct(), ProjectionEngine(horizon_months=240))
    flows, discount, ahead = _ahead(block)
    held = np.maximum(policy_values(flows, 0, discount)[:, 2], 0.0)
    at_risk = np.maximum(points["face_amount"].to_numpy() * flows.lives[:, 24] - held, 0.0).sum()
    assert ahead["amount_at_risk_not_adjustable"].iloc[2] == pytest.approx(at_risk) and ahead["amount_at_risk_adjustable"].iloc[2] == 0.0
    padded = ahead.assign(lapse_up=0.0, lapse_down=0.0, mass_lapse=0.0, mass_lapse_netted=0.0)
    assert insurance_charges(padded, FACTORS)["mortality"].iloc[2] == pytest.approx(0.00397 * at_risk)
    assert ahead["other"].iloc[0] == pytest.approx(0.02 * max(policy_values(flows, 0, discount)[:, 0].sum(), 0.0))
    _, _, easier = _ahead(block, adjustable=True)
    assert insurance_charges(easier.assign(lapse_up=0.0, lapse_down=0.0, mass_lapse=0.0, mass_lapse_netted=0.0), FACTORS)["mortality"].iloc[2] == \
        pytest.approx(0.00199 * at_risk)


def test_which_blocks_move_with_interest_rates():
    engine = ProjectionEngine(horizon_months=12)
    pensions = _points("prt", slice(0, 300))
    assert LiabilityBlock(_points("myga"), _basis("annuity"), MygaProduct(), engine).rate_sensitive
    # members may take a lump sum
    assert LiabilityBlock(pensions, _basis("group_annuity"), PrtProduct(), engine).rate_sensitive
    assert not LiabilityBlock(pensions.assign(lump_sum_share=0.0), _basis("group_annuity"), PrtProduct(), engine).rate_sensitive
    assert not LiabilityBlock(_points("whole_life"), _basis("life"), WholeLifeProduct(), engine).rate_sensitive


def test_longevity_is_charged_by_the_youngest_life_and_the_age_payments_start():
    member = dict(product="prt", contract_number="G", contract_premium=1e6, issue_date="2026-06-30", valuation_date=VALUATION, gender="Male",
                  count=1.0,
                  benefit_monthly=1000.0, member_status="retired", benefit_start_date="2020-01-01", certain_period_years=0)
    points = pd.DataFrame([
        {**member, "model_point_id": "alone at 72", "date_of_birth": "1954-12-01", "issue_age": 71},
        {**member, "model_point_id": "joint, spouse 64", "date_of_birth": "1954-12-01", "issue_age": 71, "survivor_percentage": 0.5,
         "joint_gender": "Female", "joint_date_of_birth": "1962-12-01"},
        {**member, "model_point_id": "deferred at 50", "date_of_birth": "1976-12-01", "issue_age": 49, "member_status": "deferred",
         "benefit_start_date": None,
         "normal_retirement_age": 66, "earliest_retirement_age": 66, "unreduced_retirement_age": 66},
        {**member, "model_point_id": "certain only", "date_of_birth": "1954-12-01", "issue_age": 71, "member_status": "certain_only",
         "certain_period_years": 15},
    ])
    block = LiabilityBlock(points, _basis("group_annuity"), PrtProduct(), ProjectionEngine(horizon_months=900))
    flows, discount, ahead = _ahead(block)
    values = policy_values(flows, 0, discount)
    assert ahead["longevity"].iloc[0] == pytest.approx(values[:, 0] @ [0.05, 0.03, 0.05, 0.0])               # 72, 64, starts at 66, no life
    assert ahead["longevity"].iloc[9] == pytest.approx(values[:, 9] @ [0.06, 0.05, 0.05, 0.0])               # 81, 73, still waiting at 59
    assert ahead["longevity"].iloc[20] == pytest.approx(values[:, 20] @ [0.06, 0.06, 0.04, 0.0])             # 92, 84, in payment at 70
    assert ahead["other"].iloc[0] == pytest.approx(0.005 * values[:, 0].sum())


def test_long_term_care_and_critical_illness_are_charged_for_morbidity():
    base = dict(issue_age=60, gender="Female", duration_months=24, annual_premium=3000.0, count=1.0, issue_date="2024-12-31",
                valuation_date=VALUATION)
    care = pd.DataFrame([
        {**base, "model_point_id": "two years", "product": "ltc", "benefit_monthly": 4000.0, "benefit_period_months": 24,
         "elimination_period_months": 3},
        {**base, "model_point_id": "for life", "product": "ltc", "benefit_monthly": 4000.0, "benefit_period_months": np.nan,
         "elimination_period_months": 3}])
    block = LiabilityBlock(care, build_basis("best_estimate"), LTCProduct(), ProjectionEngine(horizon_months=480))
    flows, _, ahead = _ahead(block)
    premium, claims = flows.premium[:, 12:24].sum(axis=1), flows.claim_reserve[:, 12].sum()
    assert claims > 0 and ahead["morbidity"].iloc[1] == pytest.approx(0.07 * claims + premium @ [0.09, 0.12])
    assert ahead["best_estimate"].iloc[1] < claims                                      # premiums still to come: only the claims are charged
    assert ahead["other"].iloc[1] == pytest.approx(0.005 * claims)
    cheap = dataclasses.replace(block, model_points=care.assign(annual_premium=500.0))
    dear = _ahead(cheap)[2]
    assert dear["other"].iloc[1] == pytest.approx(0.02 * (dear["best_estimate"].iloc[1] - claims) + 0.005 * claims)
    for years, rates in ((3.0, [0.15, 0.20]), (5.0, [0.15, 0.20]), (10.0, [0.225, 0.30])):
        assert _ahead(block, guarantee=years)[2]["morbidity"].iloc[1] == pytest.approx(0.07 * claims + premium @ rates)
    illness = pd.DataFrame([{**base, "model_point_id": "ci", "product": "ci", "annual_premium": 900.0, "benefit_lump_sum": 50_000.0}])
    flows, discount, ahead = _ahead(LiabilityBlock(illness, build_basis("best_estimate"), CIProduct(), ProjectionEngine(horizon_months=480)))
    held = max(policy_values(flows, 0, discount)[0, 0], 0.0)
    padded = ahead.assign(lapse_up=0.0, lapse_down=0.0, mass_lapse=0.0, mass_lapse_netted=0.0)
    assert insurance_charges(padded, FACTORS)["morbidity"].iloc[0] == pytest.approx(0.01191 * (50_000.0 - held))


@pytest.mark.parametrize("month", [0, 24])
def test_the_expense_charge_equals_projecting_higher_expenses(month):
    points = _points("whole_life")
    engine = ProjectionEngine(horizon_months=360)
    block = LiabilityBlock(points, _basis("life", policy_expense=PolicyExpense(60.0, 0.025)), WholeLifeProduct(), engine)
    flows, discount, ahead = _ahead(block, month)
    if month == 0:
        again = project_flows(dataclasses.replace(block, basis=dataclasses.replace(block.basis, policy_expense=PolicyExpense(63.6, 0.035))))
        assert ahead["expense"].iloc[0] == pytest.approx(((again.outgo - flows.outgo) @ discount).sum(), rel=1e-9)
    years = np.arange(360 - month) // 12
    extra = flows.expense[month:] * (1.06 * (1.035 / 1.025) ** years - 1.0)
    assert ahead["expense"].iloc[0] == pytest.approx(extra @ discount, rel=1e-12)
    later = flows.expense[month + 36:] * (1.06 * (1.035 / 1.025) ** years[:-36] - 1.0)
    assert ahead["expense"].iloc[3] == pytest.approx(later @ discount[36:] / discount[36], rel=1e-12)


def test_mass_lapse_floors_and_what_gains_offset():
    points = _points("myga")
    block = LiabilityBlock(points, _basis("annuity", market=_market()), MygaProduct(), ProjectionEngine(horizon_months=120))
    flows = project_flows(block)
    credited = flows.credited_rate[:, 0]
    np.testing.assert_allclose(credited, points["credited_rate"], atol=1e-3)
    treasury = float(np.median(credited)) + 0.02
    floors = mass_lapse_floors(block, flows, 0, treasury, True, FACTORS)
    np.testing.assert_array_equal(floors, np.where(credited < treasury - 0.02, 0.20, 0.15))
    np.testing.assert_array_equal(mass_lapse_floors(block, flows, 0, 0.0, False, FACTORS), 0.30)              # sold to institutions
    own = dataclasses.replace(block, model_points=points.assign(mass_lapse_floor=[0.5] + [np.nan] * (len(points) - 1)))
    np.testing.assert_array_equal(mass_lapse_floors(own, flows, 0, 0.0, True, FACTORS), [0.5] + [0.15] * (len(points) - 1))
    losses = lapse_losses(np.array([100.0, 100.0]), {"up": np.array([90.0, 104.0]), "down": np.array([107.0, 95.0]), "mass": np.array([80.0, 110.0])})
    assert losses == {"lapse_up": 4.0, "lapse_down": 7.0, "mass_lapse": 10.0, "mass_lapse_netted": -10.0}
    row = pd.DataFrame([{**losses, **{c: 0.0 for c in ("amount_at_risk_adjustable", "amount_at_risk_not_adjustable", "illness_at_risk_adjustable",
                                                       "illness_at_risk_not_adjustable", "morbidity", "longevity", "other", "expense")}}])
    assert insurance_charges(row, FACTORS)["lapse"].iloc[0] == 7.0
    assert insurance_charges(row.assign(mass_lapse=20.0, mass_lapse_netted=12.0), FACTORS)["lapse"].iloc[0] == 16.0


def test_the_risk_margin_is_six_percent_a_year_of_the_capital_to_come():
    zero = {c: 0.0 for c in ("amount_at_risk_adjustable", "amount_at_risk_not_adjustable", "illness_at_risk_adjustable",
                             "illness_at_risk_not_adjustable",
                             "morbidity", "expense", "lapse_up", "lapse_down", "mass_lapse", "mass_lapse_netted")}
    by_year = pd.DataFrame([{**zero, "scenario": "s", "year": 2027, "month": 12, "ahead": k, "longevity": 100.0 - 10 * k, "other": 20.0,
                             "risk_free_discount": 1.04 ** -(k + 1)} for k in range(3)])
    rules = BscrRules(operational_risk=0.12)
    total = 0.0
    for k, (new, lapse) in enumerate([(0.9, 0.4), (1.0, 0.5), (1.0, 0.6)]):                                   # each year's own phase-in weights
        long, other = 100.0 - 10 * k, 20.0
        module = lapse * long + (1 - lapse) * np.sqrt(long ** 2 + other ** 2 + 0.5 * long * other)
        after, before = 1.12 * module, 1.10 * np.hypot(long, other)                                           # the old formula takes at most 10%
        total += 0.06 * (before + (after - before) * new) * 1.04 ** -(k + 1)
    assert risk_margin(by_year, rules, FACTORS)["risk_margin"].tolist() == [pytest.approx(total)]


# ---------------------------------------------------------------------------
# Steps B3 and B6 to B8: along a run
# ---------------------------------------------------------------------------

def _assets():
    return pd.DataFrame([
        _bond("treasury", 2e6, "AAA", 60, sector="government"), _bond("a", 5e6, "A", 48, issuer="one"), _bond("bbb", 4e6, "BBB", 84, issuer="two"),
        {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 1.5e6, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM2"},
        {"asset_id": "cash", "asset_class": "cash", "par": 5e5}])


UP = dataclasses.replace(AssetShock("up", rate_shift=0.02).apply(FLAT), name="up")
STEP = dataclasses.replace(FLAT, name="step up", spot_rates=np.vstack([FLAT.spot_rates, *[UP.spot_rates] * 40]))      # today's curve, then 2% higher
SCENARIOS = {"flat": FLAT, "step up": STEP}


def _bel(block, base_spread, spread):
    """A best estimate made up from two spreads, in place of solving for one."""
    from amw.runner.sba import SbaBelResult

    nine = bma_sba_scenarios(FLAT)
    outgo = project_flows(block, nine["base"] if block.rate_sensitive else None).outgo.sum(axis=0)
    worth = lambda s: float(outgo @ discount_factors(FLAT, 0, len(outgo), s))
    none = pd.DataFrame()
    return SbaBelResult(bel=worth(spread), biting_scenario="decrease", base_requirement=worth(base_spread),
                        cost_of_mismatch=worth(spread) - worth(base_spread),
                        by_scenario=none, portfolio=None, menu=none, strategy=_strategy(), assets={}, liability=none, feed=-outgo, scenarios=nine,
                        meta={"base_scenario": "base"})


def _run(block, cover=1.10, tax=IncomeTax(), months=37):
    liability = project_liability_scenarios(block.model_points, block.basis, SCENARIOS, engine=block.engine, product=block.product)
    return project_alm(liability, _assets(), SCENARIOS, _strategy(), AssetProjectionEngine(horizon_months=months), size_to_reserve=cover,
                       **{**BEFORE_TAX, "income_tax": tax})


@pytest.fixture(scope="module")
def annuity():
    """Annuities whose cash flows move with rates, that all mature within 8 years, and their solved best estimate."""
    points = _points("myga", slice(0, 10))
    points = points.assign(maturity_age=points["issue_age"] + points["duration_months"] // 12 + 8, account_value=40 * points["account_value"],
                           single_premium=40 * points["single_premium"])
    basis = _basis("annuity", market=_market(), tax_reserves=TaxReserveRules(), policy_expense=PolicyExpense(75.0))
    block = LiabilityBlock(points, basis, MygaProduct(), ProjectionEngine(horizon_months=130))
    two = {k: v for k, v in bma_sba_scenarios(FLAT).items() if k in ("base", "increase")}
    liability = project_liability_scenarios(points, basis, two, engine=block.engine, product=block.product)
    bel = sba_best_estimate(liability, _assets(), two, _strategy(), tolerance=1e-4)
    return block, bel, _run(block)


@pytest.fixture(scope="module")
def life():
    basis = _basis("life", tax_reserves=TaxReserveRules(), policy_expense=PolicyExpense(60.0))
    points = _points("whole_life", slice(0, 20))
    block = LiabilityBlock(points.assign(face_amount=5 * points["face_amount"], annual_premium=5 * points["annual_premium"]), basis,
                           WholeLifeProduct(),
                           ProjectionEngine(horizon_months=900))
    return block, _bel(block, 0.012, 0.004), _run(block)


@pytest.fixture(scope="module")
def results(annuity, life):
    return {name: project_bscr(alm, bel, block, VALUATION, BscrRules(issuers=200))
            for name, (block, bel, alm) in (("annuity", annuity), ("life", life))}


def test_policy_values_add_up_to_the_best_estimate(annuity, life, results):
    for name, (block, bel, alm) in (("annuity", annuity), ("life", life)):
        out = results[name]
        opening = out.exposures[out.exposures["month"] == 0]
        np.testing.assert_allclose(opening["best_estimate"], bel.bel, rtol=1e-9)
        np.testing.assert_allclose(opening["base_requirement"], bel.base_requirement, rtol=1e-9)
        assert out.frame["year"].tolist() == [2026, 2027, 2028, 2029] * 2
        np.testing.assert_allclose(out.by_year.query("ahead == 0")["best_estimate"], out.exposures["best_estimate"], rtol=1e-9)
    spreads = results["annuity"].spreads
    assert annuity[1].bel > annuity[1].base_requirement and spreads["best_estimate"] < spreads["base_requirement"]
    step, flat = (results["annuity"].exposures.set_index(["scenario", "month"])["best_estimate"][s] for s in ("step up", "flat"))
    assert (step.iloc[1:] < flat.iloc[1:]).all()                                                        # higher rates since then


def test_the_assets_valued_again_with_no_shock_are_the_runs_own(annuity):
    block, bel, alm = annuity
    for name in SCENARIOS:
        feed = alm.liability_by_scenario[name]["operating_cash_flow"].to_numpy()
        for month in (0, 12, 36):
            again = _Revaluation(alm.inputs["asset_engine"], alm.inputs, SCENARIOS[name], alm.asset_inventory, feed, feed,
                                 alm.inputs["tax_feeds"][name],
                                 month, np.zeros(3), np.array([12.0, 120.0, 360.0])).run({})
            assert again == pytest.approx(alm.scenario(name)["asset_market_value"].iloc[month], rel=1e-10)


def test_the_requirement_is_the_one_worked_out_separately(results):
    """Every step from the exposures on, from the factors and correlations printed in the rules."""
    for name, out in results.items():
        x, now = out.exposures, out.by_year.query("ahead == 0").reset_index(drop=True)
        for i, row in out.frame.iterrows():
            e, y = x.iloc[i], now.iloc[i]
            up, down = e["asset_loss_up"] - e["liability_fall_up"], e["asset_loss_down"] - e["liability_fall_down"]
            whole = max(up, down, 0.0)
            interest = whole - min(0.5 * (e["best_estimate"] - e["base_requirement"]), 0.75 * whole)
            fixed, names = e["fixed_income"], e["named_charge"] * 10 / 200
            pair = 0.0 if up >= down else 0.25
            market = np.sqrt(fixed ** 2 + interest ** 2 + names ** 2 + 2 * pair * fixed * interest)
            mort = 0.00397 * y["amount_at_risk_not_adjustable"]
            lapse = max(y["lapse_up"], y["lapse_down"], (y["mass_lapse"] + max(y["mass_lapse_netted"], 0.0)) / 2)
            costs, other = y["expense"], y["other"]
            stressed = np.sqrt(mort ** 2 + lapse ** 2 + costs ** 2 + 2 * (0.25 * mort * costs + 0.5 * lapse * costs))
            plain = np.sqrt(mort ** 2 + other ** 2 + 2 * 0.125 * mort * other)
            w = {2026: 0.3, 2027: 0.4, 2028: 0.5, 2029: 0.6}[row["year"]]
            insurance = w * stressed + (1 - w) * plain
            basic = np.sqrt(market ** 2 + insurance ** 2 + 0.25 * market * insurance)
            gap = max(abs(e["asset_dollar_duration"] - e["liability_dollar_duration"]) / e["rate_exposed_value"], 1.0)
            old = 1.05 * np.sqrt(fixed ** 2 + (0.02 * gap * e["rate_exposed_value"]) ** 2 + names ** 2 + mort ** 2 + other ** 2)
            phase = {2026: 0.8, 2027: 0.9}.get(row["year"], 1.0)
            margin = row["risk_margin"]
            deferred = min(0.21 * (e["temporary_difference"] + margin), 0.0)
            relief = min(0.21 * 1.05 * basic, max(0.21 * margin - deferred, 0.0), 0.20 * 1.05 * basic)
            bscr = old + phase * (1.05 * basic - old) - relief
            capital = e["market_value"] - e["best_estimate"] - margin - e["current_tax_payable"] + deferred
            by_hand = {"interest": interest, "market_risk": market, "insurance_risk": insurance, "basic_bscr": basic, "old_formula": old,
                       "tax_relief": relief, "bscr": bscr, "capital": capital, "minimum_margin": 0.5e6,
                       "enhanced_capital_requirement": max(bscr, 0.5e6), "bscr_ratio": capital / max(bscr, 0.5e6)}
            for column, value in by_hand.items():
                assert row[column] == pytest.approx(value, rel=1e-9, abs=1e-6), (name, i, column)


def test_the_capital_is_the_alm_runs_on_the_economic_basis(annuity, life, results):
    """Surplus plus the IMR, with the assets at market and the reserve at best estimate, less the risk margin, all after tax."""
    for name, (block, bel, alm) in (("annuity", annuity), ("life", life)):
        f = results[name].frame
        for scenario in SCENARIOS:
            rows, own = alm.scenario(scenario), f[f["scenario"] == scenario]
            at = rows.iloc[own["month"]].reset_index(drop=True)
            before = at["surplus"] - at["admitted_deferred_tax"] + at["imr_balance"]
            economic = before + at["asset_market_value"] - at["asset_book_value"] + at["total_reserve"] - own["best_estimate"].to_numpy()
            np.testing.assert_allclose(own["capital"].to_numpy(), economic - own["risk_margin"].to_numpy() + own["deferred_tax"].to_numpy(),
                                       rtol=1e-9)
            # what the economic balance sheet gains over the statutory one is taxed in full: the net of the two deferred taxes
            moved = (at["asset_market_value"]
                     - at["asset_book_value"]) + at["total_reserve"] - own["best_estimate"].to_numpy() - own["risk_margin"].to_numpy()
            deferred = at["deferred_tax_asset"] - 0.21 * moved
            np.testing.assert_allclose(own["deferred_tax"].to_numpy(), np.minimum(deferred, 0.0), rtol=1e-8, atol=1e-6)


def test_lapse_losses_later_in_a_run_come_from_projecting_again_from_that_date(life, results):
    block, bel, alm = life
    out = results["life"]
    base, losses = project_flows(block), []
    for column, multiple in (("lapse_up", 1.4), ("lapse_down", 0.6)):
        stress = LapseStress(multiple, from_month=24)
        again = project_flows(dataclasses.replace(block, basis=dataclasses.replace(block.basis, lapse_stress=stress)))
        for scenario in SCENARIOS:
            discount = discount_factors(SCENARIOS[scenario], 24, 900 - 24, out.spreads["best_estimate"])
            losses.append(np.maximum((again.outgo - base.outgo)[:, 24:] @ discount, 0.0).sum())
            row = out.by_year.query("scenario == @scenario and month == 24")
            np.testing.assert_allclose(row[column], losses[-1] * row["lives"] / row["lives"].iloc[0], rtol=1e-9)
    assert max(losses) > 0


def test_a_bond_that_pays_the_liability_leaves_no_interest_rate_risk():
    """A certain payment in 5 years and a Treasury strip that pays it: nothing is left when rates move, under the new formula."""
    points = pd.DataFrame([dict(model_point_id="one", product="prt", contract_number="G", contract_premium=1e6, issue_date="2026-06-30",
                                valuation_date=VALUATION,
                                gender="Male", count=1.0, benefit_monthly=10_000.0, member_status="certain_only", benefit_start_date="2026-01-01",
                                certain_period_years=6, date_of_birth="1950-06-30", issue_age=76)])
    block = LiabilityBlock(points, _basis("group_annuity", policy_expense=None), PrtProduct(), ProjectionEngine(horizon_months=600))
    outgo = project_flows(block).outgo.sum(axis=0)
    paid = np.flatnonzero(outgo)
    strips = pd.DataFrame([{"asset_id": f"s{t}", "asset_class": "bond", "par": outgo[t], "coupon_rate": 0.0, "maturity_months": int(t),
                            "rating": "AAA",
                            "sector": "government"} for t in paid if t > 0] + [{"asset_id": "cash", "asset_class": "cash", "par": outgo[0] + 1.0}])
    free = dataclasses.replace(FLAT, spreads={**FLAT.spreads, "AAA": np.zeros(1)}, default_rates={**FLAT.default_rates, "AAA": np.zeros(1)})
    liability = block.engine.project(points, block.basis, product=block.product)
    alm = project_alm(liability, strips, {"flat": free}, _strategy(), AssetProjectionEngine(horizon_months=13, **NO_EXPENSES), **BEFORE_TAX)
    result = project_bscr(alm, _bel(block, 0.0, 0.0), block, VALUATION)
    f = result.frame
    assert result.exposures["asset_loss_up"].iloc[0] > 1_000 and f["interest"].max() < 1.0
    # the old formula charges a year's mismatch at least
    assert (f["duration_mismatch"] == 1.0).all()
    assert f["interest_old"].iloc[0] == pytest.approx(0.02 * result.exposures["rate_exposed_value"].iloc[0])
    assert (f["tax_relief"] == 0.0).all() and (f["deferred_tax"] == 0.0).all() and f["longevity"].max() == 0.0


def test_choices_that_change_the_requirement(annuity, results):
    block, bel, alm = annuity
    out = results["annuity"]
    first = lambda r, column: r.frame[column].iloc[0]
    new = combine_bscr([out], BscrRules(issuers=200, fully_phased_in=True))
    assert first(new, "bscr") == pytest.approx(first(new, "new_formula") - first(new, "tax_relief")) and (new.frame["lapse_weight"] == 1.0).all()
    harder = combine_bscr([out], BscrRules(issuers=200, operational_risk=0.20))
    assert first(harder, "new_formula") == pytest.approx(1.20 * first(out, "basic_bscr")) and first(harder, "old_formula") == pytest.approx(
        first(out, "old_formula") * 1.10 / 1.05)
    assert first(combine_bscr([out], BscrRules(issuers=200, alm_credit=0.5)), "interest_old") == pytest.approx(0.5 * first(out, "interest_old"))
    floor = combine_bscr([out], BscrRules(issuers=200, minimum_margin=9e6))
    assert first(floor, "enhanced_capital_requirement") == 9e6 and first(floor, "target_capital") == pytest.approx(10.8e6)
    named = combine_bscr([out], BscrRules())
    assert first(named, "concentration") == pytest.approx(first(out, "fixed_income"))                      # fewer than ten names: all of it again
    assert len(named.largest.query("scenario == 'flat' and month == 0")) == 5
    assert first(combine_bscr([out], BscrRules(issuers=5)), "concentration") == pytest.approx(first(out, "fixed_income"))
    supported = combine_bscr([out], BscrRules(issuers=200, deferred_tax_asset_supported=True)).frame
    assert (supported["deferred_tax"] >= out.frame["deferred_tax"]).all() and supported["deferred_tax"].max() > 0
    direct = project_bscr(alm, bel, block, VALUATION, BscrRules(tax_rate=0.15), years=[2027], scenarios=["step up"])
    assert direct.frame[["scenario", "year"]].values.tolist() == [["step up", 2027]] and direct.exposures["tax_rate"].tolist() == [0.15]
    same = out.exposures.query("scenario == 'step up' and year == 2027").iloc[0]
    for column in ("best_estimate", "asset_loss_up", "liability_fall_down", "temporary_difference", "fixed_income"):
        assert direct.exposures[column].iloc[0] == pytest.approx(same[column], rel=1e-10)


def test_combining_blocks_is_the_formula_on_their_sum(results):
    a, b = results["annuity"], results["life"]
    twice = combine_bscr([a, a], BscrRules(issuers=200, minimum_margin=0.0)).frame
    once = combine_bscr([a], BscrRules(issuers=200, minimum_margin=0.0)).frame
    # no mortality in it, so nothing falls with size
    for column in ("best_estimate", "risk_margin", "capital", "basic_bscr", "old_formula", "bscr"):
        np.testing.assert_allclose(twice[column], 2.0 * once[column], rtol=1e-9)
    both = combine_bscr([a, b])
    assert both.rules.issuers == 400 and both.by_year["ahead"].max() == max(r.by_year["ahead"].max() for r in (a, b))
    f = both.frame
    for column in ("market_value", "best_estimate", "fixed_income", "loss_rates_up", "lapse", "expense", "current_tax_payable"):
        if column != "lapse":
            np.testing.assert_allclose(f[column], a.frame[column] + b.frame[column], rtol=1e-9, atol=1e-6)
    assert (f["basic_bscr"] < a.frame["basic_bscr"] + b.frame["basic_bscr"]).all()
    assert (f["risk_margin"] <= (a.frame["risk_margin"] + b.frame["risk_margin"]) * (1 + 1e-12)).all()
    other_order = combine_bscr([b, a]).frame
    pd.testing.assert_frame_equal(other_order, f, rtol=1e-12)
    with pytest.raises(ValueError, match="at least one"):
        combine_bscr([])
    short = dataclasses.replace(b, exposures=b.exposures.iloc[:4])
    with pytest.raises(ValueError, match="same scenarios"):
        combine_bscr([a, short])


def test_more_workers_give_the_same_answer(life):
    block, bel, alm = life
    one, two = (project_bscr(alm, bel, block, VALUATION, years=[2026, 2027], scenarios=["flat"], workers=w).frame for w in (1, 2))
    pd.testing.assert_frame_equal(one, two)


def test_what_a_run_needs(annuity, life):
    block, bel, alm = annuity
    with pytest.raises(ValueError, match="differ from the best estimate"):
        project_bscr(alm, dataclasses.replace(bel, feed=0.9 * bel.feed), block, VALUATION, years=[2026])
    dearer = dataclasses.replace(block, basis=dataclasses.replace(block.basis, policy_expense=PolicyExpense(500.0)))
    with pytest.raises(ValueError, match="differ from the best estimate"):
        project_bscr(alm, bel, dearer, VALUATION, years=[2026])
    with pytest.raises(ValueError, match=r"differ from the ALM run \(flat\)"):
        project_bscr(dataclasses.replace(alm, liability_by_scenario={k: v * 1.1 for k, v in alm.liability_by_scenario.items()}), bel, block,
                     VALUATION,
                     years=[2027], scenarios=["flat"])
    moved = {k: AssetShock("x", rate_shift=0.001).apply(v) for k, v in bel.scenarios.items()}
    with pytest.raises(ValueError, match="does not start from the curve"):
        project_bscr(alm, dataclasses.replace(bel, scenarios=moved), block, VALUATION)
    with pytest.raises(ValueError, match="no year-end \\[2040\\]: it covers 2026 to 2029"):
        project_bscr(alm, bel, block, VALUATION, years=[2026, 2040])
    for bad in ({"operational_risk": 0.3}, {"alm_credit": 0.6}, {"issuers": 0}, {"tax_rate": 1.0}, {"premium_guarantee_years": 0}):
        with pytest.raises(ValueError, match=f"`{next(iter(bad))}` must be"):
            BscrRules(**bad)
