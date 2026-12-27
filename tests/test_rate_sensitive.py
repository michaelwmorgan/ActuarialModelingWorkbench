"""
What these tests prove: interest rates move a deferred annuity's credited rate,
lapses and surrender value as the contract terms say, and each economic
scenario's liability is projected on its own rates.

  - `MarketRates` interpolates in a straight line between tenors and holds the
    shortest and longest flat, and the last month's curve after the last month.
  - After the guarantee, the credited rate renews at each anniversary to the
    market rate less the spread, never below the minimum, and holds for the year.
  - Dynamic lapse multiplies the base lapse rate by the factor for the gap
    between the competitor rate and the credited rate, kept between the floor
    and cap.
  - The market value adjustment is `((1 + I) / (1 + J + k))^n - 1` on the
    account value while the guarantee lasts, and none after.
  - A product with rate-sensitive terms and no market path is refused.
  - Identity: a product with no rate-sensitive terms projects the same in every
    scenario; with them, higher rates bring more lapses.
  - The ALM run feeds each scenario's assets its own liability's cash flow, and
    surplus still moves by exactly each month's statutory earnings.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetProjectionEngine, PurchaseTemplate, ReinvestmentStrategy, flat_economic_scenario
from amw.core import AssumptionType, Basis, ConstantRateProvider, DiscountCurve, MarketRates, State, ValuationMethod, duration_grid
from amw.projection import Product, ProjectionEngine
from amw.projection.engine.guarantee_periods import _by_month, _guarantee_periods, _year_start_months
from amw.projection.engine.rate_sensitive import _credited_rates_by_year
from amw.projection.engine.terms import DynamicLapse, MarketValueAdjustment, PolicyValueTerms, RenewalCrediting
from amw.runner import market_rates, project_alm, project_liability_scenarios

from run_options import BEFORE_TAX


def _terms(**extra) -> PolicyValueTerms:
    return PolicyValueTerms(death_benefit="account_value", surrender_value="account_value",
                            maturity_benefit="account_value", surrender_charges=(0.07, 0.06, 0.05, 0.04, 0.03),
                            free_withdrawal=0.10, **extra)


def _product(terms: PolicyValueTerms) -> Product:
    class _Annuity(Product):
        name = "test_rate_sensitive_annuity"
        states = (State.ACTIVE, State.LAPSED, State.DEAD)
        benefit_kind = "none"
        policy_terms = terms

        def active_decrements(self):
            return (AssumptionType.MORTALITY, AssumptionType.LAPSE)

    return _Annuity()


def _basis(market=None, method=ValuationMethod.NONE) -> Basis:
    return Basis(name="flat", kind="best_estimate",
                 provider=ConstantRateProvider({AssumptionType.MORTALITY: 0.0005, AssumptionType.LAPSE: 0.004}),
                 valuation_method=method, discount=DiscountCurve(annual_rate=0.045), market=market)


def _points(**overrides) -> pd.DataFrame:
    base = {"model_point_id": ["a"], "product": ["test_rate_sensitive_annuity"], "issue_age": [60],
            "duration_months": [0], "count": [1.0], "single_premium": [100_000.0], "credited_rate": [0.045],
            "minimum_credited_rate": [0.01], "guarantee_period_years": [3], "maturity_age": [90],
            "market_rate_at_issue": [0.04], "valuation_interest_rate": [0.045]}
    base.update(overrides)
    return pd.DataFrame(base)


def credited_by_month(points: pd.DataFrame, terms: PolicyValueTerms, market: MarketRates, months: int) -> np.ndarray:
    """Each policy's annual credited rate in each month: the engine's rate for the month's policy year."""
    grid = duration_grid(points, months)
    completed = grid["completed_policy_years"]
    years = int(completed.max()) + 1
    by_year = _credited_rates_by_year(points, terms, market, _guarantee_periods(points, terms, years), _year_start_months(grid, years))
    return _by_month(by_year, completed)


def test_market_rates_interpolate_and_hold_flat():
    market = MarketRates([1.0, 5.0, 10.0], [[0.02, 0.03, 0.04], [0.03, 0.04, 0.05]])
    np.testing.assert_allclose(market.rate(np.array([0.5, 1.0, 3.0, 7.5, 30.0]), 0), [0.02, 0.02, 0.025, 0.035, 0.04])
    np.testing.assert_allclose(market.rate(5.0, np.array([0, 1, 50])), [0.03, 0.04, 0.04])
    assert MarketRates.flat(0.05).rate(7.0, 100) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="increasing"):
        MarketRates([5.0, 1.0], [[0.0, 0.0]])


def test_credited_rate_renews_after_the_guarantee():
    path = np.linspace(0.03, 0.07, 120)[:, None] * np.ones((1, 2))
    market = MarketRates([1.0, 10.0], path)
    terms = _terms(renewal_crediting=RenewalCrediting(tenor_years=5.0, spread=0.015))
    f = ProjectionEngine(horizon_months=72).project(_points(), _basis(market), product=_product(terms)).frame
    credited = credited_by_month(_points(), terms, market, 72)[0]
    np.testing.assert_allclose(credited[:36], 0.045)
    for start in (36, 48, 60):
        np.testing.assert_allclose(credited[start:start + 12], max(0.01, path[start, 0] - 0.015))
    # The account value credits that rate: monthly growth with no withdrawals in year 1.
    av = f["account_value"].to_numpy() / f["inforce_active"].to_numpy()
    assert av[2] / av[1] == pytest.approx(1.045 ** (1 / 12))
    low = MarketRates.flat(0.015)
    credited_low = credited_by_month(_points(), terms, low, 72)[0]
    np.testing.assert_allclose(credited_low[36:], 0.01)              # never below the minimum


def test_dynamic_lapse_factor():
    rule = DynamicLapse(gaps=(-0.01, 0.0, 0.01, 0.03), factors=(0.8, 1.0, 1.5, 3.0), floor=0.9, cap=2.5,
                        tenor_years=5.0, competitor_spread=0.005)
    terms = _terms(dynamic_lapse=rule)
    base = ProjectionEngine(horizon_months=24).project(_points(), _basis(MarketRates.flat(0.04)),
                                                       product=_product(_terms())).frame
    for market_rate, factor in ((0.03, 0.9), (0.04, 1.0), (0.05, 1.5), (0.06, 2.25), (0.09, 2.5)):
        f = ProjectionEngine(horizon_months=24).project(_points(), _basis(MarketRates.flat(market_rate)),
                                                        product=_product(terms)).frame
        A = f["inforce_active"].to_numpy()
        lapses = np.diff(f["decrement_lapsed"].to_numpy())
        np.testing.assert_allclose(lapses / A[:-1], 0.004 * factor, rtol=1e-12)
    # Only once the surrender charges have run off: no change in the first five years.
    late = _terms(dynamic_lapse=dataclasses.replace(rule, only_after_surrender_charges=True))
    f = ProjectionEngine(horizon_months=24).project(_points(), _basis(MarketRates.flat(0.09)), product=_product(late)).frame
    np.testing.assert_allclose(f["decrement_lapsed"], base["decrement_lapsed"])


def test_market_value_adjustment_on_surrender():
    terms = _terms(market_value_adjustment=MarketValueAdjustment(spread=0.0025))
    for J in (0.03, 0.06):
        f = ProjectionEngine(horizon_months=48).project(_points(), _basis(MarketRates.flat(J)), product=_product(terms)).frame
        av, csv = f["account_value"].to_numpy(), f["cash_surrender_value"].to_numpy()
        months = np.arange(1, 36)
        left = 3 - months / 12
        sc = np.where(months < 12, 0.07, np.where(months < 24, 0.06, 0.05))
        mva = (1.04 / (1 + J + 0.0025)) ** left - 1
        np.testing.assert_allclose(csv[1:36], av[1:36] * (1 - sc) * (1 + mva), rtol=1e-12)
        np.testing.assert_allclose(csv[36:48], av[36:48] * (1 - 0.04), rtol=1e-12)
    with pytest.raises(ValueError, match="market_rate_at_issue"):
        ProjectionEngine(horizon_months=12).project(_points(market_rate_at_issue=[np.nan]), _basis(MarketRates.flat(0.04)),
                                                    product=_product(terms))


def test_rate_sensitive_terms_need_a_market_path():
    terms = _terms(renewal_crediting=RenewalCrediting())
    with pytest.raises(ValueError, match="market"):
        ProjectionEngine(horizon_months=12).project(_points(), _basis(), product=_product(terms))


def test_market_rates_from_a_scenario():
    scenario = flat_economic_scenario(rate=0.04, spread=0.012, name="base")
    market = market_rates(scenario)
    np.testing.assert_allclose(market.tenor_years, [0.25, 50.0])
    assert market.rate(5.0, 0) == pytest.approx(0.04)
    assert market_rates(scenario, rating="A").rate(5.0, 0) == pytest.approx(0.052)


def test_each_scenario_projects_its_own_liability():
    scenarios = {"low": flat_economic_scenario(rate=0.02, name="low"),
                 "high": flat_economic_scenario(rate=0.07, name="high")}
    engine = ProjectionEngine(horizon_months=120)
    plain = project_liability_scenarios(_points(), _basis(), scenarios, engine=engine, product=_product(_terms()))
    single = engine.project(_points(), _basis(), product=_product(_terms())).frame
    for result in plain.values():                                 # nothing reads the rates: the same everywhere
        pd.testing.assert_frame_equal(result.frame, single)
    terms = _terms(renewal_crediting=RenewalCrediting(spread=0.01),
                   dynamic_lapse=DynamicLapse(tenor_years=5.0, only_after_surrender_charges=True))
    moving = project_liability_scenarios(_points(), _basis(), scenarios, engine=engine, product=_product(terms))
    assert moving["high"].scenario == "high"
    lapsed = {name: r.frame["decrement_lapsed"].iloc[-1] for name, r in moving.items()}
    assert lapsed["high"] > lapsed["low"]


def test_alm_with_a_liability_per_scenario():
    scenarios = {"low": flat_economic_scenario(rate=0.02, name="low"),
                 "high": flat_economic_scenario(rate=0.07, name="high")}
    terms = _terms(renewal_crediting=RenewalCrediting(spread=0.01), dynamic_lapse=DynamicLapse())
    liabilities = project_liability_scenarios(
        _points(duration_months=[48], account_value=[110_000.0], count=[10.0]), _basis(method=ValuationMethod.GROSS_PREMIUM),
        scenarios, engine=ProjectionEngine(horizon_months=360), product=_product(terms))
    assets = pd.DataFrame([{"asset_id": "b", "asset_class": "bond", "par": 1_200_000.0, "coupon_rate": 0.045,
                            "coupon_interval_months": 1, "maturity_months": 60, "rating": "A"},
                           {"asset_id": "cash", "asset_class": "cash", "par": 0.0}])
    strategy = ReinvestmentStrategy(name="t", templates=(PurchaseTemplate("only", rating="A", maturity_months=60),),
                                    target_cash=0.0, sale_order="pro_rata")
    alm = project_alm(liabilities, assets, scenarios, strategy, AssetProjectionEngine(horizon_months=61), **BEFORE_TAX)
    for name in scenarios:
        rows = alm.scenario(name)
        own = alm.liability_by_scenario[name]
        np.testing.assert_allclose(rows["operating_cash_flow"].to_numpy()[:60], own["operating_cash_flow"].to_numpy()[:60])
        np.testing.assert_allclose(rows["surplus"].to_numpy()[1:], (rows["surplus"] + rows["statutory_earnings"]).to_numpy()[:-1],
                                   rtol=1e-9, atol=1e-4)
    assert not np.allclose(alm.scenario("low")["operating_cash_flow"][:60], alm.scenario("high")["operating_cash_flow"][:60])
    with pytest.raises(KeyError, match="high"):
        project_alm({"low": liabilities["low"]}, assets, scenarios, strategy, AssetProjectionEngine(horizon_months=61))


def test_carvm_reads_the_market_value_adjustment():
    from amw import build_basis
    terms = _terms(market_value_adjustment=MarketValueAdjustment(spread=0.0025), nonforfeiture_minimum=True)
    stat = build_basis("statutory", assumption_set="annuity")
    points = _points(gender=["Male"], valuation_date=pd.to_datetime(["2026-12-31"]), guarantee_period_years=[5],
                     credited_rate=[0.05], valuation_interest_rate=[0.0475])
    reserve = {}
    for J in (0.02, 0.07):
        basis = dataclasses.replace(stat, market=MarketRates.flat(J))
        f = ProjectionEngine(horizon_months=72).project(points, basis, product=_product(terms)).frame
        reserve[J] = f["active_life_reserve"].to_numpy()
        assert (reserve[J][1:60] >= f["cash_surrender_value"].to_numpy()[1:60] - 1e-6).all()
    # Higher rates now: a lower value on surrender in the guarantee, so a smaller (or equal) reserve.
    assert (reserve[0.07][1:60] <= reserve[0.02][1:60] + 1e-6).all() and (reserve[0.07][1:48] < reserve[0.02][1:48]).any()
