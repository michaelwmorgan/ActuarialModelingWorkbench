"""
What these tests prove: the tax reserve, acquisition expense, taxable income, deferred tax
and admitted deferred tax of three published examples come out as published; every
contract's tax reserve lies between its surrender value and its statutory reserve; the
annual return, with capital losses carried back 3 years and forward 5 and operating losses
limited to 80% of income, agrees with one written separately; surplus moves by exactly net
income plus the change in admitted deferred tax, and current plus deferred tax is exactly
21% of pre-tax income apart from exempt interest and unused capital losses; paying the tax
inside the month loop gives the same assets as a run that takes the same tax as an
outflow; a zero rate gives the results before tax; and the limits on a negative IMR and the
2028 rule for liquidity losses move only what they should.

Back-trace: `docs/formula-map.md` Steps T1-T9.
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
    ImrEntry,
    PurchaseTemplate,
    ReinvestmentStrategy,
    flat_economic_scenario,
)
from amw.core import (
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    MarketRates,
    TaxReserveRules,
    TaxReturn,
    ValuationMethod,
    read_valuation_run,
)
from amw.projection import LTCProduct, MygaProduct, PrtProduct, WholeLifeProduct, acquisition_expense_by_year
from amw.projection.engine.tax_items import _acquisition_shares, _contract_tax_reserve
from amw.projection.statutory import carvm_reserve
from amw.runner import ImrLimits, IncomeTax, liability_series, project_alm
from amw.runner.income_tax import _acquisition_expense, first_projected_month

from run_options import BEFORE_TAX, NO_EXPENSES

RULES = TaxReserveRules()
VALUATION = "2026-12-31"
HORIZON = 120


# ---------------------------------------------------------------------------
# Published examples
# ---------------------------------------------------------------------------

def test_the_academys_life_policy():
    """American Academy of Actuaries, October 2020: mean reserve 1,500 and deficiency reserve
    200, deferred premium 75, surrender value 1,250: tax reserve 1,323, cap 1,625."""
    assert _contract_tax_reserve(RULES, np.array(1500.0 - 75.0), 1250.0, 200.0) == pytest.approx(1322.54, abs=0.01)
    assert _contract_tax_reserve(RULES, np.array(1425.0), 1700.0, 200.0) == 1625.0        # never above statutory
    assert _contract_tax_reserve(RULES, np.array(-10.0)) == 0.0


def test_the_academys_guaranteed_interest_annuity():
    """American Academy of Actuaries, November 2025: 100,000 bought July 1, 2024 at 4% for four
    years and 1% after, valued at 3.5% on December 31, 2024. The published tax reserve,
    88,027.37, is 92.81% of the reserve with later rates capped at 3.5%; it leaves out the
    surrender value, 91,787.28, which Section 807(d)(1) makes the least."""
    part = 183 / 365                                                 # of a policy year gone at each year-end
    n = 20
    by_policy_year = np.array([0.04] * 4 + [0.01] * n)
    fund = 100_000 * 1.04 ** part
    charge = np.maximum(0.10 - 0.01 * np.arange(n), 0.0)[None, :]

    def carvm(highest):
        rate = np.minimum(by_policy_year, highest)
        growth = (1 + rate[:n]) ** (1 - part) * (1 + rate[1: n + 1]) ** part - 1
        return carvm_reserve(np.zeros((1, n)), np.array([0.035]), 0, np.array([fund]), growth[None, :], charge,
                             np.array([n]))[0]

    assert fund == pytest.approx(101_985.87, abs=0.01)
    assert carvm(np.inf) == pytest.approx(96_308.90, abs=0.01)
    limited = carvm(0.035)
    assert limited == pytest.approx(94_846.86, abs=0.01)
    assert RULES.statutory_share * limited == pytest.approx(88_027.37, abs=0.01)
    reserve = _contract_tax_reserve(RULES, np.array(carvm(np.inf)), fund * 0.90, limited=np.array(limited))
    assert reserve == pytest.approx(91_787.28, abs=0.01)


def _table(months, **columns):
    zero = np.zeros(months + 1)
    return pd.DataFrame({"month": np.arange(months + 1), "premium": zero, "maint_expense": zero, "total_reserve": zero,
                         "tax_reserve": zero, "acquisition_expense_capitalized": zero, **columns})


def _single(month, amount, months):
    out = np.zeros(months + 1)
    out[month] = amount
    return out


def _no_purchases():
    return ReinvestmentStrategy(name="cash", templates=(PurchaseTemplate("bond", rating="A", maturity_months=60),),
                                target_cash=1e12)


def test_the_soas_annuity():
    """Norberg, Taxing Times, October 2019: a 10,000 annuity with investment income of 400,
    deductible expenses of 580, a statutory reserve of 9,700 and a surrender value of 9,300:
    taxable income 722, tax 151, deferred tax 126, of which 59 admitted (reserves reversing
    80 a year and acquisition expense 14), so tax takes 92 off surplus."""
    months = 72
    gap = np.concatenate([np.zeros(12), np.maximum(400 - 80 * np.arange(months - 11) / 12, 0.0)])
    liability = _table(months, premium=_single(0, 10_400.0, months), maint_expense=_single(0, 580.0, months),
                       tax_reserve=np.where(np.arange(months + 1) >= 12, 9_300.0, 0.0),
                       total_reserve=np.where(np.arange(months + 1) >= 12, 9_300.0, 0.0) + gap,
                       acquisition_expense_capitalized=_single(0, 209.0, months))
    alm = project_alm(liability, pd.DataFrame([{"asset_id": "cash", "asset_class": "cash", "par": 10_000.0}]),
                      flat_economic_scenario(rate=0.0, name="flat"), _no_purchases(), AssetProjectionEngine(horizon_months=13, **NO_EXPENSES),
                      valuation_date="2018-12-31", imr_limits=None, rbc=None, income_tax=IncomeTax(opening_acquisition_expense={}))
    year = alm.tax_returns.iloc[0]
    assert (year["tax_year"], len(alm.tax_returns)) == (2019, 1)
    assert year["acquisition_expense_deducted"] == pytest.approx(7, abs=0.05)
    assert year["taxable_income"] == pytest.approx(722, abs=0.1)
    assert year["current_tax"] == pytest.approx(151.6, abs=0.05)
    assert year["deferred_tax_asset"] == pytest.approx(126.4, abs=0.05)
    assert year["admitted_deferred_tax"] == pytest.approx(59.2, abs=0.05)
    pre_tax = 10_400 - 580 - 9_700
    assert year["surplus"] - 10_000 - pre_tax == pytest.approx(-92, abs=0.5)


# ---------------------------------------------------------------------------
# Tax reserves and acquisition expense on the products
# ---------------------------------------------------------------------------

def _with_tax(basis, rules=RULES):
    return dataclasses.replace(basis, tax_reserves=rules)


def _sample(name, step):
    return read_valuation_run(f"examples/{name}/{VALUATION}").model_points.iloc[::step].reset_index(drop=True)


@pytest.fixture(scope="module")
def myga():
    points = _sample("myga", 20)
    basis = dataclasses.replace(build_basis("best_estimate", assumption_set="annuity"), market=MarketRates.flat(0.06))
    engine = ProjectionEngine(horizon_months=24)
    return points, basis, {k: engine.project(points, b, product=MygaProduct()) for k, b in {
        "before": _with_tax(basis, None), "with": _with_tax(basis),
        "without the interest rule": _with_tax(basis, TaxReserveRules(limit_guaranteed_interest=False))}.items()}


def test_a_myga_holds_its_surrender_value_before_adjustment_or_92_81_percent(myga):
    points, _, runs = myga
    f = runs["with"].frame
    statutory, tax = f["total_reserve"], f["tax_reserve"]
    assert (tax <= statutory + 1e-6).all()
    # with rates at 6% the market value adjustment is negative, so the surrender value before it is above the cash value
    assert (tax >= np.minimum(f["cash_surrender_value"], statutory) - 1e-6).all()
    without = runs["without the interest rule"].frame["tax_reserve"]
    assert (tax <= without + 1e-6).all() and (tax < without - 1.0).any()
    assert (without >= RULES.statutory_share * statutory - 1e-6).all()
    # nothing else moves, and the two columns are the only ones added
    added = [c for c in f if c not in runs["before"].frame]
    assert added == ["tax_reserve", "acquisition_expense_capitalized"]
    pd.testing.assert_frame_equal(f.drop(columns=added), runs["before"].frame)


def test_whole_life_leaves_out_the_deficiency_reserve_and_deferred_premium():
    f = ProjectionEngine(horizon_months=24).project(
        _sample("whole_life", 40), _with_tax(build_basis("statutory", assumption_set="life")), product=WholeLifeProduct()).frame
    held = f["active_life_reserve"] - f["deferred_premium_asset"]
    expected = np.minimum(np.maximum(f["cash_surrender_value"], 0.9281 * held), np.maximum(held + f["deficiency_reserve"], 0))
    np.testing.assert_allclose(f["tax_reserve"], expected + f["disabled_life_reserve"], atol=1e-6)
    np.testing.assert_allclose(f["acquisition_expense_capitalized"], 0.092 * f["premium"], atol=1e-9)


def test_pensions_and_long_term_care_have_no_surrender_value():
    f = ProjectionEngine(horizon_months=24).project(
        _sample("prt", 100), _with_tax(build_basis("statutory", assumption_set="group_annuity")), product=PrtProduct()).frame
    np.testing.assert_allclose(f["tax_reserve"], 0.9281 * f["active_life_reserve"] + f["disabled_life_reserve"], atol=1e-6)
    assert (f["acquisition_expense_capitalized"] == 0.0).all()                              # a pension plan contract
    policies = pd.DataFrame([_policy("a"), _policy("c", "claim", 10)])
    for share in (0.9281, 1.0):
        f = ProjectionEngine(horizon_months=24).project(policies, _with_tax(_basis(), TaxReserveRules(claim_reserve_share=share))).frame
        np.testing.assert_allclose(f["tax_reserve"], 0.9281 * np.maximum(f["active_life_reserve"], 0)
                                   + share * f["disabled_life_reserve"], atol=1e-6)


def test_a_tax_reserve_needs_a_statutory_formula_reserve():
    policies = pd.DataFrame([_policy("a")])
    engine = ProjectionEngine(horizon_months=12)
    assert "tax_reserve" in engine.project(policies, _with_tax(_basis())).frame
    for other in (dict(kind=BasisKind.BEST_ESTIMATE), dict(valuation_method=ValuationMethod.GROSS_PREMIUM),
                  dict(valuation_method=ValuationMethod.NONE)):
        frame = engine.project(policies, _with_tax(dataclasses.replace(_basis(), **other))).frame
        assert "tax_reserve" not in frame and "acquisition_expense_capitalized" not in frame
    with pytest.raises(ValueError, match="statutory_share"):
        TaxReserveRules(statutory_share=1.2)
    stressed = _with_tax(_basis()).stressed("heavier mortality", {AssumptionType.MORTALITY: 1.1})
    assert stressed.tax_reserves == RULES                                                  # a stressed basis keeps them


def test_acquisition_expense_is_deducted_over_fifteen_years_from_july():
    capitalized = _single(0, 209.0, 239)
    a = _acquisition_expense(capitalized, first_projected_month("2018-12-31"), {})
    by_year = a.deducted[:228].reshape(-1, 12).sum(axis=1)
    np.testing.assert_allclose(by_year[:16], [209 / 30] + [209 / 15] * 14 + [209 / 30], rtol=1e-12)
    np.testing.assert_allclose(by_year[16:], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.diff(a.undeducted), (capitalized - a.deducted)[:-1], atol=1e-9)
    # 2012 and 2017 premiums run over 10 years: 2012's last deduction is June 2022
    old = _acquisition_expense(np.zeros(120), first_projected_month("2018-12-31"), {2012: 120.0, 2017: 120.0})
    np.testing.assert_allclose(old.deducted[[0, 41, 42, 101, 102]], [2.0, 2.0, 1.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(old.deducted_within(36)[0], 36 + 36)


def test_past_acquisition_expense_is_estimated_from_the_policies_in_force():
    dates = {"valuation_date": VALUATION, "issue_date": "2015-07-01"}
    policy = {**_policy("a", count=1.0), **dates, "annual_premium": 1200.0}
    paid = acquisition_expense_by_year(pd.DataFrame([policy]), LTCProduct())
    assert paid[2015] == pytest.approx(0.077 * 600) and paid[2017] == pytest.approx(0.077 * 1200)
    assert paid[2018] == pytest.approx(0.092 * 1200) and list(paid) == list(range(2015, 2027))
    annuities = pd.DataFrame({"model_point_id": ["a", "b"], "issue_age": 60, "count": 1.0, "single_premium": 1e5,
                              "tax_qualified": [0, 1], **dates})
    assert acquisition_expense_by_year(annuities, MygaProduct()) == {2015: pytest.approx(1750.0)}
    assert _acquisition_shares(annuities, MygaProduct()).tolist() == [0.0209, 0.0]          # the IRA is exempt
    assert acquisition_expense_by_year(annuities, PrtProduct()) == {}
    undated = annuities.drop(columns=["issue_date", "valuation_date"])
    assert acquisition_expense_by_year(undated, MygaProduct()) is None

    class Unknown(MygaProduct):
        acquisition_expense_class = "variable"
    with pytest.raises(ValueError, match="acquisition_expense_class"):
        acquisition_expense_by_year(annuities, Unknown())


# ---------------------------------------------------------------------------
# The return
# ---------------------------------------------------------------------------

def _separate_return(ordinary, capital, stand_alone=False):
    """A return written year by year, apart from the one under test."""
    years = len(ordinary)
    tax, open_gain, losses, operating = np.zeros(years), np.zeros(years), {}, 0.0
    for y in range(years):
        left = abs(capital[y])
        if capital[y] >= 0:
            for k in sorted(losses):
                used = min(left, losses[k]) if y - k <= 5 else 0.0
                losses[k] -= used
                left -= used
            open_gain[y] = left
        else:
            for k in range(max(0, y - 3), y):
                used = min(left, open_gain[k])
                open_gain[k] -= used
                left -= used
                tax[y] -= 0.21 * used
            losses[y] = left
        income = ordinary[y] + open_gain[y]
        if stand_alone:
            used = min(operating, 0.8 * max(income, 0.0))
            operating += max(-income, 0.0) - used
            income = max(income, 0.0) - used
        tax[y] += 0.21 * income
    return tax


@pytest.mark.parametrize("stand_alone", [False, True])
def test_the_annual_return_agrees_with_one_written_separately(stand_alone):
    rng = np.random.default_rng(7)
    ordinary = rng.normal(100.0, 20.0, (15, 12)) if not stand_alone else np.vstack([np.full((2, 12), -90.0), np.full((13, 12), 60.0)])
    capital = rng.normal(0.0, 60.0, (15, 12))
    if stand_alone:
        capital = np.minimum(capital, 0.0)                         # losses only, so the two rules do not interact
    tax_return = TaxReturn(IncomeTax(stand_alone=stand_alone))
    monthly = np.array([[tax_return.month(2027 + y, ordinary[y, m], capital[y, m]) for m in range(12)] for y in range(15)])
    expected = _separate_return(ordinary.sum(axis=1), capital.sum(axis=1), stand_alone)
    np.testing.assert_allclose(monthly.sum(axis=1), expected, atol=1e-9)
    np.testing.assert_allclose([row["current_tax"] for row in tax_return.years()], expected, atol=1e-9)
    assert (capital.sum(axis=1) < 0).any()


def test_losses_are_used_only_as_the_law_lets_them():
    years = TaxReturn(IncomeTax())
    for y, gain in ((2027, 50.0), (2028, -80.0), (2029, 10.0), (2033, 5.0), (2034, 100.0)):
        years.month(y, 100.0, gain)
    rows = pd.DataFrame(years.years()).set_index("tax_year")
    assert rows["capital_losses_carried_back"].tolist() == [0, 50, 0, 0, 0]
    assert rows["capital_losses_used"].tolist() == [0, 0, 10, 5, 0]                        # 2028's loss is dead in 2034
    assert rows["unused_capital_losses"].tolist() == [0, 30, 20, 15, 0]
    together = TaxReturn(IncomeTax(capital_losses_at_once=True))
    assert together.month(2027, 100.0, -300.0) == pytest.approx(-42.0)
    alone = TaxReturn(IncomeTax(stand_alone=True))
    assert [alone.month(2027, -100.0, 0.0), alone.month(2028, 50.0, 0.0)] == [0.0, pytest.approx(0.21 * 10.0)]
    assert alone.unused_operating_losses == pytest.approx(60.0)
    with pytest.raises(ValueError, match="rate"):
        IncomeTax(rate=21)


# ---------------------------------------------------------------------------
# Assets and liabilities together
# ---------------------------------------------------------------------------

def _policy(mp_id, status="active", claim_duration=0, duration=120, count=100.0):
    return {"model_point_id": mp_id, "product": "ltc", "issue_age": 60, "gender": "Female", "count": count,
            "annual_premium": 2400.0, "benefit_monthly": 4500.0, "benefit_period_months": 60, "elimination_period_months": 3,
            "duration_months": duration, "status": status, "claim_duration_months": claim_duration}


def _basis():
    provider = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.004, AssumptionType.INCIDENCE: 0.006},
        continuance=0.97 ** np.arange(400))
    return Basis(name="stat", kind=BasisKind.STATUTORY, provider=provider, discount=DiscountCurve(annual_rate=0.04),
                 valuation_method=ValuationMethod.ONE_YEAR_PRELIM_TERM)


def _portfolio():
    def bond(name, par, coupon, maturity, **more):
        return {"asset_id": name, "asset_class": "bond", "par": par, "coupon_rate": coupon, "maturity_months": maturity,
                "rating": "A", **more}
    return pd.DataFrame([
        bond("short", 4e5, 0.03, 24), bond("long", 9e5, 0.06, 180, tax_basis=8.6e5), bond("muni", 6e5, 0.04, 90, tax_exempt=True),
        bond("written down", 3e5, 0.05, 60, book_value=2.7e5, tax_basis=3e5),
        {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 5e5, "coupon_rate": 0.055, "maturity_months": 120, "rating": "CM2",
         "sellable": False},
        {"asset_id": "cash", "asset_class": "cash", "par": 5e4},
    ])


def _strategy():
    return ReinvestmentStrategy(name="test", target_cash=0.0, sale_order="pro_rata", templates=(
        PurchaseTemplate("corporate", rating="A", maturity_months=60),
        PurchaseTemplate("municipal", rating="A", maturity_months=60, weight=0.5, terms={"tax_exempt": True})))


def _scenarios():
    flat = flat_economic_scenario(rate=0.04, spread=0.01, annual_default_rate=0.02, recovery_rate=0.4, name="flat")
    return {s.name: s for s in (flat, AssetShock("up", rate_shift=0.03).apply(flat), AssetShock("down", rate_shift=-0.02).apply(flat))}


@pytest.fixture(scope="module")
def block():
    points = pd.DataFrame([{**_policy("a", count=200.0), "valuation_date": VALUATION},
                           {**_policy("c", "claim", 10, count=150.0), "valuation_date": VALUATION}])
    liability = ProjectionEngine(horizon_months=240).project(points, _with_tax(_basis()))
    engine = AssetProjectionEngine(horizon_months=HORIZON + 1, opening_imr=2e4)

    def run(**options):
        return project_alm(liability, _portfolio(), _scenarios(), _strategy(), engine, size_to_reserve=1.05,
                           **{**BEFORE_TAX, **options})
    return liability, engine, run


@pytest.fixture(scope="module")
def taxed(block):
    return block[2](income_tax=IncomeTax(), imr_limits=ImrLimits())


def test_surplus_rolls_forward_after_tax(taxed):
    for name in taxed.meta["scenarios"]:
        f = taxed.scenario(name)
        moved = (f["net_income"] + f["admitted_deferred_tax"].shift(-1) - f["admitted_deferred_tax"]
                 - f["nonadmitted_imr"].shift(-1) + f["nonadmitted_imr"])[:-1]
        np.testing.assert_allclose(np.diff(f["surplus"]), moved, atol=1e-6, err_msg=name)
        rebuilt = (f["asset_book_value"] - f["imr_balance"] - f["nonadmitted_imr"] - f["total_reserve"] - f["current_tax_payable"]
                   + f["admitted_deferred_tax"])
        np.testing.assert_allclose(f["surplus"], rebuilt, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(np.diff(f["current_tax_payable"]), (f["current_tax"] - f["tax_paid"])[:-1], atol=1e-6)
    up = taxed.scenario("flat+up")
    assert up["realized_loss_in_income"].min() < 0 and up["nonadmitted_imr"].max() > 0       # every term is in play


def test_total_tax_is_21_percent_of_income_apart_from_exempt_interest_and_unused_losses(taxed):
    for name in taxed.meta["scenarios"]:
        f, assets = taxed.scenario(name), taxed.assets[name].frame
        months = assets.groupby("month")[["realized_gain_loss", "imr_amortization"]].sum()
        gains, released = (months[c].to_numpy()[1:] for c in months)
        exempt = assets[assets["asset_id"].isin(["muni", "purchase_municipal"])].groupby("month")["investment_income"].sum().to_numpy()[1:]
        income = (f["statutory_earnings"] - f["realized_loss_in_income"]).to_numpy()[:-1] - released + gains
        unused = np.diff(f["unused_capital_losses"])
        gap = (f["current_tax"].to_numpy()[:-1] - np.diff(f["deferred_tax_asset"]) - 0.21 * (income - 0.7 * exempt + unused))
        years = f["tax_year"].to_numpy()[:-1]
        dead = np.flatnonzero(np.abs(gap) > 1e-6)                     # only a loss dying in January, five years on
        assert all(years[t] != years[t - 1] and gap[t] > 0 for t in dead), name
        assert exempt.sum() > 0


def test_the_return_by_year_adds_up_and_agrees_with_one_written_separately(taxed):
    r = taxed.tax_returns
    lines = (r["operating_cash_flow"] + r["taxable_investment_income"] - r["ordinary_default_loss"] - r["tax_reserve_increase"]
             + r["acquisition_expense_capitalized"] - r["acquisition_expense_deducted"])
    np.testing.assert_allclose(r["ordinary_income"], lines, atol=1e-6)
    np.testing.assert_allclose(r["current_tax"], 0.21 * r["taxable_income"], atol=1e-6)
    assert (r["ordinary_default_loss"] > 0).all()                                            # the mortgage loan's
    for name, years in r.groupby("scenario"):
        assert years["tax_year"].tolist() == list(range(2027, 2037))
        tax = _separate_return(years["ordinary_income"].to_numpy(), years["capital_gains"].to_numpy())
        np.testing.assert_allclose(years["current_tax"], tax, atol=1e-6)
        np.testing.assert_allclose(years["net_income"].sum(), taxed.scenario(name)["net_income"].sum(), atol=1e-6)


def test_tax_paid_inside_the_loop_is_the_run_with_that_tax_as_an_outflow(block, taxed):
    _, engine, _ = block
    res = taxed.assets["flat+up"]
    totals = res.frame.groupby("month")[["external_cashflow", "income_tax_paid", "net_asset_cashflow", "cash_balance"]].sum()
    assert totals["income_tax_paid"].abs().sum() > 0
    again = engine.project(taxed.asset_inventory, _scenarios()["flat+up"], _strategy(),
                           external_cashflows=(totals["external_cashflow"] - totals["income_tax_paid"]).to_numpy())
    columns = ["book_value", "market_value", "investment_income", "realized_gain_loss"]
    pd.testing.assert_frame_equal(res.total_by_month(columns), again.total_by_month(columns), rtol=1e-9)
    np.testing.assert_allclose(np.diff(totals["cash_balance"]), totals["net_asset_cashflow"].to_numpy()[1:], atol=1e-6)


def test_worker_processes_and_collapsed_rows_give_the_same_tax(block, taxed):
    liability, engine, _ = block
    options = dict(size_to_reserve=1.05, rbc=None)                                          # tax and the IMR limits are the defaults
    spread = project_alm(liability, _portfolio(), _scenarios(), _strategy(), engine, workers=2, **options)
    pd.testing.assert_frame_equal(spread.frame, taxed.frame)
    pd.testing.assert_frame_equal(spread.tax_returns, taxed.tax_returns)
    whole = taxed.assets["flat+up"]
    entry = ImrEntry(tax_rate=0.21, losses_to_income_from=13)
    by_rating = engine.project(taxed.asset_inventory, _scenarios()["flat+up"], _strategy(), detail="rating", imr_entry=entry)
    by_asset = engine.project(taxed.asset_inventory, _scenarios()["flat+up"], _strategy(), imr_entry=entry)
    columns = ["realized_gain_loss", "realized_loss_in_income", "imr_balance"]
    pd.testing.assert_frame_equal(by_rating.total_by_month(columns), by_asset.total_by_month(columns), rtol=1e-9)
    assert whole.frame["realized_loss_in_income"].min() < 0


def test_a_zero_rate_gives_the_results_before_tax(block):
    _, _, run = block
    before, zero = run(), run(income_tax=IncomeTax(rate=0.0))
    assert before.tax_returns is None and "net_income" not in before.frame
    pd.testing.assert_frame_equal(zero.frame[before.frame.columns], before.frame)
    np.testing.assert_allclose(zero.frame["net_income"], zero.frame["statutory_earnings"], equal_nan=True)


def test_a_given_tax_basis_is_taxed_as_the_holding_runs_off(block):
    """The difference between book value and tax basis is deferred tax at the start and has all
    been taken into the return once the holding is gone."""
    _, _, run = block
    with_basis = run(income_tax=IncomeTax())
    lines = with_basis.assets["flat"].income_tax
    sized = with_basis.asset_inventory.set_index("asset_id")
    opening = (sized.loc["long", "par"] - sized.loc["long", "tax_basis"]
               + sized.loc["written down", "book_value"] - sized.loc["written down", "tax_basis"])
    assert lines["basis_difference"].iloc[0] == pytest.approx(opening, rel=1e-9)
    assert sized.loc["long", "tax_basis"] / sized.loc["long", "par"] == pytest.approx(8.6 / 9)   # sized with the book value
    # "written down" matures in month 60, so what is left then is the "long" bond's
    long = with_basis.assets["flat"].frame.query("asset_id == 'long'").set_index("month")["par_outstanding"]
    left = (sized.loc["long", "par"] - sized.loc["long", "tax_basis"]) * long / sized.loc["long", "par"]
    np.testing.assert_allclose(lines["basis_difference"].to_numpy()[60:], left.to_numpy()[60:], rtol=1e-9)


def test_deferred_tax_is_admitted_by_reversal_surplus_and_rbc(block):
    _, _, run = block
    f = {rbc: run(income_tax=IncomeTax(), rbc_ratio=rbc).scenario("flat") for rbc in (4.0, 2.5, 1.5)}
    for rbc, share in ((4.0, 0.15), (2.5, 0.10), (1.5, 0.0)):
        admitted, gross = f[rbc]["admitted_deferred_tax"], f[rbc]["deferred_tax_asset"]
        before = f[rbc]["surplus"] - admitted
        assert (admitted <= np.maximum(share * np.maximum(before, 0.0), 0.0) + 1e-6).all()
        assert (admitted <= np.maximum(gross, 0.0) + 1e-6).all()
    assert (f[4.0]["admitted_deferred_tax"] >= f[2.5]["admitted_deferred_tax"] - 1e-6).all()
    assert f[4.0]["admitted_deferred_tax"].iloc[0] > f[2.5]["admitted_deferred_tax"].iloc[0] > 0


def test_a_deferred_tax_liability_is_held_in_full():
    bond = {"asset_id": "b", "asset_class": "bond", "par": 1e6, "coupon_rate": 0.04, "maturity_months": 240, "rating": "A",
            "tax_basis": 5e5}
    alm = project_alm(_table(24), pd.DataFrame([bond]), flat_economic_scenario(rate=0.04, name="flat"), _strategy(),
                      AssetProjectionEngine(horizon_months=25), valuation_date=VALUATION, rbc_ratio=1.0, rbc=None,
                      income_tax=IncomeTax(opening_acquisition_expense={}))
    f = alm.scenario("flat")
    assert f["deferred_tax_asset"].iloc[0] == f["admitted_deferred_tax"].iloc[0] == pytest.approx(-0.21 * 5e5)
    assert f["surplus"].iloc[0] == pytest.approx(1e6 - 0.21 * 5e5)


# ---------------------------------------------------------------------------
# The limits on a negative IMR
# ---------------------------------------------------------------------------

def test_a_negative_imr_counts_up_to_ten_percent_of_surplus():
    limits = ImrLimits()
    imr, surplus = np.array([5.0, -5.0, -20.0, -20.0]), np.array([100.0, 100.0, 100.0, 10.0])
    np.testing.assert_allclose(limits.nonadmitted(imr, surplus, 4.0), [0.0, 0.0, 20.0 - 8.0, 20.0])
    np.testing.assert_allclose(limits.nonadmitted(imr, surplus, 3.0), [0.0, 5.0, 20.0, 20.0])
    # asset month 12 ends on December 31, 2027; month 13 is January 2028
    assert limits.losses_to_income_month(VALUATION) == 13
    assert limits.losses_to_income_month("2029-06-30") == 0
    assert ImrLimits(liquidity_losses_to_income_from=None).losses_to_income_month(VALUATION) is None


def test_from_2028_liquidity_losses_go_to_income_and_gains_stay_deferred(block):
    _, _, run = block
    before, limited = run(), run(imr_limits=ImrLimits())
    for name in ("flat+up", "flat+down"):
        a, b = before.scenario(name), limited.scenario(name)
        pd.testing.assert_series_equal(a["asset_book_value"], b["asset_book_value"])        # an accounting change only
        realized = before.assets[name].total_by_month(["realized_gain_loss"])["realized_gain_loss"].to_numpy()[1:]
        loss = b["realized_loss_in_income"].to_numpy()[:-1]
        assert (loss[:12] == 0.0).all()
        by_row = before.assets[name].frame.query("month >= 13")["realized_gain_loss"]
        assert loss.sum() == pytest.approx(np.minimum(by_row, 0.0).sum(), abs=1e-6)
        rows = b["statutory_earnings"].to_numpy()[:-1] - np.diff(b["nonadmitted_imr"])
        np.testing.assert_allclose(np.diff(b["surplus"]), rows, atol=1e-6)
        assert abs(realized.sum()) > 0
    assert limited.scenario("flat+up")["surplus"].iloc[24] < before.scenario("flat+up")["surplus"].iloc[24]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def test_what_a_run_with_tax_needs(block):
    liability, engine, _ = block
    args = (_portfolio(), _scenarios()["flat"], _strategy(), engine)
    tax, limits = {**BEFORE_TAX, "income_tax": IncomeTax()}, {**BEFORE_TAX, "imr_limits": ImrLimits()}
    for option in (tax, limits):                                             # a table does not say when it was valued
        with pytest.raises(ValueError, match="valuation_date"):
            project_alm(liability.frame, *args, **option)
    plain = ProjectionEngine(horizon_months=240).project(pd.DataFrame([_policy("a")]), _basis())
    with pytest.raises(ValueError, match="TaxReserveRules.*income_tax=None"):
        project_alm(plain, *args, valuation_date=VALUATION, **tax)
    with pytest.raises(ValueError, match="opening_acquisition_expense"):
        project_alm(liability.frame, *args, valuation_date=VALUATION, **tax)
    given = project_alm(liability.frame, *args, valuation_date=VALUATION,
                        **{**tax, "income_tax": IncomeTax(opening_acquisition_expense={2026: 180.0})})
    assert given.frame["undeducted_acquisition_expense"].iloc[0] == pytest.approx(174.0)


def test_a_run_that_keeps_only_totals_has_the_same_tax_columns(block):
    liability, _, _ = block
    points = pd.DataFrame([{**_policy("a", count=200.0), "valuation_date": VALUATION},
                           {**_policy("c", "claim", 10, count=150.0), "valuation_date": VALUATION}])
    table = ProjectionEngine(horizon_months=240, chunk_size=1).project_segments(points, _with_tax(_basis()))
    pd.testing.assert_frame_equal(liability_series(table), liability_series(liability), rtol=1e-9)
    assert table.attrs["acquisition_expense_by_year"] == pytest.approx(liability.meta["acquisition_expense_by_year"])


def test_the_months_of_a_tax_year():
    assert first_projected_month("2026-12-31") == 12 * 2027                 # January
    assert first_projected_month("2027-02-28") == 12 * 2027 + 2             # March
    assert first_projected_month("2027-06-30") == 12 * 2027 + 6             # July
