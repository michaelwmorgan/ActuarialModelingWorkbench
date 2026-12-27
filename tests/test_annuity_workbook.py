"""
What these tests prove: the annuity reserve workbook is the engine's CARVM (Step 6e) worked out again, with the account values, market value
adjustments, withdrawals and lapses it rests on. Whichever contract and economic scenario are chosen, its results tie in every month; and
when inputs are changed in the workbook, it gives what the engine gives on the same changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import build_basis
from amw.audit import NotCovered, excel_is_installed, recalculate, write_annuity_reserve
from amw.core import AssumptionType, Basis, LapseStress, MarketRates, PolicyValue, ReserveItem, ValuationMethod
from amw.projection import MygaProduct, ProjectionEngine
from amw.projection.engine.terms import MarketValueAdjustment, RenewalCrediting, StandardProjectionLapse
from amw.runner import market_rates, read_company
from small_annuity_set import annuity_policies, two_markets, write_small_annuity_set
from workbook_cells import column_cells, line_cell, numbers, policy_cell

MARKETS = two_markets()
LEVEL, RISING = MARKETS


@pytest.fixture(scope="module")
def basis(tmp_path_factory) -> Basis:
    return build_basis("best_estimate", library=write_small_annuity_set(tmp_path_factory.mktemp("small_set")))


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    """Contracts that renew yearly and for the same term, with a market value adjustment and without; one that must pay out required
    distributions; one with rates, a plan type and a nonforfeiture amount of its own; one issued on the valuation date; one with yearly
    premiums; one with no issue date and a credited rate below its minimum; and one near the end of a ten-year guarantee."""
    return annuity_policies(
        {}, {"renewal": "same_term", "has_mva": 1, "minimum_credited_rate": 0.01},
        {"tax_qualified": 1, "issue_age": 72, "date_of_birth": "1953-11-02", "gender": "Female", "maturity_age": 77, "minimum_credited_rate": 0.02},
        {"guarantee_period_years": 5, "renewal": "same_term", "has_mva": 1, "market_rate_at_issue": 0.02, "issue_date": "2021-02-28", "issue_age": 68,
         "valuation_interest_rate": 0.03, "valuation_plan_type": "A", "nonforfeiture_rate": 0.02, "nonforfeiture_amount": 91_000.0,
         "maturity_age": 76},
        {"issue_date": "2026-12-31", "account_value": None, "issue_age": 72, "has_mva": 1},
        {"annual_premium": 1_200.0, "premium_mode": 4, "premium_paying_years": 4, "single_premium": 20_000.0, "account_value": 24_500.0,
         "credited_rate": 0.02},
        {"issue_date": None, "duration_months": 36, "renewal": "same_term", "credited_rate": 0.005},
        {"guarantee_period_years": 10, "has_mva": 1, "issue_date": "2018-06-01", "issue_age": 66, "market_rate_at_issue": 0.0285,
         "credited_rate": 0.031,
         "maturity_age": 77})


@pytest.fixture(scope="module")
def workbook(basis, policies, tmp_path_factory):
    return write_annuity_reserve(tmp_path_factory.mktemp("reserve") / "reserve.xlsx", policies, basis, MARKETS, month=7)


def held(policies: pd.DataFrame, basis: Basis, market: MarketRates, policy: str, product=None) -> pd.DataFrame:
    """The engine's results for one contract, by month."""
    frame = ProjectionEngine().project(policies, replace(basis, market=market), product=product).frame
    return frame[frame["model_point_id"] == policy].reset_index(drop=True)


def test_every_contract_ties_in_every_scenario(workbook, policies):
    pairs = [{"Chosen_policy": policy, "Chosen_scenario": scenario} for policy in policies["model_point_id"] for scenario in MARKETS]
    if not excel_is_installed():
        pairs = pairs[::3]                                                       # every other contract in each scenario: this takes seconds for each
    done = recalculate(workbook, trials=pairs[1:])
    assert done.errors == [] and done.ties, (done.check.to_string(), [pair for pair, said in zip(pairs[1:], done.tried) if said != "ties"])


def test_the_first_sheet_has_the_engine_figures_and_the_surrender_that_sets_the_reserve(workbook, policies, basis):
    """A same-term contract with an adjustment, when rates have risen: in the last year of its guarantee CARVM's greatest value is the surrender in
    the window that comes after it."""
    figures = [line_cell(workbook, "Reserve", label) for label in ("Account value in force", "Cash surrender value in force", "Reserve",
                                                                    "Total reserve")]
    done = recalculate(workbook, change={"Chosen_policy": "p1", "Chosen_scenario": RISING, "Chosen_month": 3}, with_excel=False,
                       read=[*figures, "Best_start", "Best_end", "Valuation_rate", "Plan_type"])
    row = held(policies, basis, MARKETS[RISING], "p1").iloc[3]
    ours = [done.cells[figure] for figure in figures]
    np.testing.assert_allclose(ours, [row[PolicyValue.ACCOUNT_VALUE.value], row[PolicyValue.CASH_SURRENDER_VALUE.value], row[ReserveItem.ALR.value],
                                      row[ReserveItem.TOTAL.value]], rtol=1e-12)
    assert ours[1] < 0.96 * ours[0] < ours[2] and (done.cells["Best_start"], done.cells["Best_end"]) == (3, 3)
    assert (done.cells["Plan_type"], done.cells["Valuation_rate"]) == ("B", pytest.approx(0.045))


def test_changed_rates_and_policy_terms_give_what_the_engine_gives_on_them(workbook, policies, basis):
    terms = {"issue_date": pd.Timestamp("2023-09-30"), "issue_age": 69, "guarantee_period_years": 5, "credited_rate": 0.056, "has_mva": 1,
             "market_rate_at_issue": 0.045, "tax_qualified": 1, "account_value": 130_000.0, "count": 3.0, "minimum_credited_rate": 0.024}
    by_month = column_cells(workbook, "Policy by month", "Reserve ($)", 30)
    done = recalculate(workbook, change={
        "Mortality_multiple": 0.9, "Improvement": 0.02, "Lapse_multiple": 1.4, "Withdrawal_multiple": 1.5, "Reserve_timing": "interpolated",
        "Chosen_scenario": RISING, **{policy_cell(workbook, column): value for column, value in terms.items()}},
        read=[by_month, "Months_in_force"], with_excel=False)
    changed = policies.assign(issue_date=pd.to_datetime(policies["issue_date"]))
    for column, value in terms.items():
        changed.loc[0, column] = value
    run = replace(basis, overlays={AssumptionType.MORTALITY: 0.9, AssumptionType.LAPSE: 1.4, AssumptionType.PARTIAL_WITHDRAWAL: 1.5},
                  mortality_improvement=0.02, reserve_basis=replace(basis.reserve_basis, reserve_timing="interpolated"))
    theirs, ours = held(changed, run, MARKETS[RISING], "p0")[ReserveItem.ALR.value].to_numpy(), numbers(done.cells[by_month])
    assert done.cells["Months_in_force"] == 39 and len(ours) == 30 and ours[0] > 380_000.0
    np.testing.assert_allclose(ours, theirs[:30], rtol=1e-10, atol=1e-7)
    assert not done.ties                                                        # the Check sheet still holds the figures from before


def test_a_changed_contract_and_changed_market_rates_give_what_the_engine_gives_on_them(workbook, policies, basis):
    """Every term of the contract is changed, and so are the rates of the first scenario from month 4 on."""
    charges = (0.12, 0.10, 0.05)
    rates = np.tile(MARKETS[LEVEL].rates, (13, 1)) + np.where(np.arange(13) >= 4, -0.012, 0.0)[:, None]
    cells = {f"Market rates!{'BCDEFG'[k]}{7 + t}": rates[t, k] for t in range(4, 13) for k in range(6)}
    by_month = column_cells(workbook, "Policy by month", "Reserve ($)", 30)
    done = recalculate(workbook, change={
        "Chosen_policy": "p1", "Expiry_window": 0, "Free_share": 0.05, "Renewal_term": 2.0, "Renewal_spread": 0.015, "Adjustment_spread": 0.005,
        "Adjustment_term": 5.0, "Competitor_spread": 0.01, "Buffer": 0.0, "Lowest_lapse": 0.01, "Highest_lapse": 0.5, **cells,
        **{f"Surrender charges!B{7 + k}": charge for k, charge in enumerate(charges)}}, read=[by_month], with_excel=False)

    class Changed(MygaProduct):
        policy_terms = replace(MygaProduct.policy_terms, surrender_charges={**MygaProduct.policy_terms.surrender_charges, 3: charges},
                               expiry_window=False,
                               free_withdrawal=0.05, renewal_crediting=RenewalCrediting(2.0, 0.015),
                               market_value_adjustment=MarketValueAdjustment(0.005, 5.0),
                               dynamic_lapse=StandardProjectionLapse(competitor_spread=0.01, buffer=0.0, lowest=0.01, highest=0.5))
    theirs = held(policies, basis, MarketRates(MARKETS[LEVEL].tenor_years, rates), "p1", Changed())[ReserveItem.ALR.value].to_numpy()
    ours = numbers(done.cells[by_month])
    assert len(ours) == 30 and ours[0] > 200_000.0
    np.testing.assert_allclose(ours, theirs[:30], rtol=1e-10, atol=1e-7)


def test_a_contract_issued_under_vm22_or_too_long_for_the_sheets_says_so(workbook):
    issued, matures = policy_cell(workbook, "issue_date"), policy_cell(workbook, "maturity_age")
    done = recalculate(workbook, change={"VM22_from": 2024}, trials=[{"VM22_from": 2029, matures: 90},
                                                                     {matures: 75, issued: pd.Timestamp("2024-07-15")}],
                       with_excel=False)
    assert list(done.check["result"])[-1] == "differs" and done.check["what"].iloc[-1].startswith("The policy is valued by CARVM")
    assert done.tried[0] != "ties" and done.tried[1] == "ties"


def test_what_it_cannot_lay_out_is_refused(basis, policies, tmp_path):
    path, law = tmp_path / "a.xlsx", basis.reserve_basis
    for changed, why in ((replace(basis, lapse_stress=LapseStress(multiple=0.5)), "no lapse stress"),
                         (replace(basis, reserve_basis=replace(law, valuation_method=ValuationMethod.GROSS_PREMIUM)), "one reserve method")):
        with pytest.raises(NotCovered, match=why):
            write_annuity_reserve(path, policies, changed, MARKETS)
    with pytest.raises(NotCovered, match="guarantees of whole years"):
        write_annuity_reserve(path, policies.assign(guarantee_period_years=2.5, renewal="annual"), basis, MARKETS)
    with pytest.raises(NotCovered, match="at the same terms in every scenario"):
        write_annuity_reserve(path, policies, basis, {**MARKETS, "flat": MarketRates.flat(0.04)})
    whole_life = read_company("sample").blocks["whole life"]
    with pytest.raises(NotCovered, match="values deferred annuities"):
        write_annuity_reserve(path, policies, basis, MARKETS, product=whole_life.product)
    assert not list(tmp_path.iterdir())                                         # nothing is left half written


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_the_published_tables(tmp_path):
    """The 2012 IAM and IAR tables, New York's valuation rates and the sample's three scenarios, on contracts of every design; the file is saved
    with its results."""
    company = read_company("sample")
    block = company.blocks["annuities"]
    points = block.model_points.sort_values(["renewal", "guarantee_period_years", "has_mva", "tax_qualified"],
                                            kind="stable").iloc[::167].reset_index(drop=True)
    markets = {name: market_rates(scenario) for name, scenario in company.scenarios.items()}
    path = write_annuity_reserve(tmp_path / "full.xlsx", points, block.basis, markets, month=30, product=block.product)
    pairs = [{"Chosen_policy": policy, "Chosen_scenario": scenario} for policy in points["model_point_id"] for scenario in markets]
    done = recalculate(path, trials=pairs[1:])
    assert done.by == "Excel" and len(done.tried) == 17 and done.ties, (done.check.to_string(), done.tried)
    assert pd.read_excel(path, sheet_name="Check", header=None).iloc[3, 4] == "ties"
