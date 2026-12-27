"""
What these tests prove: the pension reserve workbook is the engine's Steps P1 to P8 worked out again, from the census to the reserve. Whichever
certificate and economic scenario are chosen, its results tie in every month; and when inputs are changed in the workbook, it gives what the engine
gives on the same changes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import build_basis
from amw.audit import NotCovered, excel_is_installed, recalculate, write_pension_reserve
from amw.core import AssumptionType, Basis, CashFlow, MarketRates, Occupancy, ReserveItem, ValuationMethod
from amw.projection import ProjectionEngine, PrtProduct
from amw.projection.engine.terms import PayoutAnnuityTerms
from amw.runner import read_company
from small_annuity_set import two_markets
from small_pension_set import pension_certificates, short_published_tables, write_small_pension_set  # noqa: F401 (a fixture)
from workbook_cells import column_cells, line_cell, numbers, policy_cell

pytestmark = pytest.mark.usefixtures("short_published_tables")
MARKETS = two_markets()
LEVEL, RISING = MARKETS
MONTHS = 60


@pytest.fixture(scope="module")
def basis(tmp_path_factory) -> Basis:
    return build_basis("best_estimate", library=write_small_pension_set(tmp_path_factory.mktemp("small_set")))


@pytest.fixture(scope="module")
def certificates() -> pd.DataFrame:
    return pension_certificates(
        # in payment to two lives, with increases and months certain
        {"collar": "blue", "date_of_birth": "1961-08-31", "survivor_percentage": 0.5, "joint_date_of_birth": "1963-02-10", "certain_period_years": 5,
         "benefit_increase_rate": 0.02},
        # not in payment: can choose when, on the plan's equivalent reduction, or take a lump sum
        {"member_status": "deferred", "benefit_start_date": None, "gender": "Female", "date_of_birth": "1965-03-20", "survivor_percentage": 0.75,
         "earliest_retirement_age": 62, "normal_retirement_age": 64, "certain_period_years": 1, "lump_sum_share": 0.35,
         "benefit_increase_rate": 0.015,
         "count": 2.0},
        # the same, with the plan's own reduction, and the record's own share married, share to a spouse and expected age
        {"member_status": "deferred", "benefit_start_date": None, "date_of_birth": "1963-01-05", "married": 0.6,
         "preretirement_survivor_percentage": 1.0,
         "early_retirement_reduction": 0.05, "earliest_retirement_age": 62, "expected_retirement_age": 64.5, "collar": "unknown"},
        # not in payment, with its date settled; and retired, with a first payment to come
        {"member_status": "deferred", "benefit_start_date": "2027-04-01", "date_of_birth": "1962-03-15", "lump_sum_share": 0.5,
         "joint_date_of_birth": "1964-12-01"},
        {"benefit_start_date": "2026-11-01", "date_of_birth": "1962-07-01", "survivor_percentage": 1.0, "joint_gender": "F",
         "certain_period_years": 2},
        # a survivor's own pension, with no date of birth; and the rest of a certain period
        {"member_status": "beneficiary", "gender": "F", "issue_date": "2025-09-30", "certain_period_years": 4.5},
        {"member_status": "certain_only", "gender": None, "benefit_start_date": "2022-09-01", "certain_period_years": 7},
        # bought on the valuation date, in a jumbo contract; and past the normal age, on a valuation rate of its own
        {"issue_date": "2026-06-30", "issue_age": 65, "single_premium": 60_000.0, "contract_premium": 300_000_000.0},
        {"member_status": "deferred", "benefit_start_date": None, "date_of_birth": "1960-10-10", "lump_sum_share": 0.25,
         "valuation_interest_rate": 0.031})


@pytest.fixture(scope="module")
def workbook(basis, certificates, tmp_path_factory, short_published_tables):  # noqa: F811
    return write_pension_reserve(tmp_path_factory.mktemp("reserve") / "reserve.xlsx", certificates, basis, MARKETS, month=3)


def held(certificates: pd.DataFrame, basis: Basis, market: Optional[MarketRates], certificate: str, product=None) -> pd.DataFrame:
    """The engine's results for one certificate, by month."""
    frame = ProjectionEngine().project(certificates, replace(basis, market=market), product=product).frame
    return frame[frame["model_point_id"] == certificate].reset_index(drop=True)


def reserve_and_pensions(workbook, rows: int = MONTHS):
    return column_cells(workbook, "Reserve by month", "Total reserve ($)", rows), column_cells(workbook, "Payments", "Pensions paid ($)", rows)


def test_every_certificate_ties_in_every_scenario(workbook, certificates):
    pairs = [{"Chosen_policy": one, "Chosen_scenario": scenario} for one in certificates["model_point_id"] for scenario in MARKETS]
    if not excel_is_installed():
        pairs = pairs[::4]                                                       # five of them, of five kinds: each takes ten seconds
    done = recalculate(workbook, trials=pairs[1:])
    assert done.errors == [] and done.ties, (done.check.to_string(), [pair for pair, said in zip(pairs[1:], done.tried) if said != "ties"])


def test_the_first_sheet_has_the_engine_figures_and_who_they_are_held_for(workbook, certificates, basis):
    """A member who takes a lump sum in a month when rates have risen: the lump sum is due, and what is left is for members and spouses."""
    month = 9                                                                    # in which the member reaches 62 and is expected to retire
    figures = [line_cell(workbook, "Reserve", label) for label in ("Pensions paid in the month", "Reserve before they are paid", "Lump sums due",
                                                                    "Total reserve")]
    ends = ("Not yet in payment: the member and a spouse", "In payment: a spouse widowed before the pension began")
    alive, held_for = (":".join((line_cell(workbook, "Reserve", ends[0], column), line_cell(workbook, "Reserve", ends[1], column).split("!")[1]))
                       for column in "BD")
    done = recalculate(workbook, change={"Chosen_policy": "p1", "Chosen_scenario": RISING, "Chosen_month": month}, with_excel=False,
                       read=[*figures, alive, held_for, "First_month", "Expected_age", "Valuation_rate", "Rate_bucket"])
    row = held(certificates, basis, MARKETS[RISING], "p1").iloc[month]
    paid, reserve, due, total = (done.cells[figure] for figure in figures)
    np.testing.assert_allclose([paid, reserve, due, total], [row[CashFlow.ANNUITY_PAYMENT.value], row[ReserveItem.ALR.value],
                                                             row[ReserveItem.DLR.value],
                                                             row[ReserveItem.TOTAL.value]], rtol=1e-12)
    assert due > 40_000.0 and done.cells["First_month"] == month and done.cells["Expected_age"] == 62
    lives, dollars = (done.cells[cells][:, 0].astype(float) for cells in (alive, held_for))
    assert dollars.sum() == pytest.approx(reserve) and lives.sum() == pytest.approx(row[Occupancy.ACTIVE.value])
    assert (lives[:3] == 0.0).all() and lives[3] > 1.2 and lives[7] > 0.0         # nobody waits; two lives are paid, and spouses widowed before
    assert (done.cells["Rate_bucket"], done.cells["Valuation_rate"]) == ("D", pytest.approx(0.05))       # bought in the third quarter of 2024


def test_changed_terms_and_assumptions_give_what_the_engine_gives_on_them(workbook, certificates, basis, tmp_path):
    """The census record of a member who can choose when to retire, what its blanks stand for, the plan's basis, the run's mortality and the age the
    reserve is worked out at."""
    terms = {"date_of_birth": pd.Timestamp("1963-11-30"), "gender": "Male", "benefit_monthly": 1_450.0, "benefit_increase_rate": 0.03,
             "certain_period_years": 2.0, "survivor_percentage": 0.0, "normal_retirement_age": 65, "lump_sum_share": 0.6, "count": 3.0,
             "valuation_interest_rate": 0.0425}
    given = {"Mortality_multiple": 0.9, "Improvement": 0.02, "Married_share": 0.5, "Spouse_gap": 2.0, "Usual_preretirement_share": 0.75,
             "Plan_interest": 0.04, "Segment_1": 0.04, "Segment_2": 0.05, "Segment_3": 0.06, "Retirement_choice": "expected"}
    read = reserve_and_pensions(workbook)
    done = recalculate(workbook, change={"Chosen_policy": "p1", "Chosen_scenario": RISING, **given,
                                         **{policy_cell(workbook, column, 1): value for column, value in terms.items()}}, read=read, with_excel=False)
    changed = certificates.assign(date_of_birth=pd.to_datetime(certificates["date_of_birth"]))
    for column, value in terms.items():
        changed.loc[1, column] = value
    (tmp_path / "set").mkdir()
    run = build_basis("best_estimate", library=write_small_pension_set(tmp_path / "set", 0.04, (0.04, 0.05, 0.06)),
                      stress={AssumptionType.MORTALITY: 0.9})
    run = replace(run, mortality_improvement=0.02, reserve_basis=replace(run.reserve_basis, deferred_retirement_age="expected"))

    class Changed(PrtProduct):
        payout_terms = PayoutAnnuityTerms(married_share=0.5, spouse_age_gap_years=2.0, preretirement_survivor_share=0.75)
    theirs = held(changed, run, MARKETS[RISING], "p1", Changed())
    for cells, column in zip(read, (ReserveItem.TOTAL.value, CashFlow.ANNUITY_PAYMENT.value)):
        ours = numbers(done.cells[cells])
        assert len(ours) == MONTHS and ours.max() > 500.0
        np.testing.assert_allclose(ours, theirs[column].to_numpy()[:MONTHS], rtol=1e-10, atol=1e-7)
    assert not done.ties                                                        # the Check sheet still holds the figures from before


def test_changed_market_rates_and_tables_give_what_the_engine_gives_on_them(workbook, certificates, basis):
    """Rates that rise further move the lump sum of a member who retires in month 9; and the reserve has members retire at the normal age."""
    rates = MARKETS[RISING].rates + np.where(np.arange(13) >= 5, 0.01, 0.0)[:, None]
    cells = {f"Market rates!{'HIJKLM'[k]}{7 + t}": rates[t, k] for t in range(5, 13) for k in range(6)}
    due = column_cells(workbook, "Reserve by month", "Lump sums due ($)", 12)
    total = reserve_and_pensions(workbook)[0]
    done = recalculate(workbook, change={"Chosen_policy": "p3", "Chosen_scenario": RISING, **cells}, read=[due], with_excel=False)
    theirs = held(certificates, basis, MarketRates(MARKETS[RISING].tenor_years, rates), "p3")[ReserveItem.DLR.value].to_numpy()
    before = held(certificates, basis, MARKETS[RISING], "p3")[ReserveItem.DLR.value].to_numpy()
    np.testing.assert_allclose(numbers(done.cells[due]), theirs[:12], rtol=1e-12)
    assert np.flatnonzero(theirs).tolist() == [9] and theirs[9] < 0.98 * before[9]
    normal = replace(basis, reserve_basis=replace(basis.reserve_basis, deferred_retirement_age="normal"))
    done = recalculate(workbook, change={"Chosen_policy": "p2", "Retirement_choice": "normal"}, read=[total], with_excel=False)
    np.testing.assert_allclose(numbers(done.cells[total]), held(certificates, normal, MARKETS[LEVEL],
                                                                "p2")[ReserveItem.TOTAL.value].to_numpy()[:MONTHS],
                               rtol=1e-10, atol=1e-7)


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_a_certificate_bought_under_vm22_or_too_young_for_the_sheets_says_so(workbook):
    done = recalculate(workbook, change={"VM22_from": 2024}, trials=[
        {"VM22_exempt": 1}, {policy_cell(workbook, "date_of_birth"): pd.Timestamp("1975-01-01")},
        {policy_cell(workbook, "date_of_birth"): pd.Timestamp("1961-08-31")}])
    assert list(done.check["result"])[-1] == "differs" and done.check["what"].iloc[-1].startswith("The certificate is valued by the formula reserve")
    assert done.tried[0] == "ties" and done.tried[1] != "ties" and done.tried[2] == "ties"


def test_without_scenarios_lump_sums_are_worked_out_on_the_rates_as_they_are(basis, certificates, tmp_path):
    path = write_pension_reserve(tmp_path / "one.xlsx", certificates, basis)
    with pd.ExcelFile(path) as file:
        assert "Market rates" not in file.sheet_names
    if excel_is_installed():
        done = recalculate(path, trials=[{"Chosen_policy": one} for one in ("p1", "p3", "p8")])
        assert done.ties, (done.check.to_string(), done.tried)


def test_what_it_cannot_lay_out_is_refused(basis, certificates, tmp_path):
    path, law, library = tmp_path / "a.xlsx", basis.reserve_basis, basis.provider.library
    for changed, why in ((replace(basis, reserve_basis=replace(law, overlays={AssumptionType.MORTALITY: 0.9})), "the statutory table as it is"),
                         (replace(basis, reserve_basis=replace(law, valuation_method=ValuationMethod.GROSS_PREMIUM)), "one reserve method")):
        with pytest.raises(NotCovered, match=why):
            write_pension_reserve(path, certificates, changed, MARKETS)
    whole_life = read_company("sample").blocks["whole life"]
    with pytest.raises(NotCovered, match="certificates of a group annuity"):
        write_pension_reserve(path, certificates, basis, MARKETS, product=whole_life.product)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(library, "manifest", {k: v for k, v in library.manifest.items() if k != "plan_basis"})
        with pytest.raises(NotCovered, match="with a plan_basis"):
            write_pension_reserve(path, certificates, basis, MARKETS)
    assert not list(tmp_path.iterdir())                                         # nothing is left half written
