"""
What these tests prove: the whole life reserve workbook is the engine's Step 6 for life insurance worked out again. Whichever policy is
chosen, whatever its reserve method, year of issue or terms, its reserves, deferred premium asset, cash value and benefits due tie in
every month; and when inputs are changed in the workbook, it gives what the engine gives on the same changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, build_basis
from amw.audit import NotCovered, excel_is_installed, recalculate, write_whole_life_reserve
from amw.core import AssumptionType, Basis, LapseStress, ReserveItem, ValuationMethod
from amw.projection import ProjectionEngine
from amw.runner import read_company
from small_life_set import life_policies, write_small_life_set
from workbook_cells import column_cells, numbers, policy_cell


@pytest.fixture(scope="module")
def small_set(tmp_path_factory) -> BaseTableLibrary:
    return write_small_life_set(tmp_path_factory.mktemp("small_set"))


@pytest.fixture(scope="module")
def basis(small_set) -> Basis:
    return build_basis("best_estimate", library=small_set)


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    """CRVM and VM-20 policies, one of each with a premium below its net premium; the three other methods, with rates of their own, no issue
    date and a maturity age; and one paid up."""
    return life_policies(
        {"annual_premium": 2_000.0}, {"issue_date": "2020-03-10", "issue_age": 66, "gender": "Female", "smoker_status": "smoker", "premium_mode": 4,
                                      "premium_paying_years": 5},
        {"valuation_method": ValuationMethod.NET_LEVEL_PREMIUM.value, "premium_mode": 2, "valuation_interest_rate": 0.05, "nonforfeiture_rate": 0.06},
        {"valuation_method": ValuationMethod.TWO_YEAR_PRELIM_TERM.value, "annual_premium": 1_500.0, "premium_mode": 1, "count": 4.0},
        {"valuation_method": ValuationMethod.ONE_YEAR_PRELIM_TERM.value, "issue_date": None, "duration_months": 90, "maturity_age": 72,
         "underwriting_class": "preferred"},
        {"issue_date": "2016-02-29", "issue_age": 67, "maturity_age": 79, "annual_premium": 0.0},
        {"issue_date": "2021-07-01", "issue_age": 68, "annual_premium": 1_000.0},
        {"status": "paid_up", "annual_premium": 0.0, "issue_date": "2020-07-01", "issue_age": 66})


@pytest.fixture(scope="module")
def workbook(basis, policies, tmp_path_factory):
    return write_whole_life_reserve(tmp_path_factory.mktemp("reserve") / "reserve.xlsx", policies, basis, month=5)


@pytest.mark.parametrize("policy", [f"p{i}" for i in range(8)])
def test_each_policy_ties_to_the_engine(workbook, policies, basis, policy):
    done = recalculate(workbook, change={"Chosen_policy": policy, "Chosen_month": 1}, read=["Reserve!B14", "Reserve!B16", "Method"], with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    held = ProjectionEngine().project(policies, basis).frame.query(f"model_point_id == '{policy}' and month == 1").iloc[0]
    assert done.cells["Reserve!B16"] == pytest.approx(held[ReserveItem.TOTAL.value]) and held[ReserveItem.TOTAL.value] > 50_000.0
    assert done.cells["Reserve!B14"] == pytest.approx(held[ReserveItem.DEFICIENCY.value])
    assert (done.cells["Reserve!B14"] > 1_000.0) == (policy in ("p0", "p2", "p3"))       # charged less than the net premium, and not under VM-20
    assert (done.cells["Method"] == ValuationMethod.VM20_NPR.value) == (policy in ("p1", "p6", "p7"))


@pytest.mark.parametrize("timing", ["mean", "mid_terminal", "interpolated"])
def test_changed_inputs_give_what_the_engine_gives_on_them(workbook, basis, policies, timing):
    """The policy, a younger one than any the workbook was built for, the multiples and what the reserve is worked out on are changed in the
    workbook alone."""
    terms = {"issue_date": pd.Timestamp("2021-05-20"), "issue_age": 61, "face_amount": 80_000.0, "annual_premium": 6_500.0, "premium_mode": 4,
             "premium_paying_years": 7, "count": 3.0}
    by_month = column_cells(workbook, "Reserve by month", "Total reserve ($)", 40)
    done = recalculate(workbook, change={
        "Mortality_multiple": 0.9, "Improvement": 0.02, "Lapse_multiple": 1.4, "Reserve_timing": timing, "Immediate_claims": 0, "VM20_from": 2022,
        "Usual_rate": 0.03, **{policy_cell(workbook, column): value for column, value in terms.items()}},
        read=[by_month, "Months_in_force", "Method"], with_excel=False)
    changed = policies.assign(issue_date=pd.to_datetime(policies["issue_date"]))
    for column, value in terms.items():
        changed.loc[0, column] = value
    law = basis.reserve_basis
    law = replace(law, reserve_timing=timing, immediate_payment_of_claims=False, vm20_from_issue_year=2022,
                  discount=replace(law.discount, annual_rate=0.03))
    run = replace(basis, overlays={AssumptionType.MORTALITY: 0.9, AssumptionType.LAPSE: 1.4}, mortality_improvement=0.02, reserve_basis=law)
    held = ProjectionEngine().project(changed, run).frame.query("model_point_id == 'p0'")[ReserveItem.TOTAL.value].to_numpy()
    ours = numbers(done.cells[by_month])
    assert len(ours) == 40 and done.cells["Months_in_force"] == 67 and done.cells["Method"] == ValuationMethod.CRVM.value
    np.testing.assert_allclose(ours, held[:40], rtol=1e-10, atol=1e-7)
    assert not done.ties                                                        # the Check sheet still holds the figures from before


def test_a_policy_with_no_rate_or_a_method_it_does_not_have_says_so(workbook):
    """The smokers' tables start at 63, so one issued at 61 has no rate: an error, never a rate of 0."""
    rate = column_cells(workbook, "Rates", "Statutory mortality", 1)
    missing = recalculate(workbook, change={policy_cell(workbook, "issue_age"): 61, policy_cell(workbook, "smoker_status"): "smoker"},
                          read=[rate], with_excel=False)
    assert np.ravel(missing.cells[rate])[0] == "no rate" and missing.errors != [] and not missing.ties
    unknown = recalculate(workbook, change={policy_cell(workbook, "valuation_method"): "gross_premium_valuation"}, with_excel=False)
    assert list(unknown.check["result"])[-1] == "differs" and unknown.check["what"].iloc[-1].startswith("The policy has a reserve method")


def test_choices_are_tried_one_after_another(workbook):
    face = policy_cell(workbook, "face_amount", 3)
    done = recalculate(workbook, trials=[{"Chosen_policy": "p3"}, {face: 60_000.0}, {face: 50_000.0}], with_excel=False)
    assert done.tried == ["ties", "differs", "ties"] and not done.ties


def test_what_it_cannot_lay_out_is_refused(basis, tmp_path):
    points, law = life_policies({}), basis.reserve_basis
    for changed, why in ((replace(basis, lapse_stress=LapseStress(multiple=0.5)), "no lapse stress"),
                         (replace(basis, reserve_basis=replace(law, valuation_method=ValuationMethod.GROSS_PREMIUM)), "these reserve methods"),
                         (replace(basis, reserve_basis=basis), "holds statutory reserves"),
                         (replace(law, reserve_basis=replace(law, discount=replace(law.discount, annual_rate=0.01))), "two statutory ones")):
        with pytest.raises(NotCovered, match=why):
            write_whole_life_reserve(tmp_path / "a.xlsx", points, changed)
    annuities = read_company("sample").blocks["annuities"]
    with pytest.raises(NotCovered, match="values whole life insurance"):
        write_whole_life_reserve(tmp_path / "a.xlsx", points, basis, product=annuities.product)
    assert not list(tmp_path.iterdir())                                         # nothing is left half written


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_the_published_tables(tmp_path):
    """The 2015 VBT and the CSO tables of both eras, on sample policies of every kind; the file is saved with its results."""
    block = read_company("sample").blocks["whole life"]
    points = block.model_points.assign(new=block.model_points["issue_date"].dt.year >= 2020).sort_values(
        ["new", "smoker_status", "premium_mode", "premium_paying_years"], kind="stable").iloc[::125].reset_index(drop=True)
    path = write_whole_life_reserve(tmp_path / "full.xlsx", points, block.basis, month=30, product=block.product)
    done = recalculate(path, trials=[{"Chosen_policy": policy} for policy in points["model_point_id"][1:]])
    assert done.by == "Excel" and len(done.tried) == 7 and done.ties, (done.check.to_string(), done.tried)
    assert pd.read_excel(path, sheet_name="Check", header=None).iloc[3, 4] == "ties"
