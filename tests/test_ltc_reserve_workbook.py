"""
What these tests prove: the long-term care reserve workbook is the engine's Step 6 worked out again. For each policy, whatever its terms and
reserve method, the active-life reserve ties in every month and the claim reserve in whichever month is chosen; and when inputs of either
basis are changed in the workbook, it gives what the engine gives on the same changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, build_basis
from amw.audit import excel_is_installed, recalculate, write_ltc_reserve
from amw.core import AssumptionType, Basis, LapseStress, ReserveItem, ValuationMethod
from amw.projection import ProjectionEngine
from small_care_set import care_policies, write_small_care_set
from workbook_cells import column_cells, line_cell, numbers, policy_cell

ALR, DLR = ReserveItem.ALR.value, ReserveItem.DLR.value


@pytest.fixture(scope="module")
def small_set(tmp_path_factory) -> BaseTableLibrary:
    return write_small_care_set(tmp_path_factory.mktemp("small_set"))


@pytest.fixture(scope="module")
def basis(small_set) -> Basis:
    return build_basis("best_estimate", library=small_set)


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    """Each has terms the others do not: a pool restored, benefits for life, one elimination period in a lifetime, a claim open at the
    valuation date and a pool for each claim; and between them the three reserve methods, one of them still in its preliminary term."""
    return care_policies(
        {"issue_date": "2025-08-31", "benefit_restoration_months": 3},
        {"benefit_period_months": np.nan, "gender": "Male", "underwriting_class": "preferred", "premium_mode": 2, "premium_paying_years": 2,
         "valuation_method": ValuationMethod.NET_LEVEL_PREMIUM.value},
        {"elimination_once_per_lifetime": 1, "elimination_period_months": 3, "count": 4.0,
         "valuation_method": ValuationMethod.TWO_YEAR_PRELIM_TERM.value},
        {"status": "claim", "claim_duration_months": 3, "count": 6.0, "premium_mode": 1},
        {"benefit_restoration_months": 0, "underwriting_class": "other", "premium_mode": 4, "duration_months": 5, "inflation_rider": 0.0})


@pytest.fixture(scope="module")
def workbook(basis, policies, tmp_path_factory):
    return write_ltc_reserve(tmp_path_factory.mktemp("reserve") / "reserve.xlsx", policies, basis, month=4)


@pytest.mark.parametrize("policy,month", [("p0", 4), ("p1", 9), ("p2", 2), ("p3", 0), ("p3", 6), ("p4", 11)])
def test_each_policy_ties_to_the_engine(workbook, policy, month):
    active, claims = (line_cell(workbook, "Reserve", label) for label in ("Active-life reserve", "Claim reserve"))
    done = recalculate(workbook, change={"Chosen_policy": policy, "Chosen_month": month}, read=[active, claims], with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    assert done.cells[active] > 100.0 or policy == "p3"                         # lives on claim hold their cover only in proportion
    assert done.cells[claims] > 1_000.0 or month == 0 and policy != "p3"


def test_the_net_premium_follows_the_method(workbook, policies):
    """None in the preliminary term beyond that term's own claims, and the same throughout with a net level premium."""
    cells = ["First_net_premium", "Later_net_premium", "Term_months"]
    level = recalculate(workbook, change={"Chosen_policy": "p1"}, read=cells, with_excel=False).cells
    two_years = recalculate(workbook, change={"Chosen_policy": "p2"}, read=cells, with_excel=False).cells
    assert level[cells[0]] == pytest.approx(level[cells[1]]) and level[cells[2]] == 0
    assert two_years[cells[2]] == 24 and two_years[cells[0]] < two_years[cells[1]]


def test_changed_inputs_give_what_the_engine_gives_on_them(workbook, basis, policies):
    """The policy, and rates and multiples of both bases, are changed in the workbook alone."""
    month, A = 5, AssumptionType
    changes = {"Chosen_policy": "p0", "Chosen_month": month, "Mortality_multiple": 0.9, "Incidence_multiple": 1.2, "Recovery_multiple": 0.7,
               "Claim_mortality_multiple": 1.3, "Statutory_interest": 0.02, "Statutory_lapse_multiple": 0.4, "Statutory_incidence_multiple": 1.3,
               "Statutory_recovery_multiple": 1.5, policy_cell(workbook, "benefit_monthly"): 6000.0, policy_cell(workbook, "annual_premium"): 2500.0}
    months = int(ProjectionEngine().project(policies, basis).frame["month"].max()) + 1
    cells = column_cells(workbook, "Active-life reserve", "Active-life reserve ($)", months)
    done = recalculate(workbook, change=changes, read=[cells, "Claim_reserve"], with_excel=False)
    assert not done.ties                                                        # the Check sheet still holds the figures from before

    changed = policies.copy()
    changed.loc[0, ["benefit_monthly", "annual_premium"]] = 6000.0, 2500.0
    statutory = basis.reserve_basis
    law = replace(statutory, discount=replace(statutory.discount, annual_rate=0.02), overlays={A.LAPSE: 0.4, A.INCIDENCE: 1.3, A.CLAIM_RECOVERY: 1.5})
    run = replace(basis, overlays={A.MORTALITY: 0.9, A.INCIDENCE: 1.2, A.CLAIM_RECOVERY: 0.7, A.CLAIM_MORTALITY: 1.3}, reserve_basis=law)
    engine = ProjectionEngine().project(changed, run).frame.query("model_point_id == 'p0'").set_index("month")
    held = engine[ALR].reindex(range(months), fill_value=0.0)
    np.testing.assert_allclose(numbers(done.cells[cells]), held, rtol=1e-10, atol=1e-7)
    assert done.cells["Claim_reserve"] == pytest.approx(engine.loc[month, DLR], rel=1e-11)


def test_a_policy_past_its_last_age_holds_nothing(basis, tmp_path):
    points = care_policies({}, {"duration_months": 60})                         # 82 at issue, covered to 85
    path = write_ltc_reserve(tmp_path / "two.xlsx", points, basis)
    total = line_cell(path, "Reserve", "Total")
    done = recalculate(path, change={"Chosen_policy": "p1"}, read=[total], with_excel=False)
    assert done.errors == [] and done.ties and done.cells[total] == 0


def test_a_policy_it_does_not_cover_is_named(basis, tmp_path):
    """A restored pool with one elimination period in a lifetime needs a third group of lives."""
    points = care_policies({"benefit_restoration_months": 3, "elimination_once_per_lifetime": 1, "maturity_age": 84})
    done = recalculate(write_ltc_reserve(tmp_path / "one.xlsx", points, basis), with_excel=False)
    assert done.check["result"].iloc[-1] == "differs" and done.check["what"].iloc[-1].startswith("The policy's terms")


def test_what_it_cannot_lay_out_is_refused(basis, small_set, tmp_path):
    points = care_policies({})
    with pytest.raises(ValueError, match="long-term care policies"):
        write_ltc_reserve(tmp_path / "a.xlsx", points.assign(product="ci"), basis)
    with pytest.raises(ValueError, match="no lapse stress"):
        write_ltc_reserve(tmp_path / "b.xlsx", points, replace(basis, lapse_stress=LapseStress(multiple=0.5)))
    built_up = build_basis("best_estimate", library=small_set, claim_cost_reserve=False)
    with pytest.raises(ValueError, match="table of claim costs"):
        write_ltc_reserve(tmp_path / "c.xlsx", points, built_up)
    gross = replace(basis, reserve_basis=replace(basis.reserve_basis, valuation_method=ValuationMethod.GROSS_PREMIUM))
    with pytest.raises(ValueError, match="preliminary term"):
        write_ltc_reserve(tmp_path / "d.xlsx", points, gross)
    assert not list(tmp_path.iterdir())                                         # nothing is left half written


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_the_illustrative_set(tmp_path):
    """The full claim tables, worked out by Excel; the file is saved with its results."""
    points = care_policies({"issue_age": 70, "duration_months": 90, "maturity_age": None, "benefit_period_months": 36.0,
                            "elimination_period_months": 3},
                           {"issue_age": 74, "maturity_age": None, "benefit_period_months": np.nan, "status": "claim", "claim_duration_months": 5})
    path = write_ltc_reserve(tmp_path / "full.xlsx", points, build_basis("best_estimate"), month=30)
    done = recalculate(path)
    assert done.by == "Excel" and done.ties, done.check.to_string()
    assert pd.read_excel(path, sheet_name="Check", header=None).iloc[3, 4] == "ties"
    other = recalculate(path, change={"Chosen_policy": "p1", "Chosen_month": 14})
    assert other.ties, other.check.to_string()
