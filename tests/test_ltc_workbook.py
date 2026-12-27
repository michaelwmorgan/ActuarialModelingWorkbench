"""
What these tests prove: the long-term care workbook is the engine's projection worked out again. Its formulas, evaluated by a
program that knows nothing of the engine, tie to it for policies with every kind of term; and when inputs are changed in the
workbook, it gives what the engine gives on the same changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, build_basis
from amw.audit import excel_is_installed, recalculate, write_ltc_projection
from amw.core import AssumptionType, Basis, LapseStress
from amw.projection import ProjectionEngine
from small_care_set import care_policies, write_small_care_set
from workbook_cells import line_cell, policy_cell

RESULTS = ["inforce_active", "inforce_claim", "premium", "benefit", "commission", "maint_expense", "claim_expense", "net_cash_flow"]


@pytest.fixture(scope="module")
def small_set(tmp_path_factory) -> BaseTableLibrary:
    return write_small_care_set(tmp_path_factory.mktemp("small_set"))


def _basis(library: BaseTableLibrary) -> Basis:
    """Cash flows only: the workbook has no reserves."""
    return build_basis("best_estimate", library=library, locked_statutory_reserves=False)


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    """Each has terms the others do not: dates on the 31st, benefits for life, a pool of its own for each claim or restored, one elimination period in
    a lifetime, premiums that stop, and a claim open at the valuation date."""
    return care_policies(
        {"issue_date": "2025-08-31", "benefit_restoration_months": 3},
        {"benefit_period_months": np.nan, "gender": "Male", "underwriting_class": "preferred", "premium_mode": 2, "premium_paying_years": 2},
        {"elimination_once_per_lifetime": 1, "elimination_period_months": 3, "count": 4.0},
        {"status": "claim", "claim_duration_months": 3, "count": 6.0, "premium_mode": 1},
        {"benefit_restoration_months": 0, "underwriting_class": "other", "premium_mode": 4})


@pytest.fixture(scope="module")
def workbook(small_set, policies, tmp_path_factory):
    return write_ltc_projection(tmp_path_factory.mktemp("ltc") / "ltc.xlsx", policies, _basis(small_set))


def test_its_formulas_tie_to_the_engine(workbook):
    done = recalculate(workbook, with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    assert len(done.check) == len(RESULTS) + 4 + 1                              # by month, by policy, and the terms covered
    assert done.check.loc[done.check["what"].str.startswith("Benefits"), "size"].min() > 1_000.0


def test_changed_inputs_give_what_the_engine_gives_on_them(workbook, small_set, policies):
    """Policies, rates and multiples are changed in the workbook alone."""
    months = int(ProjectionEngine().project(policies, _basis(small_set)).frame["month"].max()) + 1
    changes = {"Interest": 0.03, "Mortality_multiple": 0.9, "Improvement": 0.02, "Lapse_multiple": 0.5, "Incidence_multiple": 1.2,
               "Recovery_multiple": 0.7, "Claim_mortality_multiple": 1.4, "Expense_per_policy": 120.0,
               policy_cell(workbook, "count", 1): 25.0, policy_cell(workbook, "benefit_monthly"): 6000.0}
    cells, present_value = f"Totals!C7:J{6 + months}", line_cell(workbook, "Summary", "Net cash flow")
    done = recalculate(workbook, change=changes, read=[cells, present_value], with_excel=False)
    assert not done.ties                                                        # the Check sheet still holds the figures from before

    changed = policies.copy()
    changed.loc[1, "count"], changed.loc[0, "benefit_monthly"] = 25.0, 6000.0
    basis = _basis(small_set)
    A = AssumptionType
    basis = replace(basis, discount=replace(basis.discount, annual_rate=0.03), mortality_improvement=0.02,
                    policy_expense=replace(basis.policy_expense, per_policy=120.0),
                    overlays={A.MORTALITY: 0.9, A.LAPSE: 0.5, A.INCIDENCE: 1.2, A.CLAIM_RECOVERY: 0.7, A.CLAIM_MORTALITY: 1.4})
    engine = ProjectionEngine().project(changed, basis).frame
    by_month = engine.groupby("month")[RESULTS].sum().to_numpy()
    np.testing.assert_allclose(done.cells[cells].astype(float), by_month, rtol=1e-11, atol=1e-8)
    value = (engine["net_cash_flow"] * 1.03 ** (-engine["month"] / 12)).sum()
    assert done.cells[present_value] == pytest.approx(value, rel=1e-11)


def test_a_policy_it_does_not_cover_is_named(small_set, tmp_path):
    """A restored pool with one elimination period in a lifetime needs a third group of lives."""
    points = care_policies({"benefit_restoration_months": 3, "elimination_once_per_lifetime": 1, "maturity_age": 84})
    done = recalculate(write_ltc_projection(tmp_path / "one.xlsx", points, _basis(small_set)), read=["Covered_1"], with_excel=False)
    assert done.cells["Covered_1"] == "no: restored pool"
    assert done.check.set_index("what").loc["Policies whose terms this workbook does not cover (see Policy terms)", "result"] == "differs"


def test_what_it_cannot_lay_out_is_refused(small_set, tmp_path):
    basis, points = _basis(small_set), care_policies({})
    with pytest.raises(ValueError, match="long-term care policies"):
        write_ltc_projection(tmp_path / "a.xlsx", points.assign(product="ci"), basis)
    with pytest.raises(ValueError, match="no lapse stress"):
        write_ltc_projection(tmp_path / "b.xlsx", points, replace(basis, lapse_stress=LapseStress(multiple=0.5)))
    assert not list(tmp_path.iterdir())                                         # nothing is left half written


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_the_illustrative_set(tmp_path):
    """The full claim tables, worked out by Excel; the file is saved with its results."""
    points = care_policies({"issue_age": 80, "maturity_age": 85, "benefit_period_months": 36.0},
                           {"issue_age": 80, "maturity_age": 85, "benefit_period_months": np.nan},
                       {"issue_age": 80, "maturity_age": 85, "status": "claim", "claim_duration_months": 5})
    path = write_ltc_projection(tmp_path / "full.xlsx", points, build_basis("best_estimate"))
    done = recalculate(path)
    assert done.by == "Excel" and done.ties, done.check.to_string()
    assert pd.read_excel(path, sheet_name="Check", header=None).iloc[3, 4] == "ties"
