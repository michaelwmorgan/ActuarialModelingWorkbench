"""What these tests prove: assumption tables load correctly from CSV, the statutory
and best-estimate providers serve the right monthly rates and claim curves from them, and `build_basis` puts a
basis together with statutory reserves, tax reserves and capital exposures by default."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.core import AssumptionType, BasisKind, ValuationMethod, annual_to_monthly_rate, duration_grid
from amw.assumptions import (
    BaseTableLibrary,
    BestEstimateProvider,
    StatutoryProvider,
    build_basis,
)


@pytest.fixture(scope="module")
def lib() -> BaseTableLibrary:
    return BaseTableLibrary()  # default assumption set


@pytest.fixture
def mps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_point_id": ["p1", "p2"],
            "product": ["ltc", "ltc"],
            "issue_age": [70, 75],
            "gender": ["Female", "Male"],
        }
    )


def _write_split_assumption_set(root):
    pd.DataFrame({"attained_age": [70, 71], "rate": [0.010, 0.020]}).to_csv(
        root / "inc_base.csv", index=False
    )
    pd.DataFrame({"gender": ["Female"], "factor": [1.20]}).to_csv(
        root / "inc_gender_factor.csv", index=False
    )
    pd.DataFrame({"claim_duration_months": [0, 1, 2], "rate": [1.00, 0.90, 0.80]}).to_csv(
        root / "cont_base.csv", index=False
    )
    pd.DataFrame({"claim_duration_months": [0, 1, 2], "rate": [1.00, 0.95, 0.90]}).to_csv(
        root / "cont_factor.csv", index=False
    )
    (root / "manifest.json").write_text(json.dumps({
        "frequency": "annual",
        "interest": {"best_estimate": 0.05, "statutory": 0.035},
        "tables": {
            "best_estimate": {
                "incidence": [
                    {"file": "inc_base.csv"},
                    {"file": "inc_gender_factor.csv", "value_col": "factor"},
                ],
                "continuance": ["cont_base.csv", "cont_factor.csv"],
            },
            "statutory": {
                "incidence": "inc_base.csv",
                "continuance": "cont_base.csv",
            },
        },
    }))


# --------------------------------------------------------------------------
# Table loading
# --------------------------------------------------------------------------

def test_library_loads_and_looks_up(lib):
    inc = lib.table("best_estimate", "incidence")
    assert set(inc.axis_names) == {"attained_age", "gender"}
    # the row for age 80, Female, of ltc_incidence.csv
    assert inc.lookup(attained_age=80, gender="Female") == pytest.approx(0.01795, abs=1e-4)
    assert lib.interest("statutory") == pytest.approx(0.035)
    assert lib.interest("best_estimate") == pytest.approx(0.05)


def test_library_multiplies_split_assumption_tables(tmp_path):
    _write_split_assumption_set(tmp_path)
    split_lib = BaseTableLibrary(tmp_path)
    table = split_lib.table("best_estimate", "incidence")

    annual = table.lookup(
        attained_age=np.array([70, 71]),
        gender=np.array(["Female", "Male"]),
    )

    assert set(table.axis_names) == {"attained_age", "gender"}
    assert np.allclose(annual, [0.012, 0.020])


# --------------------------------------------------------------------------
# Active-life decrements: monthly conversion + age progression
# --------------------------------------------------------------------------

def test_incidence_is_monthly_and_rises_with_age(lib, mps):
    be = BestEstimateProvider(lib)
    r0 = be.rate(AssumptionType.INCIDENCE, mps, month=0)
    r12 = be.rate(AssumptionType.INCIDENCE, mps, month=12)  # one year older
    # Monthly probability is well below the annual table rate.
    annual = lib.table("best_estimate", "incidence").lookup(
        attained_age=mps["issue_age"].to_numpy(), gender=mps["gender"].to_numpy()
    )
    assert np.all(r0 < annual)
    assert np.allclose(r0, annual_to_monthly_rate(annual))
    assert np.all(r12 > r0)  # LTC incidence rises with attained age


def test_provider_uses_multiplied_split_assumption_tables(tmp_path):
    _write_split_assumption_set(tmp_path)
    split_lib = BaseTableLibrary(tmp_path)
    mps = pd.DataFrame({
        "model_point_id": ["f", "m"],
        "product": ["ltc", "ltc"],
        "issue_age": [70, 71],
        "gender": ["Female", "Male"],
    })

    got = BestEstimateProvider(split_lib).rate(AssumptionType.INCIDENCE, mps, month=0)
    expected = annual_to_monthly_rate(np.array([0.012, 0.020]))

    assert np.allclose(got, expected)


def test_anniversary_timing_from_issue_and_valuation_dates():
    mps = pd.DataFrame({
        "model_point_id": ["p"],
        "product": ["ltc"],
        "issue_age": [60],
        "issue_date": ["2020-06-15"],
        "valuation_date": ["2025-06-14"],
    })

    grid = duration_grid(mps, 2)

    assert list(grid["attained_age"][0]) == [64, 65]
    assert list(grid["policy_year"][0]) == [5, 6]
    assert list(grid["months_since_anniversary"][0]) == [11, 0]


def test_policies_without_dates_are_timed_from_duration_months():
    mps = pd.DataFrame({
        "model_point_id": ["p"],
        "product": ["ltc"],
        "issue_age": [60],
        "duration_months": [59],
    })

    grid = duration_grid(mps, 2)

    assert list(grid["policy_duration_months"][0]) == [59, 60]
    assert list(grid["attained_age"][0]) == [64, 65]
    assert list(grid["policy_year"][0]) == [5, 6]
    assert list(grid["months_since_anniversary"][0]) == [11, 0]


def test_statutory_incidence_loaded_above_best_estimate(lib, mps):
    stat = StatutoryProvider(lib).rate(AssumptionType.INCIDENCE, mps, 0)
    be = BestEstimateProvider(lib).rate(AssumptionType.INCIDENCE, mps, 0)
    assert np.all(stat > be)  # statutory PAD loads incidence up (×1.05)


def _share_open(provider, months, **labels):
    """The share of claims still open at each claim month, for one kind of claim."""
    table = provider.claim_tables().continuance
    where = {axis: labels[axis] for axis in table.axis_names if axis != "claim_duration_months"}
    return np.array([float(table.lookup(claim_duration_months=m, **where)) for m in months])


def test_statutory_claims_last_longer_than_best_estimate(lib):
    kind = dict(disabled_age=70, gender="Female", elimination_period_months=3, benefit_period_months=60)
    be, stat = (_share_open(provider(lib), [0, 1, 36], **kind) for provider in (BestEstimateProvider, StatutoryProvider))
    assert be[0] == stat[0] == pytest.approx(1.0)
    assert be[1] < 1.0
    assert stat[2] > be[2]


def test_a_continuance_table_can_be_a_product_of_tables(tmp_path):
    _write_split_assumption_set(tmp_path)
    provider = BestEstimateProvider(BaseTableLibrary(tmp_path))
    assert np.allclose(_share_open(provider, [0, 1, 2]), [1.0, 0.855, 0.72])


@pytest.mark.parametrize("assumption", [AssumptionType.CONTINUANCE, AssumptionType.RECOVERY,
                                        AssumptionType.CLAIM_RECOVERY, AssumptionType.CLAIM_MORTALITY])
def test_claim_assumptions_are_by_claim_duration_not_projection_month(lib, mps, assumption):
    with pytest.raises(ValueError, match="claim_tables"):
        BestEstimateProvider(lib).rate(assumption, mps, 0)


# --------------------------------------------------------------------------
# build_basis
# --------------------------------------------------------------------------

def test_build_basis_wires_interest_and_method(lib):
    stat = build_basis("statutory", library=lib)
    be = build_basis("best_estimate", library=lib)
    assert stat.discount.annual_rate == pytest.approx(0.035)
    assert be.discount.annual_rate == pytest.approx(0.05)
    assert stat.valuation_method == ValuationMethod.ONE_YEAR_PRELIM_TERM
    assert be.valuation_method == ValuationMethod.GROSS_PREMIUM
    assert stat.kind == BasisKind.STATUTORY
    assert be.reserve_basis is not None
    assert be.reserve_basis.kind == BasisKind.STATUTORY
    assert be.reserve_basis.valuation_method == ValuationMethod.ONE_YEAR_PRELIM_TERM


def test_a_basis_reports_tax_reserves_and_capital_exposures_on_the_statutory_reserve_it_holds(lib):
    """Both are on by default, for either basis, and can be left out. A run that holds its
    own gross premium reserve has neither: both start from the statutory reserve."""
    for kind in ("statutory", "best_estimate"):
        basis = build_basis(kind, library=lib)
        assert basis.tax_reserves is not None and basis.tax_reserves.statutory_share == 0.9281
        assert basis.rbc_exposures
    without = build_basis("best_estimate", library=lib, tax_reserves=None, rbc_exposures=False)
    assert without.tax_reserves is None and not without.rbc_exposures

    own_reserve = build_basis("best_estimate", library=lib, locked_statutory_reserves=False)
    assert own_reserve.reserve_basis is None
    assert own_reserve.valuation_method == ValuationMethod.GROSS_PREMIUM
    assert own_reserve.tax_reserves is None and not own_reserve.rbc_exposures


def test_a_stress_given_to_build_basis_is_an_overlay(lib):
    basis = build_basis("best_estimate", library=lib, stress={AssumptionType.INCIDENCE: 1.10})
    assert basis.overlays == {AssumptionType.INCIDENCE: 1.10}
    more = basis.stressed("and lapses", {AssumptionType.LAPSE: 0.5})
    assert more.overlays == {AssumptionType.INCIDENCE: 1.10, AssumptionType.LAPSE: 0.5}
    assert more.reserve_basis is basis.reserve_basis                 # what is held is not revalued
