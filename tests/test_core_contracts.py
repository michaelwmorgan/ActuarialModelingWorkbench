"""What these tests prove: the core building blocks behave as documented —
model-point validation and defaults, rate-table lookups (including off-table
fills), discounting/present values, and the basis objects every projection
runs under."""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from amw.core import (
    AssumptionType,
    Basis,
    ConstantRateProvider,
    DiscountCurve,
    MultiplicativeRateTable,
    ProjectionResult,
    RateTable,
    State,
    coerce_model_points,
    duration_grid,
)


# --------------------------------------------------------------------------
# DiscountCurve
# --------------------------------------------------------------------------

def test_zero_rate_is_undiscounted():
    curve = DiscountCurve(annual_rate=0.0)
    assert curve.discount_factor(0) == 1.0
    assert curve.pv([1.0, 1.0, 1.0]) == pytest.approx(3.0)


def test_flat_effective_discount_factor():
    curve = DiscountCurve(annual_rate=0.06)
    assert curve.discount_factor(0) == pytest.approx(1.0)
    # 12 months == 1 year at 6% annual effective.
    assert curve.discount_factor(12) == pytest.approx(1.0 / 1.06)


def test_term_structure_curve():
    spot = np.array([0.02, 0.02, 0.10])  # rises after month 1
    curve = DiscountCurve(spot_rates=spot)
    # month 24 uses the last (held-flat) spot rate of 10%.
    assert curve.discount_factor(24) == pytest.approx(1.10 ** (-2))


# --------------------------------------------------------------------------
# RateTable
# --------------------------------------------------------------------------

def test_past_the_end_of_a_rate_table_the_last_rate_goes_on():
    rt = RateTable("lapse", np.array([0.04, 0.03, 0.02, 0.01]), {"policy_year": [1, 2, 3, 4]})
    assert rt.lookup(policy_year=[1, 4, 5, 60]) == pytest.approx([0.04, 0.01, 0.01, 0.01])


@pytest.mark.parametrize("coords, message", [
    ({"age": [59, 60], "gender": "Female"}, r"no age 59: it has 60 to 65 \(3 labels\)"),     # below the first label
    ({"age": [61], "gender": "Female"}, "no age 61"),                                         # between two labels
    ({"age": [60.5], "gender": "Female"}, "no age 60.5"),
    ({"age": [60], "gender": ["Female", "U"]}, "no gender 'U': it has 'Female', 'Male'"),
    ({"age": [60], "gender": [np.nan]}, "no gender nan"),
    ({"age": [60, 65], "gender": ["Female", "Male"]}, "no rate for age 65, gender Male"),     # a combination left out
])
def test_a_rate_the_table_does_not_have_is_an_error(coords, message):
    """A rate of zero in its place would pass for a result."""
    rates = pd.DataFrame({"age": [60, 60, 62, 62, 65], "gender": ["Female", "Male"] * 2 + ["Female"], "rate": 0.01})
    table = RateTable.from_dataframe(rates, value_col="rate", axis_cols=["age", "gender"], name="ltc_incidence.csv")
    with pytest.raises(ValueError, match=message):
        table.lookup(**{k: np.array(v, dtype=object) if k == "gender" else np.array(v) for k, v in coords.items()})


def test_a_multiplier_table_leaves_a_policy_it_does_not_have_alone():
    factors = pd.DataFrame({"policy_year": [1, 2], "factor": [0.5, 0.8]})
    table = RateTable.from_dataframe(factors, value_col="factor", axis_cols=["policy_year"], fill=1.0)
    assert table.lookup(policy_year=[1, 2, 3, 0]) == pytest.approx([0.5, 0.8, 1.0, 1.0])


def test_repeated_rows_in_a_table_file_are_refused():
    with pytest.raises(ValueError, match="repeated rows"):
        RateTable.from_dataframe(pd.DataFrame({"age": [60, 60], "rate": [0.1, 0.2]}), value_col="rate", axis_cols=["age"])


def test_rate_table_2d_broadcast_scalar_axis():
    values = np.array([[0.01, 0.02], [0.03, 0.04]])
    rt = RateTable("q", values, {"age": [60, 61], "gender": ["F", "M"]})
    out = rt.lookup(age=[60, 61], gender="M")
    assert list(out) == pytest.approx([0.02, 0.04])


def test_rate_table_from_dataframe_roundtrip():
    df = pd.DataFrame(
        {"age": [60, 60, 61, 61], "gender": ["F", "M", "F", "M"], "rate": [0.1, 0.2, 0.3, 0.4]}
    )
    rt = RateTable.from_dataframe(df, value_col="rate", axis_cols=["age", "gender"])
    assert rt.lookup(age=61, gender="F") == pytest.approx(0.3)
    assert rt.lookup(age=60, gender="M") == pytest.approx(0.2)


def test_multiplicative_rate_table_multiplies_component_axes():
    base = RateTable.from_dataframe(
        pd.DataFrame({"attained_age": [70, 71], "rate": [0.010, 0.020]}),
        value_col="rate",
        axis_cols=["attained_age"],
        name="base",
    )
    gender_factor = RateTable.from_dataframe(
        pd.DataFrame({"gender": ["Female"], "rate": [1.20]}),
        value_col="rate",
        axis_cols=["gender"],
        name="gender_factor",
        fill=1.0,
    )

    table = MultiplicativeRateTable("split_incidence", [base, gender_factor])
    got = table.lookup(attained_age=np.array([70, 71]), gender=np.array(["Female", "Male"]))

    assert table.axis_names == ["attained_age", "gender"]
    assert np.allclose(got, [0.012, 0.020])


# --------------------------------------------------------------------------
# Model points
# --------------------------------------------------------------------------

def test_coerce_fills_optional_defaults():
    df = pd.DataFrame({"model_point_id": ["a", "b"], "product": ["ltc", "ltc"], "issue_age": [60, 65]})
    out = coerce_model_points(df)
    assert "elimination_period_months" in out.columns
    assert out["status"].iloc[0] == State.ACTIVE.value
    assert out["count"].iloc[0] == 1.0


def test_coerce_rejects_missing_required_and_dupe_ids():
    with pytest.raises(ValueError):
        coerce_model_points(pd.DataFrame({"product": ["ltc"]}))
    dupe = pd.DataFrame({"model_point_id": ["a", "a"], "product": ["ltc", "ltc"], "issue_age": [60, 61]})
    with pytest.raises(ValueError):
        coerce_model_points(dupe)


# --------------------------------------------------------------------------
# Basis
# --------------------------------------------------------------------------

def test_constant_provider_and_stress_overlay():
    prov = ConstantRateProvider(rates={AssumptionType.INCIDENCE: 0.01})
    mps = pd.DataFrame({"model_point_id": ["a", "b", "c"], "issue_age": [50, 60, 70]})
    grid = duration_grid(mps, 2)
    assert prov.rate_grid(AssumptionType.INCIDENCE, mps, grid) == pytest.approx(np.full((3, 2), 0.01))
    assert prov.rate_grid(AssumptionType.LAPSE, mps, grid) == pytest.approx(np.zeros((3, 2)))

    base = Basis(name="BE", provider=prov)
    stressed = base.stressed("morb_up_10", {AssumptionType.INCIDENCE: 1.10})
    assert stressed.overlays[AssumptionType.INCIDENCE] == 1.10
    assert base.overlays == {}  # original untouched
    again = stressed.stressed("and_better", {AssumptionType.INCIDENCE: 0.90, AssumptionType.LAPSE: 0.5})
    assert again.overlays[AssumptionType.INCIDENCE] == pytest.approx(0.99)      # on top of the multiple it had, not in its place
    assert again.overlays[AssumptionType.LAPSE] == 0.5


# --------------------------------------------------------------------------
# ProjectionResult
# --------------------------------------------------------------------------

def _toy_result() -> ProjectionResult:
    frame = pd.DataFrame(
        {
            "model_point_id": ["a", "a", "b", "b"],
            "month": [0, 1, 0, 1],
            "product": ["ltc", "ltc", "di", "di"],
            "premium": [100.0, 100.0, 50.0, 50.0],
            "benefit": [0.0, 10.0, 0.0, 5.0],
            "total_reserve": [200.0, 195.0, 80.0, 78.0],
        }
    )
    return ProjectionResult(frame=frame, basis="STAT", scenario="base")


def test_aggregate_by_segment_and_total():
    res = _toy_result()
    by_product = res.aggregate(by=["product"])
    ltc_m1 = by_product[(by_product["product"] == "ltc") & (by_product["month"] == 1)]
    assert ltc_m1["premium"].iloc[0] == pytest.approx(100.0)

    totals = res.total_by_month()
    m0 = totals[totals["month"] == 0].iloc[0]
    assert m0["premium"] == pytest.approx(150.0)
    assert m0["total_reserve"] == pytest.approx(280.0)


def test_results_of_batches_are_put_together():
    res = _toy_result()
    combined = ProjectionResult.concat([res, res])
    assert len(combined.frame) == 2 * len(res.frame)


def test_the_usual_spellings_of_gender_and_smoking_are_read():
    points = pd.DataFrame({"model_point_id": list("abcde"), "product": "whole_life", "issue_age": 40,
                           "gender": ["F", "male", " Female ", "M", "X"], "smoker_status": ["NS", "S", "non-smoker", "smoker", np.nan]})
    out = coerce_model_points(points)
    assert out["gender"].tolist() == ["Female", "Male", "Female", "Male", "X"]             # X is left for the rate table to refuse
    assert out["smoker_status"].tolist()[:4] == ["nonsmoker", "smoker", "nonsmoker", "smoker"]
    assert pd.isna(out["smoker_status"].iloc[4])
