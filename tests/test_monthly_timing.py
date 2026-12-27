"""
What these tests prove: the projection runs in whole months. The day of the month counts once, in the months each policy has been in
force at the valuation date; every projection month after that is one month later. So each policy year has 12 months, an annual
premium is paid once in each, and at a month-end valuation two policies that differ only in their day of issue project the same
numbers.

Back-trace: `docs/formula-map.md` Step 0.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.core import MarketRates, duration_grid, months_in_force
from amw.projection import ProjectionEngine, get_product

MONTH_ENDS = ["2026-02-28", "2026-04-30", "2026-06-30", "2026-12-31", "2028-02-29"]


def _dated(issued, valued) -> pd.DataFrame:
    return pd.DataFrame({"issue_age": 50, "issue_date": pd.to_datetime(pd.Series(issued)),
                         "valuation_date": pd.Timestamp(valued)})


@pytest.mark.parametrize("valued", MONTH_ENDS + ["2026-01-28", "2026-03-29", "2026-08-30", "2026-06-15", "2027-01-01"])
def test_every_projection_month_is_one_month_later(valued):
    """For every issue day of a leap year and the year after it."""
    grid = duration_grid(_dated(pd.date_range("2020-01-01", "2021-12-31"), valued), 40)
    assert (np.diff(grid["policy_duration_months"], axis=1) == 1).all()
    anniversaries = grid["months_since_anniversary"] == 0
    assert (anniversaries[:, :12].sum(axis=1) == 1).all()
    np.testing.assert_array_equal(anniversaries[:, :12], anniversaries[:, 12:24])
    np.testing.assert_array_equal(np.diff(grid["completed_policy_years"], axis=1), anniversaries[:, 1:])


@pytest.mark.parametrize("valued", ["2026-02-28", "2026-06-15", "2026-06-30", "2026-07-28", "2028-02-29", "2028-03-01"])
def test_months_in_force_count_the_monthly_dates_passed(valued):
    """The last monthly date on or before the valuation date, stepping the calendar from the issue date."""
    issued = pd.date_range("2024-01-01", "2024-12-31", freq="3D").union(pd.to_datetime(["2024-02-29", "2024-03-31"]))
    value = pd.Timestamp(valued)
    for issue, months in zip(issued, months_in_force(_dated(issued, valued))):
        assert issue + pd.DateOffset(months=int(months)) <= value < issue + pd.DateOffset(months=int(months) + 1)


def test_a_policy_dated_after_the_valuation_date_starts_at_issue():
    np.testing.assert_array_equal(months_in_force(_dated(["2026-07-15", "2027-01-01", "2026-06-30"], "2026-06-30")), 0)


def test_dates_count_before_duration_months_where_both_are_given():
    points = _dated(["2026-01-31", None], "2026-06-30").assign(duration_months=[99, 17])
    np.testing.assert_array_equal(months_in_force(points), [5, 17])
    np.testing.assert_array_equal(months_in_force(points.drop(columns="valuation_date")), [99, 17])


WHOLE_LIFE = {"product": "whole_life", "issue_age": 45, "gender": "Male", "smoker_status": "nonsmoker",
              "face_amount": 100_000.0, "annual_premium": 2_000.0, "count": 1.0}
LTC = {"product": "ltc", "issue_age": 60, "gender": "Female", "count": 1_000.0, "annual_premium": 2_000.0,
       "benefit_monthly": 4_000.0, "benefit_period_months": 60, "elimination_period_months": 3, "inflation_rider": 0.03}
MYGA = {"product": "myga", "issue_age": 60, "gender": "Female", "count": 1.0, "single_premium": 100_000.0,
        "account_value": 110_000.0, "credited_rate": 0.04, "minimum_credited_rate": 0.01, "guarantee_period_years": 7,
        "renewal": "annual", "market_rate_at_issue": 0.03}


def _basis(product: str):
    if product == "ltc":
        return build_basis("statutory")
    if product == "whole_life":
        return build_basis("statutory", assumption_set="life")
    return dataclasses.replace(build_basis("statutory", assumption_set="annuity"), market=MarketRates.flat(0.04))


def _by_issue_day(policy: dict, valued: str, **columns) -> pd.DataFrame:
    """The policy issued on five days of each 31-day month of 2021, projected 60 months."""
    issued = [pd.Timestamp(2021, m, d) for m in (1, 5, 8, 12) for d in (1, 15, 29, 30, 31)]
    points = _dated(issued, valued).assign(model_point_id=[f"{d:%m-%d}" for d in issued], **{**policy, **columns})
    f = ProjectionEngine(horizon_months=60).project(points, _basis(policy["product"]),
                                                    product=get_product(policy["product"])).frame
    return f.assign(issue_month=f["model_point_id"].str[:2], issue_day=f["model_point_id"].str[3:])


@pytest.mark.parametrize("policy", [WHOLE_LIFE, LTC, MYGA], ids=lambda p: p["product"])
@pytest.mark.parametrize("valued", MONTH_ENDS)
def test_the_issue_day_makes_no_difference_at_a_month_end_valuation(policy, valued):
    f = _by_issue_day(policy, valued).sort_values(["issue_month", "issue_day", "month"])
    amounts = f.select_dtypes("number")
    first_day = amounts.groupby([f["issue_month"].to_numpy(), f["month"].to_numpy()]).transform("first")
    np.testing.assert_allclose(amounts, first_day, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("mode", [1, 2, 4, 12])
@pytest.mark.parametrize("valued", ["2026-02-28", "2026-06-30", "2026-06-15"])
def test_every_modal_premium_is_paid_whatever_the_issue_day(valued, mode):
    f = _by_issue_day(WHOLE_LIFE, valued, premium_mode=mode)
    per_policy = (f["premium"] / f["inforce_active"]).to_numpy().reshape(-1, 5, 12)          # policies x years x months
    np.testing.assert_allclose(per_policy.sum(axis=2), 2_000.0, rtol=1e-12)
    assert ((per_policy > 0).sum(axis=2) == mode).all()
