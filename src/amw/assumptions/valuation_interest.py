"""
amw.assumptions.valuation_interest
==================================
**The highest interest rate for reserves by year of issue, from an assumption set's own table.**

Inputs : a table of rates such as `interest_by_issue_year.csv` of the `life` and `annuity` sets, which has the rates that the NAIC's
         Standard Valuation Law (Model #820, Section 4b) gives for each year of issue; each policy's year of issue, guarantee
         duration and, for annuities, plan type.
Calc   : a lookup.
Outputs: a rate for each policy, which its reserve keeps for life.

Income annuities bought since 2018 have rates of their own (`income_annuity`), and the life nonforfeiture rate its own formula
(`amw.projection.statutory.nonforfeiture_interest_rate`).

Upstream  : an assumption set's table of rates.
Downstream: `providers`, for the reserves of `whole_life` and `myga` policies (Steps 6d and 6e).
Back-trace: `docs/formula-map.md` Step 1d.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

def rate_by_issue_year(table: pd.DataFrame, issue_year: np.ndarray, guarantee_years: np.ndarray,
                       column: str = "valuation_rate", plan_type: Optional[np.ndarray] = None) -> np.ndarray:
    """Each policy's rate from a table by year of issue and guarantee duration:
    the row whose `first_issue_year`..`last_issue_year` holds the issue year and
    with the shortest `max_guarantee_years` at least the policy's guarantee
    duration. NaN where no row covers the policy, or the column is blank.

    A table with a `plan_type` column (annuities) is read at each policy's own
    `plan_type`: `"A"`, `"B"` or `"C"`, as `annuity_valuation_rate` defines them."""
    # FORMULA-MAP: Step 1d — the rate for the policy's issue year, guarantee duration and (annuities) plan type.
    year = np.asarray(issue_year, dtype=float)
    years = np.asarray(guarantee_years, dtype=float)
    out = np.full(year.shape, np.nan)
    if column not in table:
        return out
    by_plan = "plan_type" in table
    if by_plan:
        if plan_type is None:
            raise ValueError("These valuation rates are by plan type, so each policy needs one.")
        plan = np.char.upper(np.asarray(plan_type).astype(str))
        unknown = sorted(set(plan) - set(table["plan_type"]))
        if unknown:
            raise ValueError(f"plan_type must be one of {sorted(set(table['plan_type']))}, not {unknown}.")
    rows = table.sort_values("max_guarantee_years", ascending=False)
    for row in rows.to_dict("records"):
        first = -np.inf if pd.isna(row["first_issue_year"]) else float(row["first_issue_year"])
        last = np.inf if pd.isna(row["last_issue_year"]) else float(row["last_issue_year"])
        inside = (year >= first) & (year <= last) & (years <= float(row["max_guarantee_years"]))
        if by_plan:
            inside &= plan == row["plan_type"]
        out = np.where(inside, float(row[column]) if pd.notna(row[column]) else np.nan, out)
    return out


__all__ = [
    "rate_by_issue_year",
]
