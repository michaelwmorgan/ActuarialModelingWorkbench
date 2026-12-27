"""
Project a block of long-term care policies
==========================================
One cell of policies, projected on the best estimate with statutory reserves held.

  1. Premiums, benefits, lives and reserves, by policy year.
  2. Where one policy's figures come from: every rate and amount behind them, with checks.

It needs no files: the cell is made up below, on the illustrative assumption set. What each column means is in
docs/data-dictionary.md, and how it is worked out in docs/formula-map.md.

Run:  python examples/project_a_block.py
"""

from __future__ import annotations

import pandas as pd

from amw import ProjectionEngine, build_basis, explain_projection_report
from amw.reporting import annual_summary, present_values


def main() -> None:
    # Cash flows on the best estimate; the reserve on the statutory basis that goes with it.
    basis = build_basis("best_estimate")
    engine = ProjectionEngine()                      # to the last policy's maturity age

    # One model point: 1,000 identical policies.
    model_points = pd.DataFrame([{
        "model_point_id": "F60_5yr",
        "product": "ltc",
        "issue_age": 60,
        "gender": "Female",
        "count": 1000.0,
        "annual_premium": 2400.0,
        "benefit_monthly": 4500.0,
        "benefit_period_months": 60,
        "elimination_period_months": 3,
    }])

    result = engine.project(model_points, basis)
    by_year = annual_summary(result)[["year", "premium", "benefit", "inforce_active", "inforce_claim", "total_reserve"]]
    worth = present_values(result, basis.discount)

    print("1. The block by policy year (year 0 is the first), every fifth year:\n")
    print(by_year.iloc[::5].to_string(index=False, float_format="{:,.0f}".format))
    print(f"\nWorth today at {basis.discount.annual_rate:.2%} a year: premiums {worth['premium']:,.0f}, benefits {worth['benefit']:,.0f}, "
          f"net cash flow {worth['net_cash_flow']:,.0f}")

    print("\n2. One policy, with every step checked:\n")
    report = explain_projection_report(model_points.iloc[0], basis, horizon_months=24)
    print(report.checks[["check", "max_absolute_difference", "status"]].to_string(index=False))
    print()
    print(report.monthly_view.head(6).T.to_string(header=False, float_format="{:,.4f}".format))
    print("\n`report.to_excel(path)` writes these tables, the rates behind them and a guide to each step.")


if __name__ == "__main__":
    main()
