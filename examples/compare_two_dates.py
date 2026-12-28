"""
Compare two valuation dates: what was expected of each block, and what happened
===============================================================================
The sample company (`inputs/companies/sample`) at December 31, 2025 and 2026. Each date has a folder with its policies, its assets and its
`company.json`, and the company's assumption sets are beside them: the layout to copy for a company of your own.

For each block, from one date to the next:

  1. What was expected, and what happened: the policies of 2025 projected for 12 months on the assumptions of 2025, against those that are
     still in the file of 2026, and what is new. The reserve on each whole life policy still in force is exactly the one expected. In the
     other blocks it also depends on what happened to the policy: a withdrawal, a claim, a member who retired, or a change in interest rates.
  2. What changed in the files: the assumption sets, the holdings bought and gone, and whether every holding kept is 12 months nearer its
     maturity, which nothing else checks.

Run:  python examples/compare_two_dates.py      (half a minute)
      python examples/compare_two_dates.py inputs/companies/private/<name> 2026-12-31 2027-12-31
"""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import Dict

import pandas as pd

from amw import ProjectionEngine
from amw.runner import Block, Company, market_rates, read_company

pd.set_option("display.width", 190)


def in_force(company: Company, block: Block, month: int = 0) -> pd.DataFrame:
    """The policies in force and the statutory reserve on them, `month` months after the valuation date, by policy. What is owed but not
    yet paid on a death or a surrender is left out: no policy file has it."""
    basis = replace(block.basis, market=market_rates(company.base_scenario))
    frame = ProjectionEngine(horizon_months=month + 1).project(block.model_points, basis, product=block.product).frame
    frame = frame[frame["month"] == month].set_index("model_point_id")
    owed = frame["disabled_life_reserve"] if block.product.benefit_kind == "none" else 0.0
    return pd.DataFrame({"policies": frame["inforce_active"] + frame.get("inforce_claim", 0.0),
                         "reserve": (frame["total_reserve"] - owed - frame.get("deferred_premium_asset", 0.0)) / 1e6})


def expected_and_actual(then: Company, now: Company, months: int) -> pd.DataFrame:
    """Every block's policies and reserve ($m) at the first date, as expected at the second, and as they are."""
    rows: Dict[tuple, pd.Series] = {}
    for name in now.blocks:
        actual = in_force(now, now.blocks[name])
        if name not in then.blocks:
            rows[name, "new policies"] = actual.sum()
            continue
        known = actual.index.isin(then.blocks[name].model_points["model_point_id"].astype(str))
        rows[name, "at the first date"] = in_force(then, then.blocks[name]).sum()
        rows[name, "expected at the second"] = in_force(then, then.blocks[name], months).sum()
        rows[name, "still in force"] = actual[known].sum()
        rows[name, "new policies"] = actual[~known].sum()
    return pd.DataFrame(rows).T


def changes_in_the_files(then: Company, now: Company, months: int) -> pd.DataFrame:
    """For every block at both dates, its assumption sets and what became of its holdings."""
    rows = {}
    for name in [name for name in now.blocks if name in then.blocks]:
        before, after = then.blocks[name], now.blocks[name]
        sets = [block.basis.provider.library.dir.name for block in (before, after)]
        held = before.assets.merge(after.assets, on="asset_id", suffixes=("_then", "_now")).query("asset_class_now != 'cash'")
        older = held["maturity_months_then"] - held["maturity_months_now"] == months
        rows[name] = {"assumptions": sets[0] if sets[0] == sets[1] else " -> ".join(sets),
                      "holdings kept": len(held), "of them not older": ", ".join(held.loc[~older, "asset_id"]) or "none",
                      "gone": ", ".join(sorted(set(before.assets["asset_id"]) - set(after.assets["asset_id"]))),
                      "bought": ", ".join(sorted(set(after.assets["asset_id"]) - set(before.assets["asset_id"])))}
    return pd.DataFrame(rows).T


def main() -> None:
    folder, first, second = sys.argv[1:] or ("sample", "2025-12-31", "2026-12-31")
    then, now = read_company(f"{folder}/{first}"), read_company(f"{folder}/{second}")
    months = (pd.Period(second, "M") - pd.Period(first, "M")).n

    print(f"{now.name} from {then.valuation_date} to {now.valuation_date}")
    print("\n1. Policies, and the statutory reserve net of deferred premiums ($m)\n")
    print(expected_and_actual(then, now, months).round({"policies": 0, "reserve": 2}).to_string())
    print("\n2. What changed in the files\n")
    print(changes_in_the_files(then, now, months).T.to_string())


if __name__ == "__main__":
    main()
