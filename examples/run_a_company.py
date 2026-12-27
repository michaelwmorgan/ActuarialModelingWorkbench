"""
Run a company: its statements, what its blocks save each other, and what if
===========================================================================
The sample company (`inputs/companies/sample`): deferred annuities, pensions, whole life and long-term care, each with its assets, as one
legal entity under US and Bermuda rules.

  1. Its statements: US statutory, and the Bermuda economic balance sheet. Bermuda's are worked out at three dates only, which is quicker.
  2. Which blocks belong together: the capital each needs alone and inside the company, and what every pair saves.
  3. The company without a block, and with it at half and at twice its size.
  4. What if deaths, interest rates or the mix of business change.
  5. Whether the figures hold together.

`python -m amw.runner sample --what-ifs` does the same for any company folder and writes the tables for the dashboard.

Run:  python examples/run_a_company.py      (a few minutes on 20 cores, most of it for Bermuda)
"""

from __future__ import annotations

import time
from dataclasses import replace

import pandas as pd

from amw.assets import AssetShock
from amw.runner import (
    WhatIf, diversification, financial_statements, read_company, reconcile, run_company, run_what_ifs, size_sensitivity,
)

pd.set_option("display.width", 190)
REGIMES = {"us": "United States", "bermuda": "Bermuda"}
WHAT_IFS = [
    WhatIf("deaths 10% fewer", {"mortality": 0.90}),
    WhatIf("rates fall 1%", market=AssetShock("down", rate_shift=-0.01)),
    WhatIf("half the pensions reinsured", size=0.5, blocks=["pensions"]),
]


def main() -> None:
    started = time.perf_counter()
    company = read_company("sample")
    company = replace(company, years=5, scenarios={"level": company.scenarios["level"]})
    result = run_company(company, workers=-1, bermuda_years=(2027, 2031))                               # and the valuation date

    print("1. The company's statements ($m, rates level)")
    for regime, title in REGIMES.items():
        statements = financial_statements(result, regime)
        for statement in statements.lines:
            print(f"\n{title}\n{statements.table(statement, 'level', 1e6).round(2).to_string()}")

    print("\n2. What the blocks save each other at December 31, 2026 ($m of capital at each regime's target)")
    for regime, title in REGIMES.items():
        found = diversification(result, regime)
        first = found.company["measure"].iloc[0]
        by_block = found.at("by_block", "level", 2026, first).set_index("block")[["alone", "adds_last", "average_share", "benefit"]] / 1e6
        by_block.columns = ["alone", "added last", "average share", "saves"]
        sources = found.at("sources", "level", 2026).set_index("source")["benefit"] / 1e6
        print(f"\n{title}: each block\n{by_block.round(2).to_string()}")
        print(f"\n{title}: each pair\n{(found.matrix('level', 2026) / 1e6).round(2).to_string()}")
        print(f"\n{title}: where the {sources.sum():.2f} comes from\n{sources.round(2).to_string()}")

    print("\n3. The company with one block at half and at twice its size: capital at the target, December 31, 2026 ($m)\n")
    sizes = pd.concat([size_sensitivity(result, regime, block, (0.0, 0.5, 1.0, 2.0)).query("year == 2026")
                      .assign(regime=title, block=block) for regime, title in REGIMES.items() for block in result.blocks])
    print((sizes.pivot_table(index=["regime", "block"], columns="size", values="together", sort=False) / 1e6).round(2).to_string())

    print("\n4. What if ($m)")
    what_ifs = run_what_ifs(result, WHAT_IFS, workers=-1)
    for regime, title in REGIMES.items():
        for year in (2026, 2031):
            print(f"\n{title}, December 31, {year}\n{what_ifs.table(regime, 'level', year, unit=1e6).round(2).to_string()}")

    checks = reconcile(result)
    print(f"\n5. {int(checks['holds'].sum())} of {len(checks)} checks hold; the largest difference is {checks['share_of_assets'].max():.0e} of the "
          "assets:\n")
    print(checks.groupby(["regime", "check"], sort=False)["holds"].all().to_string())
    assert checks["holds"].all()
    print(f"\n{time.perf_counter() - started:.0f} seconds")


if __name__ == "__main__":
    main()
