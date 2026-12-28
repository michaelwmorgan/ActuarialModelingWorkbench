"""
amw.runner.__main__
===================
**Runs a company from its folder: `python -m amw.runner <company>`.**

Inputs : a company's folder (`inputs/companies/README.md`), by path or by name, or the folder of one of its valuation dates.
Calc   : Steps C1-C5 with the options below, or only a review of the files.
Outputs: the main figures on screen, and the tables of `amw.runner.company_tables`.

    python -m amw.runner sample --review                   # what the files say, without a run
    python -m amw.runner sample                            # both regimes, statements, diversification
    python -m amw.runner sample/2025-12-31                 # an earlier valuation date; without one, the latest
    python -m amw.runner sample --regimes us --what-ifs    # US only, with the company's what-ifs
    python -m amw.runner sample --regimes us --years 30 --dividends

Upstream  : `company_files`, `review`, `company`, `what_if`, `company_tables`.
Downstream: `python dashboard/app.py`, which shows what this writes.
Back-trace: `docs/formula-map.md` Steps C1-C5.
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

import pandas as pd

from amw.runner.company import Company, CompanyResult, check_run, run_company
from amw.runner.company_files import read_company
from amw.runner.company_tables import check_output, default_company_output, write_company
from amw.runner.diversification import diversification
from amw.runner.distributable import BASES
from amw.runner.review import review_company
from amw.runner.statements import financial_statements, reconcile
from amw.runner.what_if import WhatIf, read_what_ifs, run_what_ifs

_TITLES = {"us": "United States: statutory surplus and risk-based capital", "bermuda": "Bermuda: economic balance sheet and BSCR"}


def _summary(result: CompanyResult, regime: str, scenario: str) -> str:
    """The company's capital by year and what its blocks save each other, in $ millions."""
    capital = financial_statements(result, regime).table("capital", scenario, 1e6)
    years = [y for y in capital.columns.unique() if len(capital.columns) <= 7 or y - capital.columns[0] in (0, 1, 2, 5, 10, 20, 30)]
    found = diversification(result, regime)
    blocks = found.at("by_block", scenario, int(years[0])).set_index("block")
    blocks = pd.concat([blocks[["alone", "adds_last", "average_share", "benefit"]] / 1e6, blocks["benefit_share"]], axis=1)
    return "\n\n".join([f"{_TITLES[regime]} ({scenario}, $ millions)", capital[years].round(2).to_string(),
                        f"Capital at the target each block needs alone and in the company, {years[0]}", blocks.round(3).to_string()])


def main(arguments: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m amw.runner", description="Run a company from its folder in US and Bermuda terms.")
    parser.add_argument("company", help="a company's folder or its name under inputs/companies/, for its latest valuation date; or "
                                                          "one date's, such as sample/2025-12-31")
    parser.add_argument("--review", action="store_true", help="only say what the company's files have in them")
    parser.add_argument("--regimes", nargs="+", choices=BASES, default=list(BASES))
    parser.add_argument("--years", type=int, help="how many years to project (default: what company.json says)")
    parser.add_argument("--bermuda-years", type=int, nargs="+", help="only these year-ends for Bermuda capital, besides the valuation date: quicker")
    parser.add_argument("--dividends", action="store_true", help="also pay out all capital above the target each December 31")
    parser.add_argument("--what-ifs", action="store_true", help="also run the what-ifs of company.json, or the standard ones")
    parser.add_argument("--workers", type=int, default=-1, help="worker processes (default: one a core)")
    parser.add_argument("--out", type=Path, help="where to write the tables (default: output/companies/<name>-<valuation date>)")
    args = parser.parse_args(arguments)
    with warnings.catch_warnings():
        warnings.showwarning = lambda message, *_: print(f"Note: {message}\n")
        try:
            if args.review:
                print(review_company(args.company).text())
                return
            company = read_company(args.company)
            company = company if args.years is None else replace(company, years=args.years)
            changes = read_what_ifs(args.company) if args.what_ifs else []
            check_run([company, *(change.apply(company) for change in changes)], args.regimes, args.dividends, args.bermuda_years)
            check_output(args.out or default_company_output(company.name, company.valuation_date))
        except (OSError, ValueError) as error:
            raise SystemExit(f"Nothing was run. {error}") from error
        _run(args, company, changes)


def _run(args: argparse.Namespace, company: Company, changes: List[WhatIf]) -> None:
    started = time.perf_counter()
    result = run_company(company, args.regimes, args.dividends, args.workers, bermuda_years=args.bermuda_years)
    what_ifs = run_what_ifs(result, changes, args.workers) if changes else None
    scenario = next(iter(company.scenarios))
    print(f"{company.name}, valued at {company.valuation_date}: {', '.join(result.blocks)}")
    for regime in result.regimes:
        print("\n" + _summary(result, regime, scenario))
        if what_ifs is not None:
            years = financial_statements(result, regime).frame["year"]
            year = int(min(years[years >= years.min() + 5], default=years.max()))
            print(f"\nWhat if, at the end of {year}{', paying no dividends' if args.dividends else ''} ($ millions)")
            print(what_ifs.table(regime, scenario, year, unit=1e6).round(2).to_string())
    checks = reconcile(result)
    print(f"\n{int(checks['holds'].sum())} of {len(checks)} checks of the statements hold.")
    folder = write_company(result, what_ifs, args.out, args.workers)
    print(f"Tables in {folder} after {time.perf_counter() - started:.0f} seconds. See them with: python dashboard/app.py")


if __name__ == "__main__":
    main()
