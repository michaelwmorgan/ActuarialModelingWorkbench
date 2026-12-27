"""
amw.runner
==========
**The top layer: whole runs, from one block's policies and assets to a company's statements, capital and dividends.**

Inputs : a company's folder (`read_company`), or a block's model points, basis and assets, and economic scenarios.
Calc   : one module for each group of steps, in the order a run takes them:

           S0-S5   liability_scenarios, alm       a block and the assets behind it, month by month in each economic scenario:
                                                  balance sheet, income and surplus
           T1-T9   income_tax, admitted_assets    federal income tax and deferred tax; how much of a deferred tax asset or a
                                                  negative IMR counts as surplus
           R1-R7   rbc                            US life risk-based capital at each year-end
           S6-S7   sba, liability_spread          Bermuda best estimate, and the spread that gives it
           B1-B8   bscr_liability, bscr           Bermuda solvency capital at each year-end
           D1-D7   distributable                  what can be paid to the owner each December 31
           C1-C5   company_files, review,         several blocks as one company, in either regime: its files, a check of them,
                   company, by_feature,           the run, cash flows and assets by feature, and the tables it leaves
                   company_tables
           F1-F4   statements                     balance sheet, income statement and surplus account
           V1-V4   diversification                what the blocks save each other, by pair and by source
           W1-W2   what_if                        the company again with something changed

Outputs: a result object from each, with its figures in a table (`frame`).

**What is on unless a run says otherwise.** Results are after federal income tax, investment expenses and the assumption set's policy
expenses, with US risk-based capital and the limits on a negative IMR. `income_tax=None`, `imr_limits=None` or `rbc=None` leaves one out.

Upstream  : every other package: this is the only one that may use them all.
Downstream: `python -m amw.runner <company>`, `amw.audit`, the dashboard.
Back-trace: `docs/formula-map.md` Steps S0-W2; `docs/guide.md`.
"""

from __future__ import annotations

from amw.core import IncomeTax
from amw.runner.admitted_assets import ImrLimits
from amw.runner.alm import AlmResult, liability_series, project_alm, size_assets_to_reserve
from amw.runner.bscr import BscrResult, BscrRules, combine_bscr, project_bscr, scale_bscr
from amw.runner.bscr_liability import LiabilityBlock
from amw.runner.company import (
    COMPANY,
    Block,
    Company,
    CompanyResult,
    RegimeResult,
    pay_dividends,
    run_companies,
    run_company,
)
from amw.runner.company_files import read_company
from amw.runner.company_tables import default_company_output, write_company
from amw.runner.distributable import (
    DistributableResult,
    DividendRules,
    capital_table,
    combine_distributable,
    distributable_values,
    project_distributable_earnings,
)
from amw.runner.diversification import Diversification, diversification, size_sensitivity
from amw.runner.liability_scenarios import market_rates, project_liability_scenarios
from amw.runner.rbc import RbcResult, RbcRules, combine_rbc, scale_rbc
from amw.runner.review import Review, review_company
from amw.runner.sba import RequiredAssets, SbaBelResult, required_starting_assets, sba_best_estimate
from amw.runner.statements import Statements, financial_statements, reconcile
from amw.runner.what_if import AS_IS, WhatIf, WhatIfResults, read_what_ifs, run_what_ifs, standard_what_ifs

__all__ = [
    # one block and its assets
    "AlmResult",
    "project_alm",
    "market_rates",
    "project_liability_scenarios",
    "liability_series",
    "size_assets_to_reserve",
    "IncomeTax",
    "ImrLimits",
    # United States: risk-based capital
    "RbcRules",
    "RbcResult",
    "combine_rbc",
    "scale_rbc",
    # Bermuda: best estimate and solvency capital
    "LiabilityBlock",
    "RequiredAssets",
    "SbaBelResult",
    "required_starting_assets",
    "sba_best_estimate",
    "BscrRules",
    "BscrResult",
    "project_bscr",
    "combine_bscr",
    "scale_bscr",
    # what can be paid out
    "DividendRules",
    "DistributableResult",
    "project_distributable_earnings",
    "combine_distributable",
    "distributable_values",
    "capital_table",
    # a company
    "COMPANY",
    "Block",
    "Company",
    "CompanyResult",
    "RegimeResult",
    "read_company",
    "Review",
    "review_company",
    "run_company",
    "run_companies",
    "pay_dividends",
    "Statements",
    "financial_statements",
    "reconcile",
    "Diversification",
    "diversification",
    "size_sensitivity",
    "AS_IS",
    "WhatIf",
    "WhatIfResults",
    "read_what_ifs",
    "run_what_ifs",
    "standard_what_ifs",
    "default_company_output",
    "write_company",
]
