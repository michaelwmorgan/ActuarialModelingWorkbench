"""
amw.core
========
**What every other part of the platform is written in terms of.** It uses nothing else in the platform, so it can be read first.

Inputs : policies, tables of rates, and rules, given by the packages below.
Calc   : no projection. It has
           - `ModelPointSchema`: the columns of a file of policies, or of cells of identical ones; `limits` and `table_files`: what a
             number and a cell can be;
           - `RateTable`, and for published mortality tables `SelectUltimateTable`, `ImprovementScale`, `GenerationalTable`;
           - `ClaimTables`: how long-term care claims run off;
           - `DiscountCurve`: present values on a monthly grid; `MarketRates`: the interest rates a policy's terms depend on;
           - `Basis`: the assumptions, reserve method and discount curve that a projection runs on;
           - `ProjectionResult` and the names of its columns;
           - `IncomeTax`, `TaxReturn`: the federal income tax rules and the return worked out from them;
           - where the input files are, and how work is spread over the computer's cores.
Outputs: these, for every package to import from `amw.core`.

Upstream  : nothing.
Downstream: every other package.
Back-trace: `docs/methods.md` (how the parts fit together), `docs/methods.md`.
"""

from __future__ import annotations

from .paths import inputs_root, repo_root
from .parallel import Workers, process_pool, resolve_workers, run_all
from .discount import DiscountCurve, MONTHS_PER_YEAR
from .rate_table import MultiplicativeRateTable, RateTable, annual_to_monthly_rate
from .mortality import GenerationalTable, ImprovementScale, IssueYearTable, SelectUltimateTable
from .model_point import (
    ModelPointSchema,
    State,
    ValuationRun,
    coerce_model_points,
    calendar_year_grid,
    default_model_points_root,
    duration_grid,
    issue_months,
    issue_years,
    months_in_force,
    policies_in_force,
    policy_year_grid,
    read_model_points,
    read_valuation_run,
    valuation_months,
    whole_months_between,
    write_valuation_run,
    write_model_points,
)
from .market import MarketRates
from .claim_tables import CLAIM_DURATION, DISABLED_AGE, ClaimTables, band_containing, claim_tables_from_rates, policy_labels, restressed
from .basis import (
    DEFERRED_RETIREMENT_AGES,
    RESERVE_TIMINGS,
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    LapseStress,
    PolicyExpense,
    RateProvider,
    TaxReserveRules,
    ValuationMethod,
    assumption_multiples,
)
from .income_tax import IncomeTax, TaxFeed, TaxReturn
from .result import (
    BENEFIT_COLUMNS,
    BLOCK_DETAILS,
    CASHFLOW_COLUMNS,
    INDEX_COLUMNS,
    OCCUPANCY_COLUMNS,
    POLICY_VALUE_COLUMNS,
    POLICY_VALUE_STOCKS,
    RESERVE_COLUMNS,
    RBC_COLUMNS,
    TAX_COLUMNS,
    VALUE_COLUMNS,
    CashFlow,
    Occupancy,
    PolicyValue,
    ProjectionResult,
    ReserveItem,
    RbcItem,
    TaxItem,
    run_details,
)
from .registry import PRODUCT_REGISTRY, Registry

__all__ = [
    "MONTHS_PER_YEAR",
    "DiscountCurve",
    "MultiplicativeRateTable",
    "RateTable",
    "annual_to_monthly_rate",
    "SelectUltimateTable",
    "ImprovementScale",
    "GenerationalTable",
    "IssueYearTable",
    "ModelPointSchema",
    "State",
    "ValuationRun",
    "coerce_model_points",
    "default_model_points_root",
    "duration_grid",
    "calendar_year_grid",
    "issue_months",
    "months_in_force",
    "policies_in_force",
    "issue_years",
    "policy_year_grid",
    "read_model_points",
    "read_valuation_run",
    "valuation_months",
    "inputs_root",
    "repo_root",
    "Workers",
    "process_pool",
    "resolve_workers",
    "run_all",
    "whole_months_between",
    "write_valuation_run",
    "write_model_points",
    "CLAIM_DURATION",
    "DISABLED_AGE",
    "ClaimTables",
    "band_containing",
    "claim_tables_from_rates",
    "policy_labels",
    "restressed",
    "AssumptionType",
    "assumption_multiples",
    "Basis",
    "BasisKind",
    "ConstantRateProvider",
    "LapseStress",
    "PolicyExpense",
    "RateProvider",
    "TaxReserveRules",
    "ValuationMethod",
    "IncomeTax",
    "TaxFeed",
    "TaxReturn",
    "DEFERRED_RETIREMENT_AGES",
    "RESERVE_TIMINGS",
    "MarketRates",
    "CashFlow",
    "Occupancy",
    "ProjectionResult",
    "ReserveItem",
    "PolicyValue",
    "TaxItem",
    "TAX_COLUMNS",
    "RbcItem",
    "RBC_COLUMNS",
    "POLICY_VALUE_COLUMNS",
    "POLICY_VALUE_STOCKS",
    "INDEX_COLUMNS",
    "BENEFIT_COLUMNS",
    "BLOCK_DETAILS",
    "run_details",
    "CASHFLOW_COLUMNS",
    "RESERVE_COLUMNS",
    "OCCUPANCY_COLUMNS",
    "VALUE_COLUMNS",
    "Registry",
    "PRODUCT_REGISTRY",
]
