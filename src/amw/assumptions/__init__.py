"""
amw.assumptions
===============
**Assumption sets and published tables, put together into the `Basis` a projection runs on.**

Inputs : assumption sets, one folder each under `inputs/assumptions/`: a `manifest.json` that names every table, and the tables as
         CSV files or as the Society of Actuaries' published ones (`inputs/tables/soa/`); and the regulators' and the government's
         tables under `inputs/tables/` and `inputs/economic/history/`.
Calc   : - `BaseTableLibrary`, `AssumptionSets`: the tables of a set, and which sets there are;
         - `build_basis(kind, assumption_set=...)`: a best estimate or statutory `Basis`, through `BestEstimateProvider` or
           `StatutoryProvider`;
         - `rate_by_issue_year`, `income_annuity_valuation_rate`: the highest interest rates reserves may use, by year of issue;
         - `treasury_market`, `treasury_spot_curve`: Treasury yields of a month;
         - `expected_retirement_age`, `PlanBasis`: when members of a pension plan retire, and what lump sums are worked out on.
Outputs: a `Basis`, and the figures above.

Upstream  : `amw.core`.
Downstream: `amw.projection`, `amw.runner`, `amw.audit.ltc_inputs`.
Back-trace: `docs/methods.md`; `docs/data-dictionary.md` (assumption inputs).
"""

from __future__ import annotations

from .tables import (
    AssumptionSets,
    BaseTableLibrary,
    default_assumptions_root,
    default_tables_dir,
    resolve_coords_grid,
)
from .income_annuity import income_annuity_valuation_rate, valuation_rate_bucket
from .pension import PlanBasis, expected_retirement_age, irs_unisex_mortality
from .required_distributions import required_distribution_age, required_distribution_share
from .soa import SoaTableLibrary, XtbmlTable, default_soa_tables_dir, read_xtbml
from .treasury import default_treasury_file, par_to_spot, treasury_market, treasury_rate, treasury_spot_curve
from .valuation_interest import rate_by_issue_year
from .providers import (
    BestEstimateProvider,
    StatutoryProvider,
    build_basis,
)

__all__ = [
    "AssumptionSets",
    "BaseTableLibrary",
    "default_assumptions_root",
    "default_tables_dir",
    "resolve_coords_grid",
    "SoaTableLibrary",
    "XtbmlTable",
    "default_soa_tables_dir",
    "read_xtbml",
    "rate_by_issue_year",
    "default_treasury_file",
    "par_to_spot",
    "treasury_market",
    "treasury_spot_curve",
    "treasury_rate",
    "income_annuity_valuation_rate",
    "valuation_rate_bucket",
    "PlanBasis",
    "expected_retirement_age",
    "irs_unisex_mortality",
    "required_distribution_age",
    "required_distribution_share",
    "StatutoryProvider",
    "BestEstimateProvider",
    "build_basis",
]
