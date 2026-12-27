"""
amw: Actuarial Modeling Workbench
=================================
**Projects blocks of life, annuity, pension, long-term care and critical illness business and the assets behind them, and gives a
company's balance sheets, income statements and capital under US and Bermuda rules.**

Inputs : `inputs/`: policies, assumption sets, regulatory tables, economic scenarios, and companies made up of blocks.
Calc   : one package for each stage. Each uses only those above it in this list:

           - `amw.core`: what every stage is written in terms of (policies, rate tables, discounting, a `Basis`, results);
           - `amw.assumptions`: published and company tables, put together into the rates of a `Basis`;
           - `amw.projection`: policies month by month: lives, cash flows, reserves;
           - `amw.assets`: assets month by month: income, defaults, sales, purchases, book and market value;
           - `amw.reporting`: totals and present values;
           - `amw.runner`: assets and liabilities together: tax, statements, capital, dividends, companies, what-ifs, tables for the dashboard;
           - `amw.audit`: Excel workbooks that work the results out again.
Outputs: a result object from each stage, with its figures in a table.

The names used most can be imported from here: `from amw import ProjectionEngine, build_basis, read_model_points`.

Upstream  : nothing.
Downstream: `python -m amw.runner <company>`, `python -m amw.audit <company>`, `dashboard/app.py`, `examples/`.
Back-trace: `docs/methods.md` (how it fits together), `docs/formula-map.md` (every formula).
"""

from __future__ import annotations

# The names a first projection needs. Everything else comes from its own package: `amw.runner` for a
# block with its assets, tax and capital, or a whole company; `amw.reporting`.
from amw.assets import AssetProjectionEngine
from amw.assumptions import BaseTableLibrary, build_basis
from amw.core import ProjectionResult, read_model_points, write_model_points
from amw.projection import ProjectionEngine, explain_projection_report, get_product

__version__ = "0.1.0"

__all__ = [
    "AssetProjectionEngine",
    "ProjectionResult",
    "read_model_points",
    "write_model_points",
    "BaseTableLibrary",
    "build_basis",
    "ProjectionEngine",
    "explain_projection_report",
    "get_product",
    "__version__",
]
