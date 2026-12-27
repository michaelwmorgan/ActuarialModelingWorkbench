"""
amw.reporting
=============
**Results added up.**

Inputs : liability results (`ProjectionResult`).
Calc   : `summary`: totals by month and year, and present values.
Outputs: tables.

Upstream  : `amw.core`.
Downstream: `amw.runner`, which adds up with it; `examples/`.
Back-trace: `docs/data-dictionary.md` (output columns).
"""

from __future__ import annotations

from .summary import annual_summary, monthly_totals, present_values

__all__ = ["annual_summary", "monthly_totals", "present_values"]
