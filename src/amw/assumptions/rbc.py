"""
amw.assumptions.rbc
===================
**The NAIC's life risk-based capital factors by year (Steps R1-R4).**

Inputs : `inputs/tables/naic/life_rbc_factors.csv`: the factors as printed in the life and fraternal RBC instructions, before tax,
         with the share of the tax rate that each one is relieved by (80% on bonds, 75% on mortgages and cash, all of it on most
         of the rest).
Calc   : picks the factors in force in a year. A factor that falls as the amount grows has a row for each band, `over` the amount
         it starts at: the first $500 million of net amount at risk at one factor, the next $24.5 billion at another.
Outputs: `RbcFactors`, for the years of `RBC_YEARS`.

Upstream  : `factor_table`, which reads the file.
Downstream: `amw.runner.rbc`, `amw.assets.rbc`, `amw.audit.us_capital`.
Back-trace: `docs/formula-map.md` Steps R1-R4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from amw.core import inputs_root

from .factor_table import FactorTable, factors_in_force

#: The year-ends the table has been checked for, first and last.
RBC_YEARS = (2023, 2026)


def default_rbc_file() -> Path:
    """`<repo>/inputs/tables/naic/life_rbc_factors.csv`."""
    return inputs_root() / "tables" / "naic" / "life_rbc_factors.csv"


class RbcFactors(FactorTable):
    """The NAIC's factors for one year-end."""

    label = "RBC"

    def tax_share(self, group: str, item: str = "") -> float:
        """The share of the tax rate that comes off the charge."""
        return float(self._rows(group, item)["tax_share"].iloc[0])


def rbc_factors(year: int, path: Optional[Union[str, Path]] = None) -> RbcFactors:
    """The factors for a December 31. A year the table has not been checked for is refused:
    the NAIC changes some factors most years."""
    first, last = RBC_YEARS
    if not first <= int(year) <= last:
        raise ValueError(f"The RBC factors held run from year-end {first} to {last}, not {year}. Add the year's changes to "
                         "life_rbc_factors.csv, or name the year to use (RbcRules(year=...)).")
    return RbcFactors(year=int(year), table=factors_in_force(path or default_rbc_file(), year))


__all__ = ["RBC_YEARS", "RbcFactors", "default_rbc_file", "rbc_factors"]
