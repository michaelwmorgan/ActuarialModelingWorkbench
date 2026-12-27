"""
amw.assumptions.bscr
====================
**The Bermuda Monetary Authority's solvency capital factors by year (Steps B1-B8).**

Inputs : `inputs/tables/bma/bscr_factors.csv`: the factors as printed in the Authority's rules for long-term insurers, with the
         correlation matrices and the weights that phase the new formula in; and `interest_rate_shocks.csv`, the shocks to
         interest rates by currency and term.
Calc   : picks the factors in force in a year. Class C, D and E insurers have the same ones. A year's charges come from the
         factors of the valuation, while the phase-in weights go by each year-end (`phase_in`).
Outputs: `BscrFactors`, `RateShocks` and `PhaseIn`.

Upstream  : `factor_table`, which reads the file.
Downstream: `amw.runner.bscr` and `bscr_liability`, `amw.assets.bscr`, `amw.audit.bermuda_capital`.
Back-trace: `docs/formula-map.md` Steps B1-B8.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.core import inputs_root

from .factor_table import FactorTable, factors_in_force

#: The year-ends the factors have been checked for, first and last.
BSCR_YEARS = (2024, 2026)


def _bma_file(name: str) -> Path:
    return inputs_root() / "tables" / "bma" / name


def default_bscr_file() -> Path:
    """`<repo>/inputs/tables/bma/bscr_factors.csv`."""
    return _bma_file("bscr_factors.csv")


class BscrFactors(FactorTable):
    """The BMA's factors for one year-end."""

    label = "BSCR"

    def correlation(self, group: str, risks: Sequence[str], over: Optional[str] = None) -> np.ndarray:
        """The correlation matrix of `risks` in a `correlation_*` group, 1 on the diagonal and 0
        where the table has no pair. Pairs in the group `over` replace the first's."""
        table: Dict[Tuple[str, str], float] = {}
        for name in (group, *([over] if over else [])):
            rows = self.table[self.table["group"] == name]
            for item, factor in zip(rows["item"], rows["factor"]):
                first, second = item.split("|")
                table[(first, second)] = table[(second, first)] = float(factor)
        return np.array([[1.0 if a == b else table.get((a, b), 0.0) for b in risks] for a in risks])


def bscr_factors(year: int, path: Optional[Union[str, Path]] = None) -> BscrFactors:
    """The factors for the end of `year`. A year they have not been checked for is refused."""
    first, last = BSCR_YEARS
    if not first <= int(year) <= last:
        raise ValueError(f"The BSCR factors held run from year-end {first} to {last}, not {year}. Check the BMA's rules for the "
                         "year and add what changed to bscr_factors.csv, or name the year to use (BscrRules(year=...)).")
    return BscrFactors(year=int(year), table=factors_in_force(path or default_bscr_file(), year))


@dataclass(frozen=True)
class PhaseIn:
    """How much of the BSCR comes from the formula of 2019 (`new_formula`), and how much of its
    long-term insurance risk from separate lapse and expense charges (`lapse_and_expense`)."""

    new_formula: float
    lapse_and_expense: float


FULLY_PHASED_IN = PhaseIn(1.0, 1.0)


@lru_cache(maxsize=None)                                       # the risk margin asks for every year of a long run
def phase_in(year: int, path: Optional[Union[str, Path]] = None) -> PhaseIn:
    """The weights at the end of `year`: 80% and 30% for 2026, 100% from 2028 and from 2033."""
    if int(year) < BSCR_YEARS[0]:
        raise ValueError(f"The phase-in weights held start at year-end {BSCR_YEARS[0]}, not {year}.")
    table = BscrFactors(year=int(year), table=factors_in_force(path or default_bscr_file(), year))
    return PhaseIn(table.factor("phase_in", "new_formula"), table.factor("phase_in", "lapse_and_expense"))


@dataclass(frozen=True)
class RateShocks:
    """The BMA's interest rate shocks for one currency, by term in years: what is added to the
    risk-free spot curve, `up` and `down` (negative)."""

    term_years: np.ndarray
    up: np.ndarray
    down: np.ndarray


@lru_cache(maxsize=4)
def _read_shocks(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def interest_rate_shocks(currency: str = "USD", path: Optional[Union[str, Path]] = None) -> RateShocks:
    """The interest rate shocks for a currency (Step B3). Those held are the US dollar shocks
    of the BMA's consultation of March 2018. Check them against its current file before filing."""
    table = _read_shocks(Path(path) if path else _bma_file("interest_rate_shocks.csv"))
    rows = table[table["currency"] == currency].sort_values("term_years")
    if rows.empty:
        raise ValueError(f"No interest rate shocks for {currency!r}: the file has {sorted(table['currency'].unique())}.")
    rows = rows[rows["from_year"] == rows["from_year"].max()]
    return RateShocks(*(rows[c].to_numpy(dtype=float) for c in ("term_years", "up", "down")))


__all__ = ["BSCR_YEARS", "FULLY_PHASED_IN", "BscrFactors", "PhaseIn", "RateShocks", "bscr_factors", "default_bscr_file",
           "interest_rate_shocks", "phase_in"]
