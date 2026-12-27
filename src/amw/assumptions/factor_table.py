"""
amw.assumptions.factor_table
============================
**A regulator's capital factors by year.**

Inputs : a file with a row for each group, item and band. A row is in force from its `from_year` until a later row with the same
         group and item replaces it. A factor that changes with an amount or an age has a row for each band, `over` where it
         starts.
Calc   : the rows in force in a year, and a charge that adds up its bands.
Outputs: `FactorTable`.

Upstream  : a file under `inputs/tables/`.
Downstream: `rbc` (the NAIC's factors) and `bscr` (the Bermuda Monetary Authority's); `amw.audit.capital`, which writes them out.
Back-trace: `docs/data-dictionary.md` (regulatory tables).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorTable:
    """The factors for one year-end: `table` has one row per group, item and band."""

    label: ClassVar[str] = "capital"

    year: int
    table: pd.DataFrame

    def _rows(self, group: str, item: str) -> pd.DataFrame:
        rows = self.table[(self.table["group"] == group) & (self.table["item"] == item)]
        if rows.empty:
            known = sorted(self.table.loc[self.table["group"] == group, "item"].unique())
            raise KeyError(f"No {self.year} {self.label} factor for {group!r} {item!r}"
                           + (f": expected one of {known}." if known else "."))
        return rows

    def has(self, group: str) -> bool:
        """Whether the year has factors of this group."""
        return bool((self.table["group"] == group).any())

    def items(self, group: str) -> list:
        """The group's items in the order of the table."""
        return list(dict.fromkeys(self.table.loc[self.table["group"] == group, "item"]))

    def factor(self, group: str, item: str = "") -> float:
        """The factor of a group with one, or of its first band."""
        return float(self._rows(group, item)["factor"].iloc[0])

    def average(self, group: str, amount: Union[float, np.ndarray], item: str = "") -> np.ndarray:
        """The average factor over the bands that `amount` fills: the first band's when it is 0."""
        rows = self._rows(group, item)
        start, factor = rows["over"].to_numpy(dtype=float), rows["factor"].to_numpy(dtype=float)
        amount = np.asarray(amount, dtype=float)[..., None]
        within = np.clip(amount, start, np.append(start[1:], np.inf)) - start
        total = within.sum(axis=-1)
        return np.divide((within * factor).sum(axis=-1), total, out=np.full(total.shape, factor[0]), where=total > 0)

    def band(self, group: str, at: Union[float, np.ndarray], item: str = "") -> np.ndarray:
        """The factor of the one band that `at` falls in (an age, or a number of years)."""
        rows = self._rows(group, item)
        start, factor = rows["over"].to_numpy(dtype=float), rows["factor"].to_numpy(dtype=float)
        return factor[np.clip(np.searchsorted(start, np.asarray(at, dtype=float), side="right") - 1, 0, len(factor) - 1)]


@lru_cache(maxsize=8)
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"item": str}, keep_default_na=False)


def factors_in_force(path: Union[str, Path], year: int) -> pd.DataFrame:
    """The rows of a factor file that apply at the end of `year`."""
    table = _read(Path(path))
    table = table[table["from_year"] <= int(year)]
    latest = table.groupby(["group", "item"])["from_year"].transform("max")
    return table[table["from_year"] == latest].reset_index(drop=True)


__all__ = ["FactorTable", "factors_in_force"]
