"""
amw.assumptions.pension
=======================
**Published tables for the members of a US pension plan whose benefits a group annuity takes over (pension risk transfer).**

Inputs : `inputs/tables/pbgc/`: the PBGC's expected retirement ages (29 CFR 4044.55 to 4044.58);
         and `inputs/tables/irs/`: the IRS's unisex mortality table for lump sums (Internal Revenue
         Code Section 417(e)(3)).
Calc   : when a member who has not retired yet is expected to, by the size of the pension and the ages it can start at
         (`expected_retirement_age`); and what the plan converts a pension on (`PlanBasis`): the interest rate its early
         retirement factors use, and the rates and mortality of a lump sum paid instead of the pension.
Outputs: an age for each member, and the plan's basis.

Upstream  : `amw.core.paths` (where the files are).
Downstream: `providers`, for the retirement and lump sums of `prt` policies; `amw.audit.pension_reserve`, which writes the tables out.
Back-trace: `docs/formula-map.md` Steps P2, P3 and P6.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from amw.core import inputs_root

#: The PBGC's retirement rate categories (Tables II-A, II-B and II-C).
RETIREMENT_CATEGORIES = ("low", "medium", "high")


@dataclass(frozen=True)
class PlanBasis:
    """What a pension plan converts its benefits on.

    `equivalence_interest` and `mortality` give the actuarially equivalent early
    retirement factors of a plan that states no reduction (Step P3).
    `segment_rates` are the three IRS spot segment rates a lump sum is worked out
    on, for payments in its first 5 years, the next 15 and after (Step P6), with
    the same mortality: annual rates by age from 0, half male and half female."""

    equivalence_interest: float
    segment_rates: Tuple[float, float, float]
    mortality: np.ndarray


def _tables_dir(name: str) -> Path:
    return inputs_root() / "tables" / name


@lru_cache(maxsize=1)
def pbgc_tables() -> Tuple[pd.DataFrame, np.ndarray, int, int]:
    """The PBGC's Table I (pension size limits by year) and Tables II-A to II-C as
    `ages[category, earliest age, unreduced age]`, with the first age on each axis."""
    limits = pd.read_csv(_tables_dir("pbgc") / "retirement_rate_categories.csv", index_col="unreduced_age_year")
    long = pd.read_csv(_tables_dir("pbgc") / "expected_retirement_ages.csv")
    first, unreduced = int(long["earliest_age"].min()), int(long["unreduced_age"].min())
    ages = np.full((3, int(long["earliest_age"].max()) - first + 1, int(long["unreduced_age"].max()) - unreduced + 1), np.nan)
    ages[[RETIREMENT_CATEGORIES.index(c) for c in long["category"]], long["earliest_age"] - first,
         long["unreduced_age"] - unreduced] = long["expected_age"]
    return limits, ages, first, unreduced


def _nearest(age: np.ndarray) -> np.ndarray:
    """Age nearest birthday; half years round up (29 CFR 4044.2)."""
    return np.floor(np.asarray(age, dtype=float) + 0.5)


def expected_retirement_age(age: np.ndarray, earliest_age: np.ndarray, unreduced_age: np.ndarray,
                            monthly_pension: np.ndarray, unreduced_year: np.ndarray,
                            category: Optional[np.ndarray] = None) -> np.ndarray:
    """The age each member is expected to start the pension at, by the PBGC's tables.

    `earliest_age` is the plan's; a member already past it can start no earlier
    than their age now. `monthly_pension` is the pension payable at the unreduced
    age, and `unreduced_year` the year the member reaches it: together they put
    the member in the low, medium or high category (Table I), unless `category`
    names one. The PBGC puts every member in the high category when the plan
    lets them start without leaving their job (Section 4044.56).

    The tables run from an earliest age of 42 to 70 and an unreduced age of 60 to
    70. Outside them the nearest row or column is read, and the answer is kept
    between the earliest and the unreduced age."""
    limits, ages, first_earliest, first_unreduced = pbgc_tables()
    earliest = np.maximum(np.asarray(earliest_age, dtype=float), _nearest(age))
    unreduced = np.asarray(unreduced_age, dtype=float)
    year = np.clip(np.asarray(unreduced_year, dtype=int), limits.index.min(), limits.index.max())
    pension = np.asarray(monthly_pension, dtype=float)
    # FORMULA-MAP: Step P2 — category by pension size (PBGC Table I), then the expected age (Tables II-A to II-C).
    size = np.select([pension < limits["low_below"].loc[year].to_numpy(),
                      pension <= limits["high_above"].loc[year].to_numpy()], [0, 1], default=2)
    if category is not None:
        for k, name in enumerate(RETIREMENT_CATEGORIES):
            size = np.where(np.asarray(category).astype(str) == name, k, size)
    row = np.clip(_nearest(earliest) - first_earliest, 0, ages.shape[1] - 1).astype(int)
    column = np.clip(_nearest(unreduced) - first_unreduced, 0, ages.shape[2] - 1).astype(int)
    expected = ages[size, row, column]
    expected = np.where(np.isnan(expected), earliest, expected)
    return np.maximum(np.minimum(expected, unreduced), earliest)


@lru_cache(maxsize=1)
def irs_unisex_mortality() -> np.ndarray:
    """Annual rates of death by age from 0 to 120: the table for minimum lump sums
    paid in 2027 (IRS Notice 2026-27), half the male rate and half the female."""
    table = pd.read_csv(_tables_dir("irs") / "static_mortality_2027.csv")
    return table.sort_values("attained_age")["unisex"].to_numpy(dtype=float)


__all__ = ["PlanBasis", "RETIREMENT_CATEGORIES", "expected_retirement_age", "irs_unisex_mortality", "pbgc_tables"]
