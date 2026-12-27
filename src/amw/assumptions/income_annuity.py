"""
amw.assumptions.income_annuity
==============================
**The highest interest rates for reserves on income annuities bought since 2018 (Valuation Manual VM-V, Section 1).**

Inputs : the NAIC's rates under `inputs/tables/naic/`: for each of four valuation rate buckets, A to D, every calendar quarter,
         and every day for a jumbo contract (a consideration of $250 million or more).
Calc   : the bucket of a certificate depends on the annuitant's age when it was bought and on how long its payments are certain
         or deferred (`valuation_rate_bucket`). Its rate is set then and does not change, whatever form of payment is elected
         later (Section 1.C.10).
Outputs: `income_annuity_valuation_rate`, for immediate annuities, structured settlements, and the certificates of a group
         annuity bought for the members of a pension plan.

The same rates for life insurance and other annuities, by year of issue, are in `valuation_interest`.

Upstream  : `amw.core.paths` (where the files are).
Downstream: `providers`, for the reserves of `prt` policies; `amw.audit.pension_reserve`, which writes the rates out.
Back-trace: `docs/formula-map.md` Step P8.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from amw.core import inputs_root

#: Section 1.B.2: a contract is jumbo from this initial consideration (contracts
#: issued to the same holder within 90 days are combined).
JUMBO_CONSIDERATION = 250e6
#: Tables 1.C-1 and 1.C-2, by reference period (up to 5 years, 10, 15, longer): one row for an
#: initial age under 70, 70 to 79, 80 to 89 and 90 or more. With no life contingency, the last row.
VALUATION_RATE_BUCKETS = np.array([list("DDDD"), list("CCCD"), list("BBCD"), list("ABCD")])


def default_naic_rates_dir() -> Path:
    """`<repo>/inputs/tables/naic`: the NAIC's quarterly and daily VM-V rates."""
    return inputs_root() / "tables" / "naic"


@lru_cache(maxsize=4)
def published_valuation_rates(by: str) -> pd.DataFrame:
    """The NAIC's rates by bucket (columns A to D), indexed by calendar quarter (`by` "quarter": `2026Q3`) or, for a jumbo contract, by date
    ("day": `2026-09-30`)."""
    name = {"quarter": "vm_v_quarterly_rates.csv", "day": "vm_v_daily_rates.csv"}[by]
    return pd.read_csv(default_naic_rates_dir() / name, index_col=0)


def valuation_rate_bucket(initial_age: np.ndarray, reference_years: np.ndarray,
                          life_contingent: np.ndarray = True) -> np.ndarray:
    """Each certificate's valuation rate bucket, `"A"` to `"D"`.

    `initial_age` is the annuitant's age last birthday at purchase (the younger
    life's for a joint form). `reference_years` is the time from purchase to the
    last payment that does not depend on a life or to the first one that does,
    whichever is earlier; it is rounded to the nearest year here."""
    # FORMULA-MAP: Step P8 — bucket by initial age and reference period (VM-V Tables 1.C-1 and 1.C-2).
    period = np.floor(np.asarray(reference_years, dtype=float) + 0.5)
    column = np.searchsorted([5, 10, 15], period, side="left")
    row = np.where(life_contingent, np.searchsorted([70, 80, 90], initial_age, side="right"), 3)
    return VALUATION_RATE_BUCKETS[row, column]


def income_annuity_valuation_rate(premium_date: pd.Series, initial_age: np.ndarray, reference_years: np.ndarray,
                                  contract_premium: np.ndarray, life_contingent: np.ndarray = True) -> np.ndarray:
    """The maximum valuation interest rate of each certificate: the published rate
    for its bucket, for the quarter it was bought in, or for the day when the
    contract's premium is $250 million or more. NaN for a certificate bought
    before 2018, which VM-V does not cover, or on a date the files do not reach."""
    # FORMULA-MAP: Step P8 — rate = the NAIC's for the bucket and the quarter of purchase (the day, for a jumbo contract).
    dates = pd.to_datetime(pd.Series(np.asarray(premium_date)), errors="coerce")
    bucket = valuation_rate_bucket(initial_age, reference_years, life_contingent)
    column = np.searchsorted(["A", "B", "C", "D"], bucket)
    jumbo = np.asarray(contract_premium, dtype=float) >= JUMBO_CONSIDERATION
    rows = np.arange(len(dates))
    quarter = dates.dt.year.astype("Int64").astype("string") + "Q" + dates.dt.quarter.astype("Int64").astype("string")
    by_quarter = published_valuation_rates("quarter").reindex(quarter.fillna("")).to_numpy(dtype=float)[rows, column]
    by_day = published_valuation_rates("day").reindex(
        dates.dt.strftime("%Y-%m-%d").fillna("")).to_numpy(dtype=float)[rows, column]
    return np.where(jumbo, by_day, by_quarter)


__all__ = ["JUMBO_CONSIDERATION", "VALUATION_RATE_BUCKETS", "default_naic_rates_dir", "income_annuity_valuation_rate", "published_valuation_rates",
           "valuation_rate_bucket"]
