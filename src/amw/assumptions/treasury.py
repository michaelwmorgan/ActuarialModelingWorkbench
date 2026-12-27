"""
amw.assumptions.treasury
========================
**Treasury yields: the Federal Reserve's monthly history, and the spot curve of a month.**

Inputs : `inputs/economic/history/treasury_constant_maturity.csv`, the constant maturity
         yields of every month (release H.15).
Calc   : the yield at one maturity in each month (`treasury_rate`); the yields of a month as
         they are published (`treasury_market`); and as spot rates (`treasury_spot_curve`).
         A published yield is the coupon of a bond that sells at par, paid and compounded
         twice a year. Discounting takes spot rates, compounded yearly: they are worked out
         from the shortest maturity up, so that every par bond prices at par.
Outputs: `MarketRates`, a curve by maturity.

Upstream  : nothing in the package (a file).
Downstream: `providers` (the Model #805 minimum rate from the 5-year yield at issue, Step 6j);
            a valuation's market rates; `amw.assets.economics.shifted_scenarios`, whose
            scenarios start from the spot curve. Projected rates come from the scenarios,
            never from here.
Back-trace: `docs/formula-map.md` Steps 6j and A12.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from amw.core import MarketRates, inputs_root

#: The maturity in years of each column of the file.
MATURITY_YEARS = {"3m": 0.25, "1y": 1.0, "2y": 2.0, "3y": 3.0, "5y": 5.0, "7y": 7.0, "10y": 10.0, "20y": 20.0,
                  "30y": 30.0}
#: Model #805 Section 4B: the yield may be read up to 15 months before issue.
LONGEST_LAG_MONTHS = 15


def default_treasury_file() -> Path:
    """`<repo>/inputs/economic/history/treasury_constant_maturity.csv`."""
    return inputs_root() / "economic" / "history" / "treasury_constant_maturity.csv"


@lru_cache(maxsize=4)
def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    months = pd.PeriodIndex(frame["month"].astype(str), freq="M")
    yields = frame.drop(columns="month").rename(columns=MATURITY_YEARS)
    yields.index = months
    return yields.reindex(pd.period_range(months[0], months[-1], freq="M"))


def treasury_rate(months: np.ndarray, tenor_years: float, path: Optional[Union[str, Path]] = None) -> np.ndarray:
    """The yield at `tenor_years` (one of the file's maturities) in each month,
    given as `12 x year + month - 1`. A month up to 15 months past the end of the
    file takes its last yield (the longest a contract may look back, Model #805
    Section 4B); any other month not in the file gives NaN."""
    yields = _read(Path(path) if path else default_treasury_file())
    series = yields[float(tenor_years)].to_numpy(dtype=float)
    first = yields.index[0].year * 12 + yields.index[0].month - 1
    row = np.asarray(months, dtype=np.int64) - first
    last = len(series) - 1
    known = (row >= 0) & (row <= last + LONGEST_LAG_MONTHS)
    return np.where(known, series[np.clip(row, 0, last)], np.nan)


def treasury_market(month: str, path: Optional[Union[str, Path]] = None) -> MarketRates:
    """The Treasury curve of one month (`"2026-11"`) as published, held level: the market
    rates a contract's terms refer to in a valuation at that date."""
    yields = _read(Path(path) if path else default_treasury_file())
    wanted = pd.Period(month, "M")
    if wanted not in yields.index or yields.loc[wanted].isna().all():
        raise ValueError(f"There are no Treasury rates for {month}: the file has {yields.index[0]} to {yields.index[-1]}. "
                         "Add the month's yields to it from release H.15.")
    row = yields.loc[wanted].dropna()
    return MarketRates(row.index.to_numpy(dtype=float), row.to_numpy(dtype=float)[None, :], name=f"Treasury {month}")


#: The maturities in years of the spot curve worked out from a month's yields.
SPOT_TERMS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0])


def par_to_spot(terms: np.ndarray, par_yields: np.ndarray, at: np.ndarray = SPOT_TERMS) -> np.ndarray:
    """Annual effective spot rates at the terms `at` (half-years, or the shortest term given)
    from par yields compounded twice a year. Par yields between two terms are interpolated."""
    terms, par = np.asarray(terms, dtype=float), np.asarray(par_yields, dtype=float)
    halves = np.arange(1, int(round(2.0 * max(at[-1], 0.5))) + 1)
    coupon = np.interp(halves / 2.0, terms, par) / 2.0
    discount, paid = np.empty(len(halves)), 0.0
    for i, c in enumerate(coupon):
        # FORMULA-MAP: Step A12 — a bond at par: 1 = c/2 x sum of discount factors + last one, so v[k] = (1 - c/2 x sum(v[1..k-1])) / (1 + c/2).
        discount[i] = (1.0 - c * paid) / (1.0 + c)
        paid += discount[i]
    # FORMULA-MAP: Step A12 — spot rate = v^(-1/years) - 1; under half a year (1 + yield / 2)^2 - 1.
    spot = discount ** (-2.0 / halves) - 1.0
    short = (1.0 + np.interp(at, terms, par) / 2.0) ** 2 - 1.0
    return np.where(at < 0.5, short, np.interp(at, halves / 2.0, spot))


def treasury_spot_curve(month: str, path: Optional[Union[str, Path]] = None) -> MarketRates:
    """The Treasury curve of one month (`"2026-11"`) as annual effective spot rates, which cash
    flows are discounted at."""
    par = treasury_market(month, path)
    return MarketRates(SPOT_TERMS, par_to_spot(par.tenor_years, par.rates[0])[None, :], name=f"Treasury spot {month}")


__all__ = ["default_treasury_file", "par_to_spot", "treasury_market", "treasury_rate", "treasury_spot_curve"]
