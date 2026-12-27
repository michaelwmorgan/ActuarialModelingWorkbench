"""
amw.projection.engine.guarantee_periods
=======================================
**Step 1e — a deferred annuity's guarantee periods, renewals and surrender
charges.**

Inputs : the model point's `guarantee_period_years` and `renewal`; the
         product's surrender charge schedule (one, or one per guarantee period)
         and whether the contract opens a window when a guarantee expires.
Calc   : which guarantee each policy year belongs to, and the charge that year.
Outputs: `_GuaranteePeriods`, by policy year from issue, which the credited
         rate, lapses and market value adjustment (Steps 1c and 1f), the account
         value (Step 2c) and CARVM (Step 6e) read.

Two designs, by contract (`renewal`):

  - `"annual"` (the default): one guarantee of `guarantee_period_years`, then a
    rate declared for a year at a time. Surrender charges run by policy year
    from issue and do not start again.
  - `"same_term"`: when a guarantee expires, a new one of the same length starts
    at the rates then, and the surrender charges and market value adjustment
    start again.

With `PolicyValueTerms.expiry_window`, a contract can be surrendered with no
charge and no adjustment in the first month after a guarantee expires (the
30-day window).

Upstream  : `terms` (the surrender charge schedule and expiry window), `active` (the policies' columns).
Downstream: `rate_sensitive` (Steps 1c and 1f), `policy_values` (Step 2c), `life` (CARVM, Step 6e), `rbc_items` (Step R2).
Back-trace: `docs/formula-map.md` Step 1e.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR

from .active import _col
from .terms import PolicyValueTerms

RENEWAL_DESIGNS = ("annual", "same_term")


@dataclass
class _GuaranteePeriods:
    """Each policy's guarantee periods. Arrays are (policies x completed policy years `c`),
    where `c` is policy year `c + 1`, unless noted."""

    guarantee_years: np.ndarray    # by policy: the contract's guarantee period, in years
    same_term: np.ndarray          # by policy, True: a new guarantee of the same length at each expiry
    number: np.ndarray             # 0 in the initial guarantee, then 1, 2, ...
    first_year: np.ndarray         # completed policy years when the current guarantee started
    length: np.ndarray             # years in the current guarantee
    surrender_charge: np.ndarray   # contractual surrender charge, share of the account value
    charge_years: np.ndarray       # by policy: policy years a schedule of charges lasts
    window: np.ndarray             # True in a policy year that opens with an expiry window

    @property
    def starts(self) -> np.ndarray:
        """True in the first policy year of a renewed guarantee."""
        years = np.arange(self.number.shape[1])[None, :]
        return (self.number >= 1) & (self.first_year == years)

    @property
    def end_year(self) -> np.ndarray:
        """Policy years from issue when the current guarantee ends."""
        initial = self.number == 0
        return np.where(initial, self.guarantee_years[:, None], self.first_year + self.length)


def _renewal_design(model_points: pd.DataFrame) -> np.ndarray:
    """True where the contract renews into a guarantee of the same length."""
    if "renewal" not in model_points.columns:
        return np.zeros(len(model_points), dtype=bool)
    design = model_points["renewal"].astype("string").str.strip().str.lower().fillna("annual").replace("", "annual")
    bad = ~design.isin(RENEWAL_DESIGNS).to_numpy()
    if bad.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[bad]
        raise ValueError(f"renewal must be one of {RENEWAL_DESIGNS}: {list(ids[:5])}.")
    return (design == "same_term").to_numpy(dtype=bool)


def _charge_schedules(model_points: pd.DataFrame, terms: PolicyValueTerms) -> np.ndarray:
    """Each policy's surrender charges by year of its schedule, with a 0 after the
    last: the product's one schedule, or the one for its guarantee period."""
    if not isinstance(terms.surrender_charges, Mapping):
        schedule = np.asarray(terms.surrender_charges + (0.0,), dtype=float)
        return np.broadcast_to(schedule, (len(model_points), len(schedule)))
    guarantee = _col(model_points, "guarantee_period_years", 0.0)
    longest = max((len(s) for s in terms.surrender_charges.values()), default=0)
    out = np.zeros((len(model_points), longest + 1))
    known = np.zeros(len(model_points), dtype=bool)
    for years, schedule in terms.surrender_charges.items():
        rows = guarantee == years
        out[rows, : len(schedule)] = schedule
        known |= rows
    if not known.all():
        raise ValueError(f"No surrender charge schedule for guarantee periods {sorted(set(guarantee[~known].tolist()))}: "
                         f"the product has them for {sorted(terms.surrender_charges)} years.")
    return out


def _guarantee_periods(model_points: pd.DataFrame, terms: PolicyValueTerms, n_years: int) -> _GuaranteePeriods:
    """The guarantee period, surrender charge and expiry window of each of the
    first `n_years` policy years."""
    # FORMULA-MAP: Step 1e — same_term: period k = floor(c / G), charge year c - kG; annual: G years, then 1 at a time.
    guarantee = _col(model_points, "guarantee_period_years", 0.0)
    same_term = _renewal_design(model_points)
    whole = np.floor(guarantee)
    bad = same_term & ((whole < 1) | (whole != guarantee))
    if bad.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[bad]
        raise ValueError(f"renewal 'same_term' needs a guarantee_period_years of whole years: {list(ids[:5])}.")
    G = np.broadcast_to(whole[:, None], (len(model_points), int(n_years)))
    c = np.broadcast_to(np.arange(int(n_years), dtype=float)[None, :], G.shape)
    again = same_term[:, None]
    initial = c < G
    number = np.where(again, c // np.maximum(G, 1.0), np.where(initial, 0.0, c - G + 1.0))
    first_year = np.where(again, number * G, np.where(initial, 0.0, c))
    length = np.where(again | initial, G, 1.0)

    schedules = _charge_schedules(model_points, terms)
    charge_year = np.where(again, c - first_year, c).astype(np.int64)
    rows = np.arange(len(model_points))[:, None]
    charge = schedules[rows, np.minimum(charge_year, schedules.shape[1] - 1)]
    charge_years = np.where(schedules > 0, np.arange(1, schedules.shape[1] + 1), 0).max(axis=1)
    # The window opens at each expiry of a same-term contract, and of the initial guarantee of an annual one.
    expiry = (number >= 1) & (first_year == c) & (again | (number == 1))
    return _GuaranteePeriods(guarantee_years=guarantee, same_term=same_term, number=number, first_year=first_year,
                             length=length, surrender_charge=charge, charge_years=charge_years,
                             window=expiry & bool(terms.expiry_window))


def _by_month(by_year: np.ndarray, completed: np.ndarray) -> np.ndarray:
    """A by-policy-year array read at each month's completed policy years."""
    return by_year[np.arange(by_year.shape[0])[:, None], np.asarray(completed)]


def _window_months(periods: _GuaranteePeriods, grid: Dict[str, np.ndarray]) -> np.ndarray:
    """True at the start of the window month and at its end: a surrender in the
    last month of a guarantee, or in the month after it expires, is paid with no
    charge and no market value adjustment."""
    near = np.asarray(grid["months_since_anniversary"]) <= 1
    return _by_month(periods.window, grid["completed_policy_years"]) & near


def _surrender_charge_grid(periods: _GuaranteePeriods, grid: Dict[str, np.ndarray]) -> np.ndarray:
    """The surrender charge (share of the account value) at the start of each
    month: the charge of the month's policy year, none in an expiry window."""
    charge = _by_month(periods.surrender_charge, grid["completed_policy_years"])
    return np.where(_window_months(periods, grid), 0.0, charge)


def _year_start_months(grid: Dict[str, np.ndarray], n_years: int) -> np.ndarray:
    """The projection month each policy year starts in, (policies x policy years): 0 or less
    for the year in force at the valuation date and those before it, and past the
    end of the projection for later ones."""
    in_force = np.asarray(grid["policy_duration_months"], dtype=np.int64)[:, :1]
    return MONTHS_PER_YEAR * np.arange(int(n_years))[None, :] - in_force


__all__ = ["RENEWAL_DESIGNS"]
