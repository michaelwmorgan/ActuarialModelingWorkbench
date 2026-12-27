"""
amw.projection.engine.rate_sensitive
====================================
**Steps 1c and 1f — interest rates that move a policy's credited rate, lapses
and surrender value (life and annuity products).**

Inputs : the basis's `market` path (`amw.core.MarketRates`, one per economic
         scenario); the product's `RenewalCrediting`, `DynamicLapse` or
         `StandardProjectionLapse`, and `MarketValueAdjustment` terms; the
         guarantee periods of Step 1e; the model point's `credited_rate`,
         `minimum_credited_rate`, `guarantee_period_years`,
         `market_rate_at_issue` and `has_mva`.
Calc   : the credited rate each month (renewed at each anniversary after the
         guarantee, or with each new guarantee); each month's lapse rate from the
         gap between a competitor's rate and the credited rate; the market value
         adjustment on surrender while a guarantee lasts.
Outputs: (policies x months) credited rates and lapse rates, (policies x months + 1) adjustments.

The market path drives the liability, and the liability never feeds back into
it. Each scenario's liability is projected on its own path
(`amw.runner.project_liability_scenarios`).

Upstream  : `amw.core.MarketRates` (one path for each economic scenario), `guarantee_periods`, `terms`.
Downstream: `policy_values` (credited rates, adjustments), `active` (lapse rates), `rbc_items`.
Back-trace: `docs/formula-map.md` Steps 1c and 1f.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, AssumptionType, Basis, MarketRates

from .active import _col, _stressed_annual_rates, _with_mass_lapse
from .guarantee_periods import _by_month, _GuaranteePeriods, _window_months, _year_start_months
from .terms import DynamicLapse, PolicyValueTerms, StandardProjectionLapse

#: VM-22 Section 6.C.5: the competitor's Treasury maturity by the guarantee's length (years, up to but not
#: including the limit). Under 2 years it is the 5-year with the spread, or the 3-month if higher.
COMPETITOR_TENORS = ((5.0, 5.0), (7.0, 7.0), (np.inf, 10.0))
SHORT_GUARANTEE_YEARS, SHORT_TENORS = 2.0, (0.25, 5.0)
#: The GMIR factor of a fixed annuity: 1.25 for a guaranteed minimum rate up to 1%, 1 up to 2.5%, 0.7 above.
GMIR_FACTORS = ((0.01, 1.25), (0.025, 1.0), (np.inf, 0.70))
#: The market factor `1.25 x gap^X`, the gap in percentage points: X = 2 during the surrender charges, 2.5 after.
MARKET_FACTOR, POWER_IN_CHARGES, POWER_AFTER_CHARGES = 1.25, 2.0, 2.5
#: The rate factor falls to nil once a surrender loses a fifth of the account value: 1 - 5 (1 - CSV / AV).
LOSS_SENSITIVITY = 5.0
#: Table 6.5's columns (the `lapse` table's `guarantee_status`).
ONE_YEAR_GUARANTEE, MULTI_YEAR_GUARANTEE, GUARANTEE_JUST_EXPIRED = 1, 2, 3
#: Its rows run from 3 or more years before the surrender charges end to 3 or more after.
FURTHEST_FROM_CHARGE_EXPIRY = 3


def _market_for(basis: Basis, terms: PolicyValueTerms, product_name: str) -> Optional[MarketRates]:
    """The basis's market path, which rate-sensitive terms need."""
    if terms.rate_sensitive and basis.market is None:
        raise ValueError(
            f"Product {product_name!r} has terms that read market interest rates (renewal crediting, dynamic "
            "lapse or a market value adjustment): give the basis a `market` path, e.g. "
            "`dataclasses.replace(basis, market=amw.runner.market_rates(scenario))`."
        )
    return basis.market


# ---------------------------------------------------------------------------
# Step 1c: the credited rate and the market value adjustment
# ---------------------------------------------------------------------------

def _renewed_by_year(current: np.ndarray, offered: np.ndarray, resets: np.ndarray, start: np.ndarray) -> np.ndarray:
    """A value held from one reset to the next, by policy year: `current` until
    the first reset at or after the valuation date, then `offered` at each."""
    out = np.zeros(offered.shape)
    value = current
    for c in range(offered.shape[1]):
        value = np.where(resets[:, c] & (start[:, c] >= 0), offered[:, c], value)
        out[:, c] = value
    return out


def _credited_rates_by_year(model_points: pd.DataFrame, terms: PolicyValueTerms, market: Optional[MarketRates],
                            periods: _GuaranteePeriods, start: np.ndarray) -> np.ndarray:
    """The annual credited rate in each policy year, (policies x policy years).

    The policy's `credited_rate` (that of the guarantee in force at the valuation
    date), never below its `minimum_credited_rate`. With renewal crediting it is
    reset where a renewed guarantee starts (`start`, the projection month of each
    policy year): each year for a contract renewing annually, each new guarantee
    for one renewing for the same term. A policy partway through a guarantee keeps
    its current rate to the end of it."""
    minimum = _col(model_points, "minimum_credited_rate", 0.0)
    current = np.maximum(_col(model_points, "credited_rate", 0.0), minimum)
    renewal = terms.renewal_crediting
    if renewal is None:
        return np.broadcast_to(current[:, None], start.shape).copy()
    # FORMULA-MAP: Step 1c — renewal: when a renewed guarantee starts, c = max(min, market(tenor) - spread).
    tenor = np.where(periods.same_term[:, None], periods.length, renewal.tenor_years)
    offered = np.maximum(minimum[:, None], market.rate(tenor, np.maximum(start, 0)) - renewal.spread)
    return _renewed_by_year(current, offered, periods.starts, start)


def _has_adjustment(model_points: pd.DataFrame, terms: PolicyValueTerms) -> np.ndarray:
    """Whether each contract has a market value adjustment: the product's terms,
    unless the model point's `has_mva` is 0."""
    if terms.market_value_adjustment is None:
        return np.zeros(len(model_points), dtype=bool)
    return _col(model_points, "has_mva", 1.0) != 0.0


def _adjustment(index: np.ndarray, current: np.ndarray, spread: float, years_left: np.ndarray) -> np.ndarray:
    """`((1 + I) / (1 + J + k))^n - 1` while years are left, else 0."""
    with np.errstate(invalid="ignore"):
        mva = ((1.0 + index) / (1.0 + current + spread)) ** years_left - 1.0
    return np.where(years_left > 0.0, mva, 0.0)


def _index_by_year(model_points: pd.DataFrame, terms: PolicyValueTerms, market: MarketRates,
                   periods: _GuaranteePeriods, start: np.ndarray) -> np.ndarray:
    """The index rate `I` of the guarantee in force in each policy year, (policies x policy years):
    the policy's `market_rate_at_issue` until a new guarantee starts, then the
    market rate when it does, at the guarantee's length."""
    has = _has_adjustment(model_points, terms)
    rate = _col(model_points, "market_rate_at_issue", np.nan)
    if np.isnan(rate[has]).any():
        raise ValueError("A market value adjustment needs each policy's `market_rate_at_issue`.")
    rule = terms.market_value_adjustment
    tenor = periods.length if rule.tenor_years is None else np.full(start.shape, rule.tenor_years)
    offered = market.rate(tenor, np.maximum(start, 0))
    return _renewed_by_year(np.where(has, rate, 0.0), offered, periods.starts & periods.same_term[:, None], start)


def _adjustment_years(periods: _GuaranteePeriods) -> np.ndarray:
    """Policy years from issue to the end of the guarantee an adjustment runs for,
    by policy year: none on a rate declared for a year at a time."""
    declared = (periods.number >= 1) & ~periods.same_term[:, None]
    return np.where(declared, 0.0, periods.end_year)


def _adjustment_years_left(model_points: pd.DataFrame, terms: PolicyValueTerms, periods: _GuaranteePeriods,
                           grid: Dict[str, np.ndarray]) -> np.ndarray:
    """The guarantee years left at the start of each month while a market value
    adjustment applies, (policies x months): 0 on a contract without one, once the
    guarantee has ended and in an expiry window."""
    completed = np.asarray(grid["completed_policy_years"])
    months_in = np.asarray(grid["policy_duration_months"], dtype=float)
    left = np.maximum(_by_month(_adjustment_years(periods), completed) - months_in / MONTHS_PER_YEAR, 0.0)
    return np.where(_has_adjustment(model_points, terms)[:, None] & ~_window_months(periods, grid), left, 0.0)


def _market_value_adjustment_grid(model_points: pd.DataFrame, terms: PolicyValueTerms,
                                  market: Optional[MarketRates], periods: _GuaranteePeriods,
                                  grid_next: Dict[str, np.ndarray], left: np.ndarray) -> np.ndarray:
    """The market value adjustment on a surrender at the start of each month
    `0..N`, as a share of the account value, with `left` the guarantee years left
    (`_adjustment_years_left`)."""
    rule = terms.market_value_adjustment
    if rule is None:
        return np.zeros(left.shape)
    # FORMULA-MAP: Step 1c — MVA = ((1 + I) / (1 + J + k))^n - 1, n the guarantee years left; none in an expiry window.
    index = _index_by_year(model_points, terms, market, periods, _year_start_months(grid_next, periods.number.shape[1]))
    tenor = left if rule.tenor_years is None else np.full_like(left, rule.tenor_years)
    current = market.rate(tenor, np.arange(left.shape[1])[None, :])
    return _adjustment(_by_month(index, grid_next["completed_policy_years"]), current, rule.spread, left)


def _carvm_adjustment_by_year(model_points: pd.DataFrame, terms: PolicyValueTerms, market: Optional[MarketRates],
                              periods: _GuaranteePeriods,
                              start: np.ndarray) -> Optional[Callable[[int], np.ndarray]]:
    """For CARVM at an anniversary: the market value adjustment at each later
    anniversary of the guarantee then in force (by policy year from issue,
    (policies x policy years)), with the market rates held level at their values on that
    anniversary. Guarantees that start later are valued without one: their
    window comes first, and pays the whole account value."""
    rule = terms.market_value_adjustment
    if rule is None:
        return None
    index = _index_by_year(model_points, terms, market, periods, start)
    ends = _adjustment_years(periods)
    has = _has_adjustment(model_points, terms)[:, None]
    years = np.arange(periods.number.shape[1])[None, :]

    def by_year(year: int) -> np.ndarray:
        left = np.where(has & ~periods.window, np.maximum(ends[:, [year]] - years, 0.0), 0.0)
        tenor = left if rule.tenor_years is None else np.full_like(left, rule.tenor_years)
        return _adjustment(index[:, [year]], market.rate(tenor, np.maximum(start[:, [year]], 0)), rule.spread, left)

    return by_year


# ---------------------------------------------------------------------------
# Lapses that respond to interest rates (Steps 1c and 1f)
# ---------------------------------------------------------------------------

def _dynamic_lapse_factor(rule: DynamicLapse, market: MarketRates, credited: np.ndarray,
                          surrender_charge: np.ndarray) -> np.ndarray:
    """The factor on each month's lapse rate."""
    # FORMULA-MAP: Step 1c — dynamic lapse: w x clip(f(competitor - credited), floor, cap).
    N = credited.shape[1]
    competitor = market.rate(rule.tenor_years, np.arange(N))[None, :] + rule.competitor_spread
    factor = np.clip(np.interp(competitor - credited, rule.gaps, rule.factors), rule.floor, rule.cap)
    if rule.only_after_surrender_charges:
        factor = np.where(surrender_charge[:, :N] > 0.0, 1.0, factor)
    return factor


def _lapse_table_axes(periods: _GuaranteePeriods, completed: np.ndarray) -> Dict[str, np.ndarray]:
    """Where each month falls in VM-22's Table 6.5, by policy and month:
    `years_from_charge_expiry` (0 the first policy year without a surrender
    charge, negative before it; -3 and 3 hold everything beyond) and
    `guarantee_status` (1: a guarantee of a year or less; 2: a longer one, still
    running; 3: the policy year that follows the expiry of a longer one).

    A year that follows an expiry is placed by the schedule of the guarantee that
    expired, even when a new schedule starts with it. A contract that never had
    surrender charges is placed at 3."""
    # FORMULA-MAP: Step 1f — Table 6.5: row = policy years since the surrender charges ended; column = the guarantee.
    c = np.arange(periods.number.shape[1], dtype=float)[None, :]
    charge_years = periods.charge_years[:, None]
    again = periods.same_term[:, None]
    into = np.where(again, c - periods.first_year, c)
    into = np.where(again & periods.starts, periods.length, into)
    rel = np.where(charge_years > 0, into - charge_years, FURTHEST_FROM_CHARGE_EXPIRY)
    expired = periods.starts & (again | (periods.number == 1)) & (np.floor(periods.guarantee_years)[:, None] > 1)
    status = np.where(expired, GUARANTEE_JUST_EXPIRED,
                      np.where(periods.length > 1, MULTI_YEAR_GUARANTEE, ONE_YEAR_GUARANTEE))
    limit = FURTHEST_FROM_CHARGE_EXPIRY
    return {"years_from_charge_expiry": _by_month(np.clip(rel, -limit, limit).astype(np.int64), completed),
            "guarantee_status": _by_month(status, completed)}


def _competitor_rate(rule: StandardProjectionLapse, market: MarketRates, length: np.ndarray) -> np.ndarray:
    """The rate a competitor pays in each month, for a guarantee of `length`
    years (policies x months): the Treasury rate at the tenor VM-22 gives for the length,
    plus the corporate spread."""
    months = np.arange(length.shape[1])[None, :]
    tenor = np.select([length < limit for limit, _ in COMPETITOR_TENORS], [t for _, t in COMPETITOR_TENORS])
    long = market.rate(tenor, months) + rule.competitor_spread
    bill, note = (market.rate(t, months) for t in SHORT_TENORS)
    return np.where(length < SHORT_GUARANTEE_YEARS, np.maximum(bill, note + rule.competitor_spread), long)


def standard_projection_surrender_rate(rule: StandardProjectionLapse, base: np.ndarray, minimum_rate: np.ndarray,
                                       credited: np.ndarray, competitor: np.ndarray, cash_share: np.ndarray,
                                       has_adjustment: np.ndarray, in_charges: np.ndarray) -> np.ndarray:
    """The annual full surrender rate of VM-22 Section 6.C.5 for a fixed deferred
    annuity without living benefits (its in-the-moneyness factor is 1). Arrays
    broadcast together.

    `base` is Table 6.5's rate, `minimum_rate` the guaranteed minimum rate,
    `cash_share` the cash surrender value over the account value,
    `has_adjustment` whether a market value adjustment applies and `in_charges`
    whether surrender charges are still running."""
    # FORMULA-MAP: Step 1f — w = clip(base x GMIR factor + market factor x max(0, 1 - 5(1 - CSV/AV)) x (no MVA), .5%, 90%).
    gmir = np.select([minimum_rate <= limit + 1e-12 for limit, _ in GMIR_FACTORS], [f for _, f in GMIR_FACTORS])
    power = np.where(in_charges, POWER_IN_CHARGES, POWER_AFTER_CHARGES)
    above = np.maximum(credited - competitor, 0.0) * 100.0                      # percentage points
    below = np.maximum(competitor - rule.buffer - credited, 0.0) * 100.0
    market_factor = MARKET_FACTOR * (below ** power - above ** power) / 100.0
    rate_factor = market_factor * np.maximum(1.0 - LOSS_SENSITIVITY * (1.0 - cash_share), 0.0)
    return np.clip(base * gmir + np.where(has_adjustment, 0.0, rate_factor), rule.lowest, rule.highest)


def _standard_projection_lapse(model_points: pd.DataFrame, rule: StandardProjectionLapse, basis: Basis,
                               market: MarketRates, periods: _GuaranteePeriods, grid: Dict[str, np.ndarray],
                               served: np.ndarray, credited: np.ndarray, cash_share: np.ndarray,
                               adjustment_applies: np.ndarray) -> np.ndarray:
    """The monthly lapse rates of VM-22's standard projection, (policies x months).

    `served` are the monthly rates Step 1 gave (the base table with any A/E
    overlay and stress), whose multiple of the table carries over to the result.
    A surrender this month is paid at the end of it, so `cash_share` is the
    account value's share paid then. The year that follows a guarantee's expiry
    has its whole rate in its first month and none after."""
    completed = np.asarray(grid["completed_policy_years"])
    annual_rates = getattr(basis.provider, "annual_rate_grid", None)
    if annual_rates is None:
        base, multiple = 1.0 - (1.0 - served) ** MONTHS_PER_YEAR, np.ones_like(served)
    else:
        base = np.asarray(annual_rates(AssumptionType.LAPSE, model_points, grid), dtype=float)
        monthly = 1.0 - (1.0 - base) ** (1.0 / MONTHS_PER_YEAR)
        multiple = np.divide(served, monthly, out=np.ones_like(served), where=monthly > 0)
    stress = basis.lapse_stress
    annual = standard_projection_surrender_rate(
        rule, base if stress is None else _stressed_annual_rates(base, stress), _col(model_points, "minimum_credited_rate", 0.0)[:, None], credited,
        _competitor_rate(rule, market, _by_month(periods.length, completed)), cash_share, adjustment_applies,
        np.asarray(grid["years_from_charge_expiry"]) < 0)
    # FORMULA-MAP: Step 1f — the year after an expiry: the whole annual rate in its first month, none in the other 11.
    after_expiry = np.asarray(grid["guarantee_status"]) == GUARANTEE_JUST_EXPIRED
    rate = np.where(after_expiry, np.where(np.asarray(grid["months_since_anniversary"]) == 0, annual, 0.0),
                    1.0 - (1.0 - annual) ** (1.0 / MONTHS_PER_YEAR))
    lapse = np.clip(rate * multiple, 0.0, 1.0)
    return lapse if stress is None else _with_mass_lapse(lapse, 1.0 - (1.0 - served) ** MONTHS_PER_YEAR, stress, model_points)
