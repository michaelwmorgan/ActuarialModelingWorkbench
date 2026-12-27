"""
amw.projection.engine.life
==========================
**The projection of life insurance and deferred annuities: products with `PolicyValueTerms`.**

Inputs : a batch of policies of one product, the basis, and the months to project.
Calc   : Steps 0-2 as for every product (timing, decrements, active lives and maturities), and then:

           - Steps 1c, 1e and 1f: guarantee periods and their renewal, credited rates, and lapses that respond to interest rates
             (`guarantee_periods`, `rate_sensitive`);
           - Steps 2b-2d: account values, partial withdrawals, cash values and the benefit paid on each exit (`policy_values`).
             They are worked out per policy before the lives run off, since lapses read the cash value;
           - Step 5: premiums (a single premium at issue included, others `premium_mode` times a year, Step 5b), expenses and the net
             cash flow;
           - Step 6: the reserve the basis holds: net level premium, preliminary term, CRVM (life) or CARVM (annuities) from
             `amw.projection.statutory`, held between anniversaries as `reserve_timing` says; or a gross premium valuation. Life
             insurance adds the deficiency reserve (Step 6h) and, beside a mean reserve, the deferred premium asset. A policy issued
             under VM-20 holds its net premium reserve instead, no less than its cash value (Step 6i). An annuity issued under VM-22 is refused
             unless the basis says CARVM still applies to it (Step 1d);
           - Steps T1 and R2, when the basis asks for them: each contract's tax reserve, and what risk-based capital is charged on.
Outputs: the columns of the result, `(policies x months)`.

Steps 3 and 4 do not apply: these products have no claim state.

Upstream  : `active`, `guarantee_periods`, `rate_sensitive`, `policy_values`, `cashflows`, `tax_items`, `rbc_items`; `amw.projection.statutory`.
Downstream: `runner`, which puts the columns in the result.
Back-trace: `docs/formula-map.md` Steps 1c-1f, 2b-2d, 5b and 6d-6j.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    AssumptionType,
    Basis,
    BasisKind,
    CashFlow,
    Occupancy,
    PolicyValue,
    ReserveItem,
    TaxItem,
    ValuationMethod,
    MarketRates,
    duration_grid,
    issue_years,
    policy_year_grid,
)
from amw.projection.reserves import _monthly_forward_rates, pv_curve_2d
from amw.projection.statutory import (
    LOWEST_ANNUITY_NONFORFEITURE_RATE,
    PRELIMINARY_TERM_YEARS,
    CurtateLifeReserves,
    VALUATION_MANUAL_OPERATIVE_YEAR,
    carvm_reserve,
    curtate_life_reserves,
    deferred_premium,
    gross_premium_reserves,
    held_between_anniversaries,
    immediate_claims_factor,
    minimum_cash_values,
    nonforfeiture_interest_rate,
)

from .active import (
    _build_decrement_arrays,
    _col,
    _mass_lapse_window,
    _maturity_ages,
    _roll_forward_active_lives,
)
from .base import Product, _ActiveLifeArrays, _DecrementArrays
from .cashflows import _premium_due, _premium_mode, _project_premium_and_expenses
from .claims import _check_open_claims
from .morbidity_streams import _months_to_run_off
from .guarantee_periods import _by_month, _GuaranteePeriods, _guarantee_periods, _surrender_charge_grid, _year_start_months
from .rate_sensitive import (
    _adjustment_years_left,
    _carvm_adjustment_by_year,
    _credited_rates_by_year,
    _dynamic_lapse_factor,
    _has_adjustment,
    _lapse_table_axes,
    _market_for,
    _market_value_adjustment_grid,
    _standard_projection_lapse,
)
from .rbc_items import _rbc_columns
from .tax_items import _contract_tax_reserve
from .terms import DynamicLapse, PolicyValueTerms, StandardProjectionLapse
from .policy_values import (
    NONFORFEITURE_SHARE,
    _ExitBenefitArrays,
    _PolicyValueArrays,
    _exit_benefits,
    _lookup_on,
    _nonforfeiture_rates_by_year,
    _project_policy_values,
    _single_premium_at_issue,
    _tax_qualified,
    _with_minimum_rate,
    _withdrawal_share_grid,
)

_LIFE_METHODS = tuple(PRELIMINARY_TERM_YEARS) + (ValuationMethod.CRVM, ValuationMethod.VM20_NPR)


@dataclass
class _LifeStreams:
    """One basis's projection of a life or annuity product, (policies x months) arrays."""

    decrements: _DecrementArrays
    active_lives: _ActiveLifeArrays
    values: _PolicyValueArrays
    exits: _ExitBenefitArrays
    premium: np.ndarray
    commission: np.ndarray
    maintenance_expense: np.ndarray
    net_cash_flow: np.ndarray
    # The annual credited rate and nonforfeiture rate in each policy year, (policies x policy years)
    # (Steps 1c and 6j), which CARVM reads at each anniversary.
    credited_by_year: np.ndarray
    nonforfeiture_by_year: np.ndarray


def _life_streams(model_points: pd.DataFrame, basis: Basis, product: Product, N: int,
                  grid: Dict[str, np.ndarray], grid_next: Dict[str, np.ndarray],
                  market: Optional[MarketRates] = None,
                  anniversary_cash_values: Optional[np.ndarray] = None) -> _LifeStreams:
    """Steps 1, 1c, 1e, 1f, 2, 2b-2d and 5b for a life or annuity product on
    `basis`, with the market rates of `market` (the basis's own by default) and,
    for a `nonforfeiture_minimum` surrender value, the minimum cash values per 1 of
    face at each anniversary."""
    terms = product.policy_terms
    market = market if market is not None else _market_for(basis, terms, product.name)
    completed = np.asarray(grid["completed_policy_years"])
    n_years = int(np.asarray(grid_next["completed_policy_years"]).max()) + 2
    periods = _guarantee_periods(model_points, terms, n_years)
    start = _year_start_months(grid, n_years)
    credited_by_year = _credited_rates_by_year(model_points, terms, market, periods, start)
    credited = _by_month(credited_by_year, completed)
    if terms.uses_account_value:
        # The axes an annuity's lapse and partial withdrawal tables may be on (Steps 1f and 2d).
        grid.update(_lapse_table_axes(periods, completed))
        grid["tax_qualified"] = _tax_qualified(model_points)[:, None]
    decrements = _build_decrement_arrays(model_points, basis, product, N, grid)

    P = len(model_points)
    zeros = np.zeros((P, N))
    per_policy = _col(model_points, "annual_premium", 0.0)[:, None] * _premium_due(model_points, grid)
    nonforfeiture, withdrawal_share = np.zeros((P, n_years)), zeros
    charge = _surrender_charge_grid(periods, grid_next)
    adjusted_years = _adjustment_years_left(model_points, terms, periods, grid_next)
    if terms.uses_account_value:
        nonforfeiture = _nonforfeiture_rates_by_year(model_points, basis, periods, start, market)
        withdrawal_share = _withdrawal_share_grid(model_points, terms, basis, grid,
                                                  charged=(charge > 0.0)[:, :N] | (adjusted_years > 0.0)[:, :N])
    values = _project_policy_values(
        model_points, terms, grid, grid_next, per_policy if terms.uses_account_value else zeros, credited, nonforfeiture,
        charge, _market_value_adjustment_grid(model_points, terms, market, periods, grid_next, adjusted_years),
        withdrawal_share, anniversary_cash_values)
    if isinstance(terms.dynamic_lapse, DynamicLapse):
        factor = _dynamic_lapse_factor(terms.dynamic_lapse, market, credited, charge)
        if basis.lapse_stress is not None:
            factor = np.array(np.broadcast_to(factor, (P, N)))
            factor[:, _mass_lapse_window(basis.lapse_stress)] = 1.0                      # a mass lapse does not move with rates
        decrements.lapse = np.minimum(decrements.lapse * factor, 1.0 - decrements.mortality)
    elif isinstance(terms.dynamic_lapse, StandardProjectionLapse):
        av, cash = values.account_value[:, 1:], values.cash_value[:, 1:]
        cash_share = np.divide(cash, av, out=np.ones_like(av), where=av > 0)
        decrements.lapse = _standard_projection_lapse(model_points, terms.dynamic_lapse, basis, market, periods, grid,
                                                      decrements.lapse, credited, cash_share,
                                                      adjusted_years[:, :N] > 0.0)
        decrements.lapse = np.minimum(decrements.lapse, 1.0 - decrements.mortality)

    active_lives = _roll_forward_active_lives(model_points, decrements, N)
    flows = _project_premium_and_expenses(model_points, active_lives.active, zeros, zeros, grid, basis.policy_expense,
                                          account_value=values.account_value[:, :N] if terms.uses_account_value else None)
    exits = _exit_benefits(model_points, terms, decrements, active_lives, values)

    # FORMULA-MAP: Step 2b — net cash flow = premium (with a single premium at issue) - exit benefits - expenses.
    premium = flows.premium
    premium[:, 0] += active_lives.active[:, 0] * _single_premium_at_issue(model_points, grid)
    net = (premium - flows.commission - flows.maintenance_expense - flows.claim_expense
           - exits.death - exits.surrender - exits.maturity - exits.partial_withdrawal)
    return _LifeStreams(decrements=decrements, active_lives=active_lives, values=values, exits=exits,
                        premium=premium, commission=flows.commission, maintenance_expense=flows.maintenance_expense, net_cash_flow=net,
                        credited_by_year=credited_by_year, nonforfeiture_by_year=nonforfeiture)


# ---------------------------------------------------------------------------
# Step 6: reserves
# ---------------------------------------------------------------------------

def _rates_by_issue_year(model_points: pd.DataFrame, basis: Basis, guarantee_years: Optional[np.ndarray],
                         column: str, plan_type: Optional[np.ndarray] = None) -> np.ndarray:
    """The basis's rate by year of issue, guarantee duration and (annuities) plan
    type (Step 1d), NaN where it has none."""
    provider = basis.provider
    if guarantee_years is None or not hasattr(provider, "interest_by_issue_year"):
        return np.full(len(model_points), np.nan)
    rates = provider.interest_by_issue_year(model_points, guarantee_years, column, plan_type)
    return np.full(len(model_points), np.nan) if rates is None else np.asarray(rates, dtype=float)


def _plan_type(model_points: pd.DataFrame, terms: PolicyValueTerms) -> np.ndarray:
    """Each annuity's plan type (Model #820 Section 4b.C(1)(c)(v)) for a surrender:
    its `valuation_plan_type`, else B when a surrender in the guarantee has a
    market value adjustment and none after it, and C when it has only a fixed
    surrender charge."""
    plan = np.where(_has_adjustment(model_points, terms), "B", "C")
    if "valuation_plan_type" not in model_points.columns:
        return plan
    given = model_points["valuation_plan_type"].astype("string").str.strip().str.upper()
    return np.where(given.isna() | (given == ""), plan, given.fillna("").to_numpy(dtype=str))


def _guarantee_duration(model_points: pd.DataFrame, reserve_basis: Basis,
                        product: Product) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """The guarantee duration, in years, that sets each policy's valuation rate,
    and an annuity's plan type (Step 1d): the contract's guarantee period for an
    account value, the years to maturity for life insurance (`None` when not
    known)."""
    terms = product.policy_terms
    if terms.uses_account_value:
        return _col(model_points, "guarantee_period_years", 0.0), _plan_type(model_points, terms)
    try:
        return _years_to_maturity(model_points, reserve_basis), None
    except ValueError:
        return None, None


def _valuation_rate(model_points: pd.DataFrame, reserve_basis: Basis, guarantee_years: Optional[np.ndarray] = None,
                    plan_type: Optional[np.ndarray] = None) -> np.ndarray:
    """Each policy's annual valuation interest rate: its `valuation_interest_rate`,
    else the reserve basis's rate for its year of issue, guarantee duration and
    (annuities) plan type (the `life` and `annuity` sets' tables, Step 1d), else
    the reserve basis's one-year rate."""
    curve_rate = 1.0 / float(reserve_basis.discount.discount_factor(np.array([MONTHS_PER_YEAR]))[0]) - 1.0
    by_issue_year = _rates_by_issue_year(model_points, reserve_basis, guarantee_years, "valuation_rate", plan_type)
    rate = np.where(np.isfinite(by_issue_year), by_issue_year, curve_rate)
    given = _col(model_points, "valuation_interest_rate", np.nan)
    return np.where(np.isfinite(given), given, rate)


def _nonforfeiture_basis(basis: Basis) -> Basis:
    """The statutory basis a policy's minimum cash values are figured on: the
    basis itself, or its reserve basis, whichever is statutory."""
    for candidate in (basis, basis.reserve_basis):
        if candidate is not None and BasisKind(candidate.kind) is BasisKind.STATUTORY:
            return candidate
    raise ValueError(
        f"Basis {basis.name!r}: minimum cash values are figured on the statutory (CSO) mortality and the "
        "nonforfeiture interest rate, so the basis or its reserve basis must be statutory "
        "(build_basis('best_estimate', ...) attaches one by default)."
    )


def _nonforfeiture_interest(model_points: pd.DataFrame, nonforfeiture_basis: Basis,
                            guarantee_years: np.ndarray) -> np.ndarray:
    """Each policy's nonforfeiture interest rate (Step 6g): its `nonforfeiture_rate`,
    else the basis's rate for its year of issue, else 125% of its valuation rate
    rounded (`nonforfeiture_interest_rate`; a policy whose issue year is not
    known takes the Valuation Manual's rule)."""
    valuation = _valuation_rate(model_points, nonforfeiture_basis, guarantee_years)
    years = issue_years(model_points)
    if years is None:
        years = np.full(len(model_points), VALUATION_MANUAL_OPERATIVE_YEAR)
    rate = np.array([nonforfeiture_interest_rate(v, y) for v, y in zip(valuation, years)], dtype=float)
    by_issue_year = _rates_by_issue_year(model_points, nonforfeiture_basis, guarantee_years, "nonforfeiture_rate")
    rate = np.where(np.isfinite(by_issue_year), by_issue_year, rate)
    given = _col(model_points, "nonforfeiture_rate", np.nan)
    return np.where(np.isfinite(given), given, rate)


def _minimum_cash_values(model_points: pd.DataFrame, basis: Basis, product: Product) -> np.ndarray:
    """The Model #808 minimum cash value per 1 of face at each anniversary (Step
    6g), on the statutory mortality and the nonforfeiture interest rate."""
    nonforfeiture_basis = _nonforfeiture_basis(basis)
    years = _years_to_maturity(model_points, nonforfeiture_basis)
    q = _annual_mortality(model_points, nonforfeiture_basis, int(years.max()))
    values = minimum_cash_values(q, _nonforfeiture_interest(model_points, nonforfeiture_basis, years), years,
                                 _col(model_points, "premium_paying_years", np.inf),
                                 1.0 if product.policy_terms.maturity_benefit == "face_amount" else 0.0)
    return values.cash_value


def _check_cash_value_table(model_points: pd.DataFrame, basis: Basis, product: Product) -> None:
    """Warn when a product's own cash value table falls below the Model #808
    minimum at any anniversary (when a statutory basis with mortality tables is
    at hand to figure it)."""
    try:
        nonforfeiture_basis = _nonforfeiture_basis(basis)
    except ValueError:
        return
    if not hasattr(nonforfeiture_basis.provider, "annual_rate_grid"):
        return
    minimum = _minimum_cash_values(model_points, basis, product)
    n = minimum.shape[1] - 1
    years = np.broadcast_to(np.arange(1, n + 1), (len(model_points), n))
    issue_age = np.broadcast_to(_col(model_points, "issue_age", 0.0)[:, None], years.shape)
    table = _lookup_on(product.policy_terms.cash_values, model_points, {"issue_age": issue_age, "policy_year": years})
    short = (table < minimum[:, 1:] - 1e-9).any(axis=1)
    if short.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[short]
        warnings.warn(
            f"Product {product.name!r}: the cash value table is below the Model #808 minimum cash value at some "
            f"anniversary for {int(short.sum()):,} model points ({list(ids[:5])}).",
            stacklevel=4,
        )


def _vm20_methods(model_points: pd.DataFrame, reserve_basis: Basis,
                  methods: Sequence[ValuationMethod]) -> List[ValuationMethod]:
    """CRVM becomes VM-20's net premium reserve for the policies issued in or after
    the reserve basis's `vm20_from_issue_year`, unless the basis files the Life
    PBR Exemption or the model point names its own `valuation_method` (Step 1d)."""
    methods = [ValuationMethod(m) for m in methods]
    start = reserve_basis.vm20_from_issue_year
    if start is None or reserve_basis.life_pbr_exempt or ValuationMethod.CRVM not in methods:
        return methods
    if "valuation_method" in model_points.columns:
        explicit = model_points["valuation_method"].notna().to_numpy()
    else:
        explicit = np.zeros(len(model_points), dtype=bool)
    years = issue_years(model_points)
    if years is None:
        raise ValueError(
            f"VM-20 applies to life policies issued from {start}, so every model point needs an `issue_date`, or a "
            "`valuation_date` (with `duration_months`), to tell which; or set the basis's vm20_from_issue_year to None."
        )
    # FORMULA-MAP: Step 1d — CRVM for issues before vm20_from_issue_year (or exempt); VM-20's NPR from it on.
    return [ValuationMethod.VM20_NPR if (m is ValuationMethod.CRVM and not e and y >= start) else m
            for m, e, y in zip(methods, explicit, years)]


def _under_vm22(model_points: pd.DataFrame, reserve_basis: Basis, methods: Sequence[ValuationMethod],
                formula_method: ValuationMethod) -> np.ndarray:
    """Which annuities are to be held on `formula_method` (CARVM, or CRVM for a
    payout group annuity) though issued under VM-22, in or after the reserve basis's
    `vm22_from_issue_year`. None when the company is exempt or its group passed the
    exclusion test; not one whose model point names its own `valuation_method`
    (Step 1d)."""
    start = reserve_basis.vm22_from_issue_year
    formula = np.array([ValuationMethod(m) is formula_method for m in methods], dtype=bool)
    if start is None or reserve_basis.annuity_pbr_exempt or reserve_basis.vm22_exclusion_test_passed:
        return np.zeros_like(formula)
    if "valuation_method" in model_points.columns:
        formula &= model_points["valuation_method"].isna().to_numpy()
    years = issue_years(model_points)
    # FORMULA-MAP: Step 1d — VM-22 from vm22_from_issue_year: the formula reserve only when exempt or past the exclusion test.
    return np.zeros_like(formula) if years is None else formula & (years >= start)


def _check_vm22(model_points: pd.DataFrame, reserve_basis: Basis, methods: Sequence[ValuationMethod]) -> None:
    """Refuse to hold CARVM on an annuity issued under VM-22 (Step 1d)."""
    under = _under_vm22(model_points, reserve_basis, methods, ValuationMethod.CARVM)
    if under.any():
        start = reserve_basis.vm22_from_issue_year
        ids = model_points["model_point_id"].astype(str).to_numpy()[under]
        raise ValueError(
            f"{int(under.sum()):,} annuities issued from {start} on ({list(ids[:5])}) are valued under VM-22, whose "
            "stochastic reserve needs the regulatory interest rate scenarios and is not built. CARVM still applies if "
            "the company has the annuity PBR exemption (set the basis's annuity_pbr_exempt) or the group passes "
            "VM-22's stochastic exclusion test (vm22_exclusion_test_passed)."
        )


def _years_to_maturity(model_points: pd.DataFrame, reserve_basis: Basis) -> np.ndarray:
    """Whole policy years from issue to the maturity age (Step 2's maturity age)."""
    ages = _maturity_ages(model_points, reserve_basis)
    if np.isnan(ages).any():
        raise ValueError("A curtate reserve needs a maturity age: give `maturity_age`, or a mortality table "
                         "by attained age on the reserve basis.")
    return np.maximum(np.ceil(ages - _col(model_points, "issue_age", 0.0)), 1).astype(np.int64)


def _annual_mortality(model_points: pd.DataFrame, reserve_basis: Basis, n_years: int,
                      older_by: int = 0) -> np.ndarray:
    """Annual reserve-basis mortality from issue, policy years `1..n_years`
    (for a policy issued `older_by` years older, when given), capped at 1."""
    points = model_points
    if older_by:
        points = model_points.copy()
        points["issue_age"] = points["issue_age"] + older_by
    grid = policy_year_grid(points, n_years)
    if older_by and "calendar_year" in grid:
        grid["calendar_year"] = grid["calendar_year"] + older_by
    q = reserve_basis.provider.annual_rate_grid(AssumptionType.MORTALITY, points, grid)
    return np.clip(np.asarray(q, dtype=float), 0.0, 1.0)


@dataclass
class _LifeReserveArrays:
    """A life insurance batch's held reserves in dollars, (policies x months)."""

    active_life: np.ndarray
    deficiency: np.ndarray
    deferred_premium: np.ndarray


@dataclass
class _ValuationReserves:
    """A life insurance method's curtate reserves per 1 of face, with the annual
    mortality, valuation rate and years to maturity they were figured on."""

    reserves: CurtateLifeReserves
    q: np.ndarray
    rate: np.ndarray
    years: np.ndarray


def _valuation_reserves(model_points: pd.DataFrame, reserve_basis: Basis, product: Product,
                        method: ValuationMethod) -> _ValuationReserves:
    """The curtate reserves per 1 of face of a life insurance `method` (Step 6d);
    VM-20's net premium reserve is CRVM with immediate payment of claims."""
    terms = product.policy_terms
    if terms.uses_account_value or terms.death_benefit != "face_amount":
        raise ValueError(f"{method.value} values a level face amount: product {product.name!r} "
                         "needs death_benefit='face_amount' and no account value (CARVM values account values).")
    npr = method is ValuationMethod.VM20_NPR
    base = ValuationMethod.CRVM if npr else method
    years = _years_to_maturity(model_points, reserve_basis)
    n = int(years.max())
    q = _annual_mortality(model_points, reserve_basis, n)
    q_next = _annual_mortality(model_points, reserve_basis, n, older_by=1) if base is ValuationMethod.CRVM else None
    rate = _valuation_rate(model_points, reserve_basis, years)
    claims = immediate_claims_factor(rate) if (npr or reserve_basis.immediate_payment_of_claims) else None
    reserves = curtate_life_reserves(
        base, q, rate, years, _col(model_points, "premium_paying_years", np.inf),
        1.0 if terms.maturity_benefit == "face_amount" else 0.0, q_next, death_factor=claims,
    )
    return _ValuationReserves(reserves=reserves, q=q, rate=rate, years=years)


def _check_reserve_table_lasts(model_points: pd.DataFrame, lives: np.ndarray, completed: np.ndarray, years: np.ndarray) -> None:
    """Refuse to value policies that the run still has in force (`lives`, by month) once they have matured on the reserve basis, after `years`
    policy years: without a `maturity_age` each basis has them mature at the end of its own mortality table."""
    past = (lives * (np.asarray(completed) >= years[:, None]) > 0.0).any(axis=1)
    if past.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[past]
        raise ValueError(f"{int(past.sum()):,} policies ({list(ids[:5])}) are still in force past the last age of the reserve basis's mortality "
                         "table, and the run's own table goes further: give each its `maturity_age`.")


def _curtate_life_held(model_points: pd.DataFrame, reserve_basis: Basis, product: Product,
                       method: ValuationMethod, run: _LifeStreams, grid: Dict[str, np.ndarray]) -> _LifeReserveArrays:
    """The life insurance reserves: the curtate reserve per 1 of face (Step 6d),
    held between anniversaries, times face times the lives in force; the
    deficiency reserve (Step 6h) or, for VM-20's net premium reserve, the cash
    value floor (Step 6i); and the deferred premium asset beside a mean reserve."""
    npr = method is ValuationMethod.VM20_NPR
    valued = _valuation_reserves(model_points, reserve_basis, product, method)
    reserves, q, rate, years = valued.reserves, valued.q, valued.rate, valued.years
    n = int(years.max())
    completed, since = grid["completed_policy_years"], grid["months_since_anniversary"]
    lives = run.active_lives.active
    _check_reserve_table_lasts(model_points, lives, completed, years)
    mode = _premium_mode(model_points)
    timing = reserve_basis.reserve_timing
    per_unit = held_between_anniversaries(timing, reserves.terminal, reserves.net_premium, completed, since, mode)
    face = _col(model_points, "face_amount", 0.0)[:, None]
    # The gross premium per 1 of face a year; a policy without an annual premium
    # (a single premium, say) has none to compare and holds no deficiency reserve.
    annual = _col(model_points, "annual_premium", 0.0)
    gross = np.divide(annual, face[:, 0], out=np.full(len(model_points), np.inf), where=(face[:, 0] > 0) & (annual > 0))
    quantity_a = gross_premium_reserves(reserves, q, rate, gross, years)
    # The deferred premium asset counts net premiums still to come, never more than the gross premium.
    deferred_unit = (deferred_premium(quantity_a.net_premium, completed, since, mode)
                     if timing == "mean" else np.zeros_like(per_unit))
    deficiency = np.zeros_like(lives)
    if npr:
        # FORMULA-MAP: Step 6i — NPR per policy = DPA + max(CRVM held - DPA, cash value, cost of insurance to the next paid-to date).
        rows = np.arange(len(model_points))[:, None]
        q_now = q[rows, np.clip(np.asarray(completed), 0, n - 1)]
        cost_of_insurance = face * q_now / mode[:, None]
        floor = np.maximum(run.values.cash_value[:, : lives.shape[1]], cost_of_insurance)
        per_policy = np.maximum((per_unit - deferred_unit) * face, floor) + deferred_unit * face
        per_policy = np.where(np.asarray(completed) >= years[:, None], 0.0, per_policy)
        active_life = per_policy * lives
    else:
        active_life = per_unit * face * lives
        held_a = held_between_anniversaries(timing, quantity_a.terminal, quantity_a.net_premium, completed, since, mode)
        # FORMULA-MAP: Step 6h — deficiency reserve = max(quantity A held - reserve held, 0) x face x lives.
        deficiency = np.maximum(held_a - per_unit, 0.0) * face * lives
    return _LifeReserveArrays(active_life=active_life, deficiency=deficiency, deferred_premium=deferred_unit * face * lives)


def _anniversary_month(completed: np.ndarray, year: int) -> np.ndarray:
    """The first projection month in policy year `year + 1` (the `year`-th
    anniversary), or the end of the projection when it comes later."""
    reached = completed >= year
    N = completed.shape[1]
    return np.where(reached.any(axis=1), reached.argmax(axis=1), N)


def _guaranteed_to(periods: _GuaranteePeriods, terms: PolicyValueTerms) -> np.ndarray:
    """Whole policy years from issue the rate credited in each policy year is
    guaranteed to, (policies x policy years): the end of the guarantee then in force, a rate
    declared for one year included (none declared without renewal crediting)."""
    end = np.floor(periods.end_year)
    declared = (periods.number >= 1) & ~periods.same_term[:, None]
    return np.where(declared & (terms.renewal_crediting is None), 0.0, end)


def _carvm_alr(model_points: pd.DataFrame, reserve_basis: Basis, product: Product,
               run: _LifeStreams, grid: Dict[str, np.ndarray],
               market: Optional[MarketRates] = None, limit_interest: bool = False) -> np.ndarray:
    """The annuity active-life reserve: CARVM at each anniversary in the projection
    (on the account value then), as a share of the account value, held between
    anniversaries by the reserve timing, times the account value in force (Step 6e).

    The account value grows at the rate credited then to the end of its guarantee,
    and at the minimum rate after. Later guarantees charge the contract's
    surrender charges, with a window at each expiry when the contract has one.
    An anniversary a new guarantee starts on has two values: the year that ends
    there does not count the new rate, which was not promised yet; the year that
    starts there does. CARVM counts a surrender on the valuation date itself, so
    the reserve is never below the cash surrender value, which moves between
    anniversaries in an expiry window and with the market value adjustment.

    With `limit_interest`, the reserve the tax law starts from (Step T1): interest
    guaranteed above the contract's valuation rate counts only to the end of the tax year
    (Internal Revenue Code Section 811(d)), so every rate guaranteed after the anniversary
    is taken as no more than the valuation rate. Held between anniversaries as above, each
    month is valued as if the tax year ended there."""
    terms = product.policy_terms
    if not terms.uses_account_value:
        raise ValueError(f"CARVM values an account value: product {product.name!r} has none.")
    years = _years_to_maturity(model_points, reserve_basis)
    n = int(years.max())
    q = _annual_mortality(model_points, reserve_basis, n)
    interest = _valuation_rate(model_points, reserve_basis, *_guarantee_duration(model_points, reserve_basis, product))
    highest = interest[:, None] if limit_interest else np.inf

    periods = _guarantee_periods(model_points, terms, n + 1)
    surrender_charge = np.where(periods.window, 0.0, periods.surrender_charge)
    adjustment_by_year = _carvm_adjustment_by_year(model_points, terms, market, periods, _year_start_months(grid, n + 1))
    guaranteed_to = _guaranteed_to(periods, terms)
    policy_years = np.arange(n)[None, :]
    minimum = _col(model_points, "minimum_credited_rate", 0.0)[:, None]
    # A contract that sets its nonforfeiture rate again with each guarantee promises only the lowest rate after it.
    set_again = periods.same_term & np.isnan(_col(model_points, "nonforfeiture_rate", np.nan))
    last_known = run.credited_by_year.shape[1] - 1

    completed = np.asarray(grid["completed_policy_years"])
    _check_reserve_table_lasts(model_points, run.active_lives.active, completed, years)
    first, last = int(completed[:, 0].min()), int(completed[:, -1].max()) + 1
    values = run.values
    rows = np.arange(len(model_points))
    face = _col(model_points, "face_amount", 0.0)

    def reserve_share(year: int, av: np.ndarray, nf: Optional[np.ndarray], seen_from: int) -> np.ndarray:
        """CARVM at anniversary `year` over the account value `av`, on the guarantee in force in policy year
        `seen_from + 1`."""
        known = min(seen_from, last_known)
        in_guarantee = policy_years < guaranteed_to[:, [min(seen_from, n)]]
        # FORMULA-MAP: Step T1 — for tax, each rate guaranteed after the year = min(guaranteed rate, valuation rate).
        rate = np.minimum(np.where(in_guarantee, run.credited_by_year[:, [known]], minimum), highest)
        nf_rate = np.minimum(np.where(in_guarantee | ~set_again[:, None], run.nonforfeiture_by_year[:, [known]],
                                      LOWEST_ANNUITY_NONFORFEITURE_RATE), highest)
        reserve = carvm_reserve(
            q, interest, year, av, rate,
            surrender_charge[:, :n], years, death_benefit=terms.death_benefit, face=face, nonforfeiture=nf,
            nonforfeiture_rate=nf_rate, free_withdrawal=terms.free_withdrawal,
            market_value_adjustment=None if adjustment_by_year is None else adjustment_by_year(seen_from)[:, :n])
        return np.divide(reserve, av, out=np.zeros_like(av), where=av > 0)

    share = np.zeros((len(model_points), n + 1))
    share_before = np.zeros((len(model_points), n + 1))          # as the year that ends on the anniversary sees it
    for year in range(first, min(last, n) + 1):
        month = _anniversary_month(completed, year)
        deposit = np.where(month < completed.shape[1],
                           values.deposit[rows, np.minimum(month, completed.shape[1] - 1)], 0.0)
        av = values.account_value[rows, month] + deposit
        nf = (values.nonforfeiture[rows, month] + NONFORFEITURE_SHARE * deposit) if terms.nonforfeiture_minimum else None
        share[:, year] = share_before[:, year] = reserve_share(year, av, nf, seen_from=year)
        renewed = periods.starts[:, year]
        if year >= 1 and renewed.any():
            share_before[:, year] = np.where(renewed, reserve_share(year, av, nf, seen_from=year - 1), share[:, year])
    held = held_between_anniversaries(reserve_basis.reserve_timing, share, np.zeros((len(model_points), n)),
                                      completed, grid["months_since_anniversary"], end_of_year=share_before)
    # FORMULA-MAP: Step 6e — reserve = max(share of the account value held between anniversaries x AV, cash value).
    return np.maximum(held * run.exits.account_value, run.exits.cash_surrender_value)


def _surrender_value_before_adjustment(run: _LifeStreams, terms: PolicyValueTerms) -> np.ndarray:
    """The cash surrender value in force after the surrender charge but before any market
    value adjustment, which is what the tax law compares the reserve with (Section
    807(e)(1))."""
    if terms.market_value_adjustment is None:
        return run.exits.cash_surrender_value
    values, lives = run.values, run.active_lives.active
    before = np.maximum(values.account_value * (1.0 - values.surrender_charge), values.nonforfeiture)
    return lives * np.maximum(before, 0.0)[:, : lives.shape[1]]


def _due_benefits(run: _LifeStreams) -> np.ndarray:
    """Exit benefits due at the start of each month and paid then: deaths and
    surrenders in the month before, and maturities (the life products' claim
    reserve, Step 6d)."""
    return run.exits.death + run.exits.surrender + run.exits.maturity


def _life_reserve_columns(model_points: pd.DataFrame, basis: Basis, product: Product,
                          methods: Sequence[ValuationMethod], run: _LifeStreams,
                          grid: Dict[str, np.ndarray], grid_next: Dict[str, np.ndarray],
                          N: int) -> Dict[str, np.ndarray]:
    """Held reserves and the reserve cash-flow items for a life or annuity product."""
    methods = [ValuationMethod(m) for m in methods]
    if all(m is ValuationMethod.NONE for m in methods):
        return {}
    reserve_basis = basis.reserve_basis or basis
    P = len(model_points)
    alr = np.zeros((P, N))
    deficiency = np.zeros((P, N))
    deferred = np.zeros((P, N))
    tax_rules, tax_reserve = basis.tax_reserves, np.zeros((P, N))
    dlr = _due_benefits(run)
    guarantee, plan_type = _guarantee_duration(model_points, reserve_basis, product)
    monthly = np.broadcast_to(((1.0 + _valuation_rate(model_points, reserve_basis, guarantee, plan_type))
                               ** (1.0 / MONTHS_PER_YEAR)
                               - 1.0)[:, None], (P, N)).copy()
    held = np.zeros(P, dtype=bool)
    for method in dict.fromkeys(methods):
        rows = np.array([m is method for m in methods])
        if method is ValuationMethod.NONE:
            continue
        held |= rows
        sub = model_points.loc[rows].reset_index(drop=True)
        sub_grid = {k: np.asarray(v)[rows] for k, v in grid.items()}
        sub_next = {k: np.asarray(v)[rows] for k, v in grid_next.items()}
        sub_run = _subset_streams(run, rows)
        if method in _LIFE_METHODS:
            life = _curtate_life_held(sub, reserve_basis, product, method, sub_run, sub_grid)
            alr[rows], deficiency[rows], deferred[rows] = life.active_life, life.deficiency, life.deferred_premium
            if tax_rules is not None:
                tax_reserve[rows] = _contract_tax_reserve(tax_rules, life.active_life - life.deferred_premium,
                                                          sub_run.exits.cash_surrender_value, life.deficiency)
        elif method is ValuationMethod.CARVM:
            alr[rows] = _carvm_alr(sub, reserve_basis, product, sub_run, sub_grid, basis.market)
            if tax_rules is not None:
                limited = (_carvm_alr(sub, reserve_basis, product, sub_run, sub_grid, basis.market, limit_interest=True)
                           if tax_rules.limit_guaranteed_interest else None)
                tax_reserve[rows] = _contract_tax_reserve(
                    tax_rules, alr[rows], _surrender_value_before_adjustment(sub_run, product.policy_terms), limited=limited)
        elif method is ValuationMethod.GROSS_PREMIUM:
            streams = sub_run if reserve_basis is basis else _life_streams(
                sub, reserve_basis, product, N, sub_grid, sub_next, market=basis.market,
                anniversary_cash_values=_minimum_cash_values_for(sub, basis, product))
            outgo = (streams.exits.death + streams.exits.surrender + streams.exits.maturity
                     + streams.exits.partial_withdrawal + streams.commission + streams.maintenance_expense)
            # FORMULA-MAP: Step 6 — gross premium valuation: PV of benefits and expenses less premiums, per life in force on the reserve basis, x the
            # run's lives.
            value = pv_curve_2d(reserve_basis.discount, outgo - streams.premium) - _due_benefits(streams)
            lives, valued = sub_run.active_lives.active, streams.active_lives.active
            alr[rows] = value * np.divide(lives, valued, out=np.zeros_like(value), where=valued > 0.0)
            monthly[rows] = _monthly_forward_rates(reserve_basis.discount, N)[None, :]
        else:
            raise ValueError(f"{method.value} is not a reserve method for life and annuity products.")
    # FORMULA-MAP: Step T1 — the benefits due at the start of the month are deducted in full.
    tax_reserve = tax_reserve + dlr
    for array in (alr, dlr, deficiency, deferred, tax_reserve):
        array[~held] = 0.0
    total = alr + dlr + deficiency
    # The reserve items run on the reserve net of the deferred premium asset (Step 6d).
    net = total - deferred
    columns = {
        ReserveItem.ALR.value: alr,
        ReserveItem.DLR.value: dlr,
        ReserveItem.DEFICIENCY.value: deficiency,
        ReserveItem.TOTAL.value: total,
        ReserveItem.DEFERRED_PREMIUM.value: deferred,
        CashFlow.RESERVE_INCREASE.value: np.diff(net, axis=1, append=0.0),
        CashFlow.INVESTMENT_INCOME.value: net * monthly,
    }
    if tax_rules is not None:
        columns[TaxItem.TAX_RESERVE.value] = tax_reserve
    if basis.rbc_exposures:
        columns.update(_rbc_columns(model_points, product, alr, run.active_lives.active, grid))
    return columns


def _subset_streams(run: _LifeStreams, rows: np.ndarray) -> _LifeStreams:
    """The same streams for the policies in `rows` only."""
    def pick(obj):
        return type(obj)(**{k: (None if v is None else np.asarray(v)[rows]) for k, v in vars(obj).items()})
    return _LifeStreams(
        decrements=pick(run.decrements), active_lives=pick(run.active_lives), values=pick(run.values),
        exits=pick(run.exits), premium=run.premium[rows], commission=run.commission[rows],
        maintenance_expense=run.maintenance_expense[rows],
        net_cash_flow=run.net_cash_flow[rows], credited_by_year=run.credited_by_year[rows],
        nonforfeiture_by_year=run.nonforfeiture_by_year[rows],
    )


# ---------------------------------------------------------------------------
# The whole batch
# ---------------------------------------------------------------------------

def _life_columns(run: _LifeStreams) -> Dict[str, np.ndarray]:
    """Lives, cash flows and policy values, `(policies x months)`."""
    lives, exits, zeros = run.active_lives, run.exits, np.zeros_like(run.premium)
    return {
        CashFlow.PREMIUM.value: run.premium,
        CashFlow.BENEFIT.value: zeros,
        CashFlow.DEATH_BENEFIT.value: exits.death,
        CashFlow.SURRENDER_BENEFIT.value: exits.surrender,
        CashFlow.MATURITY_BENEFIT.value: exits.maturity,
        CashFlow.PARTIAL_WITHDRAWAL.value: exits.partial_withdrawal,
        CashFlow.COMMISSION.value: run.commission,
        CashFlow.MAINT_EXPENSE.value: run.maintenance_expense,
        CashFlow.CLAIM_EXPENSE.value: zeros,
        CashFlow.NET_CASH_FLOW.value: run.net_cash_flow,
        Occupancy.ACTIVE.value: lives.active,
        Occupancy.CLAIM.value: zeros,
        Occupancy.LAPSED.value: lives.lapsed,
        Occupancy.DEAD.value: lives.dead,
        Occupancy.MATURED.value: zeros if lives.matured is None else lives.matured,
        PolicyValue.ACCOUNT_VALUE.value: exits.account_value,
        PolicyValue.CASH_SURRENDER_VALUE.value: exits.cash_surrender_value,
        PolicyValue.INTEREST_CREDITED.value: exits.interest_credited,
    }


def _minimum_cash_values_for(model_points: pd.DataFrame, basis: Basis, product: Product) -> Optional[np.ndarray]:
    """The minimum cash values a `nonforfeiture_minimum` surrender value pays
    (Step 6g); `None` for any other surrender value (a product's own cash value
    table is checked against the minimum)."""
    terms = product.policy_terms
    if terms.surrender_value == "nonforfeiture_minimum":
        return _minimum_cash_values(model_points, basis, product)
    if terms.surrender_value == "cash_value_table":
        _check_cash_value_table(model_points, basis, product)
    return None


def _project_life_batch(model_points: pd.DataFrame, basis: Basis, product: Product, N: int,
                        methods: List[ValuationMethod]) -> Dict[str, np.ndarray]:
    """Project a batch of life or annuity policies: lives, cash flows, policy values and
    reserves, `(policies x months)`.

    The statutory reserves are valued to maturity whatever the horizon. One month past it is
    projected for the reserve at the end of the last month; a gross premium valuation needs
    every policy projected to its maturity (Step 0)."""
    model_points = _with_minimum_rate(model_points, basis, product.policy_terms)
    reserve_basis = basis.reserve_basis or basis
    methods = _vm20_methods(model_points, reserve_basis, methods)
    _check_vm22(model_points, reserve_basis, methods)
    months = _months_to_run_off(model_points, [basis, reserve_basis], N) if ValuationMethod.GROSS_PREMIUM in methods else N + 1
    grid = duration_grid(model_points, months)
    grid_next = duration_grid(model_points, months + 1)
    _check_open_claims(model_points, product, grid)
    run = _life_streams(model_points, basis, product, months, grid, grid_next,
                        anniversary_cash_values=_minimum_cash_values_for(model_points, basis, product))
    columns = {**_life_columns(run), **_life_reserve_columns(model_points, basis, product, methods, run, grid, grid_next, months)}
    return {name: values[:, :N] for name, values in columns.items()}
