"""
amw.projection.engine.policy_values
===================================
**Steps 2b, 2c and 2d — account values, cash values, partial withdrawals and the
benefit paid on each exit (life and annuity products).**

Inputs : the product's `PolicyValueTerms` and guarantee periods (Step 1e); the
         model point's `face_amount`, `account_value`, `single_premium`,
         `credited_rate`, `minimum_credited_rate`, `nonforfeiture_rate`,
         `tax_qualified`, `date_of_birth`; the active lives, deaths, lapses and
         maturities of Step 2; the basis's `partial_withdrawal` rates.
Calc   : roll each policy's account value forward month by month, work out its
         cash surrender value, then pay each exit its benefit.
Outputs: `death_benefit`, `surrender_benefit`, `maturity_benefit`,
         `partial_withdrawal`, and the `account_value`, `cash_surrender_value`
         and `interest_credited` of the policies in force.

Timing: balances are at the start of the month, before its premium. Premiums
(deposits) and partial withdrawals happen at the start of the month; deaths and
lapses during month `t` are paid at the end of it, which is the start of month
`t + 1` (row `t + 1`), at that month's values; maturities happen at the start of
the month the maturity age is reached and are paid then. Exits in the last
month are paid after the projection ends, so they are not in it.

Upstream  : `guarantee_periods`, `rate_sensitive` (credited rates and adjustments), `active`; `amw.projection.statutory` (cash values).
Downstream: `life`, which pays the benefits, holds the reserve on the account value and has lapses read the cash value.
Back-trace: `docs/formula-map.md` Steps 2b, 2c, 2d and 6j.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, AssumptionType, Basis, MarketRates, issue_months, issue_years
from amw.projection.statutory import NONFORFEITURE_ANNUAL_CHARGE, annuity_nonforfeiture_rate

from .active import _col, _stressed_annual_rates
from .base import _ActiveLifeArrays, _DecrementArrays
from .guarantee_periods import _by_month, _GuaranteePeriods
from .terms import PolicyValueTerms

#: Model #805 Section 4: net considerations are 87.5% of gross considerations,
#: less an annual contract charge of $50.
NONFORFEITURE_SHARE = 0.875
#: Its interest rate is set from the 5-year Treasury (Section 4B), here the month before.
NONFORFEITURE_TENOR = 5.0


@dataclass
class _PolicyValueArrays:
    """One policy's values (not scaled by the lives in force), by month.

    `account_value`, `cash_value` and `nonforfeiture` have `N + 1` columns: the
    value at the start of months `0..N`, so a death or lapse during the last
    projected month has an end-of-month value too."""

    account_value: np.ndarray       # (policies x months + 1) at the start of each month, before its deposit
    cash_value: np.ndarray          # (policies x months + 1) cash surrender value then
    deposit: np.ndarray             # (policies x months) premium credited to the account at the start of the month
    withdrawal: np.ndarray          # (policies x months) partial withdrawal at the start of the month
    interest: np.ndarray            # (policies x months) interest credited over the month
    credited_rate: np.ndarray       # (policies x months) annual credited rate in the month
    nonforfeiture: np.ndarray       # (policies x months + 1) Model #805 minimum nonforfeiture amount (0 when not used)
    nonforfeiture_rate: np.ndarray  # (policies x months) annual interest rate it accumulates at in the month
    surrender_charge: np.ndarray    # (policies x months + 1) surrender charge, as a share of the account value


@dataclass
class _ExitBenefitArrays:
    """Exit benefits and policy values of the lives in force (scaled by them), (policies x months)."""

    death: np.ndarray
    surrender: np.ndarray
    maturity: np.ndarray
    partial_withdrawal: np.ndarray
    account_value: np.ndarray
    cash_surrender_value: np.ndarray
    interest_credited: np.ndarray


# ---------------------------------------------------------------------------
# Inputs by policy and month
# ---------------------------------------------------------------------------

def _lookup_on(table, model_points: pd.DataFrame, coords: Dict[str, np.ndarray]) -> np.ndarray:
    """`table` looked up at `coords`, taking any other axis (a class such as
    `gender`) from the model-point column of the same name."""
    args = {}
    for ax in table.axis_names:
        if ax in coords:
            args[ax] = coords[ax]
        elif ax in model_points.columns:
            args[ax] = model_points[ax].to_numpy()[:, None]
        else:
            raise KeyError(f"Table {getattr(table, 'name', table)!r} needs '{ax}', which the model points lack.")
    return np.asarray(table.lookup(**args), dtype=float)


def _new_business(grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Whether each policy is issued at the start of the projection (month 0)."""
    return np.asarray(grid["policy_duration_months"])[:, 0] <= 0


def _single_premium_at_issue(model_points: pd.DataFrame, grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Each policy's `single_premium`, paid at month 0 by a policy issued then
    (0 for a policy already in force: its premium is in its account value)."""
    return np.where(_new_business(grid), _col(model_points, "single_premium", 0.0), 0.0)


def _tax_qualified(model_points: pd.DataFrame) -> np.ndarray:
    """1 for a tax-qualified contract (`tax_qualified`; an IRA, say), else 0."""
    return (_col(model_points, "tax_qualified", 0.0) != 0.0).astype(np.int64)


def _birth_years(model_points: pd.DataFrame) -> np.ndarray:
    """Each owner's year of birth: from `date_of_birth`, else the year of issue
    less the issue age."""
    issued = issue_years(model_points)
    born = (np.full(len(model_points), np.nan) if issued is None
            else issued - _col(model_points, "issue_age", 0.0))
    if "date_of_birth" in model_points.columns:
        given = pd.to_datetime(model_points["date_of_birth"], errors="coerce").dt.year.to_numpy(dtype=float)
        born = np.where(np.isnan(given), born, given)
    return born


def _withdrawal_share_grid(model_points: pd.DataFrame, terms: PolicyValueTerms, basis: Basis,
                           grid: Dict[str, np.ndarray], charged: np.ndarray) -> np.ndarray:
    """The share of the account value withdrawn in each month; `charged` marks the
    months a surrender pays a charge or market value adjustment in.

    The basis's `partial_withdrawal` rate is a share of the account value a year
    (none when the assumption set has no such table). While a charge or
    adjustment applies it is capped at the free withdrawal share, so
    partial withdrawals are free of both. A tax-qualified contract pays out at
    least its required minimum distribution, which is also free of them. The
    monthly share is `1 - (1 - annual)^(1/12)`."""
    P, N = np.asarray(grid["policy_year"]).shape
    provider = basis.provider
    if not hasattr(provider, "has_rates") or not provider.has_rates(AssumptionType.PARTIAL_WITHDRAWAL):
        return np.zeros((P, N))
    # FORMULA-MAP: Step 2d — withdrawal share a year = max(min(table rate x any multiple, free share), RMD share if tax-qualified).
    annual = np.asarray(provider.annual_rate_grid(AssumptionType.PARTIAL_WITHDRAWAL, model_points, grid), dtype=float)
    annual = annual * basis.overlays.get(AssumptionType.PARTIAL_WITHDRAWAL, 1.0)
    if basis.lapse_stress is not None:
        annual = _stressed_annual_rates(annual, basis.lapse_stress)
    annual = np.where(charged, np.minimum(annual, terms.free_withdrawal), annual)
    qualified = _tax_qualified(model_points) == 1
    if qualified.any():
        born = _birth_years(model_points)
        if np.isnan(born[qualified]).any():
            raise ValueError("Tax-qualified contracts need a `date_of_birth`, or an `issue_date` or `valuation_date`, "
                             "for the age their required distributions start at.")
        required = provider.required_distribution_share(np.asarray(grid["attained_age"]), np.nan_to_num(born))
        if required is not None:
            annual = np.where(qualified[:, None], np.maximum(annual, required), annual)
    return 1.0 - (1.0 - np.clip(annual, 0.0, 1.0)) ** (1.0 / MONTHS_PER_YEAR)


def _annuity_issue_rates(model_points: pd.DataFrame, basis: Basis, first_year: np.ndarray) -> np.ndarray:
    """The Model #805 rate (Step 6j) from the 5-year Treasury in the month before
    the anniversary that ends `first_year` policy years (policies x policy years; 0: the issue
    date), NaN where the basis or the issue date gives none."""
    issued = issue_months(model_points)
    if issued is None or not hasattr(basis.provider, "past_treasury_rate"):
        return np.full(first_year.shape, np.nan)
    month = issued[:, None] + MONTHS_PER_YEAR * first_year.astype(np.int64)
    return annuity_nonforfeiture_rate(basis.provider.past_treasury_rate(month - 1, NONFORFEITURE_TENOR),
                                      month // MONTHS_PER_YEAR)


def _with_minimum_rate(model_points: pd.DataFrame, basis: Basis, terms: PolicyValueTerms) -> pd.DataFrame:
    """The model points with a blank `minimum_credited_rate` filled in: the Model
    #805 rate at issue (Step 6j), for a product with that minimum."""
    if not (terms.uses_account_value and terms.nonforfeiture_minimum):
        return model_points
    given = _col(model_points, "minimum_credited_rate", np.nan)
    if not np.isnan(given).any():
        return model_points
    at_issue = _annuity_issue_rates(model_points, basis, np.zeros((len(model_points), 1)))[:, 0]
    out = model_points.copy()
    out["minimum_credited_rate"] = np.where(np.isnan(given), np.nan_to_num(at_issue), given)
    return out


def _nonforfeiture_rates_by_year(model_points: pd.DataFrame, basis: Basis, periods: _GuaranteePeriods,
                                 start: np.ndarray, market: Optional[MarketRates]) -> np.ndarray:
    """The interest rate the minimum nonforfeiture amount accumulates at in each
    policy year, (policies x policy years) (Step 6j).

    The policy's `nonforfeiture_rate` when given, all its life. Otherwise the
    Model #805 rate from the 5-year Treasury when the contract was issued, set
    again when a contract that renews for the same term starts a new guarantee:
    from the past yields for a guarantee started by the valuation date, and from
    the `market` path after it. Where neither is known, `minimum_credited_rate`."""
    first = np.where(periods.same_term[:, None], periods.first_year, 0.0)
    rate = _annuity_issue_rates(model_points, basis, first)
    if market is not None:
        began = np.take_along_axis(start, first.astype(np.int64), axis=1)          # projection month it was set
        issued = issue_months(model_points)
        year = 0 if issued is None else (issued[:, None] + MONTHS_PER_YEAR * first) // MONTHS_PER_YEAR
        projected = annuity_nonforfeiture_rate(market.rate(NONFORFEITURE_TENOR, np.maximum(began, 0)), year)
        rate = np.where((began > 0) & (first > 0) & (issued is not None), projected, rate)
    rate = np.where(np.isnan(rate), _col(model_points, "minimum_credited_rate", 0.0)[:, None], rate)
    given = _col(model_points, "nonforfeiture_rate", np.nan)[:, None]
    return np.where(np.isnan(given), rate, given)


def _cash_value_table_grid(model_points: pd.DataFrame, terms: PolicyValueTerms,
                           grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Cash value per policy from the product's cash value table: face times the
    value per 1 of face at the end of the policy year, in a straight line from
    the last anniversary's value (0 at issue)."""
    completed = np.asarray(grid["completed_policy_years"])
    since = np.asarray(grid["months_since_anniversary"], dtype=float)
    issue_age = np.asarray(grid["issue_age"])
    end_of_year = _lookup_on(terms.cash_values, model_points, {"issue_age": issue_age, "policy_year": completed + 1})
    start_of_year = np.where(
        completed >= 1,
        _lookup_on(terms.cash_values, model_points, {"issue_age": issue_age, "policy_year": np.maximum(completed, 1)}),
        0.0,
    )
    per_unit = start_of_year + (end_of_year - start_of_year) * since / MONTHS_PER_YEAR
    return _col(model_points, "face_amount", 0.0)[:, None] * per_unit


def _anniversary_value_grid(model_points: pd.DataFrame, per_unit: np.ndarray,
                            grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Face times a value per 1 of face given at each anniversary (policies x years + 1,
    issue first), in a straight line between anniversaries (Model #808 Section 7's
    allowance for the time since the last anniversary). A lapse in the month before a policy
    matures is paid its value at maturity."""
    completed = np.asarray(grid["completed_policy_years"])
    since = np.asarray(grid["months_since_anniversary"], dtype=float)
    last = per_unit.shape[1] - 1
    rows = np.arange(per_unit.shape[0])[:, None]
    start = per_unit[rows, np.clip(completed, 0, last)]
    end = per_unit[rows, np.clip(completed + 1, 0, last)]
    value = np.where(completed > last, 0.0, start + (end - start) * since / MONTHS_PER_YEAR)
    return _col(model_points, "face_amount", 0.0)[:, None] * value


def _starting_nonforfeiture(model_points: pd.DataFrame, grid: Dict[str, np.ndarray],
                            rate_by_year: np.ndarray) -> np.ndarray:
    """The minimum nonforfeiture amount at the valuation date.

    The model point's `nonforfeiture_amount` when given. Otherwise, for a policy
    already in force, 87.5% of its `single_premium` less $50 at the start of each
    contract year, accumulated from issue at each year's nonforfeiture rate
    (partial withdrawals before the valuation date are not known, so not
    deducted). The $50 of an anniversary on the valuation date is still to come:
    the projection takes it in month 0."""
    if "nonforfeiture_amount" in model_points.columns:
        given = pd.to_numeric(model_points["nonforfeiture_amount"], errors="coerce").to_numpy(dtype=float)
    else:
        given = np.full(len(model_points), np.nan)
    months = np.maximum(np.asarray(grid["policy_duration_months"], dtype=float)[:, 0], 0.0)
    built = NONFORFEITURE_SHARE * _col(model_points, "single_premium", 0.0)
    for k in range(int(np.max(months, initial=0) // MONTHS_PER_YEAR) + 1):
        in_year = np.clip(months - MONTHS_PER_YEAR * k, 0.0, MONTHS_PER_YEAR)      # months of policy year k + 1 gone
        begun = months > MONTHS_PER_YEAR * k
        built = np.where(begun, (built - NONFORFEITURE_ANNUAL_CHARGE)
                         * (1.0 + rate_by_year[:, k]) ** (in_year / MONTHS_PER_YEAR), built)
    built = np.where(months > 0, built, 0.0)
    return np.where(np.isnan(given), built, given)


# ---------------------------------------------------------------------------
# Step 2c: account values and cash values
# ---------------------------------------------------------------------------

def _project_policy_values(
    model_points: pd.DataFrame,
    terms: PolicyValueTerms,
    grid: Dict[str, np.ndarray],
    grid_next: Dict[str, np.ndarray],
    premium_per_policy: np.ndarray,
    credited_rate: np.ndarray,
    nonforfeiture_rate_by_year: np.ndarray,
    surrender_charge: np.ndarray,
    market_value_adjustment: np.ndarray,
    withdrawal_share: np.ndarray,
    anniversary_cash_values: Optional[np.ndarray] = None,
) -> _PolicyValueArrays:
    """Each policy's account value, cash surrender value and minimum nonforfeiture
    amount by month (Step 2c).

    `grid_next` is the timing grid one month longer than `grid`, for the values
    at the end of the last month. `premium_per_policy` is the premium one policy
    pays at the start of each month; with an account value it is deposited, as is
    the `single_premium` of a policy issued at month 0. By month: the annual
    `credited_rate` (Step 1c) and the `withdrawal_share` of the account value (Step
    2d), (policies x months), and the `surrender_charge` and `market_value_adjustment` of a
    surrender (Steps 1e and 1c), (policies x months + 1); by policy year,
    `nonforfeiture_rate_by_year` is the Model #805 rate (Step 6j).
    `anniversary_cash_values` are the cash values per 1 of face at each anniversary
    of a `"nonforfeiture_minimum"` surrender value (Step 6g)."""
    P, N = premium_per_policy.shape
    zeros_n, zeros_n1 = np.zeros((P, N)), np.zeros((P, N + 1))
    if not terms.uses_account_value:
        if terms.surrender_value == "cash_value_table":
            cash = _cash_value_table_grid(model_points, terms, grid_next)
        elif terms.surrender_value == "nonforfeiture_minimum":
            if anniversary_cash_values is None:
                raise ValueError("A nonforfeiture_minimum surrender value needs the minimum cash values (Step 6g).")
            cash = _anniversary_value_grid(model_points, anniversary_cash_values, grid_next)
        else:
            cash = zeros_n1
        return _PolicyValueArrays(account_value=zeros_n1, cash_value=cash, deposit=zeros_n, withdrawal=zeros_n,
                                  interest=zeros_n, credited_rate=zeros_n, nonforfeiture=zeros_n1,
                                  nonforfeiture_rate=zeros_n, surrender_charge=surrender_charge)

    # FORMULA-MAP: Step 2c — AV[t+1] = (AV[t] + deposit[t] - withdrawal[t]) x (1 + c[t])^(1/12).
    new_business = _new_business(grid)
    start = _col(model_points, "account_value", np.nan)
    missing = ~new_business & np.isnan(start)
    if missing.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[missing][:5]
        raise ValueError(f"Policies in force at the valuation date need an account_value: {list(ids)}.")
    av = np.where(np.isnan(start), 0.0, start)

    deposit = np.asarray(premium_per_policy, dtype=float).copy()
    deposit[:, 0] += _single_premium_at_issue(model_points, grid)
    rate = np.asarray(credited_rate, dtype=float)
    nf_rate = _by_month(nonforfeiture_rate_by_year, grid["completed_policy_years"])
    nf_growth = (1.0 + nf_rate) ** (1.0 / MONTHS_PER_YEAR)
    anniversary = np.asarray(grid["months_since_anniversary"]) == 0
    nf = _starting_nonforfeiture(model_points, grid, nonforfeiture_rate_by_year)

    account_value, nonforfeiture = np.zeros((P, N + 1)), np.zeros((P, N + 1))
    withdrawal, interest = np.zeros((P, N)), np.zeros((P, N))
    account_value[:, 0], nonforfeiture[:, 0] = av, nf
    for t in range(N):
        funded = av + deposit[:, t]
        withdrawal[:, t] = funded * withdrawal_share[:, t]
        funded = funded - withdrawal[:, t]
        interest[:, t] = funded * ((1.0 + rate[:, t]) ** (1.0 / MONTHS_PER_YEAR) - 1.0)
        av = funded + interest[:, t]
        account_value[:, t + 1] = av
        # Model #805: 87.5% of each premium, less withdrawals and $50 each contract year, accumulated.
        nf = (nf + NONFORFEITURE_SHARE * deposit[:, t] - withdrawal[:, t]
              - NONFORFEITURE_ANNUAL_CHARGE * anniversary[:, t]) * nf_growth[:, t]
        nonforfeiture[:, t + 1] = nf

    # FORMULA-MAP: Step 2c — CSV = max(AV x (1 - SC) x (1 + MVA), nonforfeiture minimum, 0).
    if terms.surrender_value == "account_value":
        cash = account_value * (1.0 - surrender_charge) * (1.0 + market_value_adjustment)
        if terms.nonforfeiture_minimum:
            cash = np.maximum(cash, nonforfeiture)
        cash = np.maximum(cash, 0.0)
    elif terms.surrender_value == "cash_value_table":
        cash = _cash_value_table_grid(model_points, terms, grid_next)
    else:
        cash = zeros_n1
    if not terms.nonforfeiture_minimum:
        nonforfeiture = zeros_n1
    return _PolicyValueArrays(account_value=account_value, cash_value=cash, deposit=deposit,
                              withdrawal=withdrawal, interest=interest, credited_rate=rate,
                              nonforfeiture=nonforfeiture, nonforfeiture_rate=nf_rate,
                              surrender_charge=surrender_charge)


# ---------------------------------------------------------------------------
# Step 2b: the benefit paid on each exit
# ---------------------------------------------------------------------------

def _new_maturities(active_lives: _ActiveLifeArrays) -> np.ndarray:
    """Lives maturing at the start of each month (Step 2's cumulative maturities, differenced)."""
    matured = active_lives.matured
    if matured is None:
        return np.zeros_like(active_lives.active)
    return np.diff(matured, axis=1, prepend=0.0)


def _exit_benefits(
    model_points: pd.DataFrame,
    terms: PolicyValueTerms,
    decrements: _DecrementArrays,
    active_lives: _ActiveLifeArrays,
    values: _PolicyValueArrays,
) -> _ExitBenefitArrays:
    """Death, surrender and maturity benefits, partial withdrawals and the policy
    values of the lives in force (Step 2b)."""
    # FORMULA-MAP: Step 2b — death[t+1] = A[t] q[t] DB[t+1]; surrender[t+1] = A[t] w[t] CSV[t+1]; maturity at t.
    A = active_lives.active
    P, N = A.shape
    face = _col(model_points, "face_amount", 0.0)[:, None]
    av = values.account_value

    if terms.death_benefit == "face_amount":
        db = np.broadcast_to(face, (P, N + 1))
    elif terms.death_benefit == "account_value":
        db = av
    elif terms.death_benefit == "greater_of":
        db = np.maximum(face, av)
    else:
        db = np.zeros((P, N + 1))

    death, surrender = np.zeros((P, N)), np.zeros((P, N))
    death[:, 1:] = (A * decrements.mortality)[:, :-1] * db[:, 1:N]
    surrender[:, 1:] = (A * decrements.lapse)[:, :-1] * values.cash_value[:, 1:N]

    if terms.maturity_benefit == "face_amount":
        per_policy = np.broadcast_to(face, (P, N))
    elif terms.maturity_benefit == "account_value":
        per_policy = av[:, :N]
    else:
        per_policy = np.zeros((P, N))
    maturity = _new_maturities(active_lives) * per_policy

    return _ExitBenefitArrays(
        death=death,
        surrender=surrender,
        maturity=maturity,
        partial_withdrawal=A * values.withdrawal,
        account_value=A * av[:, :N],
        cash_surrender_value=A * values.cash_value[:, :N],
        interest_credited=A * values.interest,
    )
