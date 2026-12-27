"""
amw.projection.engine.cashflows
===============================
**Step 5 — premium, expenses and net product cash flow.**

Inputs : active lives (Step 2), benefits and lives on claim (Steps 3-4); the premium
         fields of the model points; the basis's `PolicyExpense`.
Calc   : a modal premium from each active life when it falls due; commissions and premium
         taxes as a share of it; a yearly expense for each policy in force, with a share of
         a deferred annuity's account value; and a share of claims paid. Net cash flow is
         what is left.
Outputs: `_CashflowArrays`: premium, commission, maintenance expense, claim expense, net cash
         flow and the share of a year's premium due each month (the reserve's premium
         annuity).

Upstream  : `active` and `claims`, through `morbidity`.
Downstream: `morbidity` and `reserving`; `life`, which takes its exit benefits off the net
            cash flow; `payout_streams`, for the yearly expense of a certificate.
Back-trace: `docs/formula-map.md` Steps 5 and 5b.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    PolicyExpense,
    valuation_months,
)

from .base import _CashflowArrays
from .active import _col, _completed_policy_year_grid

#: Premium payments a year a model point's `premium_mode` may give.
PREMIUM_MODES = (1, 2, 4, 12)


def _premium_mode(model_points: pd.DataFrame) -> np.ndarray:
    """Premium payments a year (`premium_mode`: 1, 2, 4 or 12; 12 when blank)."""
    mode = _col(model_points, "premium_mode", 12.0)
    bad = ~np.isin(mode, PREMIUM_MODES)
    if bad.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[bad]
        raise ValueError(f"premium_mode must be one of {PREMIUM_MODES} payments a year: {list(ids[:5])}.")
    return mode


def _premium_due(model_points: pd.DataFrame, grid: Dict[str, np.ndarray]) -> np.ndarray:
    """The share of a year's premium one policy pays at the start of each month, `(policies
    x months)`: `1 / mode` in the months a modal premium falls due, for
    `premium_paying_years`."""
    # FORMULA-MAP: Step 5b — modal premium = annual_premium / mode in each month where (months since anniversary) mod (12 / mode) = 0.
    mode = _premium_mode(model_points)
    step = (MONTHS_PER_YEAR / mode)[:, None]
    due = np.mod(np.asarray(grid["months_since_anniversary"], dtype=float), step) == 0
    premium_paying = _completed_policy_year_grid(grid) < _col(model_points, "premium_paying_years", np.inf)[:, None]
    return premium_paying * due / mode[:, None]


def _policy_expense_monthly(policy_expense: PolicyExpense, model_points: pd.DataFrame, horizon_months: int) -> np.ndarray:
    """What it costs to look after one policy in force each month, `(policies x months)`: a
    twelfth of the yearly expense, growing with inflation each projection year."""
    years = np.arange(horizon_months)[None, :] // MONTHS_PER_YEAR
    if policy_expense.base_year is not None:
        valuation = valuation_months(model_points, f"an expense in dollars of {policy_expense.base_year}")
        years = years + (valuation // MONTHS_PER_YEAR - policy_expense.base_year)[:, None]
    # FORMULA-MAP: Step 5 — expense a policy = (yearly expense / 12) x (1 + inflation)^(valuation year - base year + projection years completed).
    return policy_expense.per_policy / MONTHS_PER_YEAR * (1.0 + policy_expense.inflation) ** years


def _project_premium_and_expenses(
    model_points: pd.DataFrame,
    active: np.ndarray,
    benefit: np.ndarray,
    on_claim: np.ndarray,
    grid: Dict[str, np.ndarray],
    policy_expense: Optional[PolicyExpense] = None,
    account_value: Optional[np.ndarray] = None,
) -> _CashflowArrays:
    """Premium, commission, maintenance expense, claim expense, and product net cash flow.

    Active lives pay premium; it is waived on claim. The basis's yearly expense is charged
    for every policy in force, on claim or not; its shares are charged on the premium, the
    benefits paid and `account_value` (per policy at the start of each month, for a product
    that has one)."""
    # FORMULA-MAP: Step 5 — premium = A x annual premium x share due; commission = share x premium; net = premium - benefit - commission - expenses.
    P, N = active.shape
    premium_due = _premium_due(model_points, grid)

    premium = active * _col(model_points, "annual_premium", 0.0)[:, None] * premium_due
    commission, maintenance, claim_expense = np.zeros((P, N)), np.zeros((P, N)), np.zeros((P, N))
    if policy_expense is not None:
        commission = policy_expense.share_of_premium * premium
        maintenance = (active + on_claim) * _policy_expense_monthly(policy_expense, model_points, N)
        if account_value is not None:
            # FORMULA-MAP: Step 5 — and a twelfth of the yearly share of the account value in force.
            maintenance = maintenance + policy_expense.share_of_account_value / MONTHS_PER_YEAR * active * account_value
        claim_expense = policy_expense.share_of_claims * benefit
    return _CashflowArrays(
        premium=premium,
        commission=commission,
        maintenance_expense=maintenance,
        claim_expense=claim_expense,
        net_cash_flow=premium - benefit - commission - maintenance - claim_expense,
        premium_due=premium_due,
    )
