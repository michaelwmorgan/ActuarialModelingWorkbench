"""
amw.projection.engine.tax_items
===============================
**Steps T1 and T2 — what a federal income tax return needs from each contract.**

Inputs : the statutory reserve each contract holds (Steps 6, 6d-6i and P7) and its cash
         surrender value; its premiums; the basis's `TaxReserveRules`.
Calc   : Step T1, contract by contract: the greater of the surrender value and 92.81% of
         the statutory reserve, never more than the statutory reserve (Internal Revenue
         Code Section 807(d)). A deficiency reserve and the premiums not yet due are left
         out, and the surrender value is taken before any market value adjustment
         (Section 807(e)(1)). Step T2: the share of each premium the law takes as the cost
         of acquiring the contract, deducted over 15 years instead of at once (Section
         848), and the amounts of past years still being deducted.
Outputs: `tax_reserve` and `acquisition_expense_capitalized`, on a basis with
         `tax_reserves` that holds a statutory formula reserve.

Upstream  : `life`, `payout` and `reserving` (the statutory reserve and surrender value).
Downstream: `amw.runner.income_tax` (Steps T3-T8) works out the tax on them.
Back-trace: `docs/formula-map.md` Steps T1 and T2.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    TaxReserveRules,
    issue_months,
    months_in_force,
)

from .active import _col
from .base import Product

#: Section 848(c)(1): the share of net premium capitalized, by class of contract, on
#: premiums received from 2018 (Public Law 115-97) and before. `other` is every other life
#: insurance contract and noncancellable or guaranteed renewable health contract, long-term
#: care included; a pension plan contract is exempt (Section 848(e)(1)(B)(i)).
ACQUISITION_SHARES = {"annuity": 0.0209, "group_life": 0.0245, "other": 0.092, "pension_plan": 0.0}
ACQUISITION_SHARES_BEFORE_2018 = {"annuity": 0.0175, "group_life": 0.0205, "other": 0.077, "pension_plan": 0.0}
#: The months it is deducted over, from July of the year of the premium.
ACQUISITION_MONTHS = 180
ACQUISITION_MONTHS_BEFORE_2018 = 120


# ---------------------------------------------------------------------------
# Step T1: the tax reserve
# ---------------------------------------------------------------------------

def _contract_tax_reserve(rules: TaxReserveRules, reserve: np.ndarray, surrender_value: Union[float, np.ndarray] = 0.0,
                          deficiency: Union[float, np.ndarray] = 0.0, limited: Optional[np.ndarray] = None) -> np.ndarray:
    """The tax reserve of each contract from its statutory `reserve`, which leaves out the
    deficiency reserve and is net of the premiums not yet due.

    `limited` is the same reserve with the interest guaranteed above the valuation rate
    counted only to the end of the tax year (Section 811(d)), when that rule applies. The
    reserve is never negative."""
    counted = reserve if limited is None else np.minimum(limited, reserve)
    # FORMULA-MAP: Step T1 — tax reserve = min(max(surrender value, 92.81% x reserve), reserve + deficiency reserve), at least 0.
    return np.minimum(np.maximum(surrender_value, rules.statutory_share * counted), np.maximum(reserve + deficiency, 0.0))


# ---------------------------------------------------------------------------
# Step T2: acquisition expenses deducted over 15 years
# ---------------------------------------------------------------------------

def _acquisition_shares(model_points: pd.DataFrame, product: Product, premium_year: int = 2018) -> np.ndarray:
    """The share of each contract's premium capitalized in `premium_year`: by the product's
    class of contract, nil for a tax-qualified annuity (an IRA, say), which counts as a
    pension plan contract (Section 818(a))."""
    shares = ACQUISITION_SHARES if premium_year >= 2018 else ACQUISITION_SHARES_BEFORE_2018
    kind = product.acquisition_expense_class
    if kind not in shares:
        raise ValueError(f"Product {product.name!r}: acquisition_expense_class must be one of {sorted(shares)}, got {kind!r}.")
    exempt = (_col(model_points, "tax_qualified", 0.0) != 0.0) & (kind == "annuity")
    return np.where(exempt, 0.0, shares[kind])


def _acquisition_capitalized(model_points: pd.DataFrame, product: Product, premium: np.ndarray) -> np.ndarray:
    """The acquisition expense capitalized out of each month's premium, (policies x months)."""
    # FORMULA-MAP: Step T2 — capitalized = share of premium for the class of contract (2.09% annuity, 9.20% other, nil pension plan).
    return _acquisition_shares(model_points, product)[:, None] * premium


def acquisition_expense_by_year(model_points: pd.DataFrame, product: Product) -> Optional[Dict[int, float]]:
    """The acquisition expense capitalized in each past tax year on the policies now in
    force, `{year: amount}`, for the years some of it is still to be deducted.

    An estimate from the policies on the file: each has paid its `annual_premium` month by
    month since issue (for `premium_paying_years`), or its `single_premium` at issue. It is
    low by what policies that have since ended paid, which the company is still deducting;
    the company's own returns give the amounts to enter instead
    (`IncomeTax.opening_acquisition_expense`). `None` when a policy's issue date is not
    known."""
    issued = issue_months(model_points)
    if issued is None:
        return None
    months = months_in_force(model_points)
    last_year = int((issued + months).max()) // MONTHS_PER_YEAR
    count = _col(model_points, "count", 1.0)
    paying = np.minimum(months, MONTHS_PER_YEAR * _col(model_points, "premium_paying_years", np.inf))
    single = np.where(months > 0, _col(model_points, "single_premium", 0.0), 0.0)
    out: Dict[int, float] = {}
    for year in range(last_year - ACQUISITION_MONTHS // MONTHS_PER_YEAR, last_year + 1):
        from_issue = MONTHS_PER_YEAR * year - issued                       # months from issue to January
        paid = np.maximum(np.minimum(from_issue + MONTHS_PER_YEAR, paying) - np.maximum(from_issue, 0), 0.0)
        premium = _col(model_points, "annual_premium", 0.0) * paid / MONTHS_PER_YEAR + single * (issued // MONTHS_PER_YEAR == year)
        # FORMULA-MAP: Step T2 — past years: share for the year x premiums the in-force policies paid in it.
        amount = float((_acquisition_shares(model_points, product, year) * count * premium).sum())
        if amount > 0.0:
            out[year] = amount
    return out


__all__ = [
    "ACQUISITION_MONTHS",
    "ACQUISITION_MONTHS_BEFORE_2018",
    "ACQUISITION_SHARES",
    "ACQUISITION_SHARES_BEFORE_2018",
    "acquisition_expense_by_year",
]
