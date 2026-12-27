"""
amw.projection.engine.rbc_items
===============================
**Step R2 — what the risk-based capital formula charges on, contract by contract.**

Inputs : the reserve each life insurance or annuity contract holds (Steps 6d-6i and P7);
         the lives in force and face amounts; surrender charges and market value
         adjustments (Step 1e).
Calc   : a life policy's net amount at risk is its face amount in force less its reserve.
         An annuity's reserve goes into one of three interest rate risk classes, by what
         stops its owner surrendering when rates rise: low where the contract cannot be
         surrendered or pays a market value adjusted amount, medium where it pays book value
         less a charge of 5% or more, high where the charge is smaller or there is none
         (life RBC instructions, LR027). Life insurance reserves are low.
Outputs: `net_amount_at_risk` and the reserve in each class, on a basis with
         `rbc_exposures` only. The reserve is the contract's own (Annual Statement Exhibit
         5): deficiency reserves and benefits already due are not in it. For the run as a
         whole, the premium of the 12 months before the valuation date.

A contract moves between the classes as it ages: a market value adjustment ends with the
guarantee, charges fall, and in the month after a guarantee ends neither applies.

Upstream  : `life` and `payout` (the reserve and lives in force); `guarantee_periods` and
            `rate_sensitive` (surrender charges and adjustments).
Downstream: `amw.runner.rbc` (Steps R3-R7) charges on them.
Back-trace: `docs/formula-map.md` Step R2.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, RbcItem, months_in_force

from .active import _col
from .base import Product
from .guarantee_periods import _guarantee_periods, _surrender_charge_grid
from .rate_sensitive import _adjustment_years_left

#: The lines of business the formula tells apart (`Product.rbc_class`).
RBC_CLASSES = ("life", "deferred_annuity", "payout_annuity", "long_term_care", "specified_disease")
#: A surrender charge of at least this share of the account value puts a contract in the
#: medium class (LR027 line 7).
MEDIUM_RISK_CHARGE = 0.05


def rbc_class(product: Product) -> str:
    """The product's line of business in the RBC formula."""
    if product.rbc_class not in RBC_CLASSES:
        raise ValueError(f"Product {product.name!r}: rbc_class must be one of {list(RBC_CLASSES)}, got {product.rbc_class!r}.")
    return product.rbc_class


def _rbc_columns(model_points: pd.DataFrame, product: Product, reserve: np.ndarray, lives: Optional[np.ndarray] = None,
                 grid: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """The exposure columns of a life or annuity contract from its `reserve`, (policies x months); `lives`
    in force are needed for life insurance and `grid` for a contract that can be surrendered."""
    kind, columns = rbc_class(product), {RbcItem.LOW_RISK: reserve}
    if kind == "life":
        # FORMULA-MAP: Step R2 — net amount at risk = face amount x lives in force - reserve.
        columns[RbcItem.AMOUNT_AT_RISK] = _col(model_points, "face_amount", 0.0)[:, None] * lives - reserve
    elif kind == "deferred_annuity":
        completed = np.asarray(grid["completed_policy_years"])
        periods = _guarantee_periods(model_points, product.policy_terms, int(completed.max(initial=0)) + 1)
        # FORMULA-MAP: Step R2 — low while a market value adjustment applies; else medium with a charge of 5% or more, high with less.
        adjusted = _adjustment_years_left(model_points, product.policy_terms, periods, grid) > 0.0
        charged = _surrender_charge_grid(periods, grid) >= MEDIUM_RISK_CHARGE
        columns = {RbcItem.LOW_RISK: np.where(adjusted, reserve, 0.0),
                   RbcItem.MEDIUM_RISK: np.where(~adjusted & charged, reserve, 0.0),
                   RbcItem.HIGH_RISK: np.where(~adjusted & ~charged, reserve, 0.0)}
    return {item.value: values for item, values in columns.items()}


def premium_in_prior_year(model_points: pd.DataFrame) -> float:
    """The premiums the policies in force paid in the 12 months before the valuation date,
    which business risk is charged on there (Step R4).

    An estimate from the policies on the file, each paying its `annual_premium` month by
    month since issue (for `premium_paying_years`) or its `single_premium` at issue. It is
    low by what policies that have since ended paid; `RbcRules(prior_year_premium=...)` takes
    the Annual Statement's figure instead."""
    months = months_in_force(model_points)
    paying = np.minimum(months, MONTHS_PER_YEAR * _col(model_points, "premium_paying_years", np.inf))
    # FORMULA-MAP: Step R2 — last year's premium = annual premium x premium paying months in it / 12 + single premiums of contracts sold in it.
    paid = np.maximum(paying - np.maximum(months - MONTHS_PER_YEAR, 0), 0.0) / MONTHS_PER_YEAR
    sold = (months > 0) & (months <= MONTHS_PER_YEAR)
    premium = _col(model_points, "annual_premium", 0.0) * paid + _col(model_points, "single_premium", 0.0) * sold
    return float((_col(model_points, "count", 1.0) * premium).sum())


__all__ = ["MEDIUM_RISK_CHARGE", "RBC_CLASSES", "premium_in_prior_year", "rbc_class"]
