"""
amw.projection
==============
**The liability projection: policies month by month, with their cash flows, reserves and what tax and capital are worked out on.**

Inputs : a table of model points and a `Basis`; the product each policy is (`ltc`, `ci`, `whole_life`, `myga`, `prt`).
Calc   : `ProjectionEngine` carries the expected number of lives in each state forward and works out what they pay and are paid
         (`engine`). Reserves come with it: long-term care and critical illness (`reserves`), life insurance and annuities by the
         Standard Valuation Law (`statutory`), pensions (`engine.payout_reserves`).
Outputs: `ProjectionResult`, one row for each model point and month. `explain_projection` shows one policy's month step by step.

Upstream  : `amw.core`. Every assumption comes through the basis, so nothing here reads an assumption file.
Downstream: `amw.runner`, `amw.reporting`, `amw.audit.ltc`.
Back-trace: `docs/methods.md` (a walk through the calculation); `docs/formula-map.md` Steps 0-9 and P1-P9; to add a product see
            `docs/methods.md`.
"""

from __future__ import annotations

from .engine import Product, ProjectionEngine, ProjectionProgress, get_product
from .explain import ProjectionExplanation, explain_projection, explain_projection_report
from .engine.payout_census import youngest_annuitant_ages
from .engine.tax_items import ACQUISITION_MONTHS, ACQUISITION_MONTHS_BEFORE_2018, acquisition_expense_by_year
from .products import CIProduct, LTCProduct, MygaProduct, PrtProduct, WholeLifeProduct, register_products
from .reserves import (
    GrossPremiumReserve,
    NoReserve,
    PreliminaryTermReserve,
    RESERVE_METHOD_REGISTRY,
    ReserveInputs,
    ReserveMethod,
    ReserveResult,
    compute_reserves,
    disabled_life_reserve,
    future_incurred_benefit_pv,
    get_reserve_method,
    register_reserve_method,
)

__all__ = [
    "Product",
    "ProjectionEngine",
    "ProjectionProgress",
    "get_product",
    "ProjectionExplanation",
    "explain_projection",
    "explain_projection_report",
    "LTCProduct",
    "CIProduct",
    "WholeLifeProduct",
    "MygaProduct",
    "PrtProduct",
    "register_products",
    # income tax
    "ACQUISITION_MONTHS",
    "ACQUISITION_MONTHS_BEFORE_2018",
    "acquisition_expense_by_year",
    # payout annuities
    "youngest_annuitant_ages",
    # reserves
    "ReserveInputs",
    "ReserveResult",
    "ReserveMethod",
    "PreliminaryTermReserve",
    "GrossPremiumReserve",
    "NoReserve",
    "RESERVE_METHOD_REGISTRY",
    "register_reserve_method",
    "get_reserve_method",
    "compute_reserves",
    "disabled_life_reserve",
    "future_incurred_benefit_pv",
]
