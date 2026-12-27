"""
amw.projection.engine
=====================
**The projection engine: a table of model points walked forward month by month on a `Basis`.**

Inputs : a table of model points, a `Basis`, and how many months to report (without a number, to the last maturity).
Calc   : it carries the expected number of lives in each state forward; it does not simulate any one policy. Each module
         is one step, or one family of products:

    runner              loads the model points, cuts them into batches, picks the product's steps
    morbidity           long-term care and critical illness: Steps 0-6 for one batch
      morbidity_streams   Steps 1-5 in order on one basis
      active              Steps 1-2: decrement rates; active lives, claims incurred, maturities
      claims              Step 3: benefits on claims, claims open at the valuation date
      recovery            Step 4: lives who recover and may claim again
      cashflows           Step 5: premium, expenses, net cash flow (all products but payouts)
      reserving           Step 6: active-life and claim reserves
    life                life insurance and deferred annuities: Steps 1c-1f, 2b-2d, 5b, 6d-6j
      guarantee_periods   Step 1e: guarantee periods, renewals, surrender charges
      rate_sensitive      Steps 1c and 1f: credited rates, dynamic lapse, market value adjustment
      policy_values       Steps 2b-2d: account values, withdrawals, benefits on each exit
    payout              pension risk transfer: Steps P1-P9
      payout_census       Steps P1-P3: members, retirement ages, pension amounts
      payout_streams      Steps P4-P6 and P9: lives in each state, payments, expenses
      payout_reserves     Steps P7-P8: the present value of what is guaranteed
    tax_items           Steps T1-T2: tax reserves and capitalized acquisition expense
    rbc_items           Step R2: what risk-based capital is charged on
    terms               what a product's configuration may say (exit benefits, crediting, lapse)
    base                the containers the steps hand each other
    frame               Step 9: the result table
Outputs: `ProjectionResult`, one row for each model point and month.

Upstream  : `amw.core` only. Every assumption comes through the basis's rate provider, so
            the engine does not know where a rate came from.
Downstream: `amw.runner` (scenarios, ALM, capital), `amw.reporting`, `amw.audit`.
Back-trace: `docs/formula-map.md` Steps 0-9, P1-P9, T1-T2 and R2.
"""

from __future__ import annotations

from .base import Product
from .runner import ProjectionEngine, ProjectionProgress, get_product

__all__ = ["Product", "ProjectionEngine", "ProjectionProgress", "get_product"]
