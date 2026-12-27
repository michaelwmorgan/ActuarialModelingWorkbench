"""
amw.assets.engine
=================
**`AssetProjectionEngine`: a portfolio month by month, under a scenario and a reinvestment strategy. One module for each group of steps.**

Inputs : an inventory, an economic scenario, a strategy, and what the engine is set up with (prepayments, expenses, cash needs).
Calc   : in the order a projection runs them:

           holdings.py     Steps A1-A5   the opening holdings: cash flows to maturity, book yield and value, market value and
                                         defaults, before the month loop; then each month's flows on what is still held
           purchases.py    Steps A6, A8  what is bought: a cohort for each month under its template, bought at par
           month_loop.py   Step A7       the cash account, and the walk through Steps A5-A9 month by month
           income_tax.py   Steps T4, T6  what the tax return takes from the assets, and paying the tax
           sales.py        Steps A9-A10  sales at market value when cash is short, and the IMR their gains and losses go to
           frame.py        Step A11      the result: one row for each asset and month
           runner.py                     runs the steps in order, for one scenario or many
Outputs: `AssetResult`.

What is worked out before the loop does not depend on what is decided in it: a sale or default makes a position smaller but
does not change the shape of its cash flows. Reinvestment has to go month by month, because this month's purchases earn next
month's income. Month `t` holds the flows during it and the balances at its end; month 0 is the opening position.

These hold in every run, and the tests check them: the change in cash is the sum of every row's `net_asset_cashflow`; the change
in book value is income less receipts less write-offs plus purchases less what was sold; the IMR is what went in less what came out.

Upstream  : `bonds`, `pools`, `economics`, `strategy`, `statutory`.
Downstream: `amw.runner` (`project_alm`, the Bermuda best estimate), `amw.audit.bonds`.
Back-trace: `docs/formula-map.md` Steps A1-A11; `tests/test_asset_engine.py`, `test_asset_classes.py`, `test_asset_reinvestment.py`.
"""

from __future__ import annotations

from .base import CASH_ROW_ID, PURCHASE_ROW_PREFIX
from .runner import AssetProjectionEngine

__all__ = [
    "AssetProjectionEngine",
    "CASH_ROW_ID",
    "PURCHASE_ROW_PREFIX",
]
