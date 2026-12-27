"""
amw.assets.engine.month_loop
============================
**Step A7, and the month-by-month walk through Steps A5-A9.**

Inputs : the holdings' and purchase templates' result rows (Steps A1-A4 done);
         the opening cash; the external feed; the reinvestment strategy.
Calc   : reinvestment makes this part sequential (this month's purchases
         earn next month's income), the same shape as the claim-to-active
         recovery walk in the liability engine. Each month, in order:

           A5  holdings: expenses, defaults, projected flows, accrual income;
           A6  purchase cohorts: the same;
           A7  the cash account: short-rate interest (or borrowing cost),
               every row's receipts, less expenses, plus the external feed;
           A8  cash above target buys at par, or
           A9  cash below target forces sales at market value;
           then, in a run with income tax, the month's tax (Steps T4-T6), which the
           cash account pays the month after, and each row's balances at the month end.

Outputs: every row's flows and balances, and the cash account, `_CashAccount`.

Upstream  : `holdings` and `purchases` (Steps A1-A4 done), `amw.assets.strategy`, `statutory`.
Downstream: `sales` and `purchases`, which it calls each month; `frame`, which turns the rows into the result.
Back-trace: `docs/formula-map.md` Steps A5-A9 and T6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from amw.core import MONTHS_PER_YEAR

from ..bonds import annual_effective_to_monthly
from ..economics import EconomicScenario
from ..schema import AssetClass
from ..statutory import ImrEntry, InvestmentExpenses
from ..strategy import ReinvestmentStrategy
from .base import _EPS
from .holdings import _holding_flows, _HoldingRows
from .income_tax import _assess_tax, _TaxAccount
from .purchases import _buy, _record_template_balances, _template_flows, _TemplateRows
from .sales import _sell

#: flows that arrive in the cash account
_RECEIPTS = ("coupon", "principal", "recovery", "prepayment", "premium")


@dataclass
class _CashAccount:
    """The cash account: `balance[t]` at the end of month `t`, the interest
    and expenses during it, the external feed into it and the income tax paid from
    it (Step T6; nil without income tax). `cash` is the running balance inside the
    month."""

    balance: np.ndarray
    income: np.ndarray
    expense: np.ndarray
    external: np.ndarray
    tax_paid: np.ndarray
    expense_rate: float   # monthly
    cash: float


def _start_cash_account(opening_cash: float, external: np.ndarray, expenses: InvestmentExpenses,
                        n: int) -> _CashAccount:
    """The cash account at month 0: opening cash plus month 0's feed."""
    cash = opening_cash + external[0]
    balance = np.zeros(n)
    balance[0] = cash
    return _CashAccount(
        balance=balance, income=np.zeros(n), expense=np.zeros(n), external=external, tax_paid=np.zeros(n),
        expense_rate=expenses.rate(AssetClass.CASH.value) / MONTHS_PER_YEAR, cash=cash,
    )


def _settle_cash(
    cash: _CashAccount, holdings: _HoldingRows, purchases: _TemplateRows, t: int,
    scenario: EconomicScenario, borrowing_spread: float,
) -> None:
    """Step A7: the cash account through month `t`, before buying or selling."""
    # FORMULA-MAP: Step A7 — cash[t] = cash[t-1] x (1 + i_m) + receipts - expenses + external[t] - income tax paid[t].
    annual = scenario.short_rate(t - 1) + (borrowing_spread if cash.cash < 0 else 0.0)
    cash.income[t] = cash.cash * annual_effective_to_monthly(np.array(annual))
    cash.expense[t] = max(cash.cash, 0.0) * cash.expense_rate
    receipts = sum(
        holdings.flows[name][:, t].sum() + purchases.flows[name][:, t].sum() for name in _RECEIPTS
    )
    expenses = holdings.flows["expense"][:, t].sum() + purchases.flows["expense"][:, t].sum() + cash.expense[t]
    cash.cash = cash.cash + cash.income[t] + receipts - expenses + cash.external[t] - cash.tax_paid[t]


def _walk_months(
    holdings: _HoldingRows, purchases: _TemplateRows, cash: _CashAccount,
    scenario: EconomicScenario, strategy: ReinvestmentStrategy, n: int, imr: ImrEntry,
    tax: Optional[_TaxAccount] = None,
) -> None:
    """Steps A5-A9 for months 1 .. n-1, in order, filling every row; and the month's
    income tax when there is a `tax` account."""
    for t in range(1, n):
        _holding_flows(holdings, t)                                              # A5
        _template_flows(purchases, t)                                            # A6
        _settle_cash(cash, holdings, purchases, t, scenario, strategy.borrowing_spread)   # A7
        surplus = cash.cash - strategy.target_cash
        if surplus > _EPS:
            _buy(purchases, surplus, t, scenario, n)                             # A8
            cash.cash -= surplus
        elif surplus < -_EPS:
            cash.cash += _sell(-surplus, t, holdings, purchases, scenario, strategy, imr)   # A9
        if tax is not None:
            _assess_tax(tax, holdings, purchases, cash, t)                       # T4-T6
        # balances at the end of month t
        holdings.held_path[:, t] = holdings.held
        _record_template_balances(purchases, t, scenario)
        cash.balance[t] = cash.cash
