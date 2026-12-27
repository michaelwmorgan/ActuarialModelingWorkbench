"""
amw.assets.engine.income_tax
============================
**Steps T4 and T6 — what the tax return takes from the assets, and paying the tax.**

Inputs : the holdings' and purchases' flows each month (Steps A5-A9) and the cash
         account; the block's other taxable income and the tax rules (`TaxFeed`, Step T3);
         each holding's `tax_exempt` flag and `tax_basis`.
Calc   : Step T4, each month:

           taxable investment income = interest as accrued on book value (30% of it on a
             tax-exempt bond) less investment expenses and ordinary default losses
           net capital gain = gains and losses on sales, in the month of sale rather than
             as the IMR releases them, less capital default losses

         A holding whose tax basis differs from its book value is also taxed on the
         difference, as it is repaid, sold or written off. Step T5 turns the month into
         tax. Step T6 pays it from the cash account a month later: gains on the month's
         own sales are known only after the cash is settled. Until then it is owed.
Outputs: the tax paid each month, in the cash account; the lines of the return by month
         and year on the asset result (`AssetResult.income_tax`, `tax_years`).

Upstream  : `month_loop`, `holdings` and `purchases` (the month's flows), `amw.core.income_tax` (the return, Step T5);
            `amw.runner.income_tax` (the block's other income, Step T3).
Downstream: `month_loop` (the cash account pays the tax), `amw.runner.alm` (net income, Step T8).
Back-trace: `docs/formula-map.md` Steps T4 and T6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict

import numpy as np
import pandas as pd

from amw.core import TaxFeed, TaxReturn

from .holdings import _HoldingRows
from .purchases import _TemplateRows

if TYPE_CHECKING:
    from .month_loop import _CashAccount

#: the lines kept by month
_LINES = (
    "taxable_investment_income", "ordinary_default_loss", "ordinary_income", "capital_gains", "current_tax",
    "unused_capital_losses", "unused_operating_losses", "operating_losses_used", "basis_difference",
)


@dataclass
class _TaxAccount:
    """The block's tax as the month loop works it out.

    `taxed_*` is the share of each row's interest that is taxed, `capital_*` 1 where a
    default is a capital loss. `difference` is each holding's opening book value less its
    tax basis, and `lines[name][t]` what happened during month `t` (balances: at its end)."""

    feed: TaxFeed
    tax_return: TaxReturn
    taxed_holdings: np.ndarray
    taxed_purchases: np.ndarray
    capital_holdings: np.ndarray
    capital_purchases: np.ndarray
    difference: np.ndarray
    lines: Dict[str, np.ndarray]

    def by_month(self) -> pd.DataFrame:
        n = len(self.feed.tax_year)
        return pd.DataFrame({"month": np.arange(n), "tax_year": self.feed.tax_year, **self.lines})


def _start_tax_account(feed: TaxFeed, holdings: _HoldingRows, purchases: _TemplateRows, n: int) -> _TaxAccount:
    """The tax account at month 0: nothing owed yet."""
    rules, rows = feed.rules, holdings.rows
    capital = {str(c).lower() for c in rules.capital_default_classes}
    exempt = rows["tax_exempt"].to_numpy(dtype=float) if holdings.count else np.zeros(0)
    basis = pd.to_numeric(rows["tax_basis"], errors="coerce").to_numpy(dtype=float) if holdings.count else np.zeros(0)
    book = holdings.grids.book[:, 0]
    account = _TaxAccount(
        feed=feed,
        tax_return=TaxReturn(rules),
        taxed_holdings=1.0 - rules.exempt_interest_excluded * exempt,
        taxed_purchases=np.array([1.0 - rules.exempt_interest_excluded * tpl.tax_exempt for tpl in purchases.templates]),
        capital_holdings=rows["asset_class"].isin(capital).to_numpy(dtype=float) if holdings.count else np.zeros(0),
        capital_purchases=np.array([float(tpl.asset_class in capital) for tpl in purchases.templates]),
        difference=np.where(np.isnan(basis), 0.0, book - np.nan_to_num(basis)),
        lines={name: np.zeros(n) for name in _LINES},
    )
    account.lines["basis_difference"][0] = float(account.difference.sum())
    return account


def _difference_taken(tax: _TaxAccount, h: _HoldingRows, t: int) -> Dict[str, np.ndarray]:
    """Each holding's book value over its tax basis taken into the return in month `t`, by
    how the holding ran off: written off, repaid or sold. `left` is what remains."""
    g = h.grids
    opening = np.where(g.balance[:, 0] > 0.0, g.balance[:, 0], 1.0)
    before, after = h.held_path[:, t - 1], h.held
    was, now = g.balance[:, t - 1] / opening, g.balance[:, t] / opening
    # FORMULA-MAP: Step T4 — (book - tax basis) x the share of opening par written off, repaid or sold in the month.
    return {
        "default": tax.difference * was * (g.surv[:, t - 1] - g.surv[:, t]) * before,
        "repaid": tax.difference * (was - now) * g.surv[:, t] * before,
        "sold": tax.difference * now * g.surv[:, t] * (before - after),
        "left": tax.difference * now * g.surv[:, t] * after,
    }


def _assess_tax(tax: _TaxAccount, holdings: _HoldingRows, purchases: _TemplateRows, cash: _CashAccount, t: int) -> None:
    """Steps T4-T6 for month `t`, once its sales are made: the month's tax, to be paid
    from the cash account in month `t + 1`."""
    h, p = holdings.flows, purchases.flows
    # FORMULA-MAP: Step T4 — taxable investment income = interest accrued (30% if tax-exempt) - expenses; gains taxed when sold.
    interest = (float((h["income"][:, t] * tax.taxed_holdings).sum())
                + float((p["income"][:, t] * tax.taxed_purchases).sum()) + cash.income[t])
    expenses = float(h["expense"][:, t].sum() + p["expense"][:, t].sum()) + cash.expense[t]
    gains = float(h["realized_gl"][:, t].sum() + p["realized_gl"][:, t].sum())
    lost, lost_purchases = h["default_loss"][:, t], p["default_loss"][:, t]
    if tax.difference.any():
        taken = _difference_taken(tax, holdings, t)
        lost = lost - taken["default"]                       # a lower basis is a smaller loss
        interest += float(taken["repaid"].sum())
        gains += float(taken["sold"].sum())
        tax.lines["basis_difference"][t] = float(taken["left"].sum())
    # FORMULA-MAP: Step T4 — default losses: capital on corporate securities, ordinary on loans and trust securities.
    capital_loss = float((lost * tax.capital_holdings).sum() + (lost_purchases * tax.capital_purchases).sum())
    ordinary_loss = float(lost.sum() + lost_purchases.sum()) - capital_loss
    ordinary = float(tax.feed.other_income[t]) + interest - expenses - ordinary_loss
    capital = gains - capital_loss

    current = tax.tax_return.month(int(tax.feed.tax_year[t]), ordinary, capital)
    if t + 1 < len(cash.tax_paid):
        # FORMULA-MAP: Step T6 — each month's tax is paid from the cash account the month after.
        cash.tax_paid[t + 1] = current
    for name, value in (
        ("taxable_investment_income", interest - expenses), ("ordinary_default_loss", ordinary_loss),
        ("ordinary_income", ordinary), ("capital_gains", capital), ("current_tax", current),
        ("unused_capital_losses", tax.tax_return.unused_capital_losses),
        ("unused_operating_losses", tax.tax_return.unused_operating_losses),
        ("operating_losses_used", tax.tax_return.operating_losses_used),
    ):
        tax.lines[name][t] = value
