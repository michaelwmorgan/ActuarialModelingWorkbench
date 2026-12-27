"""
amw.assets.result
=================
**`AssetResult`: what the asset projection gives, one row for each asset and month.**

Inputs : the rows of the month loop and, in a run with income tax, the lines of the tax return.
Calc   : amounts are dollars of the whole position, so any total is a sum of rows (`total_by_month`). There are three kinds of
         row, by `asset_id`: a holding of the opening inventory under its own; what each purchase template bought,
         `purchase_<template>`; and the one cash account, `cash`.
Outputs: the table; the names of its columns in `AssetFlow` (income, coupons, principal, purchases, sales, defaults) and
         `AssetBalance` (book value, market value, par, cash, IMR), so that every package means the same by each.

Upstream  : `engine.frame`, which fills it.
Downstream: `amw.runner` (the asset side of an asset-liability run), `rbc` and `bscr` (charges), `amw.audit.bonds`.
Back-trace: `docs/data-dictionary.md` (every column); `docs/formula-map.md` Step A11.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

ASSET_INDEX_COLUMNS = ("asset_id", "month")


class AssetFlow(str, Enum):
    """Flow columns: dollars moving during the month ending at `month`."""

    INVESTMENT_INCOME = "investment_income"    # + accrual-basis income: book x purchase yield (+ cash interest)
    COUPON = "coupon"                          # + coupon cash received
    PRINCIPAL = "principal"                    # + scheduled principal: maturities, amortization, sinking funds, balloons
    PREPAYMENT = "prepayment"                  # + unscheduled principal at par: mortgage prepayments, bonds called
    PREPAYMENT_PREMIUM = "prepayment_premium"  # + call premium over par, or yield maintenance on a prepaid loan
    RECOVERY = "recovery"                      # + recovered par on defaulted holdings
    DEFAULT_LOSS = "default_loss"              # - book written off on defaults, net of recovery
    PURCHASE = "purchase"                      # cash spent buying assets (reported positive)
    SALE_PROCEEDS = "sale_proceeds"            # + market value received on sales
    REALIZED_GAIN_LOSS = "realized_gain_loss"  # +/- market value minus book on the slice sold
    INVESTMENT_EXPENSE = "investment_expense"  # - cost of managing the assets: rate x book value (paid in cash)
    IMR_AMORTIZATION = "imr_amortization"      # +/- interest maintenance reserve released into income
    EXTERNAL_CASHFLOW = "external_cashflow"    # +/- the external feed (e.g. liability net cash flow)
    INCOME_TAX_PAID = "income_tax_paid"        # - income tax paid from the cash account (runs with income tax)
    REALIZED_LOSS_IN_INCOME = "realized_loss_in_income"  # - loss on a sale kept out of the IMR (SSAP 7 from 2028)
    NET_ASSET_CASHFLOW = "net_asset_cashflow"  # signed cash this row put into (+) / took from (-) the cash account


class AssetBalance(str, Enum):
    """Balance columns: end-of-month positions (month 0 is the opening position)."""

    BOOK_VALUE = "book_value"
    MARKET_VALUE = "market_value"
    PAR = "par_outstanding"
    CASH = "cash_balance"
    IMR = "imr_balance"                          # realized gains/losses deferred and not yet released


ASSET_FLOW_COLUMNS = tuple(c.value for c in AssetFlow)
ASSET_BALANCE_COLUMNS = tuple(b.value for b in AssetBalance)
ASSET_VALUE_COLUMNS = ASSET_FLOW_COLUMNS + ASSET_BALANCE_COLUMNS


@dataclass
class AssetResult:
    """Asset projection output for one economic scenario.

    Parameters
    ----------
    frame
        The results table: `asset_id` and `month` plus any subset of the
        standard value columns. Whole-portfolio dollars — rows sum cleanly.
    scenario
        Name of the economic scenario the run used.
    strategy
        Name of the reinvestment strategy the run used.
    meta
        Free-form run metadata (horizon, asset counts, runtime, ...).
    income_tax, tax_years
        In a run with income tax, the lines of the block's return by asset month (Steps
        T4 and T5), and by tax year. `None` otherwise.
    """

    frame: pd.DataFrame
    scenario: str = "base"
    strategy: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    income_tax: Optional[pd.DataFrame] = None
    tax_years: Optional[pd.DataFrame] = None

    def __post_init__(self) -> None:
        missing = [c for c in ASSET_INDEX_COLUMNS if c not in self.frame.columns]
        if missing:
            raise ValueError(f"AssetResult.frame missing index columns: {missing}")

    # ------------------------------------------------------------------
    @property
    def value_columns(self) -> List[str]:
        return [c for c in self.frame.columns if c in ASSET_VALUE_COLUMNS]

    def aggregate(
        self,
        by: Optional[Sequence[str]] = None,
        items: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Sum value columns over assets, grouped by `by` and `month`.

        `by` is a list of segment columns present in `frame` (e.g. `["rating"]`).
        With `by=None` this collapses to portfolio totals by month. Balances and
        flows both add across rows, so the same grouping works for either.
        """
        cols = list(items) if items else self.value_columns
        group_keys = (list(by) if by else []) + ["month"]
        missing = [k for k in group_keys if k not in self.frame.columns]
        if missing:
            raise KeyError(f"aggregate(): grouping columns not in frame: {missing}")
        return (
            self.frame.groupby(group_keys, observed=True)[cols]
            .sum()
            .reset_index()
            .sort_values(group_keys)
            .reset_index(drop=True)
        )

    def total_by_month(self, items: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Portfolio totals by month (shorthand for `aggregate(by=None)`)."""
        return self.aggregate(by=None, items=items)
