"""
amw.assets.statutory
====================
**Investment expenses and the interest maintenance reserve: what turns income as it accrues into statutory investment income.**

Inputs : `InvestmentExpenses`, annual rates by asset class; `ImrEntry`, how much of a gain or loss goes to the IMR; and the
         gains and losses of the month loop.
Calc   : - *expenses*, paid in cash each month on the book value a month earlier::

               expense[t] = rate(class) / 12 x book_value[t-1]

         - *the IMR*: statutory accounting does not take the gain or loss that interest rates cause on a sale into income at once.
           It is held in the IMR and released in equal amounts over the months from the sale to the last payment the asset sold
           would have made (the seriatim method). Every sale of the projection counts as one caused by interest rates: assets are
           sold performing, and credit losses come through defaults. A gain makes the IMR positive and a loss negative. All of it goes in
           before tax, what is left after tax in a run with income tax, and, from 2028, none of a loss on a sale made for
           cash (SSAP No. 7 as revised).
Outputs: expenses, amounts released and the IMR balance, by row and month. With them::

             statutory net investment income = investment_income - investment_expense + imr_amortization

How much of a negative IMR counts in surplus depends on the surplus: `amw.runner.admitted_assets` (`ImrLimits`). The default expense
rates are illustrative. Set a company's own from its expense study.

Upstream  : `engine.sales` (gains and losses), `engine.holdings` and `purchases` (book values).
Downstream: `engine.month_loop`, which pays the expenses; `amw.runner.alm` (statutory earnings, Step S3).
Back-trace: `docs/formula-map.md` Steps A5 and A10; NAIC Annual Statement Instructions (IMR); New York Regulation 126.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from amw.core import MONTHS_PER_YEAR
from amw.core.limits import Number, check_number

#: Round illustrative expense rates, a year on book value: public bonds 10 basis points, agency
#: MBS and CMOs 12, CMBS and ABS 15, CLOs 20, commercial mortgage loans 30 (origination and
#: servicing), cash 5.
INVESTMENT_EXPENSE_RATES = {
    "bond": 0.0010, "mbs": 0.0012, "cmo": 0.0012, "cmbs": 0.0015, "abs": 0.0015, "clo": 0.0020, "mortgage_loan": 0.0030, "cash": 0.0005,
}


@dataclass(frozen=True)
class InvestmentExpenses:
    """Annual investment expense rates by asset class, charged on book value.

    `rates` maps an asset class (`bond`, `mbs`, `cmo`, `cmbs`, `abs`, `clo`,
    `mortgage_loan`, `cash`) to an annual rate on book value; a class left out
    is charged nothing. The default is `INVESTMENT_EXPENSE_RATES`.
    Purchase-template rows are charged at their class's rate.
    """

    rates: Mapping[str, float] = field(default_factory=INVESTMENT_EXPENSE_RATES.copy)

    def __post_init__(self) -> None:
        check_number("rates", self.rates, Number(0.0, 0.025, "a rate a year on book value as a fraction, such as 0.001 for 0.1%"))
        rates = {str(asset_class).lower(): float(rate) for asset_class, rate in self.rates.items()}
        unknown = sorted(set(rates) - set(INVESTMENT_EXPENSE_RATES))
        if unknown:
            raise ValueError(f"`rates` has {unknown}, which is not an asset class. They are {list(INVESTMENT_EXPENSE_RATES)}.")
        object.__setattr__(self, "rates", rates)

    def rate(self, asset_class: str) -> float:
        return float(self.rates.get(str(asset_class).lower(), 0.0))

    def monthly_rates(self, asset_classes) -> np.ndarray:
        """Monthly rate for each entry of `asset_classes`."""
        return np.array([self.rate(c) for c in asset_classes], dtype=float) / MONTHS_PER_YEAR

    @classmethod
    def none(cls) -> "InvestmentExpenses":
        """No investment expenses."""
        return cls(rates={})


@dataclass(frozen=True)
class ImrEntry:
    """How much of the gain or loss on a sale goes into the IMR.

    `tax_rate` comes out first: the IMR is held net of tax, at the marginal rate (SSAP 7,
    adopted 2026, paragraph 11). From month `losses_to_income_from` on, a loss goes to
    income at once and only gains are deferred (paragraphs 11 to 13): every sale here is
    made to raise cash that is paid out, so its loss is a known liquidity sale loss.
    `None`: losses are always deferred."""

    tax_rate: float = 0.0
    losses_to_income_from: Optional[int] = None

    def loss_in_income(self, gain: np.ndarray, month: int) -> np.ndarray:
        """The part of each gain or loss at `month` taken straight to income, before tax."""
        if self.losses_to_income_from is None or month < self.losses_to_income_from:
            return np.zeros_like(gain)
        return np.minimum(gain, 0.0)

    def deferred(self, gain: np.ndarray, month: int) -> np.ndarray:
        """What goes into the IMR of each gain or loss at `month`."""
        # FORMULA-MAP: Step T9 — into the IMR: (gain - loss taken to income) x (1 - tax rate).
        return (gain - self.loss_in_income(gain, month)) * (1.0 - self.tax_rate)


def schedule_release(release_diff: np.ndarray, row: int, month: int, amount: float, months: int) -> None:
    """Record `amount` to be released in equal parts over months
    `month + 1 .. month + months`, as a difference array (cumulate it along
    the months axis to get the monthly release)."""
    n = release_diff.shape[1]
    months = max(int(round(months)), 1)
    first = month + 1
    if first >= n or amount == 0.0:
        return
    per_month = amount / months
    release_diff[row, first] += per_month
    if first + months < n:
        release_diff[row, first + months] -= per_month


def imr_columns(deferred: np.ndarray, release_diff: np.ndarray):
    """IMR release and balance per row and month from the gains deferred
    (`deferred`, rows x months) and the release schedule's difference array."""
    amortization = np.cumsum(release_diff, axis=1)
    balance = np.cumsum(deferred, axis=1) - np.cumsum(amortization, axis=1)
    return amortization, balance


__all__ = ["ImrEntry", "InvestmentExpenses", "imr_columns", "schedule_release"]
