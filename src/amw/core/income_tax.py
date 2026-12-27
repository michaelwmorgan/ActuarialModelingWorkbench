"""
amw.core.income_tax
===================
**Step T5: a block's federal income tax return, built up month by month.**

Inputs : `IncomeTax`, the rules (the rate, and how losses may be used); each month's ordinary taxable income and net capital
         gain, and the tax year it falls in.
Calc   : add up the year to date and work out the year's tax as if the year ended now. The month's tax is the change since
         the month before, so a year's months add up to its annual return. A capital loss counts only against capital gains:
         the year's own, then those taxed in the three years before (a refund), then those of the five years after (Internal
         Revenue Code Sections 1211 and 1212). An operating loss lowers the tax the rest of the company pays at once or, for
         a block that is a company on its own, is carried forward without limit and offsets up to 80% of a later year's
         income (Section 172; a life insurer has no carryback).
Outputs: the tax of each month, the lines of each year's return, and the losses not yet used.

Upstream  : `amw.projection.engine.tax_items` and `amw.runner.income_tax` (Steps T1-T3, income before assets) and
            `amw.assets.engine.income_tax` (Step T4, the income of the assets).
Downstream: the asset projection, which pays the tax a month later (Step T6); `amw.runner.income_tax` (Steps T7 and T8, deferred
            tax and the balance sheet after tax); `amw.audit.statements`.
Back-trace: `docs/formula-map.md` Step T5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .limits import AMOUNT, SHARE, TAX_RATE, check_limits, check_number

#: Years a net capital loss is carried back, then forward (Section 1212(a)(1)).
CAPITAL_LOSS_YEARS_BACK = 3
CAPITAL_LOSS_YEARS_FORWARD = 5
#: The share of a year's income that operating losses carried into it may offset (Section 172(a)(2)).
OPERATING_LOSS_SHARE = 0.80


@dataclass(frozen=True)
class IncomeTax:
    """The federal income tax on a block of business and the assets behind it.

    Parameters
    ----------
    rate
        The corporate rate (Section 11).
    stand_alone
        False: the block is part of a larger company, so an operating loss lowers the
        company's other tax at once. True: the block is a company on its own, and its
        operating losses are carried forward (`OPERATING_LOSS_SHARE`).
    capital_losses_at_once
        True when the rest of the company always has capital gains to use the block's
        capital losses against. False (default): only the block's own gains.
    capital_default_classes
        The asset classes whose losses on default are capital losses: securities issued
        by a corporation (Section 165(g)). Losses on the others (mortgage loans, and
        securities issued by a trust) are ordinary bad debts (Section 166).
    exempt_interest_excluded
        The share of interest on a tax-exempt bond (`tax_exempt` in the asset inventory)
        left out of income: the company's share, 70% (Sections 807(b)(1)(B) and 812).
    opening_acquisition_expense
        The acquisition expenses capitalized in each past tax year, `{year: amount}`,
        from which the deductions still to come are worked out (Step T2). `None`: the
        projection's estimate from the premiums its in-force policies have paid.
    """

    rate: float = 0.21
    stand_alone: bool = False
    capital_losses_at_once: bool = False
    capital_default_classes: Tuple[str, ...] = ("bond", "clo")
    exempt_interest_excluded: float = 0.70
    opening_acquisition_expense: Optional[Mapping[int, float]] = None

    def __post_init__(self) -> None:
        check_limits(self, {"rate": TAX_RATE, "exempt_interest_excluded": SHARE})
        if self.opening_acquisition_expense is not None:
            check_number("opening_acquisition_expense", self.opening_acquisition_expense, AMOUNT)
            years = {int(year): float(amount) for year, amount in self.opening_acquisition_expense.items()}      # a file has the years as text
            object.__setattr__(self, "opening_acquisition_expense", years)


@dataclass(frozen=True)
class TaxFeed:
    """What an asset projection needs to pay a block's tax: the rules and, by asset month,
    the tax year and the block's ordinary taxable income from everything but the assets
    (Step T3; month 0 is the opening position and has none)."""

    rules: IncomeTax
    tax_year: np.ndarray
    other_income: np.ndarray


@dataclass(frozen=True)
class _YearEnd:
    """The year's return if the year ended now, and what it would carry into the next."""

    capital_losses_used: float           # losses of earlier years, against this year's gains
    capital_losses_carried_back: float   # this year's loss, against gains taxed in the three years before
    operating_losses_used: float
    taxable_income: float                # what the tax is charged on: negative for a refund
    operating_loss: float
    capital_losses: Dict[int, float] = field(default_factory=dict)    # by year of the loss
    gains_taxed: Dict[int, float] = field(default_factory=dict)       # by year, still open to a carryback


class TaxReturn:
    """A block's return under `rules`, month by month and year by year (Step T5)."""

    def __init__(self, rules: IncomeTax) -> None:
        self.rules = rules
        self._year: Optional[int] = None
        self._ordinary = self._capital = self._charged = 0.0
        self._start = _YearEnd(0.0, 0.0, 0.0, 0.0, 0.0)      # what the year before left
        self._now = self._start
        self._closed: List[Dict[str, float]] = []

    def month(self, tax_year: int, ordinary: float, capital: float) -> float:
        """Add a month's ordinary income and net capital gain; returns the month's tax."""
        if self._year is not None and tax_year != self._year:
            self._closed.append(self._row())
            self._start = self._now
            self._ordinary = self._capital = self._charged = 0.0
        self._year = int(tax_year)
        self._ordinary += float(ordinary)
        self._capital += float(capital)
        self._now = self._year_end()
        # FORMULA-MAP: Step T5 — the month's tax = rate x taxable income of the year to date, less the tax charged so far this year.
        charged = self.rules.rate * self._now.taxable_income
        tax, self._charged = charged - self._charged, charged
        return tax

    def _year_end(self) -> _YearEnd:
        """The return on the year to date, with the losses the years before left."""
        rules, year = self.rules, self._year
        losses = {y: x for y, x in self._start.capital_losses.items() if year - y <= CAPITAL_LOSS_YEARS_FORWARD}
        gains = {y: x for y, x in self._start.gains_taxed.items() if year - y <= CAPITAL_LOSS_YEARS_BACK}
        counted, used, back = self._capital, 0.0, 0.0
        if not rules.capital_losses_at_once:
            # FORMULA-MAP: Step T5 — capital losses only against gains: carried forward 5 years, back 3, the earliest year first.
            if counted >= 0.0:
                for y in sorted(losses):
                    taken = min(losses[y], counted)
                    losses[y] -= taken
                    counted -= taken
                    used += taken
            else:
                left, counted = -counted, 0.0
                for y in sorted(gains):
                    taken = min(gains[y], left)
                    gains[y] -= taken
                    left -= taken
                    back += taken
                losses[year] = left
        income = self._ordinary + counted
        operating_loss, loss_used = self._start.operating_loss, 0.0
        if rules.stand_alone:
            # FORMULA-MAP: Step T5 — a company on its own carries operating losses forward, against at most 80% of a year's income.
            loss_used = min(operating_loss, OPERATING_LOSS_SHARE * max(income, 0.0))
            operating_loss += max(-income, 0.0) - loss_used
            income = max(income, 0.0) - loss_used
        if not rules.capital_losses_at_once and counted > 0.0:
            gains[year] = min(counted, income) if rules.stand_alone else counted
        return _YearEnd(used, back, loss_used, income - back, operating_loss, losses, gains)

    @property
    def unused_capital_losses(self) -> float:
        """Capital losses carried forward, the year to date's included."""
        return float(sum(self._now.capital_losses.values()))

    @property
    def unused_operating_losses(self) -> float:
        """Operating losses carried forward by a company on its own, the year to date's included."""
        return float(self._now.operating_loss)

    @property
    def operating_losses_used(self) -> float:
        """Operating losses of earlier years used so far this year."""
        return float(self._now.operating_losses_used)

    def _row(self) -> Dict[str, float]:
        end = self._now
        return {
            "tax_year": self._year, "ordinary_income": self._ordinary, "capital_gains": self._capital,
            "capital_losses_used": end.capital_losses_used,
            "capital_losses_carried_back": end.capital_losses_carried_back,
            "operating_losses_used": end.operating_losses_used, "taxable_income": end.taxable_income,
            "current_tax": self._charged, "unused_capital_losses": self.unused_capital_losses,
            "unused_operating_losses": self.unused_operating_losses,
        }

    def years(self) -> List[Dict[str, float]]:
        """The lines of each year's return so far, the last one on the year to date."""
        return self._closed + ([] if self._year is None else [self._row()])


__all__ = [
    "CAPITAL_LOSS_YEARS_BACK",
    "CAPITAL_LOSS_YEARS_FORWARD",
    "OPERATING_LOSS_SHARE",
    "IncomeTax",
    "TaxFeed",
    "TaxReturn",
]
