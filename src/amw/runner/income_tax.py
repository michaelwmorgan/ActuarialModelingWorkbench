"""
amw.runner.income_tax
=====================
**Steps T3, T7 and T8 — a block's taxable income before its assets, its deferred tax, and its results after tax.**

Inputs : the liability's operating cash flow, statutory and tax reserves and capitalized
         acquisition expenses by month (Steps S2, T1 and T2); the rules (`IncomeTax`); the
         valuation date, which sets the tax years; the return the asset projection made up
         and paid (Steps T4-T6).
Calc   : Step T3: ordinary taxable income from everything but the assets, each month:

           operating cash flow - increase in the tax reserve
             + acquisition expense capitalized - acquisition expense deducted

         Step T7: the statutory balance sheet carries what past tax will be worth later. The
         differences between it and the tax return (reserves, acquisition expenses still to
         be deducted, book value over tax basis, operating losses carried forward) times the
         tax rate are the deferred tax. How much of it counts in surplus depends on what
         reverses within 3 years and within 1, worked out here (`amw.runner.admitted_assets`
         has the limits). Capital losses not yet used carry no deferred tax.
         Step T8: tax goes through net income, except the tax on gains and losses held in
         the IMR, which goes into the IMR with them; a change in deferred tax goes straight
         to surplus.
Outputs: the tax columns of `AlmResult.frame`, and `AlmResult.tax_returns`, one row per
         scenario and tax year.

**Identities**, month by month in every scenario (`tests/test_income_tax.py`):

    surplus[t+1] = surplus[t] + net_income[t] + change in admitted_deferred_tax
    current tax - change in deferred tax = 21% of pre-tax income, apart from
        tax-exempt interest and capital losses not used

Upstream  : `alm` (`liability_series`, the asset projection's return).
Downstream: `alm`, `admitted_assets`, and `bscr` (the tax on the economic balance sheet).
Back-trace: `docs/formula-map.md` Steps T3, T7 and T8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np
import pandas as pd

from amw.assets import AssetFlow, AssetResult
from amw.core import MONTHS_PER_YEAR, IncomeTax, ReserveItem, TaxFeed, TaxItem, run_details
from amw.projection import ACQUISITION_MONTHS, ACQUISITION_MONTHS_BEFORE_2018

DateLike = Union[str, pd.Timestamp]

#: SSAP 101 paragraph 11.b: (RBC ratio above, months of reversal counted, share of surplus).
DEFERRED_TAX_LIMITS = ((3.0, 36, 0.15), (2.0, 12, 0.10))
#: The deferred tax of each month (an asset, or a liability when negative), and what of it
#: reverses within the months of each limit.
DEFERRED_TAX = "deferred_tax_asset"
REVERSING_COLUMNS = ("deferred_tax_reversing_3_years", "deferred_tax_reversing_1_year")


def first_projected_month(valuation_date: DateLike) -> int:
    """The calendar month most of projection month 0 falls in, as `12 x year + month - 1`:
    January for a December 31 valuation."""
    middle = pd.Timestamp(valuation_date) + pd.Timedelta(days=15)
    return middle.year * MONTHS_PER_YEAR + middle.month - 1


# ---------------------------------------------------------------------------
# Step T2: deducting what was capitalized
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _AcquisitionExpense:
    """Acquisition expenses still to be deducted, by year capitalized (rows) and month.

    `to_date[v, t]` is what year `v` had capitalized before month `t`; it is deducted in
    equal parts over `months[v]` months, of which `start[v] .. end[v] - 1` fall after the
    year itself."""

    capitalized: np.ndarray    # (N + 1,), during each month
    to_date: np.ndarray        # (V, N + 1)
    months: np.ndarray         # (V, 1)
    start: np.ndarray          # (V, 1), projection month of the January after
    end: np.ndarray            # (V, 1)

    def deducted_within(self, months: float) -> np.ndarray:
        """At the start of each month, what of the balance is deducted in the next `months`."""
        t = np.arange(self.to_date.shape[1])[None, :]
        falling = np.clip(np.minimum(self.end, t + months) - np.maximum(self.start, t), 0, None)
        return (self.to_date / self.months * falling).sum(axis=0)

    @property
    def undeducted(self) -> np.ndarray:
        """The balance still to be deducted at the start of each month."""
        return self.deducted_within(np.inf)

    @property
    def deducted(self) -> np.ndarray:
        """The deduction during each month. A year's own capitalized amount is deducted from
        July, 6 parts in all, taken here as the premiums come in."""
        # FORMULA-MAP: Step T2 — deducted = 6/180 of the month's amount + 1/180 a month of each earlier year's, for 174 months.
        return self.deducted_within(1) + self.capitalized * 6.0 / ACQUISITION_MONTHS


def _acquisition_expense(capitalized: np.ndarray, first_month: int, opening: Mapping[int, float]) -> _AcquisitionExpense:
    """The deductions of the amounts capitalized in the projection and, `opening`, before it."""
    n = len(capitalized)
    year = (first_month + np.arange(n)) // MONTHS_PER_YEAR
    vintages = [(int(y), np.full(n, float(x))) for y, x in sorted(opening.items())]
    for y in np.unique(year):
        paid = np.cumsum(np.where(year == y, capitalized, 0.0))
        vintages.append((int(y), np.concatenate([[0.0], paid[:-1]])))
    years = np.array([y for y, _ in vintages])[:, None]
    months = np.where(years >= 2018, ACQUISITION_MONTHS, ACQUISITION_MONTHS_BEFORE_2018)
    return _AcquisitionExpense(
        capitalized=capitalized, to_date=np.array([x for _, x in vintages]), months=months,
        start=MONTHS_PER_YEAR * (years + 1) - first_month, end=MONTHS_PER_YEAR * years + 6 + months - first_month)


# ---------------------------------------------------------------------------
# Step T3: the block's taxable income before its assets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockTax:
    """One liability's side of the tax return, for ALM months `0..n`."""

    feed: TaxFeed
    acquisition: _AcquisitionExpense
    difference: np.ndarray       # statutory less tax reserve, by month to the end of the projection
    tax_reserve: np.ndarray      # (n + 1,)


def block_tax(series: pd.DataFrame, n: int, rules: IncomeTax, valuation_date: DateLike,
              opening: Mapping[int, float]) -> BlockTax:
    """Step T3 for a liability's monthly `series` (`liability_series`, to the end of its
    projection), over ALM months `0..n`; `opening` is the acquisition expense capitalized in
    each past tax year."""
    tax_reserve = series[TaxItem.TAX_RESERVE.value].to_numpy(dtype=float)
    first = first_projected_month(valuation_date)
    acquisition = _acquisition_expense(series[TaxItem.ACQUISITION_CAPITALIZED.value].to_numpy(dtype=float)[: n + 1],
                                       first, opening)
    # FORMULA-MAP: Step T3 — taxable income before investments = operating cash flow - tax reserve increase + capitalized - deducted.
    income = (series["operating_cash_flow"].to_numpy(dtype=float)[:n] - np.diff(tax_reserve[: n + 1])
              + acquisition.capitalized[:n] - acquisition.deducted[:n])
    feed = TaxFeed(rules=rules, tax_year=(first - 1 + np.arange(n + 1)) // MONTHS_PER_YEAR,
                   other_income=np.concatenate([[0.0], income]))            # ALM month t is asset month t + 1
    return BlockTax(feed=feed, acquisition=acquisition, tax_reserve=tax_reserve[: n + 1],
                    difference=series[ReserveItem.TOTAL.value].to_numpy(dtype=float) - tax_reserve)


def opening_acquisition_expense(liability: Any, rules: IncomeTax) -> Dict[int, float]:
    """The acquisition expense capitalized in past tax years: as entered in `rules`, else
    the projection's estimate (Step T2)."""
    if rules.opening_acquisition_expense is not None:
        return dict(rules.opening_acquisition_expense)
    estimate = run_details(liability).get("acquisition_expense_by_year")
    if estimate is None:
        raise ValueError(
            "The acquisition expenses capitalized before the valuation date are not known: the liability is a table, or its "
            "policies have no issue dates. Give IncomeTax(opening_acquisition_expense={year: amount}), {} for none."
        )
    return dict(estimate)


# ---------------------------------------------------------------------------
# Step T7: deferred tax
# ---------------------------------------------------------------------------

def _reversing(difference: np.ndarray, n: int, months: int) -> np.ndarray:
    """What of the reserve difference at the start of each month `0..n` reverses in the
    next `months`, from the block's own projection: no more than the difference itself, and
    nothing while it is still growing."""
    now = difference[: n + 1]
    later = difference[np.minimum(np.arange(n + 1) + months, len(difference) - 1)]
    return np.clip(now - later, np.minimum(now, 0.0), np.maximum(now, 0.0))


def _deferred_tax(block: BlockTax, lines: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The deferred tax asset at the start of each month (a liability when negative), and what of
    it reverses within the months of each of `DEFERRED_TAX_LIMITS`."""
    n, rate = len(lines) - 1, block.feed.rules.rate
    basis = lines["basis_difference"].to_numpy()
    losses = lines["unused_operating_losses"].to_numpy()
    # FORMULA-MAP: Step T7 — deferred tax = rate x (statutory - tax reserve + undeducted acquisition expense - book over tax basis + operating
    # losses).
    deferred = rate * (block.difference[: n + 1] + block.acquisition.undeducted - basis + losses)
    to_date = lines["operating_losses_used"].to_numpy()
    new_year = np.diff(lines["tax_year"].to_numpy(), prepend=lines["tax_year"].iloc[0]) != 0
    used = np.cumsum(to_date - np.where(new_year, 0.0, np.concatenate([[0.0], to_date[:-1]])))
    out = {DEFERRED_TAX: deferred}
    for (_, months, _), column in zip(DEFERRED_TAX_LIMITS, REVERSING_COLUMNS):
        ahead = np.minimum(np.arange(n + 1) + months, n)
        # FORMULA-MAP: Step T7 — reversing = rate x (fall in the reserve difference + acquisition expense deducted + fall in book over tax basis +
        # losses used) within 3 years, or 1.
        out[column] = rate * (_reversing(block.difference, n, months) + block.acquisition.deducted_within(months)
                              - (basis - basis[ahead]) + np.minimum(losses, used[ahead] - used))
    return out


# ---------------------------------------------------------------------------
# Step T8: the balance sheet and income after tax
# ---------------------------------------------------------------------------

def with_income_tax(rows: pd.DataFrame, result: AssetResult, block: BlockTax) -> pd.DataFrame:
    """One scenario's ALM rows after tax: what is owed comes off `surplus`, and the deferred tax
    is worked out but not yet counted in it (`amw.runner.admitted_assets`)."""
    lines, rate = result.income_tax, block.feed.rules.rate
    gains = result.total_by_month([c for c in (AssetFlow.REALIZED_GAIN_LOSS.value, AssetFlow.REALIZED_LOSS_IN_INCOME.value)
                                   if c in result.frame]).sort_values("month")
    deferred_gains = gains[AssetFlow.REALIZED_GAIN_LOSS.value].to_numpy(dtype=float)
    if AssetFlow.REALIZED_LOSS_IN_INCOME.value in gains:
        deferred_gains = deferred_gains - gains[AssetFlow.REALIZED_LOSS_IN_INCOME.value].to_numpy(dtype=float)

    def during(values: np.ndarray) -> np.ndarray:                       # ALM month t is asset month t + 1
        return np.concatenate([np.asarray(values, dtype=float)[1:], [np.nan]])

    out = rows.copy()
    out["tax_reserve"] = block.tax_reserve
    out["undeducted_acquisition_expense"] = block.acquisition.undeducted
    # FORMULA-MAP: Step T8 — tax owed = the month before's tax, assessed and not yet paid.
    out["current_tax_payable"] = lines["current_tax"].to_numpy()
    out["surplus"] = out["surplus"] - out["current_tax_payable"]
    out["unused_capital_losses"] = lines["unused_capital_losses"].to_numpy()
    out["unused_operating_losses"] = lines["unused_operating_losses"].to_numpy()
    out = out.assign(**_deferred_tax(block, lines))
    out["tax_year"] = np.concatenate([lines["tax_year"].to_numpy()[1:], lines["tax_year"].to_numpy()[-1:]])
    for name in ("ordinary_income", "capital_gains", "current_tax"):
        out[name] = during(lines[name])
    out["tax_paid"] = np.concatenate([out["current_tax_payable"].to_numpy()[:-1], [np.nan]])
    # FORMULA-MAP: Step T8 — net income = statutory earnings - current tax + tax on the gains and losses held in the IMR.
    out["tax_on_imr"] = during(rate * deferred_gains)
    out["net_income"] = out["statutory_earnings"] - out["current_tax"] + out["tax_on_imr"]
    return out


def tax_return_table(name: str, rows: pd.DataFrame, result: AssetResult, block: BlockTax) -> pd.DataFrame:
    """One scenario's tax return by tax year: the lines that make up taxable income, the tax,
    and the statutory results after it. The last year is part of one when the run ends
    inside it."""
    n = len(rows) - 1
    lines = result.income_tax
    monthly = pd.DataFrame({
        "tax_year": rows["tax_year"].to_numpy()[:n],
        "operating_cash_flow": rows["operating_cash_flow"].to_numpy()[:n],
        "taxable_investment_income": lines["taxable_investment_income"].to_numpy()[1:],
        "ordinary_default_loss": lines["ordinary_default_loss"].to_numpy()[1:],
        "tax_reserve_increase": np.diff(block.tax_reserve),
        "acquisition_expense_capitalized": block.acquisition.capitalized[:n],
        "acquisition_expense_deducted": block.acquisition.deducted[:n],
        **{c: rows[c].to_numpy()[:n] for c in ("statutory_earnings", "tax_paid", "tax_on_imr", "net_income")},
    })
    by_year = monthly.groupby("tax_year")
    flows = by_year.sum()
    after = np.cumsum(by_year.size().to_numpy())                             # the first month after each year
    ends = rows.iloc[after][["current_tax_payable", DEFERRED_TAX, "admitted_deferred_tax", "surplus"]]
    years = result.tax_years.set_index("tax_year")
    # FORMULA-MAP: Step T8 — ordinary income of a year = the lines above it, summed over its months.
    out = pd.concat([flows.drop(columns=["statutory_earnings", "tax_paid", "tax_on_imr", "net_income"]), years,
                     flows[["tax_paid", "statutory_earnings", "tax_on_imr", "net_income"]],
                     ends.set_index(flows.index)], axis=1)
    return out.rename_axis("tax_year").reset_index().assign(scenario=name)[["scenario", "tax_year", *out.columns]]


def check_tax_inputs(series: pd.DataFrame, valuation_date: Optional[DateLike]) -> None:
    """A run with income tax needs the liability's tax columns and the valuation date."""
    missing = [c for c in (TaxItem.TAX_RESERVE.value, TaxItem.ACQUISITION_CAPITALIZED.value) if c not in series]
    if missing:
        raise ValueError(f"Income tax needs the liability's {missing}: project it on a basis with tax_reserves=TaxReserveRules() "
                         "and a statutory reserve, or take the results before tax (income_tax=None).")
    if valuation_date is None:
        raise ValueError("Income tax needs the valuation_date, which sets the tax years (income_tax=None: before tax).")


__all__ = ["DEFERRED_TAX", "DEFERRED_TAX_LIMITS", "REVERSING_COLUMNS", "BlockTax", "block_tax", "check_tax_inputs", "first_projected_month",
           "opening_acquisition_expense", "tax_return_table", "with_income_tax"]
