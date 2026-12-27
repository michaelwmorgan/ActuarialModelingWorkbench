"""
amw.reporting.summary
=====================
**Totals of a projection by month, year and segment, and present values.**

Inputs : a `ProjectionResult`, or any table with its columns.
Calc   : a result has *flows* (premiums, benefits, expenses, increase in reserve), which add up over policies and time, and *balances*
         (reserves, lives in force), which add up over policies only. So a year's figure is the sum of a flow and the last month of a
         balance.
Outputs: `monthly_totals`, `annual_summary`, `present_values`.

Upstream  : `amw.core` (which columns are flows and which balances).
Downstream: `amw.runner` (a block's totals); `examples/`.
Back-trace: `docs/data-dictionary.md` (output columns); `docs/formula-map.md` Step 9.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import pandas as pd

from amw.core import (
    CASHFLOW_COLUMNS,
    OCCUPANCY_COLUMNS,
    POLICY_VALUE_COLUMNS,
    POLICY_VALUE_STOCKS,
    RBC_COLUMNS,
    RESERVE_COLUMNS,
    VALUE_COLUMNS,
    DiscountCurve,
    ProjectionResult,
    TaxItem,
)

FrameLike = Union[pd.DataFrame, ProjectionResult]

_STOCK_COLUMNS = (tuple(RESERVE_COLUMNS) + tuple(OCCUPANCY_COLUMNS) + POLICY_VALUE_STOCKS + (TaxItem.TAX_RESERVE.value,)
                  + RBC_COLUMNS)
# Flows summed within each year: the cash flows, the interest credited to account values and
# the acquisition expense capitalized for tax.
_FLOW_COLUMNS = (tuple(CASHFLOW_COLUMNS) + tuple(c for c in POLICY_VALUE_COLUMNS if c not in POLICY_VALUE_STOCKS)
                 + (TaxItem.ACQUISITION_CAPITALIZED.value,))


def _frame(obj: FrameLike) -> pd.DataFrame:
    return obj.frame if isinstance(obj, ProjectionResult) else obj


def _present(frame: pd.DataFrame, columns) -> List[str]:
    return [c for c in columns if c in frame.columns]


def monthly_totals(frame: FrameLike, by: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Sum value columns across model points to the `(by, month)` grain.

    Summing is valid for both flows and stocks (reserves/counts are additive across
    policies); it is the common starting point for annualisation and charts.
    """
    f = _frame(frame)
    by = list(by) if by else []
    cols = _present(f, VALUE_COLUMNS)
    group = [*by, "month"]
    return f.groupby(group, observed=True)[cols].sum().reset_index().sort_values(group).reset_index(drop=True)


def annual_summary(
    frame: FrameLike,
    by: Optional[Sequence[str]] = None,
    months_per_year: int = 12,
) -> pd.DataFrame:
    """Collapse monthly results to **policy-year** rows.

    Flows are summed within the year; reserve/in-force **stocks** carry their
    end-of-year (last month) balance. Grouped by `by` (segment columns) + `year`.
    """
    monthly = monthly_totals(frame, by=by)
    by = list(by) if by else []
    monthly["year"] = monthly["month"] // months_per_year

    flows = _present(monthly, _FLOW_COLUMNS)
    stocks = _present(monthly, _STOCK_COLUMNS)
    g = [*by, "year"]

    flow_sum = monthly.groupby(g, observed=True)[flows].sum() if flows else None
    if stocks:
        eoy_idx = monthly.groupby(g, observed=True)["month"].idxmax()
        stock_eoy = monthly.loc[eoy_idx].set_index(g)[stocks]
    else:
        stock_eoy = None

    if flow_sum is not None and stock_eoy is not None:
        out = flow_sum.join(stock_eoy)
    else:
        out = flow_sum if flow_sum is not None else stock_eoy
    return out.reset_index().sort_values(g).reset_index(drop=True)


def present_values(
    frame: FrameLike,
    discount: DiscountCurve,
    items: Optional[Sequence[str]] = None,
) -> pd.Series:
    """PV (from the valuation date) of each flow column over the portfolio."""
    monthly = monthly_totals(frame)
    flows = _present(monthly, items or CASHFLOW_COLUMNS)
    v = discount.discount_factor(monthly["month"].to_numpy())
    return pd.Series({c: float((monthly[c].to_numpy() * v).sum()) for c in flows})


__all__ = [
    "monthly_totals",
    "annual_summary",
    "present_values",
]
