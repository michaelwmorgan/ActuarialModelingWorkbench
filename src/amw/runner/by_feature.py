"""
amw.runner.by_feature
=====================
**Step C5 — each block's cash flows, reserves and assets by year, added up by the features of its policies and holdings.**

Inputs : a company's results (`run_company`).
Calc   : Policies: each block is projected once more in each scenario and added up by sex, issue age, plan and whatever else its
         policy file says about a policy (`policy_features`). Assets: the run's holdings are added up by holding type, class, rating
         and sector. Both are then taken by year as the statements take them (Step F1): a flow over the year before each
         December 31, a balance at it.
Outputs: two tables with a row for each block, scenario, combination of features and date. Any part of a table adds up, and the
         whole of it to the statements of a company that pays no dividends.

Upstream  : `company` (the runs); `amw.projection` (a block added up by feature); `alm` (the liability's cash flow, paid into the assets).
Downstream: `company_tables`, which writes them for the dashboard's Projection and Assets pages.
Back-trace: `docs/formula-map.md` Step C5.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from amw.assets import ASSET_BALANCE_COLUMNS, ASSET_FLOW_COLUMNS, AssetBalance, AssetClass, EconomicScenario
from amw.core import (
    BENEFIT_COLUMNS,
    CASHFLOW_COLUMNS,
    MONTHS_PER_YEAR,
    OCCUPANCY_COLUMNS,
    RESERVE_COLUMNS,
    CashFlow,
    Workers,
    months_in_force,
)
from amw.runner.alm import AlmResult, operating_cash_flow
from amw.runner.company import Block, CompanyResult
from amw.runner.income_tax import first_projected_month
from amw.runner.liability_scenarios import market_rates
from amw.runner.rbc import year_end_months

#: Numbers of a policy file that describe its plan rather than an amount, with what a blank one means.
PLAN_NUMBERS = {"guarantee_period_years": "none", "benefit_period_months": "lifetime", "elimination_period_months": "none", "inflation_rider": "none",
                "premium_paying_years": "for life", "certain_period_years": "none", "survivor_percentage": "none"}
#: A feature has at least two levels and at most this many; and a block at most this many combinations of features.
MOST_LEVELS, MOST_COMBINATIONS = 12, 3000
#: The features of a holding. `holding` is where it came from: held at the start, bought since, or cash.
ASSET_FEATURES = ("holding", "asset_class", "rating", "sector")
#: The scenario of a block whose cash flows are the same in all of them.
EVERY_SCENARIO = "every scenario"
#: Cash flows with a present value at the basis's discount rate: the column, and what it adds up.
PRESENT_VALUES = {"pv_premium": (CashFlow.PREMIUM.value,), "pv_benefits": BENEFIT_COLUMNS,
                  "pv_expenses": (CashFlow.COMMISSION.value, CashFlow.MAINT_EXPENSE.value, CashFlow.CLAIM_EXPENSE.value),
                  "pv_net_cash_flow": (CashFlow.NET_CASH_FLOW.value,)}


def policy_features(points: pd.DataFrame) -> pd.DataFrame:
    """What a block's policies can be grouped by, as text: sex, issue age in tens, the numbers that describe the plan (with "paid up" for the
    years of premiums of a policy that has none left to pay), and every other column of words with few enough levels, such as a region or plan
    code of the company's own. A feature that would make too many combinations is left out."""
    ages = points["issue_age"] // 10 * 10
    found = {"gender": points["gender"], "issue_age": ages.map("{0:.0f}-".format) + (ages + 9).map("{0:.0f}".format)}
    for name, blank in PLAN_NUMBERS.items():
        if name in points:
            found[name] = points[name].map(lambda v, blank=blank: blank if pd.isna(v) else f"{v:g}")
    if "premium_paying_years" in points:
        found["premium_paying_years"] = found["premium_paying_years"].mask(points["premium_paying_years"] <= months_in_force(points) // 12, "paid up")
    for name in points:
        if name not in found and not pd.api.types.is_numeric_dtype(points[name]) and not name.endswith(("_date", "_id", "date_of_birth")):
            found[name] = points[name].where(points[name].notna(), "none").astype(str)
    out = pd.DataFrame(index=points.index)
    for name, levels in found.items():
        if 2 <= levels.nunique() <= MOST_LEVELS and len(out.assign(**{name: levels}).drop_duplicates()) <= MOST_COMBINATIONS:
            out[name] = levels.astype(str)
    return out


def _by_year(monthly: pd.DataFrame, features: Sequence[str], dates: pd.DataFrame, flows: Sequence[str], balances: Sequence[str],
             later: int = 0) -> pd.DataFrame:
    """A table by feature and month taken by year. `dates` has the `month` and `year` of the valuation date and each
    December 31. `later`: the month that the first flow is in, which is 1 for assets."""
    # FORMULA-MAP: Step C5 — a flow at a date = its sum over the months since the date before; a balance = its value that month.
    ends, month = dates["month"].to_numpy(), monthly["month"].to_numpy()
    closing = np.searchsorted(ends, month - later, side="right")
    during = (month >= later) & (closing < len(ends))
    moved = monthly[during].assign(month=ends[closing[during]]).groupby([*features, "month"], observed=True)[list(flows)].sum()
    held = monthly[np.isin(month, ends)].groupby([*features, "month"], observed=True)[list(balances)].sum()
    out = moved.join(held, how="outer").fillna(0.0).reset_index()
    return out.merge(dates, on="month")


@dataclass(frozen=True)
class _PolicyTask:
    """One block in one scenario, added up by feature."""

    block: Block
    scenario: Optional[EconomicScenario]
    valuation_date: str

    def run(self, memory: Dict) -> pd.DataFrame:
        block, grouped = self.block, policy_features(self.block.model_points)
        points = block.model_points.join(grouped.add_prefix("by_"))
        basis = block.basis if self.scenario is None else replace(block.basis, market=market_rates(self.scenario))
        monthly = block.engine.project_segments(points, basis, by=[f"by_{c}" for c in grouped], product=block.product)
        monthly = monthly.rename(columns={f"by_{c}": c for c in grouped})
        for column in (*CASHFLOW_COLUMNS, *RESERVE_COLUMNS, *OCCUPANCY_COLUMNS):
            if column not in monthly:
                monthly[column] = 0.0
        # FORMULA-MAP: Step C5 — present value = sum over months t of the cash flow x v(t), at the basis's discount rate.
        v = basis.discount.discount_factor(monthly["month"].to_numpy())
        for name, parts in PRESENT_VALUES.items():
            monthly[name] = monthly[list(parts)].sum(axis=1) * v
        months = year_end_months(self.valuation_date, int(monthly["month"].max()) + MONTHS_PER_YEAR)
        dates = pd.DataFrame({"month": months, "year": (first_projected_month(self.valuation_date) + months - 1) // MONTHS_PER_YEAR})
        return _by_year(monthly, list(grouped), dates, [*CASHFLOW_COLUMNS, *PRESENT_VALUES], [*RESERVE_COLUMNS, *OCCUPANCY_COLUMNS])


def policies_by_feature(result: CompanyResult, workers: int = 1) -> pd.DataFrame:
    """Every block's cash flows, reserves and lives by feature and year to the end of the block. A block
    whose cash flows do not move with interest rates is there once, under `EVERY_SCENARIO`."""
    company = result.company
    tasks = {(name, scenario): _PolicyTask(block, company.scenarios.get(scenario), company.valuation_date) for name, block in company.blocks.items()
             for scenario in (company.scenarios if block.rate_sensitive else [EVERY_SCENARIO])}
    with Workers(workers) as pool:
        found = pool.run(tasks)
    return pd.concat([table.assign(block=name, scenario=scenario) for (name, scenario), table in found.items()], ignore_index=True)


def _assets(run: AlmResult, scenario: str) -> pd.DataFrame:
    """One run's holdings by feature and year in one scenario."""
    assets = run.assets[scenario]
    frame = assets.frame.copy()
    kind = frame["asset_id"].astype(str)
    frame["holding"] = np.select([kind.eq(AssetClass.CASH.value), kind.str.startswith("purchase_")], ["cash", "bought since"], "held at the start")
    # FORMULA-MAP: Step C5 — cash at a date = the cash account less that month's liability cash flow, which comes after it (Step F1).
    paid_in = operating_cash_flow(assets, run.inputs["dividends"].get(scenario))
    cash = frame["holding"] == "cash"
    for column in (AssetBalance.BOOK_VALUE.value, AssetBalance.MARKET_VALUE.value, AssetBalance.PAR.value, AssetBalance.CASH.value):
        if column in frame:
            frame.loc[cash, column] -= paid_in[frame.loc[cash, "month"].to_numpy()]
    features = [c for c in ASSET_FEATURES if c in frame]
    frame[features] = frame[features].astype(object).where(frame[features].notna(), "none")
    dates = run.rbc.scenario(scenario)[["month", "year"]]
    return _by_year(frame, features, dates, [c for c in ASSET_FLOW_COLUMNS if c in frame], [c for c in ASSET_BALANCE_COLUMNS if c in frame], later=1)


def assets_by_feature(result: CompanyResult) -> pd.DataFrame:
    """Every block's assets by feature and year, in every scenario: the run without dividends."""
    before = result.before_dividends or result
    runs = next(iter(before.regimes.values())).alm
    return pd.concat([_assets(run, scenario).assign(block=name, scenario=scenario) for name, run in runs.items() for scenario in run.assets],
                     ignore_index=True)


__all__ = ["ASSET_FEATURES", "EVERY_SCENARIO", "assets_by_feature", "policies_by_feature", "policy_features"]
