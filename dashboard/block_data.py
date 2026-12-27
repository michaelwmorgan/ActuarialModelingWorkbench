"""
dashboard.block_data
====================
**What the pages about a block show, as small tables: its policies' cash flows and reserves, and its assets.**

Inputs : `policies.parquet` and `assets.parquet` in a company's folder (Step C5), and what is chosen on a page: the block (or the whole
         company), economic scenario, filters on features, date.
Calc   : keeps the rows chosen and adds them up by date, by a feature or by scenario. A flow is over the year to a date and a balance at it.
Outputs: a table for each chart. There is nothing of Dash or Plotly here, so the tests can call it directly.

Upstream  : `amw.runner.by_feature`, whose tables add up to the statements; `company_data`, which reads the folder.
Downstream: `pages/projection.py` and `pages/investments.py`.
Back-trace: `docs/formula-map.md` Step C5; `docs/data-dictionary.md` (company tables).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from amw.core import BENEFIT_COLUMNS
from amw.runner import COMPANY
from amw.runner.by_feature import ASSET_FEATURES, EVERY_SCENARIO, PRESENT_VALUES
from amw.runner.statements import ASSET_LINES
from company_data import about, saved

#: Benefits by kind, in the order of the income statement, and the kinds of life in force.
BENEFITS = dict(zip(("benefit", "death_benefit", "maturity_benefit", "lump_sum", "surrender_benefit", "partial_withdrawal", "annuity_payment"),
                    ("Claims", "Death benefits", "Maturity benefits", "Lump sums", "Surrender benefits", "Partial withdrawals", "Annuity payments")))
#: What a block's policies can be compared by. Lives are a count; everything else is money.
POLICY_FIGURES = {"premium": "Premiums", "benefits": "Benefits", "expenses": "Expenses", "net_cash_flow": "Net cash flow",
                  "reserve": "Statutory reserve",
                  "profit": "Statutory profit before tax", "lives": "Lives in force"}
#: What its assets can be compared by; the first three are balances.
ASSET_FIGURES = {"book_value": "Book value", "market_value": "Market value", "unrealized": "Market less book value",
                 "investment_income": "Investment income", "default_loss": "Losses on defaults", "purchase": "Purchases", "sale_proceeds": "Sales",
                 "realized_gain_loss": "Gains and losses on sales"}
#: Cash in and out of the assets, with its sign. The liability's cash flow has a sign of its own.
ASSET_CASH = {"external_cashflow": ("The policies, net", 1), "coupon": ("Coupons", 1), "principal": ("Principal due", 1),
              "prepayment": ("Prepayments and calls", 1), "sale_proceeds": ("Sales", 1), "purchase": ("Purchases", -1)}
#: Figures at a date; every other one is over the year to it, so the first date has none.
BALANCES = ("reserve", "lives", "book_value", "market_value", "unrealized")
#: Best rating first, agencies above all and commercial mortgage categories after bonds.
RATINGS = ("Agency", "AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC", "C", "D", "CM1", "CM2", "CM3", "CM4", "CM5", "none")
_KEYS = ("block", "scenario", "date", "month", "year")
#: What the levels of the asset features are called where that is not their name in the table: a class as on the balance sheet.
_NAMES = {**{line.column: line.label for line in ASSET_LINES}, "cash": "Cash", "AGENCY": "Agency", "purchase": "Bought since",
          "held at the start": "Held at the start", "bought since": "Bought since"}


def in_order(levels: Sequence[str]) -> List[str]:
    """The levels of a feature: ratings from the best, numbers by size, words by letter."""
    def place(level: str):
        first = str(level).split("-")[0]
        number = float(first) if first.replace(".", "", 1).isdigit() else float("inf")
        return (RATINGS.index(level) if level in RATINGS else len(RATINGS), number, str(level))
    return sorted(set(levels), key=place)


def _in_words(table: pd.DataFrame) -> pd.DataFrame:
    """A table with the levels of its features as they are read, without underscores."""
    levels = {name: table[name].dropna().unique() for name in table.select_dtypes(exclude="number") if name not in _KEYS}
    return table.assign(**{name: table[name].map({level: _NAMES.get(level, level.replace("_", " ")) for level in found})
                           for name, found in levels.items()})


def _rows(company: str, table: str, block: str, scenario: Optional[str], filters: Optional[Mapping[str, Sequence[str]]] = None) -> pd.DataFrame:
    """A table's rows for a block, or for all of them, in a scenario (`None`: in every one), less what the filters leave out."""
    x = saved(company, table, _in_words)
    keep = pd.Series(True, index=x.index) if block == COMPANY else x["block"] == block
    if scenario is not None:
        keep &= x["scenario"].isin([scenario, EVERY_SCENARIO])
    for feature, levels in (filters or {}).items():
        if levels:
            keep &= x[feature].isin(levels)
    return x[keep]


def features(company: str, table: str, block: str) -> Dict[str, List[str]]:
    """What a block's rows can be split or filtered by, with the levels of each. For the whole company that starts with the block, and
    policies have nothing else in common."""
    x = _rows(company, table, block, None)
    numbers = set(x.select_dtypes("number"))
    names = list(ASSET_FEATURES) if table == "assets" else [c for c in x if c not in numbers and c not in _KEYS]
    found = {name: in_order(x[name].dropna().unique()) for name in (names if table == "assets" or block != COMPANY else [])}
    if block == COMPANY:
        found = {"block": list(about(company)["blocks"]), **found}
    return {name: levels for name, levels in found.items() if len(levels) > 1}


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

def policies(company: str, block: str, scenario: Optional[str], filters: Optional[Mapping[str, Sequence[str]]] = None) -> pd.DataFrame:
    """A block's policies by feature and date, with the figures of `POLICY_FIGURES`."""
    x = _rows(company, "policies", block, scenario, filters)
    return x.assign(
        benefits=x[list(BENEFIT_COLUMNS)].sum(axis=1), expenses=x["commission"] + x["maint_expense"] + x["claim_expense"],
        reserve=x["total_reserve"] - x["deferred_premium_asset"], profit=x["net_cash_flow"] + x["investment_income"] - x["reserve_increase"],
        lives=x["inforce_active"] + x["inforce_claim"])


def by_date(rows: pd.DataFrame, years: Optional[int] = None) -> pd.DataFrame:
    """Rows added up at each date, for `years` years (`None`: all of them)."""
    if years is not None:
        rows = rows[rows["month"] <= 12 * years]
    return rows.groupby(["month", "date"]).sum(numeric_only=True).reset_index()


def headline(rows: pd.DataFrame) -> Dict[str, float]:
    """Lives and reserve at the valuation date, and present values from it at the basis's discount rate."""
    opening = rows[rows["month"] == 0]
    out = {name: float(rows[name].sum()) for name in PRESENT_VALUES}
    return {"lives": float(opening["lives"].sum()), "reserve": float(opening["reserve"].sum()), **out,
            "loss_ratio": out["pv_benefits"] / out["pv_premium"] if out["pv_premium"] > 0 else float("nan")}


def by_feature(rows: pd.DataFrame, feature: str) -> pd.DataFrame:
    """`headline` for each level of a feature."""
    return pd.DataFrame([{feature: level, **headline(rows[rows[feature] == level])} for level in in_order(rows[feature].dropna().unique())])


def lives(rows: pd.DataFrame, years: Optional[int] = None) -> pd.DataFrame:
    """Lives by kind at each date, `persistency` (the share of the first date's still in force) and the share on claim."""
    out = by_date(rows, years)
    start = out["lives"].iloc[0] if len(out) else 0.0
    return out.assign(persistency=out["lives"] / start if start else np.nan, on_claim=out["inforce_claim"] / out["lives"].where(out["lives"] > 0))


def split(rows: pd.DataFrame, feature: str, figure: str, years: Optional[int] = None) -> pd.DataFrame:
    """One figure with a row for each date and a column for each level of a feature."""
    if years is not None:
        rows = rows[rows["month"] <= 12 * years]
    if figure not in BALANCES:
        rows = rows[rows["month"] > 0]
    wide = rows.groupby(["month", "date", feature])[figure].sum().unstack(feature).fillna(0.0)
    return wide[in_order(wide.columns)].droplevel("month")


def by_scenario(company: str, block: str, figure: str, filters: Optional[Mapping[str, Sequence[str]]] = None, years: Optional[int] = None,
                table: str = "policies") -> pd.DataFrame:
    """One figure with a row for each date and a column for each economic scenario."""
    rows = {name: by_date((policies if table == "policies" else assets)(company, block, name, filters), years)
            for name in about(company)["scenarios"]}
    return pd.DataFrame({name: x[(x["month"] > 0) | (figure in BALANCES)].set_index("date")[figure] for name, x in rows.items()})


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------

def assets(company: str, block: str, scenario: Optional[str], filters: Optional[Mapping[str, Sequence[str]]] = None) -> pd.DataFrame:
    """A block's assets by feature and date, with the figures of `ASSET_FIGURES`."""
    x = _rows(company, "assets", block, scenario, filters)
    return x.assign(unrealized=x["market_value"] - x["book_value"])


def asset_headline(rows: pd.DataFrame, date: str) -> Dict[str, float]:
    """The assets at a date, and over the year to it their income, their yield on the book value it started with, and losses."""
    every = by_date(rows)
    at = every.index[every["date"] == date]
    if not len(at):
        return {}
    now, before = every.loc[at[0]], every.loc[at[0] - 1] if at[0] else None
    return {"book_value": now["book_value"], "market_value": now["market_value"], "unrealized": now["unrealized"],
            "investment_income": np.nan if before is None else now["investment_income"], "default_loss": np.nan
            if before is None else now["default_loss"],
            "yield": np.nan if before is None or before["book_value"] <= 0 else
            now["investment_income"] / before["book_value"] * 12 / (now["month"] - before["month"])}


def holdings(rows: pd.DataFrame, feature: str, date: str) -> pd.DataFrame:
    """Balances at a date for each level of a feature that has any, with each level's share of the book value."""
    out = rows[rows["date"] == date].groupby(feature)[["book_value", "market_value", "unrealized", "par_outstanding"]].sum()
    out = out[(out.abs() >= 0.005).any(axis=1)]                                      # to the cent
    out = out.loc[in_order(out.index)]
    return out.assign(share=out["book_value"] / out["book_value"].sum()).reset_index()


def against_reserve(company: str, block: str, scenario: str) -> pd.DataFrame:
    """At each date of the run: the assets, the statutory reserve they are behind, and the assets for each dollar of it."""
    held = by_date(assets(company, block, scenario))[["month", "date", "book_value", "market_value", "investment_income", "external_cashflow"]]
    out = held.merge(by_date(policies(company, block, scenario))[["month", "reserve"]], on="month")
    return out.assign(cover=out["book_value"] / out["reserve"].where(out["reserve"] > 0))


__all__ = [
    "ASSET_CASH", "ASSET_FIGURES", "BENEFITS", "POLICY_FIGURES", "against_reserve", "asset_headline", "assets", "by_date", "by_feature",
    "by_scenario",
    "features", "headline", "holdings", "in_order", "lives", "policies", "split",
]
