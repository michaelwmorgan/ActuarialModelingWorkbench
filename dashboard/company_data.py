"""
dashboard.company_data
======================
**What the pages about a company show, as small tables.**

Inputs : a company's folder of results, `output/companies/<name>-<valuation date>/` (`amw.runner.write_company`), and what is chosen on
         a page: the regime, block, economic scenario, date and discount rate.
Calc   : picks the rows and lays them out. The only figures worked out here are the change that each what-if makes, the parts of a year's
         dividend, and the value of a business at the discount rate chosen, by the function that the run itself uses
         (`amw.runner.distributable_values`, Step D5).
Outputs: a table for each chart. A date is written as its year, `"2031"` for December 31, 2031, or as `"Jun 2026"` when the valuation date is
         not the end of a year. There is nothing of Dash or Plotly here, so the tests can call it directly.

Upstream  : `python -m amw.runner <company>`, which writes the folder; `amw.runner.company_tables`, which says what is in it.
Downstream: `pages/company.py` and `pages/dividends.py`; `block_data`, for what the pages about a block have in common with them.
Back-trace: `docs/formula-map.md` Steps C1-C5, F1-F4, V1-V4, W1-W2 and D1-D7; `docs/data-dictionary.md` (company tables).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.runner import COMPANY, distributable_values
from amw.runner.statements import OVER_A_YEAR, years_covered

#: Where `python -m amw.runner` writes a folder for each company.
COMPANIES = Path(__file__).resolve().parent.parent / "output" / "companies"

REGIMES = {"us": "US: statutory and RBC", "bermuda": "Bermuda: economic balance sheet and BSCR"}
#: The headline figures of a year, by regime: a statement line, and what to call it.
HEADLINES = {
    "us": (("invested_assets", "Invested assets"), ("reserves", "Statutory reserves"), ("surplus", "Capital and surplus"),
           ("required_capital", "Capital at the target"), ("company_action_ratio", "RBC ratio, company action level"), ("net_income", "Net income")),
    "bermuda": (("total_assets", "Assets at market value"), ("technical_provisions", "Best estimate and risk margin"),
                ("capital", "Economic capital"),
                ("target_capital", "Capital at the target"), ("bscr_ratio", "BSCR ratio"), ("net_income", "Net income")),
}
#: The capital held, the capital needed and the ratio, among the statement lines of each regime.
CAPITAL_LINES = {"us": ("surplus", "required_capital", "company_action_ratio"), "bermuda": ("capital", "target_capital", "bscr_ratio")}
#: What a what-if changes, in the order the figures are offered. Each regime has some of them.
WHAT_IF_FIGURES = {
    "above_requirement": "Capital above the target", "surplus": "Capital and surplus", "capital": "Economic capital",
    "requirement": "Capital at the target",
    "ratio": "Capital ratio", "net_income": "Net income since the valuation date", "reserves": "Reserves, net of deferred premiums",
    "best_estimate": "Best estimate", "risk_margin": "Risk margin", "diversification": "What diversification saves",
    "value_of_business": "Value of the business"}
#: The parts of a year's dividend; `released` is the fall in the surplus held.
DIVIDEND_PARTS = {"profit_on_business": "Profit on the business", "income_on_surplus": "Income on the capital held",
                  "released": "Capital released (or added)"}
CHARGES = {"asset_charge": "Assets", "insurance_charge": "Insurance", "interest_charge": "Interest rates", "other_charge": "Business and operational"}
#: The discount rates of the value chart.
RATES = tuple(np.round(np.arange(0.04, 0.1601, 0.01), 2))

_READ: Dict[Path, Tuple[float, Any]] = {}


# ---------------------------------------------------------------------------
# The folders
# ---------------------------------------------------------------------------

def read_once(path: Path, how) -> Optional[Any]:
    """A file, read once and again only when it changes. `None` when it is not there."""
    if not path.exists():
        return None
    changed = path.stat().st_mtime
    if path not in _READ or _READ[path][0] != changed:
        _READ[path] = (changed, how(path))
    return _READ[path][1]


def companies(with_table: str = "statements") -> Dict[str, str]:
    """The folders that have a table, the newest first, each with its company's name; with the valuation date as well when there are
    several of the company, and with the folder's name when there are several of the date."""
    found = sorted(COMPANIES.glob(f"*/{with_table}.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    names = {p.parent.name: about(p.parent.name)["name"] for p in found if (p.parent / "about.json").exists()}
    dated = {folder: f"{name}, {about(folder)['valuation_date']}" for folder, name in names.items()}
    out = {}
    for folder in names:
        alone = [labels[folder] for labels in (names, dated) if list(labels.values()).count(labels[folder]) == 1]
        out[folder] = alone[0] if alone else f"{names[folder]} ({folder})"
    return out


def about(company: str) -> Dict[str, Any]:
    """What was run: the company's name, blocks, scenarios, regimes and valuation date."""
    return read_once(COMPANIES / company / "about.json", lambda p: json.loads(p.read_text(encoding="utf-8")))


def saved(company: str, table: str, then: Callable[[pd.DataFrame], pd.DataFrame] = lambda frame: frame) -> Optional[pd.DataFrame]:
    """One table of a company's folder, with each row's `date`, or `None` when the run did not write it. `then` is what else is done to it as
    it is read."""
    def with_dates(path: Path) -> pd.DataFrame:
        frame = pd.read_parquet(path)
        if "month" not in frame:
            return then(frame)
        opening, date = frame["month"] == 0, frame["year"].astype(str)
        if frame.loc[~opening, "year"].eq(frame["year"].min()).any():                   # valued during a year, which then has two dates
            date = date.where(~opening, pd.Timestamp(about(company)["valuation_date"]).strftime("%b %Y"))
        return then(frame.assign(date=date))
    return read_once(COMPANIES / company / f"{table}.parquet", with_dates)


def blocks(company: str) -> Dict[str, str]:
    """The company as a whole and then its blocks, each with what to call it."""
    return {COMPANY: "The whole company", **{name: name for name in about(company)["blocks"]}}


def dates(company: str, regime: Optional[str] = None) -> List[str]:
    """The dates of a run: the valuation date and each December 31. Of one regime: those it has figures at, as a run can leave some of
    Bermuda's out."""
    x = saved(company, "statements")
    return list(x[(x["regime"] == regime) | (regime is None)].drop_duplicates("month").sort_values("month")["date"])


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------

def _lines(company: str, regime: str, block: str, scenario: Optional[str] = None) -> pd.DataFrame:
    x = saved(company, "statements")
    keep = (x["regime"] == regime) & (x["block"] == block)
    return x[keep if scenario is None else keep & (x["scenario"] == scenario)]


def _covered(rows: pd.DataFrame) -> Dict[int, str]:
    """For each date but the first, by month: the years that what happened since the date before it covers. It is one year, or several
    in a run that left year-ends out."""
    dates = rows.drop_duplicates("month").sort_values("month")
    return dict(zip(dates["month"].iloc[1:], map(str, years_covered(dates["year"].tolist(), dates["month"].tolist()))))


def statement(company: str, regime: str, block: str, scenario: str, name: str) -> pd.DataFrame:
    """One statement with a row for each line (`label`, and whether it is a `total`) and a column for
    each date, in millions of dollars; a ratio is in percent and its label says so. A line that is
    zero at every date is left out, unless it is a total, and so is the first date in a statement of
    what happened over a year, whose columns are named by the years they cover."""
    x = _lines(company, regime, block, scenario)
    x = x[x["statement"] == name]
    named = dict(zip(x["month"], x["date"]))
    if name in OVER_A_YEAR:
        named, x = _covered(x), x[x["month"] > 0]
    value = np.where(x["dollars"], x["value"] / 1e6, (100.0 * x["value"]).round(1))
    wide = x.assign(value=value, label=x["label"] + np.where(x["dollars"], "", ", %")).pivot(
        index=["place", "label", "total"], columns="month", values="value")
    keep = wide.index.get_level_values("total") | (wide.abs().max(axis=1) > 0)
    # + 0.0: no minus zero
    return (wide[keep] + 0.0).rename(columns=named).sort_index(level="place").reset_index().drop(columns="place").rename_axis(columns=None)


def by_year(company: str, regime: str, block: str) -> pd.DataFrame:
    """Capital, the capital needed, the ratio, the ratio at the target and net income, for each scenario and date, and the years that
    the net income covers."""
    held, needed, ratio = CAPITAL_LINES[regime]
    x = _lines(company, regime, block)
    x = x[x["line"].isin([held, needed, ratio, "net_income"])].drop_duplicates(["scenario", "month", "line"])
    wide = x.pivot(index=["scenario", "month", "date"], columns="line", values="value").reindex(about(company)["scenarios"], level="scenario")
    out = wide.rename(columns={held: "held", needed: "needed", ratio: "ratio"}).reset_index().rename_axis(columns=None)
    return out.assign(target=out["ratio"] * out["needed"] / out["held"], net_income=out["net_income"].where(out["month"] > 0),
                      covers=out["month"].map(_covered(x)))


def headline(company: str, regime: str, block: str, scenario: str, date: str) -> Dict[str, float]:
    """The figures at the head of the page, by name."""
    x = _lines(company, regime, block, scenario)
    at = x[x["date"] == date].drop_duplicates("line").set_index("line")["value"]
    if at.empty:
        return {}
    figures = {**at.to_dict(), "reserves": sum(at.get(c, 0.0) for c in ("active_life_reserve", "deficiency_reserve", "disabled_life_reserve"))}
    covers = _covered(x).get(x.loc[x["date"] == date, "month"].iloc[0])
    if covers is None:
        figures["net_income"] = float("nan")                                   # a balance sheet date: no year has passed
    several = f", {covers}" if covers and "-" in covers else ""
    return {label + several * (line == "net_income"): float(figures[line]) for line, label in HEADLINES[regime]}


def checks(company: str) -> pd.DataFrame:
    """Whether each statement reconciles (Step F4), with the largest difference in dollars."""
    x = saved(company, "checks")
    return pd.DataFrame({"Regime": x["regime"].map({"us": "US", "bermuda": "Bermuda"}), "Block": x["name"], "Check": x["check"],
                         "Largest difference": x["largest_difference"].round(2), "Holds": np.where(x["holds"], "yes", "NO")})


# ---------------------------------------------------------------------------
# Diversification
# ---------------------------------------------------------------------------

def _at(company: str, table: str, regime: str, scenario: str, date: Optional[str] = None) -> pd.DataFrame:
    """Rows of a diversification table for the capital requirement (not the Bermuda risk margin, which the folder has too)."""
    x = saved(company, f"diversification_{table}")
    keep = (x["regime"] == regime) & (x["scenario"] == scenario)
    if date is not None:
        keep &= x["date"] == date
    if "measure" in x:
        keep &= x["measure"] == CAPITAL_LINES[regime][1]
    return x[keep].reset_index(drop=True)


def saving(company: str, regime: str, scenario: str, date: str) -> Dict[str, float]:
    """Step V1: what the blocks need `apart` and `together`, and what they save (`benefit`, `benefit_share`)."""
    x = _at(company, "company", regime, scenario, date)
    return {} if x.empty else x.iloc[0][["apart", "together", "benefit", "benefit_share"]].astype(float).to_dict()


def saving_by_year(company: str, regime: str, scenario: str) -> pd.DataFrame:
    """Step V1 at every date."""
    return _at(company, "company", regime, scenario)[["date", "apart", "together", "benefit"]]


def pair_matrix(company: str, regime: str, scenario: str, date: str, share: bool = False) -> pd.DataFrame:
    """Step V2: what each two blocks save, in dollars or as a share of what the two need apart. Each
    pair is there once: below the diagonal, which is blank with everything above it."""
    names = about(company)["blocks"]
    out = pd.DataFrame(np.nan, index=names[1:], columns=names[:-1])
    for one, other, value in _at(company, "pairs", regime, scenario,
                                 date)[["block", "other", "benefit_share" if share else "benefit"]].itertuples(index=False):
        first, second = sorted((one, other), key=names.index)
        out.loc[second, first] = value
    return out


def sources(company: str, regime: str, scenario: str, date: str) -> pd.DataFrame:
    """Step V3: where the saving comes from, the largest first. A source that is nothing is left out."""
    x = _at(company, "sources", regime, scenario, date)[["source", "benefit"]]
    return x[x["benefit"].abs() > 0.5].sort_values("benefit", ascending=False).reset_index(drop=True)


def shares(company: str, regime: str, scenario: str, date: str) -> pd.DataFrame:
    """Step V1 for each block: what it needs alone, its fair share of the company's requirement, and what it adds when it joins last."""
    return _at(company, "by_block", regime, scenario, date)[["block", "alone", "average_share", "adds_last", "benefit", "benefit_share"]]


def saving_by_size(company: str, regime: str, scenario: str, date: str) -> pd.DataFrame:
    """Step V4: what the company saves with one block at other sizes, a column for each block."""
    return _at(company, "sizes", regime, scenario, date).pivot(index="size", columns="block",
                                                               values="benefit").reindex(columns=about(company)["blocks"])


# ---------------------------------------------------------------------------
# What-ifs
# ---------------------------------------------------------------------------

def what_if_figures(company: str, regime: str, block: str) -> Dict[str, str]:
    """The figures that the what-ifs have for a block, with their names."""
    x = saved(company, "what_ifs")
    if x is None:
        return {}
    there = set(x.loc[(x["regime"] == regime) & (x["block"] == block), "figure"])
    return {figure: label for figure, label in WHAT_IF_FIGURES.items() if figure in there}


def what_ifs(company: str, regime: str, block: str, scenario: str, date: str) -> pd.DataFrame:
    """Every figure of every what-if at one date (Step W2), in the order they were run: the company
    as it stands is the first row."""
    x = saved(company, "what_ifs")
    if x is None:
        return pd.DataFrame()
    x = x[(x["regime"] == regime) & (x["block"] == block) & (x["scenario"] == scenario) & (x["date"] == date)]
    order = list(dict.fromkeys(x["what_if"]))
    return x.pivot(index="what_if", columns="figure", values="value").loc[order, list(what_if_figures(company, regime, block))].reset_index()


def what_if_changes(table: pd.DataFrame, figure: str) -> pd.DataFrame:
    """How far each what-if moves one figure from the company as it stands."""
    if table.empty or figure not in table:
        return pd.DataFrame(columns=["what_if", "change"])
    return pd.DataFrame({"what_if": table["what_if"], "change": table[figure] - table[figure].iloc[0]}).iloc[1:].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dividends
# ---------------------------------------------------------------------------

def dividend_scenarios(company: str, regime: str) -> List[str]:
    """The scenarios that dividends were worked out in."""
    x = saved(company, "dividends")
    there = set(x.loc[x["basis"] == regime, "scenario"])
    return [name for name in about(company)["scenarios"] if name in there]


def year_ends(company: str, regime: str, block: str, scenario: str) -> pd.DataFrame:
    """A block's dates, with the fall in the surplus it holds (`released`) and its capital before the
    dividend (`capital_before`). The first is the valuation date: from the opening surplus to the target."""
    x = saved(company, "dividends")
    out = x[(x["basis"] == regime) & (x["block"] == block) & (x["scenario"] == scenario)].sort_values("month").reset_index(drop=True)
    released = out["surplus_held"].shift(1) - out["surplus_held"]
    if len(out):
        released.iloc[0] = out["distributable_earnings"].iloc[0]
    before = out["surplus_before"] if regime == "us" else out["capital"] + out["distributable_earnings"]
    return out.assign(released=released, capital_before=before)


def value_at(company: str, regime: str, block: str, scenario: str, rate: float) -> Dict[str, float]:
    """What a block is worth at one discount rate (Step D5)."""
    rows = year_ends(company, regime, block, scenario)
    return {} if rows.empty else distributable_values(rows, (float(rate),)).iloc[0].to_dict()


def value_table(company: str, regime: str, rate: float) -> pd.DataFrame:
    """The company and each block, in every scenario, at one discount rate."""
    columns = ["opening_surplus", "day_one", "day_one_deferred_tax", "surplus_held", "pv_profit_on_business", "cost_of_capital", "value_of_business",
               "appraisal_value", "return_on_capital"]
    rows = [{"block": block, "scenario": scenario, **{c: value[c] for c in columns}}
            for block in blocks(company) for scenario in dividend_scenarios(company, regime)
            if (value := value_at(company, regime, block, scenario, rate))]
    return pd.DataFrame(rows, columns=["block", "scenario", *columns])


def value_by_rate(company: str, regime: str, block: str, rates: Sequence[float] = RATES) -> pd.DataFrame:
    """The value of a block's business at each discount rate, a column for each scenario."""
    return pd.DataFrame({name: distributable_values(rows, tuple(rates)).set_index("discount_rate")["value_of_business"]
                         for name in dividend_scenarios(company, regime) if len(rows := year_ends(company, regime, block, name))})


__all__ = [
    "CAPITAL_LINES", "CHARGES", "DIVIDEND_PARTS", "REGIMES", "WHAT_IF_FIGURES", "about", "blocks", "by_year", "checks", "companies", "dates",
    "dividend_scenarios", "headline", "pair_matrix", "saved", "saving", "saving_by_size", "saving_by_year", "shares", "sources", "statement",
    "value_at",
    "value_by_rate", "value_table", "what_if_changes", "what_if_figures", "what_ifs", "year_ends",
]
