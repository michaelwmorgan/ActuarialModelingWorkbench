"""
amw.runner.statements
=====================
**Steps F1-F4 — balance sheets, income statements and capital by year, in the US and in Bermuda.**

Inputs : a company's results (`amw.runner.company.run_company`): each block's monthly run and
         capital requirement, and the company's.
Calc   : Step F1: a run's monthly cash flows, income and tax are added up over each year, and its
         assets by class and liabilities by kind are taken at each December 31. Where year-ends
         were left out (`bermuda_years`), over the years since the one before.
         Step F2: US statutory. Assets at book value less reserves, IMR and tax is surplus;
         revenue less benefits, expenses, reserve increase and tax is net income; and net income,
         the change in what counts of deferred tax and IMR, and dividends move surplus from one
         year-end to the next.
         Step F3: Bermuda. Assets at market value less the best estimate, risk margin and tax is
         capital, and its change over the year is the economic income statement.
         Step F4: every figure is checked against one worked out another way (`reconcile`).
Outputs: `Statements`: a table with a row for each scenario and year-end and a column for each
         line, and the lines in order with their names, ready to show or to write to Excel.

A company's statements add up its blocks', apart from what is worked out on the company as a
whole: deferred tax and a negative IMR that count, the risk margin, and the capital requirement.
The first date closes no year. It has a balance sheet only, after any dividend paid that day.

Upstream  : `company` (the runs), `alm`, `rbc`, `bscr`.
Downstream: the Company page of the dashboard, `examples/`, and the workbooks of `amw.audit`.
Back-trace: `docs/formula-map.md` Steps F1-F4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetBalance, AssetClass, AssetFlow
from amw.core import MONTHS_PER_YEAR, CashFlow, ReserveItem
from amw.runner.alm import AlmResult, operating_cash_flow, year_totals
from amw.runner.company import COMPANY, CompanyResult, RegimeResult

#: The statements of what happened over a year, which the valuation date itself does not have.
OVER_A_YEAR = ("income statement", "surplus account")
#: Differences up to this share of the balance sheet are rounding.
RECONCILES_WITHIN = 1e-7


@dataclass(frozen=True)
class Line:
    """One line of a statement: its column in `Statements.frame`, its name, and whether it is a
    total. A line that is a ratio, or a number of anything but dollars, has `dollars=False`."""

    column: str
    label: str
    total: bool = False
    dollars: bool = True


#: Asset classes, in the order of the balance sheet.
ASSET_LINES = (
    Line(AssetClass.BOND.value, "Bonds"), Line(AssetClass.MBS.value, "Agency mortgage-backed securities"),
    Line(AssetClass.CMO.value, "Collateralized mortgage obligations"), Line(AssetClass.CMBS.value, "Commercial mortgage-backed securities"),
    Line(AssetClass.ABS.value, "Asset-backed securities"), Line(AssetClass.CLO.value, "Collateralized loan obligations"),
    Line(AssetClass.MORTGAGE_LOAN.value, "Commercial mortgage loans"), Line(AssetClass.CASH.value, "Cash (borrowed when negative)"))
_BENEFITS = (
    Line(CashFlow.BENEFIT.value, "Claims"), Line(CashFlow.DEATH_BENEFIT.value, "Death benefits"),
    Line(CashFlow.SURRENDER_BENEFIT.value, "Surrender benefits"), Line(CashFlow.MATURITY_BENEFIT.value, "Maturity benefits"),
    Line(CashFlow.PARTIAL_WITHDRAWAL.value, "Partial withdrawals"), Line(CashFlow.ANNUITY_PAYMENT.value, "Annuity payments"),
    Line(CashFlow.LUMP_SUM.value, "Lump sums"))
_EXPENSES = (
    Line(CashFlow.COMMISSION.value, "Commissions and premium taxes"), Line(CashFlow.MAINT_EXPENSE.value, "Maintenance expenses"),
    Line(CashFlow.CLAIM_EXPENSE.value, "Claim expenses"))
_INVESTMENT = (
    Line(AssetFlow.INVESTMENT_INCOME.value, "Investment income"), Line(AssetFlow.INVESTMENT_EXPENSE.value, "Less: investment expenses"))

#: The lines of each statement, in order, by regime.
LINES: Dict[str, Dict[str, Tuple[Line, ...]]] = {
    "us": {
        "balance sheet": (
            *ASSET_LINES, Line("invested_assets", "Invested assets at book value", True),
            Line(ReserveItem.DEFERRED_PREMIUM.value, "Deferred premiums"), Line("deferred_tax_admitted", "Deferred tax that counts"),
            Line("negative_imr_admitted", "Negative IMR that counts"), Line("total_assets", "Total assets", True),
            Line(ReserveItem.ALR.value, "Policy reserves"), Line(ReserveItem.DEFICIENCY.value, "Deficiency reserves"),
            Line(ReserveItem.DLR.value, "Claim reserves and benefits due"), Line("imr_liability", "Interest maintenance reserve"),
            Line("current_tax_payable", "Income tax owed"), Line("deferred_tax_liability", "Deferred tax liability"),
            Line("total_liabilities", "Total liabilities", True), Line("surplus", "Capital and surplus", True)),
        "income statement": (
            Line(CashFlow.PREMIUM.value, "Premiums"), *_INVESTMENT, Line(AssetFlow.IMR_AMORTIZATION.value, "IMR released into income"),
            Line("revenue", "Total revenue", True),
            *_BENEFITS, Line("reserve_increase", "Increase in reserves, net of deferred premiums"), *_EXPENSES,
            Line("benefits_and_expenses", "Total benefits and expenses", True),
            Line("gain_before_tax", "Gain from operations before tax", True), Line("income_tax", "Less: federal income tax"),
            Line("net_gain", "Net gain from operations", True), Line(AssetFlow.DEFAULT_LOSS.value, "Less: losses on defaults"),
            Line("sale_losses", "Less: losses on sales not held in the IMR"), Line("net_income", "Net income", True)),
        "surplus account": (
            Line("surplus_start", "Surplus at the start of the year", True), Line("net_income", "Net income"),
            Line("change_in_deferred_tax", "Change in deferred tax that counts"),
            Line("change_in_nonadmitted_imr", "Less: increase in negative IMR that does not count"),
            Line("dividend", "Less: dividends to the owner"), Line("surplus", "Surplus at the end of the year", True)),
        "capital": (
            Line("asset_risk", "Asset risk (C-1)"), Line("interest_rate_risk", "Interest rate risk (C-3a)"),
            Line("insurance_risk", "Insurance risk (C-2)"), Line("business_risk", "Business risk (C-4a)"),
            Line("covariance", "Less: offset between risks"), Line("rbc_after_covariance", "Risk-based capital after covariance", True),
            Line("operational_risk", "Operational risk"), Line("authorized_control_level", "Authorized control level (half the total)", True),
            Line("surplus", "Total adjusted capital", True), Line("rbc_ratio", "RBC ratio (authorized control level)", True, False),
            Line("company_action_ratio", "RBC ratio (company action level)", True, False),
            Line("required_capital", "Capital at the target ratio"), Line("excess_capital", "Capital above the target", True)),
    },
    "bermuda": {
        "balance sheet": (
            *ASSET_LINES, Line("total_assets", "Total assets at market value", True),
            Line("best_estimate", "Best estimate liability"), Line("risk_margin", "Risk margin"),
            Line("technical_provisions", "Technical provisions", True), Line("current_tax_payable", "Income tax owed"),
            Line("deferred_tax_liability", "Deferred tax liability (an asset when negative)"),
            Line("total_liabilities", "Total liabilities", True), Line("capital", "Economic capital and surplus", True)),
        "income statement": (
            Line(CashFlow.PREMIUM.value, "Premiums"), *_INVESTMENT, Line(AssetFlow.REALIZED_GAIN_LOSS.value, "Gains and losses on sales"),
            Line("unrealized_gains", "Change in market over book value"), Line(AssetFlow.DEFAULT_LOSS.value, "Less: losses on defaults"),
            Line("revenue", "Total revenue", True), *_BENEFITS, *_EXPENSES,
            Line("best_estimate_increase", "Increase in the best estimate"), Line("risk_margin_increase", "Increase in the risk margin"),
            Line("benefits_and_expenses", "Total benefits and expenses", True), Line("gain_before_tax", "Income before tax", True),
            Line("current_tax", "Less: current tax"), Line("deferred_tax_increase", "Less: increase in deferred tax"),
            Line("net_income", "Net income on the economic balance sheet", True)),
        "surplus account": (
            Line("capital_start", "Capital at the start of the year", True), Line("net_income", "Net income on the economic balance sheet"),
            Line("dividend", "Less: dividends to the owner"), Line("capital", "Capital at the end of the year", True)),
        "capital": (
            Line("fixed_income", "Fixed income risk"), Line("concentration", "Concentration risk"), Line("interest", "Interest rate risk"),
            Line("market_offset", "Less: offset between market risks"), Line("market_risk", "Market risk", True),
            Line("mortality", "Mortality risk"), Line("morbidity", "Morbidity risk"), Line("longevity", "Longevity risk"),
            Line("lapse_charged", "Lapse risk, as phased in"), Line("expense_charged", "Expense risk, as phased in"),
            Line("other_charged", "Other insurance risk, as phased out"),
            Line("insurance_offset", "Less: offset between insurance risks"), Line("insurance_risk", "Insurance risk", True),
            Line("basic_offset", "Less: offset between market and insurance risk"), Line("basic_bscr", "Basic BSCR", True),
            Line("operational_risk", "Operational risk"), Line("phase_in", "Difference while the new formula is phased in"),
            Line("tax_relief", "Less: tax relief"), Line("bscr", "BSCR", True), Line("minimum_margin", "Minimum margin of solvency"),
            Line("enhanced_capital_requirement", "Enhanced capital requirement", True), Line("capital", "Economic capital and surplus", True),
            Line("bscr_ratio", "BSCR ratio", True, False), Line("target_capital", "Target capital level (120%)"),
            Line("excess_capital", "Capital above the target", True)),
    },
}


def years_covered(years: Sequence[int], months: Sequence[int]) -> List[Union[int, str]]:
    """What to call each date but the first in a statement of what happened since the one before:
    its year, or every year it covers where year-ends were left out, such as `"2028-2031"`."""
    # FORMULA-MAP: Step F1 — the first year covered = the date's year + 1 - the years since the date before, rounded up.
    first = [year + 1 - math.ceil((month - before) / MONTHS_PER_YEAR) for year, month, before in zip(years[1:], months[1:], months)]
    return [last if since == last else f"{since}-{last}" for since, last in zip(first, years[1:])]


@dataclass
class Statements:
    """One regime's statements of a block or a company.

    `frame` has a row for each scenario and year-end and a column for each line, in dollars.
    `lines` has every statement's lines in order: `"balance sheet"`, `"income statement"`,
    `"surplus account"` and `"capital"`."""

    regime: str
    name: str
    frame: pd.DataFrame
    lines: Dict[str, Tuple[Line, ...]]

    def table(self, statement: str, scenario: str, unit: float = 1.0) -> pd.DataFrame:
        """One statement of one scenario with its lines down and years across, in `unit` dollars
        (`1e6`: millions). Lines that are zero in every scenario and year are left out, and so is
        the first date in a statement of what happened over a year, whose columns are named by the
        years they cover (`years_covered`)."""
        if statement not in self.lines:
            raise KeyError(f"No statement {statement!r}: there are {list(self.lines)}.")
        rows = self.frame[self.frame["scenario"] == scenario]
        if rows.empty:
            raise KeyError(f"No scenario {scenario!r}: there are {list(self.frame['scenario'].unique())}.")
        names = rows["year"].tolist()
        if statement in OVER_A_YEAR:
            names, rows = years_covered(names, rows["month"].tolist()), rows.iloc[1:]
        shown = [line for line in self.lines[statement] if line.total or self.frame[line.column].abs().max() > 0]
        values = [rows[line.column].to_numpy() / (unit if line.dollars else 1.0) + 0.0 for line in shown]           # + 0.0: no minus zero
        return pd.DataFrame(values, index=pd.Index([line.label for line in shown], name=statement), columns=names)


# ---------------------------------------------------------------------------
# Step F1: a run by year
# ---------------------------------------------------------------------------

#: The liability's columns that are benefits.
BENEFIT_LINES = tuple(line.column for line in _BENEFITS)
_YEAR_FLOWS = (*BENEFIT_LINES, *(line.column for line in _EXPENSES), CashFlow.PREMIUM.value)
_ASSET_FLOWS = (AssetFlow.INVESTMENT_INCOME.value, AssetFlow.INVESTMENT_EXPENSE.value, AssetFlow.IMR_AMORTIZATION.value,
                AssetFlow.DEFAULT_LOSS.value, AssetFlow.REALIZED_GAIN_LOSS.value, AssetFlow.REALIZED_LOSS_IN_INCOME.value)
_RESERVES = (ReserveItem.ALR.value, ReserveItem.DLR.value, ReserveItem.DEFICIENCY.value, ReserveItem.DEFERRED_PREMIUM.value, ReserveItem.TOTAL.value)


def run_by_year(run: AlmResult, scenario: str, months: np.ndarray, value: AssetBalance) -> pd.DataFrame:
    """One run's flows since the date before each of `months`, and its balances at them, with the
    assets by class at book or market `value`."""
    liability, assets, rows = run.liability_of(scenario), run.assets[scenario], run.scenario(scenario)
    flows = assets.total_by_month([c for c in _ASSET_FLOWS if c in assets.frame])
    nothing = pd.Series(np.zeros(len(rows)))
    out: Dict[str, np.ndarray] = {}
    # FORMULA-MAP: Step F1 — a flow of the year = its sum over the ALM months since the date before; the assets' ALM month t is asset month t + 1.
    for column in _YEAR_FLOWS:
        out[column] = year_totals(liability.get(column, nothing).to_numpy(dtype=float), months)
    for column in _ASSET_FLOWS:
        out[column] = year_totals(flows[column].to_numpy(dtype=float)[1:], months) if column in flows else np.zeros(len(months))
    for column in ("current_tax", "tax_on_imr", "dividend_paid"):
        out[column] = year_totals(rows.get(column, nothing).to_numpy(dtype=float), months)
    for column in _RESERVES:
        out[column] = liability.get(column, nothing).to_numpy(dtype=float)[months]
    out["imr_balance"] = rows[AssetBalance.IMR.value].to_numpy()[months]
    out["current_tax_payable"] = rows.get("current_tax_payable", nothing).to_numpy()[months]
    for column in (AssetBalance.BOOK_VALUE.value, AssetBalance.MARKET_VALUE.value):
        out[f"all_{column}"] = rows[f"asset_{column}"].to_numpy()[months]
    held = assets.frame[assets.frame["month"].isin(months)].pivot_table(index="month", columns="asset_class", values=value.value, aggfunc="sum")
    for line in ASSET_LINES:
        out[line.column] = held.get(line.column, pd.Series(0.0, index=months)).fillna(0.0).to_numpy(dtype=float)
    # FORMULA-MAP: Step F1 — cash at a balance sheet date = the cash account less that month's liability cash flow, which comes after it.
    out[AssetClass.CASH.value] = out[AssetClass.CASH.value] - operating_cash_flow(assets, run.inputs["dividends"].get(scenario))[months]
    return pd.DataFrame(out)


def _change(balance: pd.Series) -> pd.Series:
    """A balance's change since the date before; none for the first."""
    return balance.diff().fillna(0.0)


def _together(view: RegimeResult, name: str, value: AssetBalance) -> pd.DataFrame:
    """Step F1 for a block, or added up over the company's: a row for each scenario and date,
    beside the capital requirement's own figures."""
    capital = view.capital[name].frame
    pieces: List[pd.DataFrame] = []
    for scenario, at in capital.groupby("scenario", sort=False):
        months = at["month"].to_numpy()
        pieces.append(sum(run_by_year(run, scenario, months, value) for run in view.runs(name)))
    # FORMULA-MAP: Step F1 — a company's line = its blocks' added up, but for what is worked out on the company as a whole.
    return pd.concat(pieces, ignore_index=True)


# ---------------------------------------------------------------------------
# Step F2: US statutory
# ---------------------------------------------------------------------------

def _us(view: RegimeResult, name: str) -> pd.DataFrame:
    """The columns of every US line."""
    x, capital = _together(view, name, AssetBalance.BOOK_VALUE), view.capital[name].frame.reset_index(drop=True)
    by = capital["scenario"].to_numpy()

    def change(column: pd.Series) -> pd.Series:
        return column.groupby(by, sort=False, group_keys=False).apply(_change)
    out = pd.concat([capital[["scenario", "year", "month"]], x], axis=1)
    admitted, negative = capital["admitted_deferred_tax"], (-x["imr_balance"]).clip(lower=0.0)
    # FORMULA-MAP: Step F2 — total assets = invested assets at book value + deferred premiums + deferred tax and negative IMR that count.
    out["invested_assets"] = x[[line.column for line in ASSET_LINES]].sum(axis=1)
    out["deferred_tax_admitted"], out["deferred_tax_liability"] = admitted.clip(lower=0.0), (-admitted).clip(lower=0.0)
    out["negative_imr_admitted"], out["imr_liability"] = negative - capital["nonadmitted_imr"], x["imr_balance"].clip(lower=0.0)
    out["total_assets"] = out[["invested_assets", ReserveItem.DEFERRED_PREMIUM.value, "deferred_tax_admitted", "negative_imr_admitted"]].sum(axis=1)
    # FORMULA-MAP: Step F2 — surplus = total assets - reserves - IMR - tax owed - deferred tax liability.
    out["total_liabilities"] = out[[ReserveItem.ALR.value, ReserveItem.DEFICIENCY.value, ReserveItem.DLR.value, "imr_liability",
                                    "current_tax_payable", "deferred_tax_liability"]].sum(axis=1)
    out["surplus"] = out["total_assets"] - out["total_liabilities"]

    # FORMULA-MAP: Step F2 — net gain = premium + net investment income + IMR released - benefits - reserve increase - expenses - tax; net income is
    # after losses on defaults and sales.
    out["reserve_increase"] = change(x[ReserveItem.TOTAL.value])
    out["revenue"] = (x[CashFlow.PREMIUM.value] + x[AssetFlow.INVESTMENT_INCOME.value] - x[AssetFlow.INVESTMENT_EXPENSE.value]
                      + x[AssetFlow.IMR_AMORTIZATION.value])
    out["benefits_and_expenses"] = x[[line.column for line in (*_BENEFITS, *_EXPENSES)]].sum(axis=1) + out["reserve_increase"]
    out["gain_before_tax"] = out["revenue"] - out["benefits_and_expenses"]
    out["income_tax"] = x["current_tax"] - x["tax_on_imr"]
    out["net_gain"] = out["gain_before_tax"] - out["income_tax"]
    out["sale_losses"] = -x[AssetFlow.REALIZED_LOSS_IN_INCOME.value]
    out["net_income"] = out["net_gain"] - x[AssetFlow.DEFAULT_LOSS.value] - out["sale_losses"]

    # FORMULA-MAP: Step F2 — surplus at the end = at the start + net income + change in deferred tax that counts - increase in negative IMR that does
    # not - dividends.
    out["surplus_start"] = out["surplus"].groupby(by, sort=False).shift(1)
    out["change_in_deferred_tax"], out["change_in_nonadmitted_imr"] = change(admitted), change(capital["nonadmitted_imr"])
    out["dividend"] = x["dividend_paid"]

    risks = ["asset_risk", "interest_rate_risk", "insurance_risk", "business_risk"]
    out[[*risks, "rbc_after_covariance", "operational_risk", "authorized_control_level", "rbc_ratio", "required_capital",
         "excess_capital"]] = capital[
        [*risks, "rbc_after_covariance", "operational_risk", "authorized_control_level", "rbc_ratio", "required_capital", "excess_capital"]]
    out["covariance"] = capital[risks].sum(axis=1) - capital["rbc_after_covariance"]
    # FORMULA-MAP: Step F2 — ratio to the company action level = ratio to the authorized control level / 2.
    out["company_action_ratio"] = capital["rbc_ratio"] / 2.0
    return out


# ---------------------------------------------------------------------------
# Step F3: Bermuda
# ---------------------------------------------------------------------------

def _bermuda(view: RegimeResult, name: str) -> pd.DataFrame:
    """The columns of every Bermuda line."""
    x, capital = _together(view, name, AssetBalance.MARKET_VALUE), view.capital[name].frame.reset_index(drop=True)
    by = capital["scenario"].to_numpy()

    def change(column: pd.Series) -> pd.Series:
        return column.groupby(by, sort=False, group_keys=False).apply(_change)
    out = pd.concat([capital[["scenario", "year", "month"]], x], axis=1)
    # FORMULA-MAP: Step F3 — capital = assets at market value - best estimate - risk margin - tax owed - deferred tax liability.
    out["total_assets"] = x[[line.column for line in ASSET_LINES]].sum(axis=1)
    out["best_estimate"], out["risk_margin"] = capital["best_estimate"], capital["risk_margin"]
    out["technical_provisions"] = out["best_estimate"] + out["risk_margin"]
    out["deferred_tax_liability"] = -capital["deferred_tax"]
    out["total_liabilities"] = out["technical_provisions"] + out["current_tax_payable"] + out["deferred_tax_liability"]
    out["capital"] = out["total_assets"] - out["total_liabilities"]

    # FORMULA-MAP: Step F3 — net income = premium + investment income, gains and losses - benefits - expenses - increases in best estimate, risk
    # margin and tax.
    out["unrealized_gains"] = change(x["all_market_value"] - x["all_book_value"])
    out["revenue"] = (x[CashFlow.PREMIUM.value] + x[AssetFlow.INVESTMENT_INCOME.value] - x[AssetFlow.INVESTMENT_EXPENSE.value]
                      + x[AssetFlow.REALIZED_GAIN_LOSS.value] + out["unrealized_gains"] - x[AssetFlow.DEFAULT_LOSS.value])
    out["best_estimate_increase"], out["risk_margin_increase"] = change(out["best_estimate"]), change(out["risk_margin"])
    out["benefits_and_expenses"] = (x[[line.column for line in (*_BENEFITS, *_EXPENSES)]].sum(axis=1) + out["best_estimate_increase"]
                                    + out["risk_margin_increase"])
    out["gain_before_tax"] = out["revenue"] - out["benefits_and_expenses"]
    out["deferred_tax_increase"] = change(out["deferred_tax_liability"])
    out["net_income"] = out["gain_before_tax"] - x["current_tax"] - out["deferred_tax_increase"]
    # FORMULA-MAP: Step F3 — capital at the end = at the start + net income - dividends.
    out["capital_start"] = out["capital"].groupby(by, sort=False).shift(1)
    out["dividend"] = x["dividend_paid"]

    market, insurance = ["fixed_income", "concentration", "interest"], ["mortality", "morbidity", "longevity"]
    copied = [*market, "market_risk", *insurance, "insurance_risk", "basic_bscr", "operational_risk", "tax_relief", "bscr", "minimum_margin",
              "enhanced_capital_requirement", "bscr_ratio", "target_capital", "excess_capital"]
    out[copied] = capital[copied]
    weight = capital["lapse_weight"]
    # FORMULA-MAP: Step F3 — shown = lapse and expense risk x their phase-in weight, and the charge for other insurance risk they replace x the rest.
    out["lapse_charged"], out["expense_charged"] = weight * capital["lapse"], weight * capital["expense"]
    out["other_charged"] = (1.0 - weight) * capital["other"]
    phased = out[["lapse_charged", "expense_charged", "other_charged"]].sum(axis=1)
    out["market_offset"] = capital[market].sum(axis=1) - capital["market_risk"]
    out["insurance_offset"] = capital[insurance].sum(axis=1) + phased - capital["insurance_risk"]
    out["basic_offset"] = capital["market_risk"] + capital["insurance_risk"] - capital["basic_bscr"]
    out["phase_in"] = capital["before_relief"] - capital["basic_bscr"] - capital["operational_risk"]
    return out


def financial_statements(result: CompanyResult, regime: str, name: str = COMPANY) -> Statements:
    """The statements of a block, or of the company, in one regime (Steps F1 to F3)."""
    view = result[regime]
    if name not in view.capital:
        raise KeyError(f"No block {name!r}: there are {list(view.capital)}.")
    return Statements(regime, name, _us(view, name) if regime == "us" else _bermuda(view, name), LINES[regime])


# ---------------------------------------------------------------------------
# Step F4: do they reconcile?
# ---------------------------------------------------------------------------

def _checks(result: CompanyResult, regime: str, name: str) -> Dict[str, pd.Series]:
    """Each check's difference in dollars, by scenario and date."""
    s, capital = financial_statements(result, regime, name).frame, result[regime].capital[name].frame.reset_index(drop=True)
    later = s.groupby("scenario", sort=False).cumcount() > 0
    if regime == "us":
        moved = (s["surplus_start"] + s["net_income"] + s["change_in_deferred_tax"] - s["change_in_nonadmitted_imr"] - s["dividend"])
        return {
            "Surplus on the balance sheet = total adjusted capital": s["surplus"] - capital["total_adjusted_capital"],
            "Surplus at the start + the year's income and changes = at the end": (moved - s["surplus"])[later],
            "Assets by class = book value of all assets": s["invested_assets"] - s["all_book_value"],
            "Reserves by kind = total reserve": (s[ReserveItem.ALR.value] + s[ReserveItem.DEFICIENCY.value] + s[ReserveItem.DLR.value]
                                                 - s[ReserveItem.DEFERRED_PREMIUM.value] - s[ReserveItem.TOTAL.value]),
        }
    moved = s["capital_start"] + s["net_income"] - s["dividend"]
    return {
        "Capital on the balance sheet = capital in the BSCR": s["capital"] - capital["capital"],
        "Capital at the start + the year's income - dividends = at the end": (moved - s["capital"])[later],
        "Assets by class = market value in the BSCR": s["total_assets"] - capital["market_value"],
        "Tax owed = tax owed in the BSCR": s["current_tax_payable"] - capital["current_tax_payable"],
    }


def reconcile(result: CompanyResult) -> pd.DataFrame:
    """Whether the statements hold together (Step F4): for each regime, block and check, the largest
    difference in dollars over every scenario and year, and as a share of the assets."""
    rows = []
    for regime, view in result.regimes.items():
        for name in view.capital:
            assets = financial_statements(result, regime, name).frame["total_assets"].abs().max()
            for check, difference in _checks(result, regime, name).items():
                largest = float(difference.abs().max())
                # FORMULA-MAP: Step F4 — a statement reconciles when its largest difference is under 0.00001% of the assets.
                rows.append({"regime": regime, "name": name, "check": check, "largest_difference": largest,
                             "share_of_assets": largest / max(assets, 1.0), "holds": largest <= RECONCILES_WITHIN * max(assets, 1.0)})
        if result.best_estimates and regime == "bermuda":
            for name, best in result.best_estimates.items():
                found = view.capital[name].frame.query("month == 0")["best_estimate"]
                largest = float((found - best.bel).abs().max())
                rows.append({"regime": regime, "name": name, "check": "Best estimate at the valuation date = the scenario-based approach's",
                             "largest_difference": largest, "share_of_assets": largest / max(best.bel, 1.0),
                             "holds": largest <= 1e-6 * max(best.bel, 1.0)})
    return pd.DataFrame(rows)


__all__ = ["ASSET_LINES", "BENEFIT_LINES", "LINES", "Line", "Statements", "financial_statements", "reconcile", "run_by_year", "years_covered"]
