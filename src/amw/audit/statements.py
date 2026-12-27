"""
amw.audit.statements
====================
**Balance sheets and income statements in Excel, rolled forward month by month with the federal income tax (Steps S3, T2-T9 and F1-F3).**

Inputs : a company's results in one regime, before any dividend (`run_company`): for each block its opening balance sheet; each month's
         premiums, benefits, expenses and reserves; what its assets earn, lose and release from the IMR, and what the tax return takes from
         them; and the tax rules (`IncomeTax`).
Calc   : in Excel, one step in each cell:

           - for each block `<block> months`, a row for each month: cash flow, statutory earnings, the deduction of acquisition expenses,
             taxable income, the tax and what is owed of it, net income, and the assets and the IMR carried from one month to the next;
           - for each block `<block> tax years`, a row for each tax year: its acquisition expenses, and the losses carried back and forward;
           - `Deferred tax`, for the US, a row for each block at each year-end: the deferred tax and what of it reverses within 3 years and 1;
           - `Years`, a row for each block and the company at each year-end: every line of the statements.
Outputs: a workbook with the statements of any block or the company over the years, and of all of them side by side at one year-end.

**What follows a change.** Change a cash flow, a reserve or the tax rate, and income, tax, cash and surplus follow. The other assets, and
what all of them earn, are the run's: the workbook does not work out what more or less money would have earned. Run the company again
for that.

Upstream  : `amw.runner.company`, `amw.runner.statements` (the figures compared with), `amw.runner.alm`, `amw.runner.income_tax`;
            `company_sheets`, `limits`, `input_map`.
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps S3, T2-T9 and F1-F3; `docs/guide.md`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetClass, AssetFlow
from amw.core import MONTHS_PER_YEAR, CashFlow, ReserveItem, TaxItem
from amw.core.income_tax import CAPITAL_LOSS_YEARS_BACK, CAPITAL_LOSS_YEARS_FORWARD, OPERATING_LOSS_SHARE, IncomeTax
from amw.projection import ACQUISITION_MONTHS, ACQUISITION_MONTHS_BEFORE_2018
from amw.runner.alm import AlmResult, liability_series
from amw.runner.company import COMPANY, CompanyResult
from amw.runner.income_tax import DEFERRED_TAX_LIMITS, first_projected_month, opening_acquisition_expense
from amw.runner.statements import BENEFIT_LINES, LINES, financial_statements

from .company_sheets import Dates, difference_sheet, engine_sheet, input_table, lists_sheet, place_terms
from .input_map_company import BERMUDA_STATEMENTS, US_STATEMENTS
from .limits import deferred_tax_steps, imr_steps, limit_choices
from .sheets import Book, Comparison, Grid, Listed, largest, tidy
from .step_sheets import TOP, Col, Columns, DatedSheet, Given, NamedCells, Part, StepSheet, Term

_PREMIUM, _CAPITALIZED, _TAX_RESERVE = CashFlow.PREMIUM.value, TaxItem.ACQUISITION_CAPITALIZED.value, TaxItem.TAX_RESERVE.value
_EXPENSES = (CashFlow.COMMISSION.value, CashFlow.MAINT_EXPENSE.value, CashFlow.CLAIM_EXPENSE.value)
_POLICY, _DEFICIENCY, _CLAIMS, _DEFERRED_PREMIUM = (
    one.value for one in (ReserveItem.ALR, ReserveItem.DEFICIENCY, ReserveItem.DLR, ReserveItem.DEFERRED_PREMIUM))
_INCOME, _SPENT, _RELEASED, _LOST, _GAINS, _AT_A_LOSS = (one.value for one in (
    AssetFlow.INVESTMENT_INCOME, AssetFlow.INVESTMENT_EXPENSE, AssetFlow.IMR_AMORTIZATION, AssetFlow.DEFAULT_LOSS, AssetFlow.REALIZED_GAIN_LOSS,
    AssetFlow.REALIZED_LOSS_IN_INCOME))
_CASH = AssetClass.CASH.value
_CLASSES = tuple(one.value for one in AssetClass)
#: The statements shown, and the lines of capital under them.
_STATEMENTS = ("income statement", "balance sheet", "surplus account")
_CAPITAL = {
    "us": (("control_level", "Authorized control level", "dollars"), ("rbc_ratio", "Surplus over the authorized control level", "percent")),
    "bermuda": (("requirement", "Enhanced capital requirement", "dollars"),
                ("bscr_ratio", "Capital over the enhanced capital requirement", "percent")),
}
#: The inputs of a month that are flows during it, and balances at its end: a name, a heading.
_LABELS = {line.column: line.label for line in LINES["us"]["income statement"]}
_LIABILITY_FLOWS = (
    (_PREMIUM, "Premiums"), *((name, _LABELS[name]) for name in BENEFIT_LINES), (CashFlow.COMMISSION.value, "Commissions and premium taxes"),
    (CashFlow.MAINT_EXPENSE.value, "Maintenance expenses"), (CashFlow.CLAIM_EXPENSE.value, "Claim expenses"),
    (_CAPITALIZED, "Acquisition expense capitalized for tax"),
)
_ASSET_FLOWS = (
    (_INCOME, "Investment income"), (_SPENT, "Investment expenses"), (_RELEASED, "IMR released into income"), (_LOST, "Losses on defaults"),
    (_GAINS, "Gains and losses on sales"), (_AT_A_LOSS, "Of them losses that go to income (negative)"),
)
_TAX_FLOWS = (("taxable_investment_income", "Taxable investment income, less expenses"),
              ("ordinary_default_loss", "Losses on defaults that are ordinary"), ("capital_gains", "Net capital gain"))
_RESERVES = ((_POLICY, "Policy reserves"), (_DEFICIENCY, "Deficiency reserves"), (_CLAIMS, "Claim reserves and benefits due"),
             (_DEFERRED_PREMIUM, "Deferred premiums"), (_TAX_RESERVE, "Tax reserve"))
_BALANCES = (*_RESERVES, ("basis_difference", "Book value of assets over their tax basis"))
_OPENING = (("opening_book", "Assets at book value, at the start"), ("opening_imr", "IMR, at the start"))
#: The engine's monthly figures, for comparison only: the column of the inputs, what it is, and the column of the months it is compared with.
_ENGINE = (("engine_book", "Assets at book value", "book"), ("engine_imr", "IMR", "imr"), ("engine_tax", "Current tax", "current_tax"),
           ("engine_income", "Net income", "net_income"))
#: The Bermuda input that says what of the book value of the assets is not cash.
_OTHER_BOOK = "other_assets_at_book"
#: What of the deferred tax reverses soon: the end of the keys, the years, the months.
_SOON = (("3", "3 years", 36), ("1", "1 year", 12))
#: The first tax year whose acquisition expense is deducted over the longer period, and the months of a year's that fall in the year itself.
_LONGER_FROM, _OWN_MONTHS = 2018, 6
#: A dollar amount smaller than this is compared as if it were this big: each is the difference of balances of millions.
_LEAST = 1000.0

_HOW_TO = [
    "Statements: choose a scenario and a business (a block, or the company) to see its income statement, balance sheet and surplus account for every "
    "year.",
    "Side by side: the same lines for every block and the company, at the year-end chosen there.",
    "To follow the calculation, take a block. Its sheet of inputs has what the projection gives month by month. Its sheet of months carries the "
    "balance sheet forward from the opening one, with the tax return of the year to date. Its sheet of tax years has the acquisition expenses still "
    "to be deducted, and the losses carried back and forward.",
    "Then Years has the statements: each row is a business at a year-end, and each column a line or a step. For the company most lines add up its "
    "blocks'.",
    "Change an input (blue on yellow), or a tax rule on Choices, and income, tax, cash and surplus follow. The other assets and what they earn are "
    "the run's, so run the company again to see what more or less money earns.",
    "The Check sheet compares with the engine for the scenario chosen. After you change an input it shows what the change does.",
]
_SOURCES = [
    "Income tax: Internal Revenue Code Sections 11 (rate), 807 (tax reserves), 848 (acquisition expenses), 1211 and 1212 (capital losses), 172 "
    "(operating losses).",
    "Statutory accounting: NAIC SSAP No. 101 (deferred tax), SSAP No. 7 and INT 23-01 (interest maintenance reserve).",
    "docs/methods.md has the references for both regimes.",
]


def write_statements(path: Union[str, Path], result: CompanyResult, regime: str, title: str = "") -> Path:
    """Write the workbook for a company's statements in one regime, and give back where it is. Of a result with dividends it shows the
    company before them (`write_dividends` shows it after)."""
    return _StatementWorkbook(Path(path), result.before_dividends or result, regime,
                              title or f"{result.company.name}: statements, {'United States' if regime == 'us' else 'Bermuda'}").write()


# ---------------------------------------------------------------------------
# A block's months (Steps S3, T2, T3, T5, T6, T8 and T9)
# ---------------------------------------------------------------------------

def _month_parts(given: Sequence[Tuple[str, str]]) -> List[Part]:
    """A row is a month: flows during it, and balances at its end. The first row is the opening balance sheet, which no month comes before. `given`
    are the inputs, `{taxes.}` the block's tax years."""
    def of_year(key: str) -> str:
        return f"INDEX({{taxes.{key}_all}},{{year_row}})"
    at_once, alone = 'IF(Losses_at_once="yes",', 'IF(Stand_alone="yes",'
    return [
        Part("The month", "", (
            Col("tax_year", "Tax year", "integer", "The calendar year of the month.", f"INT((First_month+{{t}}-1)/{MONTHS_PER_YEAR})", width=9),
            Col("date", "Month-end", "date", "The last day of the month.", f"DATE({{tax_year}},MOD(First_month+{{t}}-1,{MONTHS_PER_YEAR})+2,0)",
                width=13),
            Col("no", "No. of the year-end", "integer", "The first on Lists that is not before it.", 'COUNTIF(Month_list,"<"&{t})+1', width=11),
            Col("row", "Row of the inputs", "integer", "Of the scenario chosen and the month.", "Month_start+{t}+1", width=11),
            Col("same_year", "Same tax year as a month before (1 = yes)", "integer", "", "IF({tax_year}={tax_year_before},1,0)", "0", width=13))),
        Part("What the projection gives", "S3", tuple(
            Col(name, heading, "dollars", "From the block's inputs, in the row given.", f"INDEX({{given.{name}_all}},{{row}})", again=i > 0)
            for i, (name, heading) in enumerate(given))),
        Part("Statutory earnings before tax", "S3", (
            Col("operating", "Operating cash flow", "dollars", "Premiums - benefits - expenses.",
                f"{{{_PREMIUM}}}-SUM({{benefit_lines}})-SUM({{expense_lines}})", ""),
            Col("net_investment", "Net investment income", "dollars", "Investment income - investment expenses.", f"{{{_INCOME}}}-{{{_SPENT}}}", ""),
            Col("reserve", "Statutory reserve, net of deferred premiums", "dollars", "Policy + deficiency + claim reserves - deferred premiums.",
                f"{{{_POLICY}}}+{{{_DEFICIENCY}}}+{{{_CLAIMS}}}-{{{_DEFERRED_PREMIUM}}}"),
            Col("reserve_increase", "Increase in the reserve", "dollars", "Now - a month earlier.", "{reserve}-{reserve_before}", ""),
            Col("earnings", "Statutory earnings before tax", "dollars",
                "Operating cash flow + net investment income + IMR released - defaults + losses that go to income (negative) - increase in the "
                "reserve.",
                f"{{operating}}+{{net_investment}}+{{{_RELEASED}}}-{{{_LOST}}}+{{{_AT_A_LOSS}}}-{{reserve_increase}}", ""))),
        Part("The deduction of acquisition expense", "T2", (
            Col("own_year", "Deducted of the month's own", "dollars", "The months that fall in the year itself / those it is deducted over.",
                f"{{{_CAPITALIZED}}}*Own_months/Spread", ""),
            Col("earlier_years", "Deducted of earlier years'", "dollars",
                "The monthly deduction of every tax year that has ended and is not yet all deducted.",
                "SUMPRODUCT({taxes.a_month_all}*({taxes.year_ends_all}<{t})*({taxes.ends_all}>={t}))", ""),
            Col("deducted", "Acquisition expense deducted", "dollars", "Both of them.", "{own_year}+{earlier_years}", ""),
            Col("undeducted", "Acquisition expense still to be deducted", "dollars", "A month earlier + capitalized - deducted.",
                f"{{undeducted_before}}+{{{_CAPITALIZED}}}-{{deducted}}", "SUM({taxes.left_at_start_all})"))),
        Part("Ordinary taxable income", "T3", (
            Col("tax_reserve_increase", "Increase in the tax reserve", "dollars", "Now - a month earlier.",
                f"{{{_TAX_RESERVE}}}-{{{_TAX_RESERVE}_before}}", ""),
            Col("ordinary", "Ordinary taxable income", "dollars", "Operating cash flow - increase in the tax reserve + acquisition expense "
                "capitalized - deducted + taxable investment income - ordinary default losses.",
                f"{{operating}}-{{tax_reserve_increase}}+{{{_CAPITALIZED}}}-{{deducted}}+{{taxable_investment_income}}-{{ordinary_default_loss}}",
                ""))),
        Part("The tax return of the year to date", "T5", (
            Col("ordinary_to_date", "Ordinary income to date", "dollars", "Of the tax year's months so far.",
                "{same_year}*{ordinary_to_date_before}+{ordinary}", "0"),
            Col("capital_to_date", "Net capital gain to date", "dollars", "Of the tax year's months so far.",
                "{same_year}*{capital_to_date_before}+{capital_gains}", "0"),
            Col("year_row", "Row of the tax year", "integer", "On the block's sheet of tax years.", "MATCH({tax_year},{taxes.t_all},0)", "",
                width=10),
            Col("year_losses", "Capital losses of earlier years", "dollars", "At the start of the year.", of_year("losses"), ""),
            Col("year_gains", "Gains open to a carryback", "dollars", "At the start of the year.", of_year("gains"), "", again=True),
            Col("year_operating_loss", "Operating losses of earlier years", "dollars", "At the start of the year.", of_year("operating_loss"), "",
                again=True),
            Col("losses_used", "Capital losses used", "dollars", "Of earlier years, against the gain to date.",
                at_once + "0,MIN(MAX({capital_to_date},0),{year_losses}))", ""),
            Col("losses_back", "Capital losses carried back", "dollars", "The loss to date, against gains of the 3 years before.",
                at_once + "0,MIN(MAX(-{capital_to_date},0),{year_gains}))", ""),
            Col("capital_counted", "Capital gain that counts", "dollars",
                "The gain to date - losses used. A loss, only when the company has other gains.",
                at_once + "{capital_to_date},MAX({capital_to_date},0)-{losses_used})", ""),
            Col("income_to_date", "Income to date", "dollars", "Ordinary income + the capital gain that counts.",
                "{ordinary_to_date}+{capital_counted}", ""),
            Col("operating_losses_used", "Operating losses used", "dollars", "Up to 80% of income, by a block that files on its own.",
                alone + "MIN({year_operating_loss},Loss_share*MAX({income_to_date},0)),0)", "0"),
            Col("taxable_to_date", "Taxable income to date", "dollars",
                "Income - losses used and carried back. A block on its own has no negative income.",
                alone + "MAX({income_to_date},0)-{operating_losses_used},{income_to_date})-{losses_back}", ""),
            Col("tax_to_date", "Tax to date", "dollars", "Rate x taxable income to date.", "Tax_rate*{taxable_to_date}", "0"),
            Col("operating_loss", "Operating losses not used yet", "dollars",
                "Of earlier years + this year's - used, for a block that files on its own.",
                alone + "{year_operating_loss}+MAX(-{income_to_date},0)-{operating_losses_used},0)", "0"),
            Col("used_since_start", "Operating losses used since the start", "dollars", "A month earlier + the change in what this year uses.",
                "{used_since_start_before}+{operating_losses_used}-{same_year}*{operating_losses_used_before}", "0"))),
        Part("The month's tax, and net income", "T5, T6, T8", (
            Col("current_tax", "Current tax", "dollars", "Tax to date - tax to date a month earlier, in the same year.",
                "{tax_to_date}-{same_year}*{tax_to_date_before}", ""),
            Col("tax_owed", "Income tax owed", "dollars", "The month's tax: it is paid the month after.", "{current_tax}", "0"),
            Col("tax_on_imr", "Tax on what goes into the IMR", "dollars", "Rate x (gains and losses on sales - those that go to income).",
                f"Tax_rate*({{{_GAINS}}}-{{{_AT_A_LOSS}}})", ""),
            Col("net_income", "Net income", "dollars", "Statutory earnings - current tax + tax on what goes into the IMR.",
                "{earnings}-{current_tax}+{tax_on_imr}", ""))),
        Part("The balance sheet, carried forward", "S3, T9", (
            Col("book", "Assets at book value", "dollars",
                "A month earlier + operating cash flow + net investment income - defaults + gains on sales - the tax owed a month earlier.",
                f"{{book_before}}+{{operating}}+{{net_investment}}-{{{_LOST}}}+{{{_GAINS}}}-{{tax_owed_before}}",
                "INDEX({given.opening_book_all},{row})"),
            Col("imr", "Interest maintenance reserve", "dollars", "A month earlier + gains and losses that go into it, after tax - released.",
                f"{{imr_before}}+{{{_GAINS}}}-{{{_AT_A_LOSS}}}-{{tax_on_imr}}-{{{_RELEASED}}}", "INDEX({given.opening_imr_all},{row})"))),
        Part("Less the engine's figures: 0 when the two agree", "", tuple(
            Col(f"off_{key}", heading, "tiny", "This sheet's - the engine's, from the inputs.", f"{{{own}}}-INDEX({{given.{key}_all}},{{row}})",
                None if own in ("book", "imr") else "", again=i > 0) for i, (key, heading, own) in enumerate(_ENGINE))),
    ]


# ---------------------------------------------------------------------------
# A block's tax years (Steps T2, T5 and T7)
# ---------------------------------------------------------------------------

def _tax_year_parts() -> List[Part]:
    """A row is a tax year, from the first one whose acquisition expense is still being deducted. What a year leaves for later ones is kept by its
    age, a capital loss for 5 years and a gain that a later loss can be carried back to for 3. The oldest stands first and is used first. `{months.}`
    are the block's months."""
    def of_months(key: str) -> str:
        return f"SUMIF({{months.tax_year_all}},{{t}},{{months.{key}_all}})"

    def by_age(name: str, new: str, used: str, oldest: int, what: str) -> Tuple[Col, ...]:
        """What is left of each earlier year's at the start of the row's year: a year ago it was a year younger, and the older ones were used
        first."""
        def left(age: int) -> str:
            younger = f"{{{name}_a{age - 1}_before}}"
            return f"{younger}-MIN({younger},MAX({{{used}_before}}-SUM({{{name}_over_a{age - 1}_before}}),0))"
        return tuple(Col(f"{name}_a{age}", f"From {age} year{'s' * (age > 1)} before", "dollars",
                         f"{what} of the year before." if age == 1 else "A year ago, less what was used of it: what the older ones did not cover.",
                         f"{{{new}_before}}" if age == 1 else left(age), "0", again=1 < age < oldest) for age in range(oldest, 0, -1))
    at_once, alone = 'IF(Losses_at_once="yes",', 'IF(Stand_alone="yes",'
    return [
        Part("Acquisition expense, by the year it was capitalized", "T2", (
            Col("opening_expense", "Capitalized before the projection", "dollars", "From the block's inputs.",
                "SUMIF({given.past_year_all},{t},{given.past_expense_all})"),
            Col("capitalized", "Capitalized in the projection", "dollars", "The year's months added up.", of_months(_CAPITALIZED)),
            Col("spread", "Months it is deducted over", "integer", "By the tax year, from Choices.", "IF({t}>=Spread_from,Spread,Spread_before)"),
            Col("year_ends", "The year's last month", "integer", "December, as a month of the projection.",
                f"{MONTHS_PER_YEAR}*({{t}}+1)-First_month"),
            Col("ends", "Last month of the deduction", "integer", "So many months on, less those that fall in the year itself.",
                "{year_ends}+{spread}-Own_months"),
            Col("a_month", "Deducted a month, after the year", "dollars", "What was capitalized / the months it is deducted over.",
                "({opening_expense}+{capitalized})/{spread}"),
            Col("left_at_start", "Still to be deducted at the start", "dollars", "Of what was capitalized before the projection, by the months left.",
                "{opening_expense}/{spread}*MAX({ends}-MAX({year_ends},0),0)"))),
        Part("The year's income", "T5", (
            Col("ordinary", "Ordinary income", "dollars", "The year's months added up.", of_months("ordinary")),
            Col("capital", "Net capital gain", "dollars", "The year's months added up.", of_months("capital_gains"), again=True))),
        Part("Capital losses of earlier years at the start of the year, the oldest first", "T5", (
            *by_age("loss", "new_loss", "losses_used", CAPITAL_LOSS_YEARS_FORWARD, "The loss carried forward"),
            Col("losses", "All of them", "dollars", "Added up.", "SUM({loss_ages})"))),
        Part("Gains of earlier years open to a carryback, the oldest first", "T5", (
            *by_age("gain", "new_gain", "losses_back", CAPITAL_LOSS_YEARS_BACK, "The gain taxed"),
            Col("gains", "All of them", "dollars", "Added up.", "SUM({gain_ages})", again=True))),
        Part("The year's tax return", "T5", (
            Col("losses_used", "Capital losses used", "dollars", "Of earlier years, against the year's gain.",
                at_once + "0,MIN(MAX({capital},0),{losses}))"),
            Col("losses_back", "Capital losses carried back", "dollars", "The year's loss, against gains of the 3 years before.",
                at_once + "0,MIN(MAX(-{capital},0),{gains}))"),
            Col("new_loss", "Capital loss carried forward", "dollars", "The year's loss - what is carried back.",
                at_once + "0,MAX(-{capital},0)-{losses_back})"),
            Col("capital_counted", "Capital gain that counts", "dollars",
                "The year's gain - losses used. A loss, only when the company has other gains.",
                at_once + "{capital},MAX({capital},0)-{losses_used})"),
            Col("income", "Income", "dollars", "Ordinary income + the capital gain that counts.", "{ordinary}+{capital_counted}"),
            Col("operating_loss", "Operating losses of earlier years", "dollars",
                "A year ago + that year's loss - what it used, for a block that files on its "
                "own.", alone + "{operating_loss_before}+MAX(-{income_before},0)-{operating_losses_used_before},0)", "0"),
            Col("operating_losses_used", "Operating losses used", "dollars", "Up to 80% of the year's income, by a block that files on its own.",
                alone + "MIN({operating_loss},Loss_share*MAX({income},0)),0)"),
            Col("taxable", "Taxable income", "dollars", "Income - losses used and carried back. A block on its own has no negative income.",
                alone + "MAX({income},0)-{operating_losses_used},{income})-{losses_back}"),
            Col("tax", "Tax of the year", "dollars", "Rate x taxable income.", "Tax_rate*{taxable}"),
            Col("new_gain", "Gain taxed, open to a carryback", "dollars",
                "The gain that counts. For a block on its own no more than its income after operating "
                "losses.", at_once + "0," + alone + "MIN({capital_counted},{taxable}+{losses_back}),{capital_counted}))"))),
    ]


def _deduction_amounts() -> List[Part]:
    """What of each tax year's acquisition expense is deducted soon after each year-end, for the deferred tax that reverses."""
    return [Part("Acquisition expense deducted after the year-end", "T7", (
        Col("by_then", "Deducted a month of what is capitalized by then", "dollars",
            "What was capitalized before the projection, and in it up to the date, / the months it is deducted "
            "over.", "({opening_expense}+IF(AND({no}>1,{t}<=YEAR({date})),{capitalized},0))/{spread}"),
        *(Col(f"months_{end}", f"Months of it in the {years} after", "integer",
              "From the date, or the end of the tax year, to the last month of the deduction "
              f"or {years} on.", f"MAX(MIN({{ends}},INDEX(Month_list,{{no}})+{months})-MAX({{year_ends}},INDEX(Month_list,{{no}})),0)",
              again=end != "3")
          for end, years, months in _SOON)))]


# ---------------------------------------------------------------------------
# The workbook
# ---------------------------------------------------------------------------

class _StatementWorkbook:
    """Writes the workbook."""

    def __init__(self, path: Path, result: CompanyResult, regime: str, title: str) -> None:
        self.view, self.us, self.regime, self.company = result[regime], regime == "us", regime, result.company
        self.blocks, self.tax = result.blocks, result.company.income_tax or IncomeTax(rate=0.0)
        self.businesses = [*self.blocks, COMPANY]
        self.runs: Dict[str, AlmResult] = dict(zip(self.blocks, self.view.runs()))
        self.engine = {name: financial_statements(result, regime, name).frame for name in self.businesses}
        whole = self.engine[COMPANY]
        self.scenarios = list(dict.fromkeys(whole["scenario"]))
        rows = whole[whole["scenario"] == self.scenarios[0]]
        month_ends = rows["month"].to_numpy(dtype=int)
        self.dates = [pd.Timestamp(self.company.valuation_date) if m == 0 else pd.Timestamp(int(y), 12, 31) for m, y in zip(month_ends, rows["year"])]
        self.of = Dates(self.businesses, self.scenarios, self.dates, month_ends)
        self.N = min(int(run.meta["horizon_months"]) for run in self.runs.values())
        self.B, self.D = len(self.blocks), len(self.dates)
        self.classes = [name for name in _CLASSES if name == _CASH or any(self.engine[block][name].abs().max() > 0 for block in self.blocks)]
        self.shown = {statement: [line for line in LINES[regime][statement] if line.total
                                  or any(frame[line.column].abs().max() > 0 for frame in self.engine.values())] for statement in _STATEMENTS}
        self.labels = {line.column: line.label for statement in _STATEMENTS for line in LINES[regime][statement]}
        seen = {line.column for lines in self.shown.values() for line in lines}
        self.benefits, self.expenses = ([name for name in names if name in seen] or [names[0]] for names in (BENEFIT_LINES, _EXPENSES))
        self.book = Book(path, title, "Carries every block's balance sheet forward month by month, works out its income tax, and puts together the "
                         "statements of each block and the company. It is the calculation of amw.runner (Steps S3, T2-T9 and F1-F3 of "
                         "docs/formula-map.md) worked out again in Excel, and the Check sheet shows that the two agree.", _HOW_TO, _SOURCES,
                         US_STATEMENTS if self.us else BERMUDA_STATEMENTS)
        self.tabs = self._tabs()
        self.taken: Dict[str, bool] = {}

    def _tabs(self) -> Dict[str, str]:
        """A short name for each block to start its sheets' names with: Excel takes 31 letters, and not all signs."""
        out: Dict[str, str] = {}
        for i, block in enumerate(self.blocks):
            name = re.sub(r"[^\w \-]", "", block)[:18].strip() or f"block {i + 1}"
            out[block] = name if name.lower() not in {used.lower() for used in out.values()} else f"{name[:15]} {i + 1}"
        return out

    def write(self) -> Path:
        """The results first, then the choices, each block's sheets, the year-ends and the check."""
        book = self.book
        over_years = book.sheet("Statements", "result", "The statements of the business chosen, year by year ($).",
                                "Balances are at each date, and income is since the date before.", (56, *[16] * self.D))
        side_by_side = book.sheet("Side by side", "result", "The statements of every block and the company at the year-end chosen ($).",
                                  widths=(56, *[16] * (self.B + 1)))
        book.choice(over_years, 3, "Scenario", self.scenarios[0], "text", "Scenario", "=Scenario_list")
        book.choice(over_years, 4, "Business", COMPANY, "text", "Business", "=Business_list")
        book.choice(side_by_side, 3, "Year-end", self.dates[min(1, self.D - 1)], "date", "Year_end", "=Year_end_list")
        self._choices()
        lists_sheet(book, (("Scenario", "Scenario_list", self.scenarios, "text"), ("Business", "Business_list", self.businesses, "text"),
                           ("Year-end", "Year_end_list", self.dates, "date"),
                           ("Its month of the projection", "Month_list", self.of.months, "integer")))
        self.sheets: Dict[str, Union[StepSheet,
                                     Columns]] = {}                        # each block's inputs, months and tax years, by their names in formulas
        for e, block in enumerate(self.blocks):
            self._block(e, block)
        self._year_ends()
        if self.us:
            self._deferred_tax()
        self._years()
        self._over_years(over_years)
        self._side_by_side(side_by_side)
        book.check(self._compare())
        return book.close()

    # -- choices -------------------------------------------------------------------------------------

    def _choices(self) -> None:
        """The tax rules and limits, and what the choices stand for in the tables."""
        run, yes_no = next(iter(self.runs.values())), ("yes", "no")
        of_first = Grid(f"{self.tabs[self.blocks[0]]} inputs", TOP, 0, len(self.scenarios) * (self.N + 1))
        cells = NamedCells(self.book, "Choices", "input",
                           "The tax rules, the limits on what counts in surplus, and what the choices on the first two sheets stand for.",
                           headings=("Choice", "Value", "Name", "What it does"))
        cells.part("The tax return", "T5")
        cells.givens((
            Given("Valuation_date", "Valuation date", self.dates[0], "date", "It sets the tax years."),
            Given("Tax_rate", "Corporate income tax rate", self.tax.rate, "percent", "Section 11. Zero: before tax."),
            Given("Stand_alone", "Each block files a tax return on its own", "yes" if self.tax.stand_alone else "no", "text",
                  "Yes: it carries operating losses forward. No: the company has other income to use them against at once.", yes_no),
            Given("Losses_at_once", "The company has other gains to use capital losses against", "yes" if self.tax.capital_losses_at_once else "no",
                  "text",
                  "No: a block's own gains only, 3 years back and 5 forward.", yes_no),
            Given("Loss_share", "Most of a year's income that operating losses can offset", OPERATING_LOSS_SHARE, "percent", "Section 172(a)(2).")))
        cells.part("The deduction of acquisition expense", "T2")
        cells.givens((
            Given("Spread", "Months it is deducted over", ACQUISITION_MONTHS, "integer", "Section 848(a)."),
            Given("Spread_before", "The same for earlier tax years", ACQUISITION_MONTHS_BEFORE_2018, "integer",
                  "Section 848(a) before Public Law 115-97."),
            Given("Spread_from", "The first tax year with the longer period", _LONGER_FROM, "integer", "Public Law 115-97."),
            Given("Own_months", "Months of it that fall in the year itself", _OWN_MONTHS, "integer",
                  "The deduction starts in July: Section 848(a)(2).")))
        if self.us:
            given = run.meta.get("rbc_ratio", 0.0)
            cells.part("What counts of a negative interest maintenance reserve and of deferred tax", "T7, T9")
            cells.givens(limit_choices(run.inputs["run"]["imr_limits"], 0.0 if given == "calculated" else float(given)))
        cells.part("The choices on Statements and Side by side, as places in the tables")
        cells.terms([
            *place_terms((("Scenario_no", "Number of the scenario chosen", "Scenario", "Scenario_list"),
                          ("Business_no", "Number of the business chosen", "Business", "Business_list"),
                          ("Year_no", "Number of the year-end shown side by side", "Year_end", "Year_end_list"))),
            Term("Months", "How many months are projected", f"COUNTIF({of_first.block()},Scenario)-1",
                 how="The rows of the scenario on the first block's inputs, less the one of the opening balance sheet."),
            Term("Month_start", "Rows of a block's inputs before the scenario chosen", "(Scenario_no-1)*(Months+1)",
                 how="A sheet of inputs has a row for the opening balance sheet and each month of each scenario."),
            Term("First_month", "The first projected month, counted from year 0",
                 f"{MONTHS_PER_YEAR}*YEAR(Valuation_date+15)+MONTH(Valuation_date+15)-1",
                 how="12 x year + month - 1 of the day 15 days after the valuation date: January for a December 31 valuation.")])

    # -- a block -------------------------------------------------------------------------------------

    def _month_inputs(self, run: AlmResult) -> pd.DataFrame:
        """What the run gives for every scenario and month. A row has the flows during a month and the balances at its end; the first is
        the opening balance sheet. The liability's month `t` is over at the end of the assets' month `t + 1`."""
        tables, n = [], self.N + 1
        for scenario in self.scenarios:
            liability, assets, rows = run.liability_of(scenario), run.assets[scenario], run.scenario(scenario)
            totals = assets.total_by_month([name for name, _ in _ASSET_FLOWS if name in assets.frame]).sort_values("month")
            table = pd.DataFrame({"scenario": scenario, "month": np.arange(n)})

            def during(values: pd.Series) -> np.ndarray:
                return np.concatenate([[0.0], values.to_numpy(dtype=float)[: n - 1]])
            nothing = pd.Series(np.zeros(n))
            for name, _ in _LIABILITY_FLOWS:
                table[name] = during(liability.get(name, nothing))
            for name, _ in _ASSET_FLOWS:
                table[name] = totals[name].to_numpy(dtype=float)[:n] if name in totals else 0.0
            for name in (*(name for name, _ in _TAX_FLOWS), "basis_difference"):
                table[name] = 0.0 if assets.income_tax is None else assets.income_tax[name].to_numpy(dtype=float)[:n]
            for name, _ in _RESERVES:
                table[name] = liability.get(name, nothing).to_numpy(dtype=float)[:n]
            table["opening_book"], table["opening_imr"] = np.nan, np.nan
            table.loc[0, ["opening_book", "opening_imr"]] = rows["asset_book_value"].iloc[0], rows["imr_balance"].iloc[0]
            table["engine_book"], table["engine_imr"] = rows["asset_book_value"].to_numpy()[:n], rows["imr_balance"].to_numpy()[:n]
            table["engine_tax"] = during(rows.get("current_tax", nothing))
            table["engine_income"] = during(rows["net_income"] if "net_income" in rows else rows["statutory_earnings"])
            tables.append(table)
        return pd.concat(tables, ignore_index=True)

    def _block(self, e: int, block: str) -> None:
        """A block's three sheets: its inputs, its months and its tax years. The `Read me` sheet and the `Formula list` have those of the first block
        for all."""
        tab, run = self.tabs[block], self.runs[block]
        months, given = self._month_inputs(run), [(name, heading) for name, heading in (*_LIABILITY_FLOWS, *_ASSET_FLOWS, *_TAX_FLOWS, *_BALANCES)
                                                  if name not in (*BENEFIT_LINES, *_EXPENSES) or name in (*self.benefits, *self.expenses)]
        rules = run.inputs["run"]["income_tax"]
        past = opening_acquisition_expense(self._liability(run, self.scenarios[0]), rules) if rules is not None and rules.rate else {}
        first = (first_projected_month(self.dates[0]) - 1) // MONTHS_PER_YEAR
        years = range(min([*past, first]), (first_projected_month(self.dates[0]) + self.N - 1) // MONTHS_PER_YEAR + 1)
        inputs = self._inputs_sheet(e, block, months, given, past or {first: 0.0})

        def told(text: str) -> str:
            return "" if e else f"{text} The other blocks have one like it." if self.B > 1 else text
        dated = {"amounts": _deduction_amounts(), "dates": self.D} if self.us else {}
        holds = f"{block} in the scenario chosen: a row for each month, a column for each step ($)."
        by_month = StepSheet(self.book, f"{tab} months", holds,
                             "Flows are during the month and balances at its end. The first row is the opening balance sheet.",
                             "Month", _month_parts(given), self.N + 1, width=16, height=66, listed=told(holds), frozen=3)
        holds = f"{block} in the scenario chosen: acquisition expenses by the year they were capitalized, and the tax return of each year ($)."
        by_year: StepSheet = (DatedSheet if self.us else StepSheet)(
            self.book, f"{tab} tax years", holds, "The last year may be cut short by the end of the projection.", "Tax year", _tax_year_parts(),
            rows=len(years), start=years[0], opening=[years[0]], width=15, listed=told(holds), **dated)
        by_month.together("benefit_lines", self.benefits[0], self.benefits[-1])
        by_month.together("expense_lines", self.expenses[0], self.expenses[-1])
        for name, oldest in (("loss", CAPITAL_LOSS_YEARS_FORWARD), ("gain", CAPITAL_LOSS_YEARS_BACK)):
            by_year.together(f"{name}_ages", f"{name}_a{oldest}", f"{name}_a1")
            for age in range(1, oldest):
                by_year.together(f"{name}_over_a{age}", f"{name}_a{oldest}", f"{name}_a{age + 1}")
        by_month.write(given=inputs, taxes=by_year)
        by_year.write(given=inputs, months=by_month)
        self.sheets.update({f"given_{e}": inputs, f"months_{e}": by_month, f"taxes_{e}": by_year})

    def _inputs_sheet(self, e: int, block: str, table: pd.DataFrame, given: Sequence[Tuple[str, str]], past: Mapping[int, float]) -> Columns:
        """What the projection gives for a block, month by month in every scenario, and the acquisition expense it capitalized before."""
        book, sheet, n = self.book, f"{self.tabs[block]} inputs", len(table)
        columns = [*(("input", name, heading) for name, heading in (*given, *_OPENING)),
                   *(("engine", name, f"The engine's: {heading}") for name, heading, _ in _ENGINE)]
        holds = f"What the projection gives for {block}, month by month in every scenario ($)."
        ws = book.sheet(sheet, "input", holds,
                        "Flows are during the month and balances at its end. The first row of a scenario is the opening balance sheet.",
                        (14, 8, *[15] * len(columns), 4, 10, 22), "" if e else f"{holds}{' The other blocks have one like it.' * (self.B > 1)}")
        book.headings(ws, TOP - 1, ["Scenario", "Month", *[heading for _, _, heading in columns]], figures=1)
        ws.set_row(TOP - 1, 67)
        book.values(ws, Grid(sheet, TOP, 0, n), table["scenario"], role="calc")
        book.values(ws, Grid(sheet, TOP, 1, n), table["month"], "integer", "calc")
        grids: Dict[str, Grid] = {}
        for j, (role, name, heading) in enumerate(columns):
            grids[name] = Grid(sheet, TOP, 2 + j, n)
            book.values(ws, grids[name], table[name], "dollars", role)
            if role == "input":
                self._takes(f"Months.{name}", heading, grids[name])
        left = 3 + len(columns)
        book.headings(ws, TOP - 1, ["Tax year", "Acquisition expense capitalized before the projection"], left, figures=0)
        grids["past_year"], grids["past_expense"] = Grid(sheet, TOP, left, len(past)), Grid(sheet, TOP, left + 1, len(past))
        book.values(ws, grids["past_year"], sorted(past), "integer")
        book.values(ws, grids["past_expense"], [past[year] for year in sorted(past)], "dollars")
        self._takes("Past acquisition expense", "Acquisition expense capitalized before the projection", Grid(sheet, TOP, left, len(past), 2))
        ws.freeze_panes(TOP, 2)
        return Columns(grids)

    def _takes(self, key: str, heading: str, cells: Grid) -> None:
        """An input that every block has: on the input map once, with the cells of the first block."""
        if key not in self.taken:
            self.taken[key] = True
            self.book.takes(key, f"Each block's inputs: {heading}", cells)

    @staticmethod
    def _liability(run: AlmResult, scenario: str) -> Any:
        """The liability projection behind a run, in full."""
        given = run.inputs["run"]["liability"]
        return given[scenario] if isinstance(given, dict) else given

    # -- the year-ends ---------------------------------------------------------------------------------

    def _year_ends(self) -> None:
        """What is not worked out month by month: the assets other than cash, how much of the reserve difference is left later, and the
        regime's own figures, for each business at every year-end of every scenario."""
        us = self.us
        self.others = [name for name in self.classes if name != _CASH]
        more = ((*((f"later_{end}", f"Statutory less tax reserve, {years} later") for end, years, _ in _SOON),
                 ("control_level", "Authorized control level"))
                if us else ((_OTHER_BOOK, "Assets other than cash, at book value"), ("best_estimate", "Best estimate"),
                            ("risk_margin", "Risk margin"),
                            ("deferred_tax", "Deferred tax on the economic balance sheet"), ("requirement", "Enhanced capital requirement")))
        tables = {}
        for name in self.businesses:
            capital, frame = self.view.capital[name].frame.reset_index(drop=True), self.engine[name]
            table = pd.DataFrame(index=range(self.of.by_block))
            if name != COMPANY:
                table[self.others] = frame[self.others].to_numpy()
            if us:
                table["control_level"] = capital["authorized_control_level"]
                if name != COMPANY and self.tax.rate:
                    for (end, _, _), values in zip(_SOON, self._later(self.runs[name])):
                        table[f"later_{end}"] = values
            else:
                table = table.assign(**{one: capital[one] for one in ("best_estimate", "risk_margin", "deferred_tax")},
                                     requirement=capital["enhanced_capital_requirement"])
                if name != COMPANY:
                    run = self.runs[name].frame
                    table[_OTHER_BOOK] = run.loc[run["month"].isin(self.of.months), "asset_book_value"].to_numpy() - frame[_CASH].to_numpy()
            tables[name] = table
        self.sheets["ends"] = input_table(
            self.book, "Year-ends",
            f"Assets other than cash at {'book' if us else 'market'} value, and other figures of the run, for each business at every year-end of "
            "every scenario ($).", "", self.of, [*((name, self.labels[name]) for name in self.others), *more], tables, who="Business")

    def _later(self, run: AlmResult) -> List[np.ndarray]:
        """The statutory less the tax reserve 3 years and 1 year after each year-end, which can be after the run ends."""
        out: Tuple[List[np.ndarray], List[np.ndarray]] = ([], [])
        for scenario in self.scenarios:
            series = liability_series(self._liability(run, scenario))
            difference = (series[ReserveItem.TOTAL.value] - series[_TAX_RESERVE]).to_numpy(dtype=float)
            for found, (_, months, _) in zip(out, DEFERRED_TAX_LIMITS):
                found.append(difference[np.minimum(self.of.months + months, len(difference) - 1)])
        return [np.concatenate(found) for found in out]

    def _place(self) -> Part:
        """The columns that say which business and year-end a row is, and which row of the inputs it reads."""
        return Part("The business and the year-end", "", (
            Col("business", "Business", "label", "", "", width=26), Col("no", "No. of the year-end", "integer", "", "", width=11),
            Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,{no})", width=13),
            Col("month", "Month of the projection", "integer", "From Lists.", "INDEX(Month_list,{no})", width=11),
            Col("row", "Row of Year-ends", "integer", "Of the business, the scenario chosen and the year-end.",
                "INT(({t}-1)/Year_ends)*Scenarios*Year_ends+Scenario_start+{no}", width=11)))

    def _placed(self, sheet: StepSheet) -> None:
        """Fill in which business and year-end each row is."""
        sheet.fill_in("business", [self.businesses[row // self.D] for row in range(sheet.rows)])
        sheet.fill_in("no", [row % self.D + 1 for row in range(sheet.rows)])

    def _own(self, key: str, heading: str, words: str, formula: str, kind: str = "dollars", added: bool = False, opening: bool = True,
             again: bool = False) -> Col:
        """A column with a row for each business at each year-end. `{months.}` and `{taxes.}` in its formula are the row's block's own sheets. If it
        is `added`, the company's is its blocks' added up. Without an `opening` the first year-end has none."""
        last = self.B * self.D - 1

        def of_row(row: int) -> str:
            e, d = divmod(row, self.D)
            if added and e == self.B:
                return f"SUMIF({{no[$0:{last}]}},{{no}},{{{key}[$0:{last}]}})"
            return formula.replace("{months.", f"{{months_{e}.").replace("{taxes.", f"{{taxes_{e}.").replace("{d}", str(d + 1))
        return Col(key, heading, kind, f"{words}{' The company: its blocks added up.' * added}", of_row, None if opening else "", again=again)

    def _deferred_tax(self) -> None:
        """Step T7 for each block at each year-end: the deferred tax, and what of it reverses within 3 years and within 1."""
        def at(key: str, month: str = "{month}") -> str:
            return f"INDEX({{months.{key}_all}},{month}+1)"
        now = [Part("What the tax return has yet to count", "T7", (
            self._own("difference", "Statutory less tax reserve", "From the block's months.", f"{at('reserve')}-{at(_TAX_RESERVE)}"),
            self._own("undeducted", "Acquisition expense still to be deducted", "From the block's months.", at("undeducted")),
            self._own("over_basis", "Assets at book value over their tax basis", "From the block's months.", at("basis_difference")),
            self._own("operating_loss", "Operating losses not used yet", "From the block's months.", at("operating_loss")),
            Col("deferred", "Deferred tax, all of it", "dollars",
                "Rate x (reserve difference + acquisition expense - assets over tax basis + operating losses).",
                "Tax_rate*({difference}+{undeducted}-{over_basis}+{operating_loss})")))]
        soon = [Part(f"What of it reverses within {years}", "T7", (
            Col(f"then_{end}", f"The month {years} later", "integer", "Or the last one projected.", f"MIN({{month}}+{months},Months)",
                again=end != "3"),
            Col(f"later_{end}", f"Statutory less tax reserve, {years} later", "dollars", "From Year-ends.",
                f"INDEX({{ends.later_{end}_all}},{{row}})",
                again=end != "3"),
            Col(f"fall_{end}", "Fall in the reserve difference", "dollars", "Between nothing and the difference itself: the middle one of the three.",
                f"MEDIAN({{difference}}-{{later_{end}}},0,{{difference}})", again=end != "3"),
            self._own(f"deducted_{end}", "Acquisition expense deducted", "Deducted a month x months, for each tax year, from the block's tax years.",
                      f"SUMPRODUCT({{taxes.by_then_at_{{d}}_all}},{{taxes.months_{end}_at_{{d}}_all}})", again=end != "3"),
            self._own(f"basis_{end}", "Fall in assets over tax basis", "Now - at that month, from the block's months.",
                      f"{{over_basis}}-{at('basis_difference', f'{{then_{end}}}')}", again=end != "3"),
            self._own(f"used_{end}", "Operating losses used", "From now to that month, and no more than there are now.",
                      f"MIN({{operating_loss}},{at('used_since_start', f'{{then_{end}}}')}-{at('used_since_start')})", again=end != "3"),
            Col(f"soon_{end}", f"Deferred tax that reverses within {years}", "dollars",
                "Rate x (fall in the reserve difference + acquisition expense - fall in assets over tax basis + operating "
                "losses).", f"Tax_rate*({{fall_{end}}}+{{deducted_{end}}}-{{basis_{end}}}+{{used_{end}}})",
                again=end != "3")))
            for end, years, months in _SOON]
        dated = {}
        for e in range(self.B):                                                              # a column of the tax years for each year-end
            taxes = self.sheets[f"taxes_{e}"]
            for key in ("by_then", *(f"months_{end}" for end, _, _ in _SOON)):
                cells = taxes.grids[key]
                dated.update({(e, f"{key}_at_{d + 1}"): Grid(cells.sheet, cells.top, cells.left + d, cells.rows) for d in range(self.D)})
        sheet = StepSheet(self.book, "Deferred tax", "Each block's deferred tax at each year-end, and what of it reverses soon enough to count ($).",
                          "", "No.",
                          [self._place(), *now, *soon], self.B * self.D, width=16, height=66, start=1, frozen=4)
        self._placed(sheet)
        sheet.write(ends=self.sheets["ends"], **{f"months_{e}": self.sheets[f"months_{e}"] for e in range(self.B)},
                    **{f"taxes_{e}": Columns({key: cells for (block, key), cells in dated.items() if block == e}) for e in range(self.B)})
        self.sheets["deferred"] = sheet

    # -- the statements by year (Steps T7, T9 and F1 to F3) ---------------------------------------------------

    def _balance(self, key: str, heading: str, of: str, again: bool = True) -> Col:
        """A balance at the year-end, from the block's months."""
        return self._own(key, heading, "From the block's months.", f"INDEX({{months.{of}_all}},{{month}}+1)", added=True, again=again)

    def _flow(self, key: str, again: bool = True, heading: str = "") -> Col:
        """A flow of the year: its months added up."""
        label = heading or self.labels[key].removeprefix("Less: ")
        return self._own(key, label[0].upper() + label[1:], "The year's months added up.",
                         f"SUMIF({{months.no_all}},{{no}},{{months.{key}_all}})", added=True, opening=False, again=again)

    def _change(self, key: str, heading: str, of: str) -> Col:
        """The change in a balance since the year-end before."""
        return self._own(key, heading, "Now - a year-end earlier.", f"{{{of}}}-{{{of}_before}}", opening=False)

    def _line(self, key: str, heading: str, words: str, formula: str) -> Col:
        """A line of the year worked out from others."""
        return self._own(key, heading, words, formula, opening=False)

    def _at_year_end(self, key: str, heading: str, of: str = "", again: bool = False, added: bool = False) -> Col:
        """A figure of `Year-ends`, for the scenario chosen."""
        return self._own(key, heading, "From Year-ends, in the row given.", f"INDEX({{ends.{of or key}_all}},{{row}})", added=added, again=again)

    def _years(self) -> None:
        """The sheet with every line of the statements: a row for each business at each year-end."""
        parts = self._us_parts() if self.us else self._bermuda_parts()
        sheet = self.years = StepSheet(
            self.book, "Years", "Every line of the statements for the scenario chosen: a row for each block and the company at each year-end ($).",
            "Balances are at the year-end, and flows since the one before.", "No.", [self._place(), *parts], (self.B + 1) * self.D, width=16,
            height=66,
            start=1, frozen=4, opening=range(1, (self.B + 1) * self.D, self.D))
        self._placed(sheet)
        for key, names in (("other_assets", self.others), ("every_class", [*self.others, _CASH]), ("benefit_lines", self.benefits),
                           ("expense_lines", self.expenses)):
            if names:
                sheet.together(key, names[0], names[-1])
        sheet.write(**self.sheets)

    def _assets(self, all_of_it: Col) -> Part:
        """The assets, by class."""
        others = tuple(self._at_year_end(name, self.labels[name], again=i > 0, added=True) for i, name in enumerate(self.others))
        if self.us:
            return Part("Assets at book value", "F1, F2", (all_of_it, *others, Col(
                _CASH, self.labels[_CASH], "dollars", "What the other assets leave of it.",
                "{invested_assets}" + "-SUM({other_assets})" * bool(others))))
        return Part("Assets at market value", "F1, F3", (all_of_it, *others, self._own(
            _CASH, self.labels[_CASH], "Assets at book value - the book value of the others, from Year-ends.",
            f"{{book}}-INDEX({{ends.{_OTHER_BOOK}_all}},{{row}})", added=True)))

    def _us_parts(self) -> List[Part]:
        """Step F2: every line of the US statements, with how much of the deferred tax and of a negative IMR counts."""
        reserves = f"{{{_POLICY}}}+{{{_DEFICIENCY}}}+{{{_CLAIMS}}}"
        return [
            self._assets(self._balance("invested_assets", "Invested assets at book value", "book", again=False)),
            Part("Reserves and tax owed", "F1", (
                *(self._balance(name, heading, name) for name, heading in _RESERVES[:4]),
                Col("reserve", "Reserves, net of deferred premiums", "dollars", "Policy + deficiency + claim reserves - deferred premiums.",
                    f"{reserves}-{{{_DEFERRED_PREMIUM}}}"),
                self._balance("imr", "Interest maintenance reserve", "imr"), self._balance("current_tax_payable", "Income tax owed", "tax_owed"),
                Col("before_limits", "Surplus before limits", "dollars", "Assets - reserves - IMR - tax owed.",
                    "{invested_assets}-{reserve}-{imr}-{current_tax_payable}"))),
            Part("Deferred tax", "T7", (
                self._own("deferred", "Deferred tax, all of it", "From Deferred tax.", "{deferred.deferred}", added=True),
                *(self._own(f"soon_{end}", f"What reverses within {years}", "From Deferred tax.", f"{{deferred.soon_{end}}}", added=True, again=True)
                  for end, years, _ in _SOON),
                self._at_year_end("control_level", "Authorized control level"))),
            Part("How much of a negative interest maintenance reserve counts", "T9", imr_steps("{imr}", "{before_limits}", "{control_level}")),
            Part("How much of the deferred tax counts", "T7", deferred_tax_steps("{deferred}", "{soon_3}", "{soon_1}", "{control_level}")),
            Part("The balance sheet", "F2", (
                Col("deferred_tax_admitted", "Deferred tax that counts, an asset", "dollars", "When it is one.", "MAX({admitted_deferred_tax},0)"),
                Col("negative_imr_admitted", "Negative IMR that counts", "dollars", "Negative IMR - what does not count.",
                    "{imr_asset}-{nonadmitted_imr}"),
                Col("total_assets", "Total assets", "dollars", "Invested assets + deferred premiums + deferred tax and negative IMR that count.",
                    f"{{invested_assets}}+{{{_DEFERRED_PREMIUM}}}+{{deferred_tax_admitted}}+{{negative_imr_admitted}}"),
                Col("imr_liability", "Interest maintenance reserve, a liability", "dollars", "When it is one.", "MAX({imr},0)"),
                Col("deferred_tax_liability", "Deferred tax liability", "dollars", "When it is one.", "MAX(-{admitted_deferred_tax},0)"),
                Col("total_liabilities", "Total liabilities", "dollars",
                    "Policy + deficiency + claim reserves + IMR + tax owed + deferred tax liability.",
                    f"{reserves}+{{imr_liability}}+{{current_tax_payable}}+{{deferred_tax_liability}}"),
                Col("surplus", "Capital and surplus", "dollars", "Total assets - total liabilities.", "{total_assets}-{total_liabilities}"))),
            Part("The income statement", "F1, F2", (
                self._flow(_PREMIUM, again=False), *(self._flow(name) for name in (_INCOME, _SPENT, _RELEASED)),
                self._line("revenue", "Total revenue", "Premiums + investment income - expenses + IMR released.",
                           f"{{{_PREMIUM}}}+{{{_INCOME}}}-{{{_SPENT}}}+{{{_RELEASED}}}"),
                *(self._flow(name) for name in self.benefits), self._change("reserve_increase", "Increase in reserves, net of deferred premiums",
                                                                            "reserve"),
                *(self._flow(name) for name in self.expenses),
                self._line("benefits_and_expenses", "Total benefits and expenses", "Benefits + increase in reserves + expenses.",
                           "SUM({benefit_lines})+{reserve_increase}+SUM({expense_lines})"),
                self._line("gain_before_tax", "Gain from operations before tax", "Revenue - benefits and expenses.",
                           "{revenue}-{benefits_and_expenses}"),
                self._flow("current_tax", heading="Current tax"), self._flow("tax_on_imr", heading="Tax on what goes into the IMR"),
                self._line("income_tax", "Federal income tax", "Current tax - tax on what goes into the IMR.", "{current_tax}-{tax_on_imr}"),
                self._line("net_gain", "Net gain from operations", "Gain before tax - tax.", "{gain_before_tax}-{income_tax}"),
                self._flow(_LOST), self._own("sale_losses", "Losses on sales not held in the IMR",
                                             "The year's months added up, with the sign changed.",
                                             f"-SUMIF({{months.no_all}},{{no}},{{months.{_AT_A_LOSS}_all}})", added=True, opening=False),
                self._line("net_income", "Net income", "Net gain - losses on defaults and sales.", f"{{net_gain}}-{{{_LOST}}}-{{sale_losses}}"))),
            Part("The surplus account", "F2", (
                self._line("surplus_start", "Surplus at the start of the year", "A year-end earlier.", "{surplus_before}"),
                self._change("change_in_deferred_tax", "Change in deferred tax that counts", "admitted_deferred_tax"),
                self._change("change_in_nonadmitted_imr", "Increase in negative IMR that does not count", "nonadmitted_imr"),
                self._own("unexplained", "Surplus the account does not explain",
                          "Surplus - (at the start + net income + change in deferred tax that counts - increase in negative IMR that does not): 0.",
                          "{surplus}-({surplus_start}+{net_income}+{change_in_deferred_tax}-{change_in_nonadmitted_imr})", "tiny", opening=False),
                Col("rbc_ratio", "Surplus over the authorized control level", "percent", "Surplus / authorized control level.",
                    "IF({control_level}>0,{surplus}/{control_level},0)"))),
        ]

    def _bermuda_parts(self) -> List[Part]:
        """Step F3: every line of the Bermuda statements, on the economic balance sheet."""
        return [
            self._assets(self._balance("book", "Assets at book value", "book", again=False)),
            Part("The economic balance sheet", "F3", (
                Col("total_assets", "Total assets at market value", "dollars", "The classes added up.", "SUM({every_class})"),
                self._at_year_end("best_estimate", "Best estimate liability"), self._at_year_end("risk_margin", "Risk margin", again=True),
                Col("technical_provisions", "Technical provisions", "dollars", "Best estimate + risk margin.", "{best_estimate}+{risk_margin}"),
                self._balance("current_tax_payable", "Income tax owed", "tax_owed"),
                self._own("deferred_tax_liability", "Deferred tax liability (an asset when negative)",
                          "The deferred tax on Year-ends, with the sign changed.",
                          "-INDEX({ends.deferred_tax_all},{row})"),
                Col("total_liabilities", "Total liabilities", "dollars", "Technical provisions + tax owed + deferred tax liability.",
                    "{technical_provisions}+{current_tax_payable}+{deferred_tax_liability}"),
                Col("capital", "Economic capital and surplus", "dollars", "Total assets - total liabilities.", "{total_assets}-{total_liabilities}"),
                Col("over_book", "Market over book value of the assets", "dollars", "Total assets - assets at book value.",
                    "{total_assets}-{book}"))),
            Part("The income statement", "F1, F3", (
                self._flow(_PREMIUM, again=False), *(self._flow(name) for name in (_INCOME, _SPENT, _GAINS)),
                self._change("unrealized_gains", "Change in market over book value", "over_book"), self._flow(_LOST),
                self._line("revenue", "Total revenue", "Premiums + net investment income + gains - losses on defaults.",
                           f"{{{_PREMIUM}}}+{{{_INCOME}}}-{{{_SPENT}}}+{{{_GAINS}}}+{{unrealized_gains}}-{{{_LOST}}}"),
                *(self._flow(name) for name in (*self.benefits, *self.expenses)),
                self._change("best_estimate_increase", "Increase in the best estimate", "best_estimate"),
                self._change("risk_margin_increase", "Increase in the risk margin", "risk_margin"),
                self._line("benefits_and_expenses", "Total benefits and expenses",
                           "Benefits + expenses + increases in the best estimate and the risk margin.",
                           "SUM({benefit_lines})+SUM({expense_lines})+{best_estimate_increase}+{risk_margin_increase}"),
                self._line("gain_before_tax", "Income before tax", "Revenue - benefits and expenses.", "{revenue}-{benefits_and_expenses}"),
                self._flow("current_tax"), self._change("deferred_tax_increase", "Increase in deferred tax", "deferred_tax_liability"),
                self._line("net_income", "Net income on the economic balance sheet", "Income before tax - current tax - increase in deferred tax.",
                           "{gain_before_tax}-{current_tax}-{deferred_tax_increase}"))),
            Part("The surplus account", "F3", (
                self._line("capital_start", "Capital at the start of the year", "A year-end earlier.", "{capital_before}"),
                self._own("unexplained", "Capital the account does not explain", "Capital - (at the start + net income): 0.",
                          "{capital}-({capital_start}+{net_income})", "tiny", opening=False),
                self._at_year_end("requirement", "Enhanced capital requirement"),
                Col("bscr_ratio", "Capital over the enhanced capital requirement", "percent", "Capital / requirement.",
                    "IF({requirement}>0,{capital}/{requirement},0)"))),
        ]

    # -- results ---------------------------------------------------------------------------------------

    def _lines(self, ws: Any, headings: Sequence[str], heading_kind: str, place: str, words: str) -> None:
        """The statements one under the other. `headings` are formulas for the top of each column, and `place` for the row of `Years` that it reads,
        in which `{n}` is the number of the column."""
        book, row, count = self.book, TOP, len(headings)
        kinds = {column.key: column.kind for column in self.years.columns}
        top = book.format(heading_kind, bold=True, bottom=1, bg_color="#E8EDF0", align="right")
        ws.write_string(TOP - 1, 0, "Row of Years that the column reads", book.words)
        for j in range(count):
            book.formula(ws, TOP - 1, 1 + j, place.format(n=j + 1), book.format("integer", font_color="#595959", italic=True, font_size=8))
        book.lists(Listed("Row of Years that a column reads", words, Grid(ws.name, TOP - 1, 1), tidy(place.format(n=1)), "F1"))
        self.rows: Dict[str, int] = {}
        for statement in (*_STATEMENTS, "capital"):
            ws.write_string(row, 0, statement.capitalize(), book.heading)
            for j, text in enumerate(headings):
                book.formula(ws, row, 1 + j, text, top)
            row += 1
            for name, label, kind, total in ([(line.column, line.label, kinds[line.column], line.total) for line in self.shown[statement]]
                                             if statement != "capital" else [(*one, one[2] == "percent") for one in _CAPITAL[self.regime]]):
                role, cells = "total" if total else "calc", self.years.grids[name].block()
                ws.write_string(row, 0, label, book.format("text", role))
                for j in range(count):
                    at = Grid(ws.name, TOP - 1, 1 + j).at(fix="r").split("!")[1]
                    book.formula(ws, row, 1 + j, f"INDEX({cells},{at})", book.format(kind, role))
                if not self.rows:
                    book.lists(Listed("A line of the statements", "Its column of Years, in the row at the top of the column.", Grid(ws.name, row, 1),
                                      tidy(f"INDEX({cells},B${TOP})"), "F1"))
                self.rows[name] = row
                row += 1
            row += 1
        ws.freeze_panes(TOP, 1)

    def _over_years(self, ws: Any) -> None:
        self._lines(ws, [f"INDEX(Year_end_list,{d + 1})" for d in range(self.D)], "date", "(Business_no-1)*Year_ends+{n}",
                    "Of the business chosen, at the year-end of the column.")
        if self.D > 1:
            self.book.bars(ws, f"A{max(self.rows.values()) + 4}", "Net income of the business chosen ($m)",
                           Grid("Statements", TOP, 2, 1, self.D - 1).block(),
                           [("Net income", Grid("Statements", self.rows["net_income"], 2, 1, self.D - 1).block())])

    def _side_by_side(self, ws: Any) -> None:
        self._lines(ws, [f"INDEX(Business_list,{b + 1})" for b in range(self.B + 1)], "text", "({n}-1)*Year_ends+Year_no",
                    "Of the column's business, at the year-end chosen.")
        ws.write_string(4, 0, "The company's figures add up its blocks', apart from "
                        + ("deferred tax and a negative IMR that count, and the capital requirement." if self.us
                           else "the risk margin, deferred tax and the capital requirement."),
                        self.book.format("text", italic=True, font_color="#595959"))

    # -- the check ---------------------------------------------------------------------------------------

    def _compare(self) -> List[Comparison]:
        """Every line of the statements, then the months, then that the statements hold together."""
        steps = {column.key: column for column in self.years.columns}
        names = [name for name in dict.fromkeys(line.column for lines in self.shown.values() for line in lines) if name in steps]
        engine = engine_sheet(self.book, "Business", self.of, [(steps[name], name) for name in names], list(self.engine.values()))
        out = difference_sheet(self.book, "Business", self.of, [(self.years, steps[name]) for name in names], engine, _LEAST)
        for e, block in enumerate(self.blocks):
            months = self.sheets[f"months_{e}"]
            assert isinstance(months, StepSheet)
            out += [Comparison(f"{block}, month by month: {heading if heading == 'IMR' else heading.lower()}", largest(months.whole(f"off_{key}")),
                               largest(months.whole(own)), _LEAST) for key, heading, own in _ENGINE]
        held = "surplus" if self.us else "capital"
        out.append(Comparison(f"The {held} account ends at the balance sheet's {held}", largest(self.years.whole("unexplained")),
                              largest(self.years.whole(held)), _LEAST))
        return out


__all__ = ["write_statements"]
