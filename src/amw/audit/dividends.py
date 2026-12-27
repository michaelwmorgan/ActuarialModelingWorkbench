"""
amw.audit.dividends
===================
**Distributable earnings in Excel: what each block and the company can pay their owner every year, and what that is worth (Steps D1-D7).**

Inputs : a company's results in one regime with dividends paid (`run_company(..., dividends=True)`): for each block by itself and inside
         the company, the year's income and expenses, the balances behind its surplus and its capital requirement at every year-end of
         every scenario, and what its assets earn each month; the choices (`DividendRules`).
Calc   : in Excel, one step in each cell:

           - `Earned rates`: what a dollar left in each block's assets becomes, after tax;
           - `Account`, a row for each block by itself, and for the company, at each year-end: net income and surplus in the run, the surplus
             that has to be held, how much deferred tax and negative IMR count in it, and the dividend that is left;
           - `In the company`, a row for each block at each year-end: its share of the company's requirement, and of what the company holds;
           - `All businesses`: the lines of all of them, where the year's income comes from, and the dividend that needs no approval;
           - `Present values`, `Return` and `Values`: what each is worth, the cost of capital, and the return on it.
Outputs: a workbook that ties to the engine for each block, by itself and in the company, and for the company.

**What follows a change.** Discount rates and the last year counted change the value alone, exactly. A dividend changes what the
assets earn, so the engine repeats the whole projection until capital comes out at the target (Step D3). The workbook takes the
income and the requirement of that last run. With another target it works out again how much deferred tax and negative IMR count,
and adds what the surplus held more or less would earn after tax, at the rate the block's assets earned that year. That is a close
estimate: it leaves out that the requirement moves a little with the assets held. Run the company again for the exact figures.

Upstream  : `amw.runner.distributable` and `amw.runner.company` (the figures compared with), `amw.runner.statements` (`run_by_year`);
            `company_sheets`, `limits`, `input_map`.
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps D1-D7; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetBalance, AssetFlow
from amw.core import MONTHS_PER_YEAR, CashFlow
from amw.runner.admitted_assets import ImrLimits
from amw.runner.alm import AlmResult
from amw.runner.company import COMPANY, CompanyResult
from amw.runner.distributable import ORDINARY_SHARE, DistributableResult
from amw.runner.income_tax import DEFERRED_TAX, REVERSING_COLUMNS
from amw.runner.rbc import combine_rbc
from amw.runner.statements import BENEFIT_LINES, run_by_year

from .company_sheets import Dates, difference_sheet, engine_sheet, input_table, lists_sheet, place_terms
from .input_map_company import BERMUDA_DIVIDENDS, US_DIVIDENDS
from .limits import deferred_tax_steps, imr_steps, limit_choices
from .sheets import Book, Comparison, Grid, Listed, largest, tidy
from .step_sheets import TOP, Col, Columns, Given, NamedCells, Part, StepSheet, Term

#: How often the return on capital is halved in on: enough for the last digit. It is looked for between these two rates.
HALVINGS = 60
_LOWEST, _HIGHEST = -0.9, 10.0
#: Dollars here are differences of balances of millions: smaller ones are compared as if they were this many.
_LEAST = 1000.0

#: What the run gives of a block: the column of `Projection`, its heading. Flows are of the year to the year-end.
_FLOWS = (
    ("premium", "Premiums"), ("investment_income", "Investment income"), ("investment_expense", "Investment expenses"),
    ("imr_amortization", "IMR released into income"), ("benefits", "Benefits"), ("commission", "Commissions and premium taxes"),
    ("expenses", "Maintenance and claim expenses"), ("income_tax", "Federal income tax"), ("default_loss", "Losses on defaults"),
    ("sale_losses", "Losses on sales not held in the IMR"),
)
_BALANCES = (
    ("book_value", "Assets at book value"), ("total_reserve", "Statutory reserve, net of deferred premiums"),
    ("imr_balance", "Interest maintenance reserve"), ("current_tax_payable", "Income tax owed"), ("deferred", "Deferred tax, all of it"),
    ("soon_3", "Deferred tax reversing in 3 years"), ("soon_1", "Deferred tax reversing in 1 year"),
)
_ENGINE_NAMES = {"deferred": DEFERRED_TAX, "soon_3": REVERSING_COLUMNS[0], "soon_1": REVERSING_COLUMNS[1]}
#: The regime's own: for a block, and for the company the engine's column too.
_OF_BLOCKS = {
    "us": (("requirement", "Authorized control level"), ("run_admitted", "Deferred tax that counted in the run"),
           ("run_nonadmitted", "Negative IMR that did not count in the run")),
    "bermuda": (("requirement", "Enhanced capital requirement"), ("control_level", "Authorized control level"),
                ("market_value", "Assets at market value"),
                ("best_estimate", "Best estimate"), ("risk_margin", "Risk margin"), ("economic_tax", "Deferred tax on the economic balance sheet")),
}
_OF_COMPANY = {
    "us": (("requirement", "authorized_control_level", "Authorized control level"),
           ("run_admitted", "admitted_deferred_tax", "Deferred tax that counted in the run"),
           ("run_nonadmitted", "nonadmitted_imr", "Negative IMR that did not count in the run")),
    "bermuda": (("requirement", "enhanced_capital_requirement", "Enhanced capital requirement"),
                ("control_level", "authorized_control_level", "Authorized control level"), ("economic", "capital", "Economic capital in the run")),
}

#: The lines of `By year`: the column of `All businesses` (none for a heading), its label, and whether it is a total.
_BY_YEAR = (
    ("", "Net income", False), ("premium", "Premiums", False), ("net_investment", "Investment income less expenses", False),
    ("imr_amortization", "IMR released into income", False), ("benefits", "Less: benefits", False),
    ("reserve_increase", "Less: increase in reserves", False),
    ("commission", "Less: commissions and premium taxes", False), ("expenses", "Less: maintenance and claim expenses", False),
    ("income_tax", "Less: federal income tax", False), ("losses", "Less: losses on defaults and sales", False),
    ("added_income", "Income on surplus the run did not hold", False), ("net_income", "Net income", True),
    ("", "Surplus", False), ("start", "Surplus at the start of the year", False), ("net_income", "Net income", False),
    ("other", "Other changes in surplus", False), ("available", "Surplus before the dividend", True),
    ("dividend", "Less: distributable earnings (negative: put in)", False), ("surplus_held", "Surplus held", True), ("", "Capital", False),
    ("requirement", "Requirement it holds capital for", False), ("required", "Capital needed at the target", False),
    ("capital", "Capital held", False),
    ("ratio", "Capital over the requirement", True), ("", "Where the year's income comes from", False),
    ("income_on_surplus", "Income on surplus", False),
    ("profit", "Profit on the business, with other changes in surplus", False), ("", "Dividends without approval", False),
    ("limit", "Dividend that needs no approval (blank: not known yet)", False), ("over", "Distributable earnings are above it", False),
)
#: What the `Check` sheet compares of `All businesses`: a column and the engine's (`DistributableResult.frame`).
_COMPARED = (
    ("before", "surplus_before"), ("dividend", "distributable_earnings"), ("surplus_held", "surplus_held"), ("capital", "capital"),
    ("required", "required_capital"), ("net_income", "net_income"), ("other", "other_surplus_changes"), ("income_on_surplus", "income_on_surplus"),
    ("profit", "profit_on_business"), ("released", "released_at_end"), ("net_gain", "net_gain"), ("limit", "ordinary_dividend_limit"),
    ("over", "over_ordinary_limit"),
)
#: The measures of `Values`: the engine's name, heading, kind of figure.
_VALUES = (
    ("opening_surplus", "Surplus before any dividend", "dollars"), ("day_one", "Paid out at the valuation date", "dollars"),
    ("day_one_deferred_tax", "Change in what counts when it is paid", "dollars"), ("surplus_held", "Surplus held at the start", "dollars"),
    ("pv_distributable_earnings", "Present value of what is paid later", "dollars"), ("appraisal_value", "Appraisal value", "dollars"),
    ("value_of_business", "Value of the business", "dollars"), ("pv_profit_on_business", "Present value of its profit", "dollars"),
    ("cost_of_capital", "Cost of holding capital", "dollars"), ("return_on_capital", "Return on capital", "percent"),
)
_HOW_TO = [
    "Summary: choose a scenario and the business to show, and change the target, the discount rates or the last year-end counted.",
    "By year: the business shown, from premiums to distributable earnings, a column for each year.",
    "To follow the calculation, start at Account: each row is a business at a year-end and each column a step, so following one row is following "
    "them all. In the company has the same for the blocks inside the company, which share its requirement. All businesses lines them up, and Values "
    "has the present values.",
    "Projection, Company and Monthly hold what the run gives: the company's last projection, with the dividends paid. Change a figure there to see "
    "what it is worth.",
    "Another target changes the surplus held, what counts in it, and the income on it at the rate the block's assets earned. That the requirement "
    "itself moves a little is left out: run the company again for the exact figures.",
    "The Check sheet compares with the engine for the scenario chosen. After you change an input it shows what the change does.",
]
_SOURCES = {
    "us": ["Dividends that need no approval: the insurance holding company laws of Delaware and many other states (the larger of 10% of surplus and "
           "the net gain from operations of the year before).",
           "The authorized control level is worked out in the US capital workbook.", "docs/methods.md has the references for both regimes."],
    "bermuda": ["Dividends that need no approval: Bermuda's Insurance Act 1978, Section 31B (25% of statutory capital and surplus of the year "
                "before).",
                "The enhanced capital requirement, the best estimate and the risk margin are worked out or taken in the Bermuda capital workbook.",
                "docs/methods.md has the references for both regimes."],
}


def write_dividends(path: Union[str, Path], result: CompanyResult, regime: str, title: str = "") -> Path:
    """Write the workbook for a company that pays dividends (`run_company(..., dividends=True)`) in one regime, and give back where
    it is."""
    if not result[regime].dividends:
        raise ValueError("The company pays no dividends in this result: run_company(..., dividends=True).")
    return _Dividends(Path(path), result, regime,
                      title or f"{result.company.name}: distributable earnings, {'United States' if regime == 'us' else 'Bermuda'}").write()


# ---------------------------------------------------------------------------
# Steps that both sheets of blocks have
# ---------------------------------------------------------------------------

def _run_steps() -> List[Part]:
    """Step D1: net income and surplus in the run, from what it gives."""
    return [
        Part("Net income in the run", "D1", (
            Col("net_investment", "Investment income less expenses", "dollars", "The one - the other.", "{investment_income}-{investment_expense}",
                ""),
            Col("reserve_increase", "Increase in reserves", "dollars", "The reserve now - at the row before.",
                "{total_reserve}-{total_reserve_before}", ""),
            Col("losses", "Losses on defaults and sales", "dollars", "Both of them.", "{default_loss}+{sale_losses}", ""),
            Col("run_income", "Net income in the run", "dollars",
                "Premiums + investment income + IMR released - benefits - increase in reserves - expenses - tax - losses.",
                "{premium}+{net_investment}+{imr_amortization}-{benefits}-{reserve_increase}-{commission}-{expenses}-{income_tax}-{losses}", ""))),
        Part("Surplus before limits in the run", "D1", (
            Col("run_unlimited", "Surplus before limits, in the run", "dollars",
                "Assets - reserve - IMR - tax owed: a negative IMR in full, and no deferred "
                "tax.", "{book_value}-{total_reserve}-{imr_balance}-{current_tax_payable}"),
            Col("imr_asset", "Negative IMR", "dollars", "The reserve when it is negative: an asset.", "MAX(-{imr_balance},0)"),
            Col("tax_asset", "Deferred tax asset", "dollars", "The deferred tax when it is one.", "MAX({deferred},0)"))),
    ]


def _backwards(name: str, wanted: str, words: str, again: bool = False) -> Tuple[Col, ...]:
    """Step D2: the limits of Steps T7 and T9 worked backwards, to `{name}_needed`: the least surplus before them with which `wanted` counts after
    them. Above some RBC ratios more counts. When surplus passes such a ratio less is needed, but at least what passes the ratio."""
    def if_it_counts(before: str, asset: str, share: str) -> str:
        return f"IF({{{before}}}>0,MAX({{{before}}}-{{{asset}}},{{{before}}}/(1+{share})),{{{before}}})"

    def above(ratio: str, before: str, if_so: str) -> str:
        return f"IF({{{before}}}>{{{ratio}}},MAX({{{if_so}}},{{{ratio}}}),{{{before}}})"
    less = "The surplus - the asset, or the surplus / (1 + the share of it that the asset can be) if that is more."
    passed = "The one before, when the surplus passes the RBC ratio for it, and at least what passes it."
    return (
        Col(f"{name}_wanted", "Wanted after the limits", "dollars", words, wanted, "", again=again),
        Col(f"{name}_none", "Surplus for it, if no deferred tax counts", "dollars", "A deferred tax liability is held in full on top.",
            f"{{{name}_wanted}}-MIN({{deferred}},0)", "", again=again),
        Col(f"{name}_if_1y", "If 1 year of deferred tax counts", "dollars", less, if_it_counts(f"{name}_none", "tax_1y", "Tax_share_1y"), "",
            again=again),
        Col(f"{name}_at_1y", "Needed with the lower ratio", "dollars", passed, above("pass_1y", f"{name}_none", f"{name}_if_1y"), "", again=again),
        Col(f"{name}_if_3y", "If 3 years of deferred tax count", "dollars", less, if_it_counts(f"{name}_none", "tax_3y", "Tax_share_3y"), "",
            again=again),
        Col(f"{name}_at_3y", "Needed with the higher ratio", "dollars", passed, above("pass_3y", f"{name}_at_1y", f"{name}_if_3y"), "", again=again),
        Col(f"{name}_if_imr", "If a negative IMR counts", "dollars", less, if_it_counts(f"{name}_at_3y", "imr_asset", "Imr_share"), "", again=again),
        Col(f"{name}_at_imr", "Needed with the ratio for the IMR", "dollars", passed, above("pass_imr", f"{name}_at_3y", f"{name}_if_imr"), "",
            again=again),
        Col(f"{name}_needed", "Surplus needed before any limit", "dollars", "The negative IMR + what is needed besides, when Choices limits it.",
            f'IF(Imr_limited="yes",{{imr_asset}}+{{{name}_at_imr}},{{{name}_at_3y}})', "", again=again),
    )


def _ratios_passed(level: str) -> Part:
    """What the limits look at, for `_backwards`."""
    def passes(ratio: str) -> str:
        return f"IF(Ratio_given>0,IF(Ratio_given>{ratio},-1E+99,1E+99),{ratio}*{level}+{{tolerance}})"
    words = "The ratio x authorized control level + the run's tolerance. With a ratio given on Choices: any surplus passes, or none."
    return Part("The limits on what counts: the surplus that passes each RBC ratio, and the deferred tax that then counts", "D2, T7, T9", (
        Col("tolerance", "The run's tolerance", "dollars", "Its share of the opening reserve.", "{tolerance_before}",
            "Run_tolerance*MAX(ABS({total_reserve}),1)"),
        Col("pass_1y", "For 1 year of deferred tax", "dollars", words, passes("Tax_ratio_1y"), ""),
        Col("pass_3y", "For 3 years of deferred tax", "dollars", words, passes("Tax_ratio_3y"), "", again=True),
        Col("pass_imr", "For a negative IMR", "dollars", words, passes("Imr_ratio"), "", again=True),
        Col("tax_1y", "Deferred tax reversing in 1 year", "dollars", "No more than all of it.", "MIN({tax_asset},MAX({soon_1},0))", ""),
        Col("tax_3y", "Deferred tax reversing in 3 years", "dollars", "No more than all of it.", "MIN({tax_asset},MAX({soon_3},0))", "", again=True)))


# ---------------------------------------------------------------------------
# The workbook
# ---------------------------------------------------------------------------

class _Dividends:
    """Writes the workbook. The businesses are numbered: each block by itself, each block in the company, then the company."""

    def __init__(self, path: Path, result: CompanyResult, regime: str, title: str) -> None:
        view = result[regime]
        whole, self.first = view.dividends[COMPANY], result.before_dividends[regime]
        self.us, self.regime, self.blocks, self.rules, self.tax = regime == "us", regime, result.blocks, whole.rules, result.company.income_tax
        self.labels = [*(f"{name}, by itself" for name in self.blocks), *(f"{name}, in the company" for name in self.blocks), COMPANY]
        self.results: List[DistributableResult] = [*(view.dividends[name] for name in self.blocks), *(whole.blocks[name] for name in self.blocks),
                                                   whole]
        self.scenarios = list(dict.fromkeys(whole.frame["scenario"]))
        rows = whole.frame[whole.frame["scenario"] == self.scenarios[0]]
        months = rows["month"].to_numpy(dtype=int)
        self.dates = [pd.Timestamp(result.company.valuation_date) if m == 0 else pd.Timestamp(int(y), 12, 31) for m, y in zip(months, rows["year"])]
        self.of = Dates(self.labels, self.scenarios, self.dates, months)
        self.B, self.D, self.R = len(self.blocks), len(self.dates), len(self.rules.discount_rates)
        self.target = self._target(whole)
        self.book = Book(path, title, "Works out what every block, and the company, can pay its owner each year and still hold the capital it needs, "
                         "and what that is worth. It is the calculation of amw.runner.distributable (Steps D1-D7 of docs/formula-map.md) worked "
                         "out again in Excel, and the Check sheet shows that the two agree.", _HOW_TO,
                         _SOURCES[regime],
                         US_DIVIDENDS if self.us else BERMUDA_DIVIDENDS)

    def _target(self, whole: DistributableResult) -> float:
        """The target, as a multiple of the requirement."""
        if self.us:
            return float(whole.capital.rules.target_ratio)
        return float(whole.capital.factors.factor("target_capital_level") if self.rules.bermuda_target is None else self.rules.bermuda_target)

    def write(self) -> Path:
        """The results first, then the inputs, the calculation, and the check."""
        book = self.book
        summary = book.sheet("Summary", "result", "What the business shown is worth, and what each block is worth by itself and in the company ($).",
                             widths=(62, *[18] * max(self.R, 6)))
        by_year = book.sheet("By year", "result", "The business shown on Summary, year by year ($).", widths=(54, *[15] * self.D))
        self._summary_choices(summary)
        self._choices()
        lists_sheet(book, (("Scenario", "Scenario_list", self.scenarios, "text"), ("Business", "Business_list", self.labels, "text"),
                           ("Year-end", "Year_end_list", self.dates, "date"),
                           ("Its month of the projection", "Month_list", self.of.months, "integer")))
        self.sheets: Dict[str,
                          Union[StepSheet, Columns]] = {}                                                      # by the name formulas use for them
        self._projection()
        self._company()
        self._monthly()
        self._account_sheets()
        self._all_businesses()
        self._values()
        self._summary(summary)
        self._by_year(by_year)
        book.check(self._compare())
        return book.close()

    # -- choices ---------------------------------------------------------------------------------

    def _summary_choices(self, ws: Any) -> None:
        choice = self.book.choice
        choice(ws, 3, "Scenario", self.scenarios[0], "text", "Scenario", "=Scenario_list")
        choice(ws, 4, "Business to show", COMPANY, "text", "Business", "=Business_list")
        choice(ws, 5, "Capital to hold, as a multiple of the " + ("authorized control level" if self.us else "enhanced capital requirement"),
               self.target, "number" if self.us else "percent", "Target")
        choice(ws, 6, "Last year-end counted: the surplus held then is released", self.dates[-1], "date", "Last_year_end", "=Year_end_list")
        for j, rate in enumerate(self.rules.discount_rates):
            choice(ws, 7 + j, f"Discount rate {j + 1}", rate, "percent", f"Rate_{j + 1}")

    def _limits(self) -> Tuple[Optional[ImrLimits], float]:
        """The limits on a negative IMR in the run, and the RBC ratio it was given for them (0: worked out)."""
        rules = self.results[-1].statutory.admission
        return rules.imr_limits, rules.rbc_ratio or 0.0

    def _choices(self) -> None:
        """The other choices, what the run was made with, and what the choices stand for in the tables."""
        adds, yes_no = "yes" if self.rules.owner_adds_capital else "no", ("yes", "no")
        cells = NamedCells(self.book, "Choices", "input", "The other choices, what the run was made with, and what the choices on Summary stand for.",
                           headings=("Choice", "Value", "Name", "What it does"))
        cells.part("What can be paid", "D3, D4, D6")
        cells.givens((
            Given("Owner_adds", "The owner puts in what is missing in a year short of capital", adds, "text",
                  "No: nothing is paid until capital is back at the target.", yes_no),
            Given("Tax_rate", "Corporate income tax rate", self.tax.rate if self.tax else 0.0, "percent", "On what surplus held more or less earns."),
            Given("Ordinary_share", "Dividend that needs no approval, as a share of surplus", ORDINARY_SHARE[self.regime], "percent",
                  "Of statutory surplus at the last year-end. In the US the net gain from operations, if that is more." if self.us
                  else "Of statutory surplus at the last year-end.")))
        cells.part("What counts of a negative interest maintenance reserve and of deferred tax", "T7, T9")
        cells.givens(limit_choices(*self._limits()))
        cells.part("What the run was made with: leave these as they are", "D3")
        cells.givens((
            Given("Run_target", "Capital to hold, as a multiple of the requirement", self.target, "number" if self.us else "percent",
                  "The run held this much. Change the one on Summary to see another."),
            Given("Run_owner_adds", "The owner puts in what is missing", adds, "text", "", yes_no),
            Given("Run_tolerance", "How close to the target capital comes, as a share of the opening reserve", self.rules.tolerance, "rate",
                  "The run is repeated until it is within this.")))
        if not self.us:
            floor = self.rules.statutory_floor
            cells.givens((Given("Run_floor", "Statutory surplus that has to be left ($)", "none" if floor is None else floor,
                                "dollars", 'The dividend may not take statutory surplus below this. "none": no floor.'),))
        cells.part("The choices on Summary, as places in the tables")
        cells.terms([
            *place_terms((("Scenario_no", "Number of the scenario chosen", "Scenario", "Scenario_list"),
                          ("Business_no", "Number of the business shown", "Business", "Business_list"),
                          ("Last_no", "Number of the last year-end counted", "Last_year_end", "Year_end_list"))),
            Term("Blocks", "How many blocks there are", "(COUNTA(Business_list)-1)/2",
                 how="Each block is on Lists twice: by itself and in the company."),
            Term("Rates", "How many discount rates there are", str(self.R), how="On Summary."),
            Term("Input_start", "Rows of a business before the scenario chosen on Projection", "(Scenario_no-1)*(Year_ends+1)",
                 how="A scenario has a row before any dividend, then one for each year-end."),
            Term("Month_start", "Rows of Monthly before the scenario chosen", "(Scenario_no-1)*MAX(Month_list)",
                 how="A scenario has a row for each month up to the last year-end.")])

    # -- inputs ------------------------------------------------------------------------------------

    def _run_rows(self, block: str, result: DistributableResult) -> pd.DataFrame:
        """A block's inputs: for each scenario a row before any dividend, then one for each year-end."""
        pieces, required = [], "authorized_control_level" if self.us else "enhanced_capital_requirement"
        unpaid, months = self.first.capital[block].frame, self.of.months
        for scenario in self.scenarios:
            run, frame = result.alm, result.capital.frame
            at = frame[frame["scenario"] == scenario].reset_index(drop=True)
            x = run_by_year(run, scenario, months, AssetBalance.BOOK_VALUE)
            row = run.scenario(scenario).iloc[months].reset_index(drop=True)
            nothing = pd.Series(np.zeros(self.D))
            table = x.assign(
                benefits=x[list(BENEFIT_LINES)].sum(axis=1), expenses=x[CashFlow.MAINT_EXPENSE.value] + x[CashFlow.CLAIM_EXPENSE.value],
                income_tax=x["current_tax"] - x["tax_on_imr"],
                sale_losses=-x[AssetFlow.REALIZED_LOSS_IN_INCOME.value], book_value=x["all_book_value"],
                **{name: row.get(theirs, nothing) for name, theirs in _ENGINE_NAMES.items()}, requirement=at[required],
                **({"run_admitted": row.get("admitted_deferred_tax", nothing), "run_nonadmitted": row.get("nonadmitted_imr", nothing)} if self.us else
                   {**{name: at[name] for name in ("market_value", "best_estimate", "risk_margin")}, "economic_tax": at["deferred_tax"],
                    "control_level": self._control_level(run, scenario)}))
            opening = self.first.alm[block].scenario(scenario).iloc[0]
            before = {"book_value": opening["asset_book_value"],
                      **{name: opening.get(_ENGINE_NAMES.get(name, name), 0.0) for name, _ in _BALANCES[1:]},
                      "requirement": unpaid.loc[unpaid["scenario"] == scenario, required].iloc[0],
                      "control_level": self._control_level(self.first.alm[block], scenario)[0]}
            pieces += [pd.DataFrame([before]), table]
        return pd.concat(pieces, ignore_index=True)

    @staticmethod
    def _control_level(run: AlmResult, scenario: str) -> np.ndarray:
        """The authorized control level of a block's run at every year-end."""
        return run.rbc.frame.loc[run.rbc.frame["scenario"] == scenario, "authorized_control_level"].to_numpy(dtype=float)

    def _projection(self) -> None:
        dates = [self.dates[0], *self.dates]
        tables = {label: self._run_rows(block, result) for label, block, result in zip(self.labels, [*self.blocks, *self.blocks], self.results)}
        self.sheets["projection"] = input_table(
            self.book, "Projection", "What the projection gives for each block, by itself and in the company, in the year to each year-end ($).",
            "The first row of a scenario is before any dividend. The others are after the dividends of the run.",
            Dates(self.labels[:-1], self.scenarios, dates, self.of.months), [*_FLOWS, *_BALANCES, *_OF_BLOCKS[self.regime]], tables, who="Business")

    def _company(self) -> None:
        """What is worked out on the company as a whole: its requirement, and what counts in its statutory surplus."""
        columns, whole = _OF_COMPANY[self.regime], self.results[-1]
        limits = combine_rbc([run.rbc for run in self.first.alm.values()], whole.statutory.rules).frame
        first, last = (pd.concat([x.reset_index(drop=True) for x in (requirement, counted[counted.columns.difference(requirement.columns)])], axis=1)
                       for requirement, counted in ((self.first.capital[COMPANY].frame, limits), (whole.capital.frame, whole.statutory.frame)))
        pieces = []
        for scenario in self.scenarios:
            pieces += [first[first["scenario"] == scenario].iloc[:1], last[last["scenario"] == scenario]]
        table = pd.concat(pieces, ignore_index=True)
        self.sheets["company"] = input_table(
            self.book, "Company", "What is worked out on the company as a whole, with the dividends of the run ($).",
            "The first row of a scenario is before any dividend.", Dates([COMPANY], self.scenarios, [self.dates[0], *self.dates], self.of.months),
            [(name, heading) for name, _, heading in columns], {COMPANY: table.rename(columns={theirs: name for name, theirs, _ in columns})},
            who="Business")

    def _monthly(self) -> None:
        """Step D4: what each block's assets earn every month, and what a dollar left in them becomes."""
        n, runs, scenarios = int(self.of.months[-1]), self.labels[:-1], self.scenarios
        ws = self.book.sheet("Monthly", "input",
                             "Net investment income of each block's assets, and their book value, month by month in every scenario ($).",
                             "Income is during the month and book value at its start.", (14, 8, *[15] * (2 * len(runs))))
        self.book.headings(ws, TOP - 1, ["Scenario", "Month", *["Net investment income", "Book value"] * len(runs)], figures=1)
        ws.set_row(TOP - 1, 28)
        rows, grids = n * len(scenarios), {}
        self.book.values(ws, Grid("Monthly", TOP, 0, rows), [scenario for scenario in scenarios for _ in range(n)], role="calc")
        self.book.values(ws, Grid("Monthly", TOP, 1, rows), [t for _ in scenarios for t in range(1, n + 1)], "integer", "calc")
        for e, label in enumerate(runs):
            ws.write_string(TOP - 2, 2 + 2 * e, label, self.book.format("text", bold=True))
            for j, (key, name, heading) in enumerate((("income", "net_investment_income", "Net investment income"),
                                                      ("book", "asset_book_value", "Book value"))):
                cells = grids[f"{key}_{e}"] = Grid("Monthly", TOP, 2 + 2 * e + j, rows)
                self.book.values(ws, cells, np.concatenate([self.results[e].alm.scenario(s)[name].to_numpy()[:n] for s in scenarios]), "dollars")
                if e == 0:
                    self.book.takes(f"Monthly.{name}", f"Monthly, each block: {heading.lower()}", cells)
        ws.freeze_panes(TOP, 2)

        def steps(e: int, label: str) -> Part:
            return Part(label, "D4", (
                Col(f"income_of_{e}x", "Net investment income", "dollars", "Of the month, from Monthly.",
                    f"INDEX({{monthly.income_{e}_all}},{{row}})", "", again=e > 0),
                Col(f"book_of_{e}x", "Book value", "dollars", "At its start, from Monthly.", f"INDEX({{monthly.book_{e}_all}},{{row}})", "",
                    again=e > 0),
                Col(f"rate_of_{e}x", "Return after tax", "rate", "Income / book value x (1 - tax rate).",
                    f"IF({{book_of_{e}x}}>0,{{income_of_{e}x}}/{{book_of_{e}x}},0)*(1-Tax_rate)", "", again=e > 0),
                Col(f"grown_of_{e}x", "What $1 has become", "factor", "A month earlier x (1 + return).",
                    f"{{grown_of_{e}x_before}}*(1+{{rate_of_{e}x}})", "1", again=e > 0)))
        sheet = StepSheet(self.book, "Earned rates", "What $1 left in each block's assets at the start has become after tax, in the scenario chosen.",
                          "", "Month",
                          (Part("The month", "", (Col("row", "Row of Monthly", "integer", "Of the scenario chosen and the month.", "Month_start+{t}",
                                                      ""),)),
                           *(steps(e, label) for e, label in enumerate(runs))), n + 1, frozen=2)
        sheet.write(monthly=Columns(grids))
        self.sheets["earned"] = sheet

    # -- the two sheets of steps (Steps D1 to D4 and D7) ----------------------------------------------------

    def _account_sheets(self) -> None:
        """`Account`, for a business that holds capital of its own: each block by itself, then the company. It has the rows of a business one under
        another. `In the company`, for each block inside it: it has the rows of a date one under another, so that the company can add them up."""
        level = "{requirement}" if self.us else "{control_level}"
        own, inside = (self._own_us, self._inside_us) if self.us else (self._own_bermuda, self._inside_bermuda)
        rows, dates = (self.B + 1) * (self.D + 1), self.D + 1
        account = StepSheet(
            self.book, "Account", "What a business that holds capital of its own can pay: each block by itself, and the company ($).",
            "The rows of a block have the same formulas. So have the company's, which read its blocks added up. The first row of each is before any "
            "dividend.", "No.",
            [self._place("{no}+1+Input_start+INT(({t}-1)/(Year_ends+1))*Scenarios*(Year_ends+1)", True), self._given(True), *_run_steps(),
             *own(level)], rows,
            width=16, height=66, start=1, frozen=3, opening=range(1, rows, dates))
        blocks = StepSheet(
            self.book, "In the company", "What each block has of the company's capital, and pays of its dividend ($).",
            "Every row has the same formulas. The first rows, one for each block, are before any dividend.", "No.",
            [self._place("{no}+1+Input_start+(Blocks+MOD({t}-1,Blocks))*Scenarios*(Year_ends+1)", False), self._given(False),
             *self._by_date(_run_steps()),
             *self._by_date(inside(level))], self.B * dates, width=16, height=66, start=1, frozen=3, opening=range(1, self.B + 1))
        account.fill_in("business", [name for name in (*(self.labels[: self.B]), COMPANY) for _ in range(dates)])
        account.fill_in("no", [k for _ in range(self.B + 1) for k in range(dates)])
        blocks.fill_in("business", [name for _ in range(dates) for name in self.blocks])
        blocks.fill_in("no", [k for k in range(dates) for _ in self.blocks])
        self.sheets.update(account=account, inside=blocks)
        account.write(**self.sheets)
        blocks.write(**self.sheets)

    def _place(self, row: str, own: bool) -> Part:
        """Which business and date a row is, and which row of the inputs it reads."""
        if own:                                                                    # the company's figures are on a sheet of their own
            company = self.B * (self.D + 1)
            return Part("The business and the date", "", (*self._which(), Col(
                "row", "Row of Projection", "integer", "Of the business, the scenario chosen and the date. The company: of the sheet Company.",
                lambda k: "{no}+1+Input_start" if k >= company else row, width=11)))
        return Part("The block and the date", "", (*self._which(), Col(
            "row", "Row of Projection", "integer", "Of the block in the company, the scenario chosen and the date.", row, width=11)))

    @staticmethod
    def _which() -> Tuple[Col, ...]:
        return (Col("business", "Business", "label", "", "", width=26),
                Col("no", "No. of the year-end", "integer", "0: before any dividend.", "", width=11),
                Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,MAX({no},1))", width=13),
                Col("month", "Month of the projection", "integer", "From Lists.", "INDEX(Month_list,MAX({no},1))", width=11))

    def _given(self, own: bool) -> Part:
        """What the run gives. The company's are its blocks' added up, but for what is worked out on the company as a whole."""
        whole = {name for name, _, _ in _OF_COMPANY[self.regime]}

        def read(name: str, heading: str, i: int) -> Col:
            first = "" if name in dict(_FLOWS) else None
            text = f"INDEX({{projection.{name}_all}},{{row}})"
            if not own:
                return Col(name, heading + (", by itself" if name == "requirement" else ""), "dollars", "From Projection.", text, first, again=i > 0)
            words = "From Projection. The company: from Company." if name in whole else "From Projection. The company: its blocks in it added up."
            of_company = f"INDEX({{company.{name}_all}},{{row}})" if name in whole else self._blocks_added(name)
            return Col(name, heading, "dollars", words, self._company_differs(text, of_company), first, again=i > 0)
        columns = [*_FLOWS, *_BALANCES, *_OF_BLOCKS[self.regime]]
        return Part("What the run gives", "D1", tuple(read(name, heading, i) for i, (name, heading) in enumerate(columns)))

    def _company_differs(self, block: str, company: Union[str, Any]) -> Any:
        """The formula of a column of `Account` whose rows of the company have another one."""
        first = self.B * (self.D + 1)
        return lambda row: block if row < first else company if isinstance(company, str) else company(row - first)

    def _blocks_added(self, name: str) -> Any:
        """The blocks in the company added up, for its row at a date: they are one under another on `In the company`."""
        return lambda k: f"SUM({{inside.{name}[${k * self.B}:{(k + 1) * self.B - 1}]}})"

    def _by_date(self, parts: Sequence[Part]) -> List[Part]:
        """The same steps on `In the company`, where the row of a block at the date before is as many rows up as there are blocks. `{whole.key}` is
        the company's figure at the row's date, and `{all.key}` the blocks' at that date."""
        first = self.B * (self.D + 1)

        def one(rule: Any) -> Any:
            if rule is None or rule == "":
                return rule

            def of_row(row: int) -> str:
                k, text = row // self.B, rule if isinstance(rule, str) else rule(row)
                text = text.replace("_before}", f"_{self.B}_before}}")
                text = text.replace("{whole.", "{account.").replace("@}", f"[${first + k}]}}")
                return text.replace("{all.", "{").replace("#}", f"[${k * self.B}:{(k + 1) * self.B - 1}]}}")
            return of_row
        return [Part(part.title, part.step, tuple(Col(c.key, c.heading, c.kind, c.words, one(c.formula), one(c.first), c.again, c.array, c.width)
                                                  for c in part.columns)) for part in parts]

    def _income_now(self, own: bool) -> Part:
        """Step D4: the year's net income on the surplus held now."""
        def grown(e: int, month: str) -> str:
            return f"INDEX({{earned.grown_of_{e}x_all}},{month}+1)"

        def rate(row: int) -> str:
            e = row // (self.D + 1) if own else self.B + row % self.B
            return "" if own and e == self.B else f"{grown(e, '{month}')}/{grown(e, '{month_before}')}-1"
        earns: Any = "{earned}*ROUND({unlimited_before}-{run_unlimited_before},4)"
        words = "Rate x (surplus before limits held at the row before - the run's)."
        return Part("Net income on the surplus held", "D4", (
            Col("start", "Surplus at the start of the year", "dollars", "Held at the row before.", "{surplus_held_before}", ""),
            Col("earned", "Rate earned after tax", "rate", "What $1 has become now / at the row before - 1, from Earned rates.", rate, ""),
            Col("added_income", "Income on surplus the run did not hold", "dollars", words + " The company: its blocks added up." * own,
                self._company_differs(earns, self._blocks_added("added_income")) if own else earns, ""),
            Col("net_income", "Net income", "dollars", "In the run + on surplus it did not hold.", "{run_income}+{added_income}", ""),
            Col("available_unlimited", "Surplus before limits and before the dividend", "dollars", "Held at the row before + net income.",
                "{unlimited_before}+{net_income}", "")))

    @staticmethod
    def _paid(held: str) -> Part:
        """Step D4: what is left to pay. `held` is how the surplus held is worked out."""
        return Part("The surplus held, and what is paid", "D4", (
            Col("surplus_held", "Surplus held", "dollars", "Before limits - negative IMR that does not count + deferred tax that counts.", held),
            Col("other", "Other changes in surplus", "dollars", "Change in deferred tax that counts - in negative IMR that does not.",
                "{admitted_deferred_tax}-{admitted_deferred_tax_before}-({nonadmitted_imr}-{nonadmitted_imr_before})", ""),
            Col("dividend", "Distributable earnings", "dollars", "Surplus before limits, before the dividend - held. Negative: put in.",
                "{available_unlimited}-{unlimited}", "")))

    @staticmethod
    def _left_over() -> Part:
        """Step D3: what the run's last pass left over the surplus it had to hold."""
        return Part("What the run held over that: within its tolerance", "D3", (
            Col("nothing_paid", "Nothing paid in the run (1 = yes)", "integer", "Its surplus is the one before + net income.",
                "IF(ABS({run_unlimited_before}+{run_income}-{run_unlimited})<0.01,1,0)", ""),
            Col("run_had_to", "Surplus the run had to hold", "dollars",
                "What was needed. In a year short of capital, when the owner adds nothing, what there was.",
                'IF(AND(Run_owner_adds="no",{nothing_paid}=1),MIN({run_needed},{run_unlimited}),{run_needed})', ""),
            Col("left", "Left over", "dollars", "Surplus before limits in the run - what it had to hold.", "{run_unlimited}-{run_had_to}", "")))

    @staticmethod
    def _held(needed: str) -> Part:
        """Steps D2 and D3: the surplus held now, before limits."""
        return Part("What is held, before limits", "D2, D3", (
            Col("unlimited", "Surplus before limits, held", "dollars",
                "What is needed + left over. No more than there is, when the owner adds nothing.",
                f'IF(Owner_adds="yes",{needed}+{{left}},MIN({needed}+{{left}},{{available_unlimited}}))', "{run_unlimited}"),))

    @staticmethod
    def _what_counts(level: str) -> List[Part]:
        """Steps T9 and T7 for the surplus held."""
        return [Part("How much of a negative interest maintenance reserve counts", "T9", imr_steps("{imr_balance}", "{unlimited}", level)[1:]),
                Part("How much of the deferred tax counts", "T7", deferred_tax_steps("{deferred}", "{soon_3}", "{soon_1}", level))]

    def _own_us(self, level: str) -> List[Part]:
        """Step D2, US, where the capital held is statutory surplus: what the run held and needed, and what is held now."""
        return [
            Part("What counted in the run", "D2", (
                Col("run_surplus", "Statutory surplus in the run", "dollars",
                    "Before limits - negative IMR that did not count + deferred tax that did.",
                    "{run_unlimited}-{run_nonadmitted}+{run_admitted}"),)),
            _ratios_passed(level),
            Part("What the run had to hold: the limits backwards from its target", "D2", _backwards(
                "run", f"Run_target*{level}", "The run's target x authorized control level.")),
            self._left_over(), self._income_now(True),
            Part("What has to be held now: the same from the target on Summary", "D2", _backwards(
                "hold", f"Target*{level}", "Target x authorized control level.", again=True)),
            self._held("{hold_needed}"), *self._what_counts(level), self._paid("{unlimited}-{nonadmitted_imr}+{admitted_deferred_tax}"),
        ]

    def _own_bermuda(self, level: str) -> List[Part]:
        """Step D2, Bermuda, where the capital held is economic, and more than the target if statutory surplus would fall below its floor."""
        def needed(name: str, target: str, heading: str, again: bool = False) -> Tuple[Col, ...]:
            return (Col(f"{name}_target", f"{heading}, for the target", "dollars", "The target x enhanced capital requirement + the gap.",
                        f"{target}*{{requirement}}+{{gap}}", "", again=again),
                    Col(f"{name}_needed", heading, "dollars", "The larger of that and what leaves the floor, when there is one.",
                        f"IF(ISNUMBER(Run_floor),MAX({{{name}_target}},{{floor_needed}}),{{{name}_target}})", "", again=again))
        own = "{market_value}-{best_estimate}-{risk_margin}-{current_tax_payable}+{economic_tax}"
        return [
            Part("Economic capital in the run", "D2", (
                Col("economic", "Economic capital in the run", "dollars",
                    "Assets at market value - best estimate - risk margin - tax owed + deferred tax. The company: from "
                    "Company.", self._company_differs(own, "INDEX({company.economic_all},{row})"), ""),
                Col("gap", "Surplus before limits over economic capital", "dollars", "In the run.", "{run_unlimited}-{economic}", ""))),
            _ratios_passed(level),
            Part("What leaves the floor of statutory surplus: the limits backwards from it", "D2", _backwards(
                "floor", "N(Run_floor)", "The floor on Choices.")),
            Part("What the run had to hold, before limits", "D2", needed("run", "Run_target", "Surplus the run needed")),
            self._left_over(), self._income_now(True),
            Part("What has to be held now, before limits: the same from the target on Summary", "D2",
                 needed("hold", "Target", "Surplus needed now", True)),
            self._held("{hold_needed}"),
            Part("Economic capital held", "D2", (Col("economic_held", "Economic capital held", "dollars", "Surplus before limits - the gap.",
                                                     "{unlimited}-{gap}", ""),)),
            *self._what_counts(level), self._paid("{unlimited}-{nonadmitted_imr}+{admitted_deferred_tax}"),
        ]

    # In the steps of a block in the company, `{whole.key@}` is the company's figure at the date and `{all.key#}` the blocks' (`_by_date`).

    @staticmethod
    def _shares() -> Part:
        """Step D7: a block's share of the company's requirement, and its part of what the company cannot count."""
        def part(key: str) -> str:
            return f"IF(SUM({{all.{key}#}})>0,{{{key}}}/SUM({{all.{key}#}}),0)"
        return Part("Its share of the company", "D7", (
            Col("share", "Share of the company's requirement", "percent", "Its own requirement / the blocks' added up.",
                "IF(SUM({all.requirement#})>0,{requirement}/SUM({all.requirement#}),1/Blocks)"),
            Col("shared_requirement", "Requirement it holds capital for", "dollars", "Its share x the company's requirement.",
                "{share}*{whole.requirement@}"),
            Col("imr_part", "Part of the blocks' negative IMR", "percent", "Its own / the blocks' added up.", part("imr_asset")),
            Col("tax_part", "Part of the blocks' deferred tax assets", "percent", "Its own / the blocks' added up.", part("tax_asset"), again=True)))

    @staticmethod
    def _its_part_of_what_counts() -> Part:
        """Step D7: the limits belong to the company, and what does not count falls on the blocks that have it."""
        return Part("Its part of what counts", "D7", (
            Col("nonadmitted_imr", "Negative IMR that does not count", "dollars", "Its part x the company's.", "{imr_part}*{whole.nonadmitted_imr@}"),
            Col("admitted_deferred_tax", "Deferred tax that counts", "dollars", "Its own - its part x what of the company's does not count.",
                "{deferred}-{tax_part}*({whole.deferred@}-{whole.admitted_deferred_tax@})")))

    def _inside_us(self, level: str) -> List[Part]:
        """Step D7, US: a block holds its share of the company's statutory surplus."""
        return [
            self._shares(),
            Part("Its statutory surplus in the run", "D7", (
                Col("run_not_counted", "What did not count of it in the run", "dollars",
                    "Its part of the company's negative IMR + its part of the company's deferred tax that did "
                    "not.", "{imr_part}*{whole.run_nonadmitted@}+{tax_part}*({whole.deferred@}-{whole.run_admitted@})"),
                Col("run_surplus", "Statutory surplus in the run", "dollars", "Before limits + deferred tax - what did not count.",
                    "{run_unlimited}+{deferred}-{run_not_counted}"),
                Col("left", "Left over by the run's last pass", "dollars", "Its surplus - its share of what the company had to hold.",
                    "{run_surplus}-{share}*({whole.run_surplus@}-{whole.left@})", ""))),
            self._income_now(False),
            self._its_part_of_what_counts(),
            Part("What it holds, before limits", "D7", (
                Col("share_held", "Its share of the company's surplus", "dollars", "Share x what the company holds + left over.",
                    "{share}*({whole.surplus_held@}-{whole.left@})+{left}", ""),
                Col("unlimited", "Surplus before limits, held", "dollars", "Its share + negative IMR that does not count - deferred tax that counts.",
                    "{share_held}+{nonadmitted_imr}-{admitted_deferred_tax}", "{run_unlimited}"))),
            self._paid("{unlimited}-{nonadmitted_imr}+{admitted_deferred_tax}"),
        ]

    def _inside_bermuda(self, level: str) -> List[Part]:
        """Step D7, Bermuda: a block holds its share of the company's economic capital."""
        return [
            self._shares(),
            Part("Its economic capital in the run", "D7", (
                Col("own_economic", "Economic capital by itself", "dollars",
                    "Assets at market value - best estimate - risk margin - tax owed + deferred tax.",
                    "{market_value}-{best_estimate}-{risk_margin}-{current_tax_payable}+{economic_tax}", ""),
                Col("economic", "Economic capital in the run", "dollars", "Its own + its share of the company's that is not in the blocks' added up.",
                    "{own_economic}+{share}*({whole.economic@}-SUM({all.own_economic#}))", ""),
                Col("gap", "Surplus before limits over economic capital", "dollars", "In the run.", "{run_unlimited}-{economic}", ""),
                Col("left", "Left over by the run's last pass", "dollars", "Its capital - its share of what the company had to hold.",
                    "{economic}-{share}*({whole.economic@}-{whole.left@})", ""))),
            self._income_now(False),
            Part("What it holds, before limits", "D7", (
                Col("economic_held", "Economic capital held", "dollars", "Share x what the company holds + left over.",
                    "{share}*({whole.economic_held@}-{whole.left@})+{left}", ""),
                Col("unlimited", "Surplus before limits, held", "dollars", "Economic capital held + the gap.", "{economic_held}+{gap}",
                    "{run_unlimited}"))),
            self._its_part_of_what_counts(), self._paid("{unlimited}-{nonadmitted_imr}+{admitted_deferred_tax}"),
        ]

    # -- every business side by side (Steps D4 and D6) -----------------------------------------------------------

    def _all_businesses(self) -> None:
        """The lines of every business, a row for each at each year-end, and what is worked out for all of them alike."""
        B, D = self.B, self.D
        whole = 2 * B * D

        def link(key: str, inside: str = "") -> Any:
            """The figure of the row's business on the sheet that works it out. `inside` is the key on `In the company`, where it differs."""
            def of_row(row: int) -> str:
                e, k = row // D, row % D + 1
                if B <= e < 2 * B:
                    return f"{{inside.{inside or key}[{k * B + e - B}]}}"
                return f"{{account.{key}[{min(e, B) * (D + 1) + k}]}}"
            return of_row

        def line(key: str, heading: str, kind: str = "dollars", again: bool = True) -> Col:
            return Col(key, heading, kind, "From Account, or In the company.", link(key), again=again)
        months = self.of.months
        known = [k > 1 and (not self.us or months[k - 1] - months[k - 2] == MONTHS_PER_YEAR) for k
                 in range(D)] if self.us else [k > 0 for k in range(D)]
        limit = "MAX(Ordinary_share*MAX({start},0),{net_gain_before})" if self.us else "Ordinary_share*MAX({start},0)"
        held = "surplus_held" if self.us else "economic_held"
        parts = [
            Part("The business and the year-end", "", (
                Col("business", "Business", "label", "", "", width=34), Col("no", "No. of the year-end", "integer", "", "", width=11),
                Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,{no})", width=13),
                Col("years", "Years since the valuation date", "number", "Its month of the projection / 12.",
                    f"INDEX(Month_list,{{no}})/{MONTHS_PER_YEAR}",
                    width=11))),
            Part("Net income", "D1, D4", (
                line("premium", "Premiums", again=False), line("net_investment", "Investment income less expenses"),
                line("imr_amortization", "IMR released into income"), line("benefits", "Benefits"), line("reserve_increase", "Increase in reserves"),
                line("commission", "Commissions and premium taxes"), line("expenses", "Maintenance and claim expenses"),
                line("income_tax", "Federal income tax"), line("losses", "Losses on defaults and sales"),
                line("added_income", "Income on surplus the run did not hold"), line("net_income", "Net income"))),
            Part("Surplus", "D4", (
                line("start", "Surplus at the start of the year"), line("other", "Other changes in surplus"),
                line("dividend", "Distributable earnings"),
                line("surplus_held", "Surplus held"),
                Col("available", "Surplus before the dividend", "dollars", "Surplus held + distributable earnings.", "{surplus_held}+{dividend}"),
                Col("before", "Surplus before the dividend, as the engine shows it", "dollars", "At the first date the opening surplus.",
                    "IF({no}=1,{start},{available})"))),
            Part("Capital", "D2", (
                Col("requirement", "Requirement it holds capital for", "dollars", "A block in the company: its share of the company's.",
                    link("requirement", "shared_requirement"), again=True),
                Col("required", "Capital needed at the target", "dollars", "Target x requirement.", "Target*{requirement}"),
                Col("capital", "Capital held", "dollars", "Surplus held." if self.us else "Economic capital held, from the same sheets.", link(held)),
                Col("ratio", "Capital over the requirement", "percent", "Capital / requirement.", "IF({requirement}>0,{capital}/{requirement},0)"))),
            Part("Where the year's income comes from", "D4", (
                Col("earned", "Rate earned after tax", "rate", "From Account, or In the company. The company has none of its own.",
                    lambda row: "" if row >= whole else link("earned")(row), again=True),
                Col("income_on_surplus", "Income on surplus", "dollars", "Rate x surplus at the start. The company: its blocks in it added up.",
                    lambda row: "{earned}*{start}" if row < whole else
                    f"SUMIF({{no[${B * D}:{whole - 1}]}},{{no}},{{income_on_surplus[${B * D}:{whole - 1}]}})"),
                Col("profit", "Profit on the business", "dollars", "Net income + other changes - income on surplus. The first date closes no year.",
                    "IF({no}=1,0,{net_income}+{other}-{income_on_surplus})"))),
            Part("Dividends that need no approval", "D6", (
                Col("net_gain", "Net gain from operations", "dollars", "Net income before losses on defaults and sales.", "{net_income}+{losses}"),
                Col("limit", "Dividend that needs no approval", "dollars",
                    "The larger of a share of last year-end's surplus and last year's net gain. Empty when that year is not a whole one of the "
                    "projection." if self.us else "A share of last year-end's surplus.",
                    lambda row: limit if known[row % D] else ""),
                Col("over", "Above it", "text", "Whether the distributable earnings are.",
                    'IF(AND(ISNUMBER({limit}),{dividend}>{limit}),"yes","no")'))),
            Part("What the values count", "D5", (
                Col("counted", "Counted (1 = yes)", "integer", "Up to the last year-end on Summary.", "IF({no}<=Last_no,1,0)"),
                Col("released", "Surplus released at the end", "dollars", "What is held at the last year-end counted.",
                    "IF({no}=Last_no,{surplus_held},0)"),
                Col("later", "Paid after the valuation date", "dollars", "Distributable earnings counted, but for the first, + surplus released.",
                    "IF({no}>1,{counted}*{dividend},0)+{released}"),
                Col("owner", "What the owner gets for the surplus held at the start", "dollars", "The same, less that surplus at the first date.",
                    "{later}-IF({no}=1,{surplus_held},0)"),
                Col("length", "Years since the year-end before", "number", "Its years less the row before's. 0 at the first date.",
                    lambda row: "{years}-{years_before}" if row % D else "0", shows=1))),
        ]
        sheet = StepSheet(self.book, "All businesses",
                          "Every line of each business in the scenario chosen: a row for each at each year-end, a column for each line ($).",
                          "", "No.", parts, (2 * B + 1) * D, width=16, height=66, start=1, frozen=4)
        sheet.fill_in("business", [name for name in self.labels for _ in range(D)])
        sheet.fill_in("no", [d + 1 for _ in self.labels for d in range(D)])
        sheet.write(**self.sheets)
        self.sheets["all"] = sheet

    # -- Step D5: values -------------------------------------------------------------------------------

    def _values(self) -> None:
        """What each business is worth: the present values row by row, the return by halving, then the sheet `Values`."""
        n, D, R = len(self.labels), self.D, self.R
        everything = self.sheets["all"]

        def at_rate(j: int) -> Part:
            again = j > 1
            return Part(f"At discount rate {j}", "D5", (
                Col(f"factor_{j}", "Present value of $1", "factor", "(1 + rate) ^ -years.", f"(1+Rate_{j})^(-{{all.years}})", again=again),
                Col(f"paid_{j}", "Of what is paid later", "dollars", "Paid after the valuation date x it.", f"{{all.later}}*{{factor_{j}}}",
                    again=again),
                Col(f"profit_{j}", "Of the profit", "dollars", "Profit on the business counted x it.",
                    f"{{all.counted}}*{{all.profit}}*{{factor_{j}}}", again=again),
                Col(f"cost_{j}", "Cost of capital", "dollars", "What surplus at the start should earn at the rate - what it earns.",
                    f"{{all.start}}*((1+Rate_{j})^{{all.length}}-1)-{{all.income_on_surplus}}", again=again),
                Col(f"cost_now_{j}", "Of the cost of capital", "dollars", "The cost counted x the present value of $1.",
                    f"{{all.counted}}*{{cost_{j}}}*{{factor_{j}}}", again=again)))
        worth = StepSheet(self.book, "Present values", "What each line of All businesses is worth at the valuation date at each discount rate ($).",
                          "It has the rows of All businesses.", "No.", (
                              Part("The business and the year-end", "", (
                                  Col("business", "Business", "label", "From All businesses.", "{all.business}", width=34),
                                  Col("date", "Year-end", "date", "From All businesses.", "{all.date}", width=13))),
                              *(at_rate(j + 1) for j in range(R))),
                          n * D, start=1, frozen=3)
        worth.write(all=everything)
        self.sheets["worth"] = worth

        def flows(e: int, key: str) -> str:
            return f"{{all.{key}[${e * D}:{(e + 1) * D - 1}]}}"

        def halving(e: int, label: str) -> Part:
            again = e > 0
            return Part(label, "D5", (
                Col(f"low_of_{e}x", "From", "rate", "The middle of the row before when it is worth more than 0 there, else the same.",
                    f"IF({{worth_of_{e}x_before}}>0,{{middle_of_{e}x_before}},{{low_of_{e}x_before}})", str(_LOWEST), again=again),
                Col(f"high_of_{e}x", "To", "rate", "The middle of the row before when it is worth no more than 0 there, else the same.",
                    f"IF({{worth_of_{e}x_before}}>0,{{high_of_{e}x_before}},{{middle_of_{e}x_before}})", str(_HIGHEST), again=again),
                Col(f"middle_of_{e}x", "The middle", "rate", "Of the two.", f"({{low_of_{e}x}}+{{high_of_{e}x}})/2", again=again),
                Col(f"worth_of_{e}x", "Worth at the middle ($)", "cents", "What the owner gets x (1 + the middle) ^ -years, added up.",
                    f"SUMPRODUCT({flows(e, 'owner')}*(1+{{middle_of_{e}x}})^(-{flows(e, 'years')}))", again=again)))
        returns = StepSheet(self.book, "Return", "The return on capital, found by halving the range it lies in until no digit changes.",
                            "It is the rate at which what the owner gets later is worth the surplus held at the start.", "Halving",
                            [halving(e, label) for e, label in enumerate(self.labels)], HALVINGS, width=13, height=28, start=1, opening=(1,))
        returns.write(all=everything)

        def ends(rate: float, is_so: str) -> Any:
            return lambda row: f"IF(SUMPRODUCT({flows(row // R, 'owner')}*(1+{rate})^(-{flows(row // R, 'years')})){is_so},1,0)"

        def added(key: str) -> Any:
            return lambda row: f"SUMIF({{worth.business_all}},{{business}},{{worth.{key}_{row % R + 1}_all}})"

        def at_first(key: str) -> str:
            return f"INDEX({{all.{key}_all}},{{first}})"
        formulas: Dict[str, Tuple[str, Any]] = {
            "opening_surplus": ("At the start of the first row of All businesses.", at_first("start")),
            "day_one": ("Distributable earnings at the first date.", at_first("dividend")),
            "day_one_deferred_tax": ("Other changes in surplus at the first date.", at_first("other")),
            "surplus_held": ("After the first dividend.", at_first("surplus_held")),
            "pv_distributable_earnings": ("Added up on Present values.", added("paid")),
            "appraisal_value": ("Paid out at the valuation date + present value of what is paid later.", "{day_one}+{pv_distributable_earnings}"),
            "value_of_business": ("Present value of what is paid later - surplus held at the start.", "{pv_distributable_earnings}-{surplus_held}"),
            "pv_profit_on_business": ("Added up on Present values.", added("profit")),
            "cost_of_capital": ("Added up on Present values.", added("cost_now")),
            "return_on_capital": ("Where the halving on Return ends. Empty when no rate from -90% to 1,000% does it.",
                                  lambda row: ("IF(AND({owner_first}<0,{at_low}=1,{at_high}=1),"
                                               f'INDEX({{return.middle_of_{row // R}x_all}},{HALVINGS}),"")')),
        }
        # the values above, but for the return, which reads the three columns before it
        columns = tuple(Col(name, heading, kind, formulas[name][0], formulas[name][1]) for name, heading, kind in _VALUES)
        values = StepSheet(
            self.book, "Values", "What each business is worth to its owner at each discount rate ($).",
            "Present values are at the valuation date, of what is paid up to the last year-end counted, with the surplus held then released.", "No.",
            (
                Part("The business and the discount rate", "", (
                    Col("business", "Business", "label", "", "", width=34),
                    Col("rate", "Discount rate", "percent", "From Summary.", lambda row: f"Rate_{row % R + 1}", width=11),
                    Col("first", "Its first row of All businesses", "integer", "A business has a row for each year-end.",
                        "INT(({t}-1)/Rates)*Year_ends+1",
                        width=11))),
                Part("Values", "D5", columns[:-1]),
                Part("The return on capital: the same at every discount rate", "D5", (
                    Col("owner_first", "What the owner gets at the first date", "dollars",
                        "Less the surplus held at the start. Below 0, or there is no return.",
                        at_first("owner")),
                    Col("at_low", "Worth 0 or more at -90% (1 = yes)", "integer", "What the owner gets, at the lowest rate looked at.",
                        ends(_LOWEST, ">=0")),
                    Col("at_high", "Worth 0 or less at 1,000% (1 = yes)", "integer", "The same at the highest.", ends(_HIGHEST, "<=0")),
                    columns[-1]))),
            n * R, width=17, height=54, start=1, frozen=3)
        values.fill_in("business", [name for name in self.labels for _ in range(R)])
        values.write(all=everything, worth=worth, **{"return": returns})
        self.value = values

    # -- results ---------------------------------------------------------------------------------------

    def _line(self, ws: Any, row: int, column: int, formula: str, kind: str = "dollars", heading: str = "", words: str = "", step: str = "D5",
              name: str = "", **look: Any) -> None:
        """A formula of a result sheet. One with a `heading` is on the `Formula list`, once for all those that are alike."""
        cell = Grid(ws.name, row, column)
        self.book.formula(ws, row, column, formula, self.book.format(kind, **look))
        if name:
            self.book.name(name, cell.at(fix="rc"))
        if heading:
            self.book.lists(Listed(heading, words, cell, tidy(self.book.on(ws, formula)), step, name=name))

    def _summary(self, ws: Any) -> None:
        book, row, look = self.book, 8 + self.R, {"bold": True, "font_color": "#1F4E79"}
        shown = (self.R - 1) // 2
        rate = f'TEXT(Rate_{shown + 1},"0.0%")'

        def million(name: str) -> str:
            return f'TEXT({name}/1000000,"#,##0.00")&" million'
        self._line(ws, row, 0, f'"At "&{rate}&" the company is worth $"&{million("Worth_together")} to its owner."', "text", **look)
        self._line(ws, row + 1, 0, f'"Its blocks by themselves would be worth $"&{million("Worth_apart")}."', "text", **look)
        self._line(ws, row + 2, 0, f'"Being one company adds $"&{million("Worth_added")}."', "text", **look)

        row += 5
        ws.write_string(row - 1, 0, "Row of Values that the column reads", book.words)
        book.formula(ws, row, 0, '"What it is worth: "&Business', book.heading)
        for j in range(self.R):
            self._line(ws, row - 1, 1 + j, f"(Business_no-1)*Rates+{j + 1}", "integer", "Row of Values that a column reads" * (j == 0),
                       "Of the business shown, at the discount rate of the column.", font_color="#595959", italic=True, font_size=8)
            book.formula(ws, row, 1 + j, f'"At "&TEXT(Rate_{j + 1},"0.0%")', book.figure_heading)
        for i, (name, heading, kind) in enumerate(_VALUES):
            strong = {"bold": True} if name in ("appraisal_value", "return_on_capital") else {}
            ws.write_string(row + 1 + i, 0, heading, book.format("text", **strong))
            for j in range(self.R):
                at = Grid("Summary", row - 1, 1 + j).at(fix="r").split("!")[1]
                self._line(ws, row + 1 + i, 1 + j, f"INDEX({self.value.whole(name)},{at})", kind, "A value of the business shown" * (i + j == 0),
                           "Its column of Values, in the row at the top of the column.", **strong)
        row += len(_VALUES) + 1
        ws.write_string(row, 0,
                        "Appraisal value = paid out at the valuation date + present value of what is paid later. Value of the business = its profit "
                        "less the cost of holding capital.", book.format("text", italic=True, font_color="#595959"))

        row += 2
        book.formula(ws, row, 0, f'"Each block, at "&{rate}', book.heading)
        book.headings(ws, row, ["Worth by itself", "Worth in the company", "Added by being in it", "Surplus held by itself",
                                "Surplus held in the company",
                                "Surplus freed"], 1, figures=0)
        ws.set_row(row, 28)
        table = Grid("Summary", row + 1, 1, self.B + 1, 6)
        for b, name in enumerate((*self.blocks, "All of them")):
            last, at = b == self.B, row + 1 + b
            strong = {"bold": True, "top": 1} if last else {}
            ws.write_string(at, 0, name, book.format("text", **strong))
            for j, (measure, inside) in enumerate((("appraisal_value", 0), ("appraisal_value", self.B), ("", 0), ("surplus_held", 0),
                                                   ("surplus_held", self.B))):
                if measure:
                    text = f"SUM({table.down(j, 0, self.B - 1)})" if last else self.value.grids[measure].at((b + inside) * self.R + shown)
                    self._line(ws, at, 1 + j, text, heading=("" if j else "Added up" if last else "A value of each block") * (b in (0, self.B)),
                               words="Of the blocks." if last else "From Values, by itself or in the company.",
                               name={0: "Worth_apart", 1: "Worth_together"}.get(j, "") if last else "", **strong)
            self._line(ws, at, 3, f"{table.at(b, 1)}-{table.at(b, 0)}", heading="Added by being in the company" * (b == 0),
                       words="In the company - by itself.",
                       step="D7", name="Worth_added" * last, **strong)
            self._line(ws, at, 6, f"{table.at(b, 3)}-{table.at(b, 4)}", heading="Surplus freed" * (b == 0), words="Held by itself - in the company.",
                       step="D7", **strong)
        ws.write_string(row + 3 + self.B, 0,
                        "A block in the company is charged its share of the company's requirement, so the shares add up to what the company holds.",
                        book.format("text", italic=True, font_color="#595959"))
        paid, held = (Grid("By year", self._line_row(name), 1, 1, self.D).block() for name in ("dividend", "surplus_held"))
        book.bars(ws, f"A{row + 6 + self.B}", "The business shown: paid to its owner, and surplus held, at each year-end ($m)",
                  Grid("By year", TOP, 1, 1, self.D).block(), [("Distributable earnings", paid), ("Surplus held", held)])

    @staticmethod
    def _line_row(name: str) -> int:
        """The row of `By year` with the last line of that name: a balance's own, where the line is shown twice."""
        return TOP + 1 + max(i for i, (line, _, _) in enumerate(_BY_YEAR) if line == name)

    def _by_year(self, ws: Any) -> None:
        """The account of the business shown with the years across, then what every business pays."""
        book, every = self.book, self.sheets["all"]
        assert isinstance(every, StepSheet)
        kinds, title = {column.key: column.kind for column in every.columns}, book.format("text", bold=True, font_color="#1F4E79")
        ws.write_string(TOP - 1, 0, "Row of All businesses that the column reads", book.words)
        book.formula(ws, TOP, 0, "Business", book.heading)
        for d in range(self.D):
            self._line(ws, TOP - 1, 1 + d, f"(Business_no-1)*Year_ends+{d + 1}", "integer", "Row of All businesses that a column reads" * (d == 0),
                       "Of the business shown, at the year-end of the column.", "D4", font_color="#595959", italic=True, font_size=8)
            book.formula(ws, TOP, 1 + d, f"INDEX(Year_end_list,{d + 1})", book.format("date", bold=True, bottom=1, bg_color="#E8EDF0"))
        for i, (name, label, total) in enumerate(_BY_YEAR):
            row, role = TOP + 1 + i, "total" if total else "calc"
            ws.write_string(row, 0, label, book.format("text", role) if name else title)
            for d in range(self.D if name else 0):
                at = Grid("By year", TOP - 1, 1 + d).at(fix="r").split("!")[1]
                text = f"INDEX({every.whole(name)},{at})"
                if name == "limit":                                                       # an empty cell reads as 0
                    text = f'IF({text}="","",{text})'
                book.formula(ws, row, 1 + d, text, book.format(kinds[name], role, align="right"))
                if (i, d) == (1, 0):
                    book.lists(Listed("A line of the business shown", "Its column of All businesses, in the row at the top of the column.",
                                      Grid("By year", row, 1), tidy(text), "D4"))
        row = TOP + len(_BY_YEAR) + 2
        ws.write_string(row, 0, "Distributable earnings of every business", title)
        for e, label in enumerate(self.labels):
            role = "total" if label == COMPANY else "calc"
            ws.write_string(row + 1 + e, 0, label, book.format("text", role))
            for d in range(self.D):
                book.formula(ws, row + 1 + e, 1 + d, every.grids["dividend"].at(e * self.D + d), book.format("dollars", role))
        ws.freeze_panes(TOP + 1, 1)

    # -- the check ---------------------------------------------------------------------------------------

    def _compare(self) -> List[Comparison]:
        """The engine's figures for every scenario, and how far the workbook's are from them for the one chosen."""
        book, every, account, inside, n, R = self.book, self.sheets["all"], self.sheets["account"], self.sheets["inside"], len(self.labels), self.R
        assert isinstance(every, StepSheet) and isinstance(account, StepSheet) and isinstance(inside, StepSheet)
        steps = {column.key: column for column in every.columns}
        engine = engine_sheet(book, "Business", self.of, [(steps[name], theirs) for name, theirs in _COMPARED],
                              [result.frame for result in self.results])
        out = difference_sheet(book, "Business", self.of, [(every, steps[name]) for name, _ in _COMPARED], engine, _LEAST)
        out += [Comparison(f"Left over by the run beyond its tolerance: {what}",
                           f"MAX({largest(sheet.whole('left'))}-MAX({account.whole('tolerance')}),0)",
                           f"MAX({account.whole('tolerance')})") for what, sheet in (("each block by itself and the company", account),
                                                                                     ("blocks in the company", inside))]

        S = len(self.scenarios)
        ws = book.sheet("Engine values", "check", "The engine's values of each business at every discount rate, for every scenario ($).",
                        widths=(34, 14, 12, *[18] * len(_VALUES)))
        book.headings(ws, TOP - 1, ["Business", "Scenario", "Discount rate", *[heading for _, heading, _ in _VALUES]], figures=2)
        ws.set_row(TOP - 1, 40)
        frame = pd.concat([result.values.assign(business=label) for label, result in zip(self.labels, self.results)], ignore_index=True)
        book.values(ws, Grid("Engine values", TOP, 0, len(frame), 2), frame[["business", "scenario"]], role="engine")
        book.values(ws, Grid("Engine values", TOP, 2, len(frame)), frame["discount_rate"], "percent", "engine")
        theirs = {name: Grid("Engine values", TOP, 3 + j, len(frame)) for j, (name, _, _) in enumerate(_VALUES)}
        for name, _, kind in _VALUES:
            book.values(ws, theirs[name], frame[name], kind, "engine")
        ws.freeze_panes(TOP, 3)
        apart = StepSheet(book, "Values differ", "The workbook's values less the engine's, for the scenario chosen.", "It has the rows of Values.",
                          "No.", (
            Part("The row", "", (
                Col("business", "Business", "label", "From Values.", "{values.business}", width=34),
                Col("rate", "Discount rate", "percent", "From Values.", "{values.rate}", width=11),
                Col("row", "Row of Engine values", "integer", "Of the business, the scenario chosen and the discount rate.",
                    "INT(({t}-1)/Rates)*Scenarios*Rates+(Scenario_no-1)*Rates+MOD({t}-1,Rates)+1", width=11))),
            Part("Differences", "", tuple(
                Col(name, heading, "tiny", "The value - the engine's, in the row given. N makes an empty one 0.",
                    f"N({{values.{name}}})-N(INDEX({{theirs.{name}_all}},{{row}}))", again=j > 0) for j, (name, heading, _) in enumerate(_VALUES)))),
            n * R, width=17, kind="check", start=1, frozen=3)
        assert len(frame) == n * S * R
        apart.write(values=self.value, theirs=Columns(theirs))
        return out + [Comparison(heading, largest(apart.whole(name)), largest(self.value.whole(name)), _LEAST if kind == "dollars" else 1.0)
                      for name, heading, kind in _VALUES]


__all__ = ["write_dividends"]
