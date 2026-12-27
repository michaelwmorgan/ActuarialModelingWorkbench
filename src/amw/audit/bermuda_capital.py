"""
amw.audit.bermuda_capital
=========================
**Bermuda solvency capital and the economic balance sheet in Excel, for each block and the company: Steps B1, B3, B6-B8, C3
and V1-V4 worked out again.**

Inputs : a company's Bermuda results (`amw.runner.company.run_company`): each block's assets and their market values, its best
         estimate, what assets and best estimate lose under the interest rate shocks, and what it is charged on for
         insurance, lapses and expenses now and in every year ahead; the Bermuda Monetary Authority's factors and
         correlations; each scenario's risk-free curves.
Calc   : every asset's charge from its rating and market value; the interest rate charge and its offset; insurance risk with
         the correlations, by the new formula and the old; the risk margin, year by year to the end of the business; capital
         on the economic balance sheet; tax relief and the enhanced capital requirement. All of it is worked out for each
         block, for the company and for every other set of blocks (`amw.audit.capital`).
Outputs: a workbook that ties to the engine for each block and the company at every year-end of every scenario.

The values under the shocks (Step B3) and under the stresses on lapses and expenses (Steps B4 and B5) come from projecting the
block again, so they are inputs here. The bond workbook works out a bond's value on any curve, a shocked one too.

Upstream  : `capital` and `capital_inputs` (the sheets both regimes share); `amw.runner.bscr` and `amw.assets.bscr` (the figures
            compared with).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps B1-B8, C3 and V1-V4; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetBalance
from amw.assets.bscr import counterparty_names
from amw.assumptions.bscr import BSCR_YEARS, FULLY_PHASED_IN, phase_in
from amw.core import MONTHS_PER_YEAR, ReserveItem
from amw.runner.bscr import INSURANCE_RISKS, LARGEST_COUNTERPARTIES, MARKET_RISKS, OLD_OPERATIONAL_CAP, STRESSED_RISKS
from amw.runner.company import CompanyResult
from amw.runner.income_tax import DEFERRED_TAX

from .capital import CapitalWorkbook, Choices, Line
from .capital_inputs import Assets, Factors, Pick
from .company_sheets import input_table
from .input_map_company import BERMUDA_CAPITAL
from .sheets import Grid
from .step_sheets import TOP, Col, DatedSheet, Given, Part, StepSheet, Term

_YES_NO = ("yes", "no")
#: A block's items by year-end: the engine's column and its heading.
BALANCES = (
    ("best_estimate", "Best estimate"), ("base_requirement", "What the base scenario alone needs"), ("asset_loss_up", "Rates up: fall in the assets"),
    ("liability_fall_up", "Rates up: fall in the best estimate"), ("asset_loss_down", "Rates down: fall in the assets"),
    ("liability_fall_down", "Rates down: fall in the best estimate"), ("asset_dollar_duration", "Dollar duration of the assets"),
    ("liability_dollar_duration", "Dollar duration of the best estimate"), ("current_tax_payable", "Tax owed"),
    ("statutory_reserve", "Statutory reserve"), ("book_value", "Book value of the assets"),
    ("statutory_difference", "Statutory balance sheet's net liabilities over the tax return's"),
)
#: What a block is charged on now and in every year ahead: the engine's columns added up, and a heading.
AHEAD = (
    ("amount_at_risk", "Net amount at risk"), ("illness_at_risk", "Critical illness at risk"), ("morbidity", "Morbidity charge on long-term care"),
    ("longevity", "Longevity charge"), ("other", "Other insurance risk charge"), ("lapse_up", "Loss with lapses up"),
    ("lapse_down", "Loss with lapses down"), ("mass_lapse", "Loss in a mass lapse"),
    ("mass_lapse_netted", "Loss in a mass lapse, gains netted"), ("expense", "Loss with expenses up"),
)
_SPLIT = ("amount_at_risk", "illness_at_risk")
#: The insurance charges, in the order of the columns: the last five are the stressed ones, the first four those with other insurance risk.
CHARGES = (("other", "Other insurance risk"), ("mortality", "Mortality"), ("morbidity", "Morbidity"), ("longevity", "Longevity"), ("lapse", "Lapse"),
           ("expense", "Expense"))
_WITH_OTHER, _STRESSED = ("other", "mortality", "morbidity", "longevity"), ("mortality", "morbidity", "longevity", "lapse", "expense")
_MARKET = ("fixed_income", "interest", "concentration")
#: Charges side by side that a formula reads as one block: the first and the last.
_BLOCKS = {"market": ("fixed_income", "concentration"), "with_other": ("other", "longevity"), "stressed": ("mortality", "expense")}
#: Groups of factors that set what a block is charged on: they are in the amounts on `Years ahead`. The correlations have a sheet of their own.
_NOT_HERE = ("cash_diversification", "disability_premium", "disability_claims", "longevity", "other_insurance", "lapse", "mass_lapse_multiple",
             "mass_lapse_floor", "expense", "correlation_market", "correlation_market_rates_up", "correlation_long_term",
             "correlation_long_term_stressed",
             "phase_in")

#: Steps used in more than one place.
INSURANCE_STRESSED = "SQRT(SUMPRODUCT(MMULT({stressed},Correlation_stressed),{stressed}))"
INSURANCE_OTHER = "SQRT(SUMPRODUCT(MMULT({with_other},Correlation_other),{with_other}))"
INSURANCE = "{lapse_weight}*{insurance_stressed}+(1-{lapse_weight})*{insurance_with_other}"
OLD_INSURANCE = "SQRT({mortality}^2+{morbidity}^2+{longevity}^2+{other}^2+2*F_correlation_old_mortality_longevity*{mortality}*{longevity})"
MARKET = "SQRT(SUMPRODUCT(MMULT({market},IF({loss_rates_up}>={loss_rates_down},Correlation_market_up,Correlation_market)),{market}))"
OLD_MARKET = "SQRT({fixed_income}^2+{interest_old}^2+{concentration}^2)"
BASIC = "SQRT({market_risk}^2+{insurance_risk}^2+2*F_correlation_basic_market_long_term*{market_risk}*{insurance_risk})"
OPERATIONAL = "Operational_risk*{basic_bscr}"
NEW = "{basic_bscr}+{operational_risk}"
OLD = "SQRT({old_market_risk}^2+{old_insurance_risk}^2)*(1+Old_operational_risk)"
PHASED = "{old_formula}+({new_formula}-{old_formula})*{new_formula_weight}"
_HOW_TO = [
    "Summary: choose a scenario and a year-end, and change the size of a block. The whole workbook follows, and the economic balance sheet is at the "
    "foot of the table.",
    "Diversification: what each block needs alone and adds to the company, what every pair saves, where the saving comes from, and one block at "
    "other sizes.",
    "Assets and Market values: change an asset's class, rating, issuer or market value, or add one in the empty rows. What the assets lose under the "
    "interest rate shocks is on Balances and does not follow.",
    "Factors, Correlations and Choices: change a factor or a correlation, the operational risk charge, the phase-in or the number of issuers.",
    "Cases has the formula itself. Each row is a set of blocks at a date and each column a step, so following one row is following them all. Risk "
    "margin has the years ahead of every case.",
    "The Check sheet compares with the engine for the scenario and year-end chosen. After you change an input it shows what the change does.",
]
_SOURCES = ["Bermuda Monetary Authority, Insurance (Prudential Standards) (Class C, Class D and Class E Solvency Requirement) Rules 2011, as "
            "amended: factors in inputs/tables/bma/bscr_factors.csv (docs/methods.md has the references).",
            "Interest rate shocks: the BMA's consultation of March 2018, in inputs/tables/bma/interest_rate_shocks.csv."]


def write_bermuda_capital(path: Union[str, Path], result: CompanyResult, title: str = "") -> Path:
    """Write the workbook for a company's Bermuda results, and give back where it is."""
    return _BermudaCapital(Path(path), result, title or f"{result.company.name}: Bermuda solvency capital",
                           "Works out the economic balance sheet, the risk margin and the enhanced capital requirement from each block's assets, "
                           "best estimate and insurance exposures, for every block by itself and for the company, and what the blocks save each "
                           "other. It is the calculation of amw.runner.bscr (Steps B1-B8 of docs/formula-map.md) worked out again in Excel, and "
                           "the Check sheet shows that the two agree.", _HOW_TO, _SOURCES, BERMUDA_CAPITAL).write()


class _BermudaCapital(CapitalWorkbook):
    regime, requirement, held, ratio = "bermuda", "target_capital", "capital", "bscr_ratio"
    names, name_of = ("by_counterparty", "counterparty", "value"), staticmethod(counterparty_names)
    lines = (
        Line("fixed_income", "Fixed income risk"), Line("interest", "Interest rate risk"), Line("concentration", "Concentration"),
        Line("market_risk", "Market risk"), Line("mortality", "Mortality"), Line("morbidity", "Morbidity"), Line("longevity", "Longevity"),
        Line("other", "Other insurance risk"), Line("lapse", "Lapse"), Line("expense", "Expense"), Line("insurance_risk", "Long-term insurance risk"),
        Line("basic_bscr", "Basic BSCR"), Line("operational_risk", "Operational risk"), Line("new_formula", "BSCR by the new formula"),
        Line("old_formula", "BSCR by the old formula"), Line("before_relief", "BSCR before tax relief, as phased in"),
        Line("tax_relief", "Tax relief", saves=False), Line("bscr", "BSCR"), Line("minimum_margin", "Minimum margin of solvency"),
        Line("enhanced_capital_requirement", "Enhanced capital requirement"), Line("target_capital", "Capital needed at the target"),
        Line("market_value", "Assets at market value", saves=False), Line("best_estimate", "Best estimate"), Line("risk_margin", "Risk margin"),
        Line("current_tax_payable", "Tax owed", saves=False), Line("deferred_tax", "Deferred tax", saves=False),
        Line("capital", "Capital on the economic balance sheet", saves=False), Line("excess_capital", "Capital above the target", saves=False),
        Line("bscr_ratio", "BSCR ratio: capital over the enhanced requirement", "percent", False),
    )

    # -- choices and inputs -------------------------------------------------------------------

    def choices(self) -> List[Choices]:
        rules = self.whole.rules
        return [
            Choices("The formula", "B6", (
                Given("Company_issuers", "Number of issuers, all of one size (0: the names on the Assets sheet)", rules.issuers or 0, "integer",
                      "The ten largest counterparties are charged twice."),
                Given("Cash_rating", "Credit rating of the bank that holds the cash", rules.cash_rating, "text", "In S&P's notation or Moody's."),
                Given("Operational_risk", "Operational risk, as a share of the rest", rules.operational_risk, "percent",
                      "1% to 20%, from the company's own assessment of its risk management."),
                Given("Old_operational_cap", "The most the old formula takes of it", OLD_OPERATIONAL_CAP, "percent"),
                Given("Alm_credit", "Credit for asset and liability management in the old interest rate charge", rules.alm_credit, "percent",
                      "Up to 50%."),
                Given("Premiums_adjustable", "Premiums or charges can be changed enough to matter", "yes" if rules.adjustable_premiums else "no",
                      "text",
                      "yes halves the mortality and critical illness factors.", _YES_NO),
                Given("Fully_phased_in", "The new formula alone, at every date", "yes" if rules.fully_phased_in else "no", "text",
                      "yes takes lapse and expense charges in full too. no takes the weights on Correlations, by year.", _YES_NO))),
            Choices("Tax and the minimum", "B8", (
                Given("Tax_rate", "Tax rate for deferred tax and tax relief", float(self.whole.exposures["tax_rate"].iloc[0]), "percent"),
                Given("Asset_supported", "Future profits support a net deferred tax asset", "yes" if rules.deferred_tax_asset_supported else "no",
                      "text",
                      "no: only a net liability is held.", _YES_NO),
                Given("Minimum_margin", "Minimum margin of solvency ($)", "by size" if rules.minimum_margin is None else rules.minimum_margin,
                      "dollars",
                      "by size: the BMA's floor for the assets the company has."))),
        ]

    def terms(self) -> List[Term]:
        return [
            Term("Old_operational_risk", "Operational risk in the old formula", "MIN(Operational_risk,Old_operational_cap)", "percent",
                 "The charge, up to the most the old formula takes."),
            Term("Bank_row", "Row of the bank's rating on the rating scale",
                 "IFERROR(MATCH(Cash_rating,Rating_scale,0),IFERROR(MATCH(Cash_rating,Rating_moodys,0),0))",
                 how="On Factors, in S&P's notation or else in Moody's. 0: not there."),
            Term("Bank_rating", "BSCR rating of the bank", 'IF(Bank_row=0,"8",INDEX(Rating_bscr,Bank_row)&"")', "text",
                 "From the scale; 8 is not rated."),
            Term("Years_listed", "Years ahead listed for each year-end", "MAX(Ahead_years)+1",
                 how="Years ahead has a row for each block in each of them."),
            Term("Curve_terms_listed", "Terms of a risk-free curve", "COUNT(Curve_terms)", how="Counted on Curves."),
        ]

    def inputs(self) -> None:
        self.factors = Factors(self.book, self.whole.factors, ("bond", "rmbs", "cmbs_abs", "mortgage", "cash"),
                               "Source: Bermuda Monetary Authority; inputs/tables/bma/bscr_factors.csv. Factors for longevity, long-term care, "
                               "lapses and expenses are in the amounts on Years ahead.", _NOT_HERE)
        self.factors.in_use([Pick("mortality", "Mortality", "Premiums_adjustable", "amount_at_risk|adjustable", "amount_at_risk|not_adjustable"),
                             Pick("illness", "Critical illness", "Premiums_adjustable", "illness_at_risk|adjustable",
                                  "illness_at_risk|not_adjustable")])
        self._correlations()
        self.assets = Assets(self.book, self.runs, self.of, AssetBalance.MARKET_VALUE.value, self.name_of, self.ten_largest_names())
        values = self.assets.amounts("Market values", "Market value of each asset at every year-end, before the month's liability cash flow ($).")
        self.tables = {"own": input_table(
            self.book, "Balances",
            "Each block's best estimate, its values under the interest rate shocks, and its statutory and tax balances, at every year-end ($).",
            "From the projection: Steps S6, B2 and B3 for the first eight, S3 and T7 for the rest.", self.of, BALANCES,
            {block: self._balances_of(block) for block in self.blocks})}
        self._ahead_inputs()
        self._curves()
        kind = "{asset.asset_class}"
        self.asset_sheet("Each asset's factor, market value and charge, for the scenario chosen ($).", (
            Part("Its BSCR rating", "B1", (
                Col("scale_row", "Row of its rating on the rating scale", "integer",
                    "On Factors, in S&P's notation or else in Moody's. 0: not there.",
                    "IFERROR(MATCH({asset.rating},Rating_scale,0),IFERROR(MATCH({asset.rating},Rating_moodys,0),0))"),
                Col("bscr", "BSCR rating", "text", "From the scale; 8 is not rated.", 'IF({scale_row}=0,"8",INDEX(Rating_bscr,{scale_row})&"")'))),
            Part("Its factor", "B1", (
                Col("treasury", "US government bond (1 = yes)", "integer", "A bond whose sector on Assets is government or treasury.",
                    f'IF(AND({kind}="bond",OR({{asset.sector}}="government",{{asset.sector}}="treasury")),1,0)'),
                Col("security", "Group of its factor, if a security", "text",
                    "bond, rmbs for residential mortgages, or else cmbs_abs, by its class on Assets.",
                    f'IF({kind}="bond","bond",IF(OR({kind}="mbs",{kind}="cmo"),"rmbs","cmbs_abs"))'),
                Col("group", "Group of its factor", "text", "cash, mortgage, or that of a security.",
                    f'IF({{asset_id}}="","",IF({kind}="cash","cash",IF({kind}="mortgage_loan","mortgage",{{security}})))'),
                Col("item", "Item of its factor", "text",
                    "The bank's rating for cash, commercial for a mortgage, 0 for the US government, else its BSCR rating.",
                    'IF({group}="cash",Bank_rating,IF({group}="mortgage","commercial",IF({treasury}=1,"0",{bscr})))'),
                Col("row", "Row of its factor", "integer", "Of the group and item on Factors.",
                    'IF({group}="",0,MATCH({group}&"|"&{item},Factor_key,0))'),
                Col("factor", "Factor", "factor", "From Factors.", "IF({row}=0,0,INDEX(Factor_value,{row}))"))),
            Part("Its counterparty", "B6", (
                Col("name", "Counterparty", "label", "The government, the bank, the issuer on Assets, or itself without one.",
                    'IF({group}="","",IF({treasury}=1,"US government",IF({group}="cash","bank",IF({asset.issuer}="",{asset_id},{asset.issuer}))))',
                    width=34),
                Col("counted", "One counterparty (1 = yes)", "integer", "It stands for one name on Assets.", "IF({asset.names}=1,1,0)"))),
        ), (Part("Amounts by year-end", "B1", (
            Col("value", "Market value", "dollars", "From Market values.", "N(INDEX({value.by_date},1,Scenario_start+{no}))"),
            Col("charge", "Charge", "dollars", "Market value, at least 0, x factor.", "MAX({value},0)*{factor}"),
            Col("amount", "Amount with a counterparty", "dollars", "Market value, at least 0, for one that stands for one name.",
                "MAX({value},0)*{counted}"),
            Col("again", "Charged again", "dollars", "The charge once more: for the ten largest counterparties.", "{charge}*{counted}"))),),
            {"Asset_block": "block", "Asset_group": "group", "Asset_treasury": "treasury", "Asset_name": "name", "Asset_value": "value",
             "Charge": "charge"}, value=values)

    def _balances_of(self, block: str) -> pd.DataFrame:
        """The engine's exposures by date, with the statutory balances behind its deferred tax (Step B8)."""
        run = self.runs[block]
        rows = pd.concat([run.scenario(name).set_index("month").loc[self.months] for name in self.scenarios], ignore_index=True)
        tax = run.inputs["run"]["income_tax"]
        return self.parts[block].exposures.reset_index(drop=True).assign(
            statutory_reserve=rows[ReserveItem.TOTAL.value], book_value=rows["asset_book_value"],
            statutory_difference=0.0 if tax is None or tax.rate == 0 else rows[DEFERRED_TAX] / tax.rate)

    def _correlations(self) -> None:
        """The correlation matrices, with a name each, and beside them the weights by year of the new formula and of lapse and expense charges."""
        factors, book = self.whole.factors, self.book
        tables = (
            ("Correlation_market", "Market risk, when rates down is the worse shock", _MARKET, factors.correlation("correlation_market", _MARKET)),
            ("Correlation_market_up", "Market risk, when rates up is the worse shock", _MARKET,
             factors.correlation("correlation_market", _MARKET, over="correlation_market_rates_up")),
            ("Correlation_other", "Insurance risk with other insurance risk", _WITH_OTHER, factors.correlation("correlation_long_term", _WITH_OTHER)),
            ("Correlation_stressed", "Insurance risk with lapse and expense risk", _STRESSED,
             factors.correlation("correlation_long_term_stressed", _STRESSED)),
        )
        assert set(MARKET_RISKS) == set(_MARKET) and set(INSURANCE_RISKS) == set(_WITH_OTHER) and set(STRESSED_RISKS) == set(_STRESSED)
        ws = book.sheet("Correlations", "input",
                        "How much of two risks is taken to come together, and the weights of the new formula by year. Each table has a name that "
                        "formulas use.", "Market risk with insurance risk, and the old formula's, are on Factors.",
                        (64, *[14] * 5, 4, 16, 16, 16))
        row = TOP - 2
        for name, holds, risks, matrix in tables:
            ws.write_string(row, 0, f"{name}: {holds}", book.format("text", bold=True))
            book.headings(ws, row + 1, ["", *[r.replace("_", " ") for r in risks]], figures=1)
            cells = Grid("Correlations", row + 2, 1, len(risks), len(risks))
            for i, risk in enumerate(risks):
                ws.write_string(row + 2 + i, 0, risk.replace("_", " "))
            book.values(ws, cells, matrix, "percent")
            book.name(name, cells.block())
            book.takes(name, f"Correlations: {holds.lower()}", cells)
            row += len(risks) + 4
        years = [BSCR_YEARS[0]]
        while phase_in(years[-1]) != FULLY_PHASED_IN:
            years.append(years[-1] + 1)
        ws.write_string(TOP - 2, 7, "Phase_years, Phase_new, Phase_lapse: weights by year. The last year's stay.", book.format("text", bold=True))
        book.headings(ws, TOP - 1, ["Year", "New formula", "Lapse and expense charges"], 7, figures=0)
        cells = Grid("Correlations", TOP, 7, len(years), 3)
        book.values(ws, Grid("Correlations", TOP, 7, len(years)), years, "integer")
        weights = Grid("Correlations", TOP, 8, len(years), 2)
        book.values(ws, weights, [[w.new_formula, w.lapse_and_expense] for w in map(phase_in, years)], "percent")
        for name, column in (("Phase_years", 0), ("Phase_new", 1), ("Phase_lapse", 2)):
            book.name(name, cells.down(column))
        book.takes("Phase-in", "Correlations: weights by year", weights)

    def _ahead_inputs(self) -> None:
        """What each block is charged on in every year ahead, from every year-end of every scenario: the blocks one under another in each year."""
        self.last_year = [int(part.by_year["ahead"].max()) for part in self.parts.values()]
        years, tables = max(self.last_year) + 1, []
        every = pd.MultiIndex.from_product([self.scenarios, self.months, range(years)], names=["scenario", "month", "ahead"])
        for part in self.parts.values():
            x = part.by_year
            wide = pd.DataFrame({name: x[f"{name}_adjustable"] + x[f"{name}_not_adjustable"] if name in _SPLIT else x[name] for name, _ in AHEAD})
            tables.append(wide.set_index(pd.MultiIndex.from_frame(x[["scenario", "month",
                                                                     "ahead"]])).reindex(every).fillna(0.0).to_numpy(dtype=float))
        n, book = len(every) * self.B, self.book
        ws = book.sheet("Years ahead", "input",
                        "What each block is charged on at every year-end and in each year after it, until the business has run off ($).",
                        "From the projection: Steps B4 and B5. Each scenario's year-ends in turn, and for each the years ahead, with the blocks one "
                        "under another.", (22, 16, 13, 12, *[17] * len(AHEAD)))
        book.headings(ws, TOP - 1, ["Block", "Scenario", "Year-end", "Years ahead", *[heading for _, heading in AHEAD]], figures=2)
        ws.set_row(TOP - 1, 54)
        date_of = dict(zip(self.months, self.dates))
        keys = [(block, scenario, date_of[month], k) for scenario, month, k in every for block in self.blocks]
        book.values(ws, Grid("Years ahead", TOP, 0, n, 2), [key[:2] for key in keys], role="calc")
        book.values(ws, Grid("Years ahead", TOP, 2, n), [key[2] for key in keys], "date", role="calc")
        ahead = Grid("Years ahead", TOP, 3, n)
        book.values(ws, ahead, [key[3] for key in keys], "integer", role="calc")
        book.name("Ahead_years", ahead.block())
        amounts = np.stack(tables, axis=1).reshape(n, len(AHEAD))
        for j, (name, heading) in enumerate(AHEAD):
            cells = Grid("Years ahead", TOP, 4 + j, n)
            book.values(ws, cells, amounts[:, j], "dollars")
            book.name(f"Ahead_{name}", cells.block())
            book.takes(f"Years ahead.{name}", f"Years ahead: {heading}", cells)
        ws.freeze_panes(TOP, 4)

    def _curves(self) -> None:
        """The risk-free curve seen from each year-end of each scenario, and what $1 in each year ahead is worth (Step B7)."""
        paths, book = {name: self.company.scenarios[name] for name in self.scenarios}, self.book
        terms = np.unique(np.concatenate([path.tenor_months for path in paths.values()]))
        n, count = self.S * self.D, len(terms)
        ws = book.sheet("Curves", "input", "The risk-free curve at every year-end of every scenario: annual spot rates by term in months.",
                        widths=(16, 13, *[10] * count))
        book.headings(ws, TOP - 1, ["Scenario", "Year-end", *[float(t) for t in terms]], figures=1)
        book.values(ws, Grid("Curves", TOP, 0, n), [s for s in self.scenarios for _ in self.dates], role="calc")
        book.values(ws, Grid("Curves", TOP, 1, n), [d for _ in self.scenarios for d in self.dates], "date", role="calc")
        rates = Grid("Curves", TOP, 2, n, count)
        book.values(ws, rates, [paths[s].spot(int(m), terms) for s in self.scenarios for m in self.months], "rate")
        book.name("Curve_rates", rates.block())
        book.name("Curve_terms", Grid("Curves", TOP - 1, 2, 1, count).block())
        book.takes("Curves", "Curves", rates)
        ws.freeze_panes(TOP, 2)
        sheet = DatedSheet(
            book, "Discount factors", "What $1 is worth k + 1 years earlier, on the risk-free curve seen from each year-end of the scenario chosen.",
            "The rate for a term is on the line between the two nearest terms of the curve.", "Years ahead, k", (
                Part("Where the term is on the curve", "B7", (
                    Col("term", "Term: months", "integer", "k + 1 years.", f"{MONTHS_PER_YEAR}*({{t}}+1)"),
                    Col("low", "Place of the term below it", "integer", "The last of Curves at or below it, but not the very last.",
                        "MIN(IFERROR(MATCH({term},Curve_terms,1),1),Curve_terms_listed-1)"),
                    Col("below", "The term below it", "integer", "From Curves.", "INDEX(Curve_terms,1,{low})"),
                    Col("above", "The term above it", "integer", "From Curves.", "INDEX(Curve_terms,1,{low}+1)"),
                    Col("share", "Share of the way to it", "factor", "From the term below to the one above, 0 to 1.",
                        "MIN(MAX(({term}-{below})/({above}-{below}),0),1)"))),),
            (Part("By year-end", "B7", (
                Col("rate", "Spot rate", "rate", "Between the rates for the two terms, by the share.",
                    "INDEX(Curve_rates,Scenario_start+{no},{low})*(1-{share})+INDEX(Curve_rates,Scenario_start+{no},{low}+1)*{share}"),
                Col("factor", "Discount factor", "factor", "1 / (1 + spot rate)^(k + 1).", "1/(1+{rate})^({t}+1)"))),),
            max(self.last_year) + 1, self.D, start=0)
        book.name("Discount_factor", sheet.grids["factor"].block())
        sheet.write()

    # -- what a block is charged on ------------------------------------------------------------

    def exposures(self) -> List[Part]:
        added = "Its assets' at the date, from Asset charges, added up."
        return [
            Part("Its assets", "B1", (
                Col("fixed_income_charge", "Assets: charge", "dollars", added, self.total_of_assets("Charge")),
                Col("named_charge", "Part with a counterparty other than the government", "dollars", "The same without US government bonds.",
                    self.total_of_assets("Charge", "(Asset_treasury=0)")),
                Col("market_value", "Assets at market value", "dollars", added, self.total_of_assets("Asset_value")),
                Col("rate_exposed_value", "Bonds and mortgages at market value", "dollars", "The same without cash.",
                    self.total_of_assets("Asset_value", '(Asset_group<>"cash")')))),
            Part("Its best estimate, the interest rate shocks, and its statutory and tax balances", "B2, B3", (
                self.input_row(self.tables["own"]),
                *(Col(name, heading, "dollars", "From Balances.", f"INDEX({{own.{name}_all}},{{row}})", again=j > 0)
                  for j, (name, heading) in enumerate(BALANCES)))),
            Part("For deferred tax", "B8", (
                Col("temporary_difference", "Economic balance sheet's net liabilities over the tax return's", "dollars",
                    "Statutory's + (best estimate - statutory reserve) - (market - book value of the assets). Before the risk margin.",
                    "{statutory_difference}+{best_estimate}-{statutory_reserve}-({market_value}-{book_value})"),)),
        ]

    def between(self) -> None:
        self.names_sheet("Counterparties",
                         "Market value of what each block has with every counterparty, and the charge on it, by block and date ($).", "B6",
                         "amount", "again", "Market value", "Charged again")

    def write_cases(self) -> None:
        """The formula and, on a sheet of its own, the years ahead of every case, which read each other."""
        for key, (first, last) in _BLOCKS.items():
            self.table.together(key, first, last)
        self._risk_margin()
        self.table.write()

    @staticmethod
    def _weight(name: str, heading: str) -> Col:
        """The weight in a year of the new formula, or of lapse and expense charges."""
        return Col({"Phase_new": "new_formula_weight", "Phase_lapse": "lapse_weight"}[name], heading, "percent", "By year, from Correlations.",
                   f'IF(Fully_phased_in="yes",1,LOOKUP({{year}},Phase_years,{name}))')

    def _risk_margin(self) -> None:
        """Steps B4 to B7 for every case, a row for each year ahead: the insurance charges, the capital they need and its cost."""
        average, own = self.factors.average, self.table.grids
        rows = [(case, k) for case in self.cases for k in range(max(self.last_year[b] for b in case.blocks) + 1)]
        self.first_year: Dict[int, int] = {}
        for i, (case, _) in enumerate(rows):
            self.first_year.setdefault(case.row, i)
        self.years = {row: sum(1 for case, _ in rows if case.row == row) for row in self.first_year}

        def of_case(name: str) -> Callable[[int], str]:
            return lambda row: own[name].at(rows[row][0].row, fix="rc")

        def ahead(name: str) -> Callable[[int], str]:
            sizes = own["sizes"]
            return lambda row: f"MMULT({sizes.across(rows[row][0].row, fix='rc')},INDEX(Ahead_{name},{{row}}):INDEX(Ahead_{name},{{row}}+Blocks-1))"
        headings, added = dict(AHEAD), "How much of each block x its own on Years ahead, added up."

        def amount(key: str, name: str, again: bool = True) -> Col:
            return Col(key, headings[name], "dollars", added, ahead(name), again=again)
        self.margin = StepSheet(
            self.book, "Risk margin",
            "What insurance risk will need in each year ahead, and what holding it costs, for every set of blocks on Cases ($).",
            "The first row of a set, no years ahead, has the charges of today, which Cases reads.", "Row", (
                Part("The set of blocks and the year", "", (
                    Col("what", "Blocks", "label", "", "", width=44), Col("case", "No. on Cases", "integer", "", "", width=9),
                    Col("k", "Years ahead, k", "integer", "", "", width=9),
                    Col("no", "No. of the year-end", "integer", "From Cases.", of_case("no"), width=11),
                    Col("year", "Year", "integer", "The year of the year-end, and k more.", lambda row: f"{of_case('year')(row)}+{{k}}", width=8),
                    Col("row", "Row of Years ahead", "integer", "The first block's. The others are under it.",
                        "((Scenario_start+{no}-1)*Years_listed+{k})*Blocks+1", width=11))),
                Part("What the set is charged on in that year", "B4, B5", (
                    amount("amount_at_risk", "amount_at_risk", False), amount("illness_at_risk", "illness_at_risk"), amount("care", "morbidity"),
                    amount("lapse_up", "lapse_up"), amount("lapse_down", "lapse_down"), amount("mass_lapse", "mass_lapse"),
                    amount("mass_lapse_netted", "mass_lapse_netted"), amount("expense_loss", "expense"))),
                Part("Factors", "B4", (
                    Col("mortality_factor", "Mortality factor", "factor",
                        "The average over the bands on Factors in use that the net amount at risk fills.",
                        average("mortality", "{amount_at_risk}")),
                    Col("illness_factor", "Critical illness factor", "factor", "The same for critical illness.",
                        average("illness", "{illness_at_risk}"),
                        again=True))),
                Part("The charges", "B4, B5", (
                    amount("other", "other"),
                    Col("mortality", "Mortality", "dollars", "Net amount at risk x factor.", "{amount_at_risk}*{mortality_factor}"),
                    Col("morbidity", "Morbidity", "dollars", "Long-term care + critical illness at risk x factor.",
                        "{care}+{illness_at_risk}*{illness_factor}"),
                    amount("longevity", "longevity"),
                    Col("lapse", "Lapse", "dollars", "The largest of lapses up, down, and half of a mass lapse with gains netted and not.",
                        "MAX({lapse_up},{lapse_down},0.5*({mass_lapse}+MAX({mass_lapse_netted},0)))"),
                    Col("expense", "Expense", "dollars", "At least 0.", "MAX({expense_loss},0)"))),
                Part("Insurance risk, by the new formula and the old", "B6", (
                    self._weight("Phase_lapse", "Weight of lapse and expense charges"),
                    Col("insurance_stressed", "Insurance risk with lapse and expense", "dollars", "Square root of c'Rc.", INSURANCE_STRESSED),
                    Col("insurance_with_other", "Insurance risk with other insurance risk", "dollars", "Square root of c'Rc.", INSURANCE_OTHER),
                    Col("insurance_risk", "Insurance risk, new formula", "dollars", "The two by weight.", INSURANCE),
                    Col("old_insurance_risk", "Insurance risk, old formula", "dollars", "Square root of the squares - half of mortality x longevity.",
                        OLD_INSURANCE))),
                Part("The cost of holding capital for it", "B7", (
                    self._weight("Phase_new", "Weight of the new formula"),
                    Col("new_needed", "Capital by the new formula", "dollars", "With operational risk.", "(1+Operational_risk)*{insurance_risk}"),
                    Col("old_needed", "Capital by the old formula", "dollars", "With operational risk.",
                        "(1+Old_operational_risk)*{old_insurance_risk}"),
                    Col("needed", "Capital needed", "dollars", "Old formula + (new - old) x weight.",
                        "{old_needed}+({new_needed}-{old_needed})*{new_formula_weight}"),
                    Col("discount", "Discount factor for k + 1 years", "factor", "From Discount factors, at the year-end.",
                        "INDEX(Discount_factor,{k}+1,{no})"),
                    Col("cost", "Cost of it today", "dollars", "6% x capital x discount factor.", "F_cost_of_capital*{needed}*{discount}")))),
            len(rows), width=16, height=66, start=1, frozen=2)
        for key in ("with_other", "stressed"):
            self.margin.together(key, *_BLOCKS[key])
        for key, values in (("what", [case.what for case, _ in rows]), ("case", [case.row + 1 for case, _ in rows]), ("k", [k for _, k in rows])):
            self.margin.fill_in(key, values)
        self.margin.write()

    # -- the formula ------------------------------------------------------------------------------

    def steps(self) -> List[Part]:
        def today(name: str) -> Callable[[int], str]:
            return lambda row: self.margin.grids[name].at(self.first_year[row])

        def every_year(row: int) -> str:
            costs, first = self.margin.grids["cost"], self.first_year[row]
            return f"SUM({costs.at(first)}:{costs.at(first + self.years[row] - 1).split('!')[1]})"
        return [
            Part("Interest rate shocks", "B3", (
                Col("loss_rates_up", "Loss when rates rise", "dollars", "Fall in the assets - fall in the best estimate.",
                    "{asset_loss_up}-{liability_fall_up}"),
                Col("loss_rates_down", "Loss when rates fall", "dollars", "Fall in the assets - fall in the best estimate.",
                    "{asset_loss_down}-{liability_fall_down}"),
                Col("worse", "The larger loss", "dollars", "At least 0.", "MAX({loss_rates_up},{loss_rates_down},0)"),
                Col("sba_offset", "Offset for the scenario-based approach", "dollars",
                    "50% of (best estimate - what the base scenario needs), up to 75% of the loss.",
                    "MIN(F_sba_offset_share*MAX({best_estimate}-{base_requirement},0),F_sba_offset_limit*{worse})"),
                Col("duration_mismatch", "Duration mismatch, in years of the assets", "number",
                    "Difference of dollar durations / bonds and mortgages, at least 1.",
                    "MAX(IF({rate_exposed_value}>0,ABS({asset_dollar_duration}-{liability_dollar_duration})/{rate_exposed_value},0),1)"),
                Col("interest_old", "Interest rate risk, old formula", "dollars", "2% x mismatch x bonds and mortgages x (1 - credit).",
                    "F_interest_duration_shock*{duration_mismatch}*{rate_exposed_value}*(1-Alm_credit)"))),
            self.ten_largest("B6", "ten_largest", "Charge on the ten largest again", "The charge of the ten largest counterparties once more."),
            Part("Charges for market risk", "B1, B3, B6", (
                Col("fixed_income", "Fixed income risk", "dollars", "The charge on the assets.", "{fixed_income_charge}"),
                Col("interest", "Interest rate risk", "dollars", "The larger loss - offset.", "{worse}-{sba_offset}"),
                Col("concentration", "Concentration", "dollars",
                    "The ten largest again; or with the number of issuers on Choices, their share of the charge.",
                    f"IF(Company_issuers>0,{{named_charge}}*MIN({LARGEST_COUNTERPARTIES}/MAX(Company_issuers,1),1),{{ten_largest}})"))),
            Part("Charges for insurance risk today", "B4, B5", tuple(
                Col(name, heading, "dollars", "From Risk margin, no years ahead.", today(name), again=j > 0) for j,
                (name, heading) in enumerate(CHARGES))),
            Part("The new formula", "B6", (
                Col("market_risk", "Market risk", "dollars", "Square root of c'Rc. Fixed income and interest correlate 0 when rates up is the worse.",
                    MARKET),
                self._weight("Phase_lapse", "Weight of lapse and expense charges"),
                Col("insurance_stressed", "Insurance risk with lapse and expense", "dollars", "Square root of c'Rc.", INSURANCE_STRESSED),
                Col("insurance_with_other", "Insurance risk with other insurance risk", "dollars", "Square root of c'Rc.", INSURANCE_OTHER),
                Col("insurance_risk", "Long-term insurance risk", "dollars", "The two by weight.", INSURANCE),
                Col("basic_bscr", "Basic BSCR", "dollars", "Square root of (market^2 + insurance^2 + 2 x 12.5% x both).", BASIC),
                Col("operational_risk", "Operational risk", "dollars", "Its share of the basic BSCR.", OPERATIONAL),
                Col("new_formula", "BSCR by the new formula", "dollars", "Basic BSCR + operational risk.", NEW))),
            Part("The old formula, and the two as phased in", "B6", (
                Col("old_market_risk", "Market risk, old formula", "dollars", "Square root of the squares.", OLD_MARKET),
                Col("old_insurance_risk", "Insurance risk, old formula", "dollars", "Square root of the squares - half of mortality x longevity.",
                    OLD_INSURANCE),
                Col("old_formula", "BSCR by the old formula", "dollars", "Square root of the squares, with operational risk up to 10%.", OLD),
                self._weight("Phase_new", "Weight of the new formula"),
                Col("before_relief", "BSCR before tax relief", "dollars", "Old formula + (new - old) x weight.", PHASED))),
            Part("Capital on the economic balance sheet", "B7, B8", (
                Col("risk_margin", "Risk margin", "dollars", "The cost of every year ahead on Risk margin, added up.", every_year),
                Col("difference", "Net liabilities over the tax return's", "dollars", "With the risk margin.",
                    "{temporary_difference}+{risk_margin}"),
                Col("deferred_tax", "Deferred tax", "dollars", "Rate x the difference. A net asset only when Choices says it is supported.",
                    'IF(AND({difference}>0,Asset_supported<>"yes"),0,Tax_rate*{difference})'),
                Col("capital", "Capital on the economic balance sheet", "dollars", "Assets - best estimate - risk margin - tax owed + deferred tax.",
                    "{market_value}-{best_estimate}-{risk_margin}-{current_tax_payable}+{deferred_tax}"))),
            Part("The requirement", "B8", (
                Col("relief_most", "Tax that a loss would save", "dollars", "Deferred tax liability + rate x risk margin, at least 0.",
                    "MAX(-{deferred_tax}+Tax_rate*{risk_margin},0)"),
                Col("tax_relief", "Tax relief", "dollars",
                    "The smallest of rate x BSCR by the new formula, the tax that a loss would save, and 20% of that BSCR.",
                    "MIN(Tax_rate*{new_formula},{relief_most},F_deferred_tax_limit*{new_formula})"),
                Col("bscr", "BSCR", "dollars", "Before tax relief - tax relief.", "{before_relief}-{tax_relief}"),
                Col("margin_by_size", "Minimum margin for the assets", "dollars", "The band on Factors that they fall in.",
                    "LOOKUP(MAX({market_value},0),Over_minimum_margin,Band_minimum_margin)"),
                Col("minimum_margin", "Minimum margin of solvency", "dollars",
                    "The one on Choices, or by the size of the assets. None for no block at all.",
                    "IF(SUM({sizes})=0,0,IF(ISNUMBER(Minimum_margin),Minimum_margin,{margin_by_size}))"),
                Col("enhanced_capital_requirement", "Enhanced capital requirement", "dollars", "The larger of the two.",
                    "MAX({bscr},{minimum_margin})"),
                Col("target_capital", "Capital needed at the target", "dollars", "120% of it.",
                    "F_target_capital_level*{enhanced_capital_requirement}"),
                Col("bscr_ratio", "BSCR ratio", "percent", "Capital / enhanced capital requirement.",
                    "IF({enhanced_capital_requirement}>0,{capital}/{enhanced_capital_requirement},0)"),
                Col("excess_capital", "Capital above the target", "dollars", "Capital - capital needed.", "{capital}-{target_capital}"))),
        ]

    # -- Step V3 --------------------------------------------------------------------------------------

    def sources(self) -> List[Tuple[str, str]]:
        """The BSCR before tax relief with the blocks taken into one company a step at a time: each step's fall is a source. Then tax relief and
        the minimum margin."""
        charges = [*_MARKET, "interest_old", *[name for name, _ in CHARGES]]
        modules = {"market_risk": MARKET, "insurance_stressed": INSURANCE_STRESSED, "insurance_with_other": INSURANCE_OTHER,
                   "insurance_risk": INSURANCE, "old_market_risk": OLD_MARKET, "old_insurance_risk": OLD_INSURANCE}
        rest = {"basic_bscr": BASIC, "operational_risk": OPERATIONAL, "new_formula": NEW, "old_formula": OLD, "before_relief": PHASED}
        by_key = {column.key: column for part in self.formula for column in part.columns}

        def with_company(formula: str) -> str:
            for name in ("loss_rates_up", "loss_rates_down", "lapse_weight", "new_formula_weight"):
                formula = formula.replace(f"{{{name}}}", self.of_company(name))
            return formula

        def added(names: Sequence[str]) -> Dict[str, str]:
            return {name: self.added(name) for name in names}
        modules, rest = ({name: with_company(formula) for name, formula in one.items()} for one in (modules, rest))
        target, floor = "F_target_capital_level", ("enhanced_capital_requirement", "bscr")
        sheet = self.sources_sheet(
            ("The blocks' own BSCR before tax relief, added up", "Their market and insurance risk added up, then the formula",
             "Their charges added up, then the formula", "The company's own interest rate risk",
             "The company's own charges: its BSCR before tax relief"),
            [by_key[name] for name in (*charges, *modules, *rest)], [
                added(["before_relief"]), {**added(["market_risk", "insurance_risk", "old_market_risk", "old_insurance_risk"]), **rest},
                {**added(charges), **modules, **rest},
                {**added(charges), **{name: self.of_company(name) for name in ("interest", "interest_old")}, **modules, **rest},
                {"before_relief": self.of_company("before_relief")}],
            (Col("saved", "Fall from the stage above, at the target", "dollars", "120% of the fall in the BSCR before tax relief.",
                 f"{target}*({{before_relief_before}}-{{before_relief}})"),),
            (("Tax relief: the company's less the blocks'", f"{target}*({self.of_company('tax_relief')}-{self.added('tax_relief')})"),
             ("Minimum margin: what it adds to the blocks' BSCR less what it adds to the company's",
              f"{target}*({self.added(floor[0])}-{self.added(floor[1])}-({self.of_company(floor[0])}-{self.of_company(floor[1])}))")),
            _BLOCKS)
        return [(name, sheet.grids["saved"].at(1 + i)) for i, name in enumerate((
            "Market risk against insurance risk", "Between risks of the same module, such as mortality against longevity",
            "Interest rate gains against losses", "Size, concentration and lapses",
            "Tax relief (less of it when negative)", "Minimum margin of solvency met once"))]


__all__ = ["write_bermuda_capital"]
