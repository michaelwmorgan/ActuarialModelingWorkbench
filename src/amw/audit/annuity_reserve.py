"""
amw.audit.annuity_reserve
=========================
**The CARVM reserve of one deferred annuity at a time in Excel: Step 6e worked out again in live formulas, from the account value up.**

Inputs : policies in the model point layout; a best estimate `Basis` that holds statutory reserves, such as the `annuity` set's; the market rates
         of each economic scenario. The contract's terms, the rates, past Treasury yields and what the law sets are written out as input sheets.
Calc   : for the policy, the month and the scenario chosen on the first sheet:

           - Policy: its record, and what follows from it once;
           - Terms and Market: the scenario's rates, also at the terms that the contract, its adjustment and its competitors go by;
           - Policy years: each policy year's guarantee, surrender charge, credited rate, index rate and nonforfeiture rate;
           - Policy by month: the account value, its minimum nonforfeiture amount, its cash surrender value and the withdrawals; the policies in
             force, with lapses by VM-22's formula; and what is held for them;
           - Valuations and the eight CARVM sheets: for every policy year, one valuation at the anniversary it starts on and one at the
             anniversary it ends on. Guaranteed values go forward a year at a time, and the greatest present value comes back from maturity;
           - Exhibit: the two valuations behind the chosen month, side by side.

Outputs: a workbook that ties to the engine in every month for every policy in it and every scenario, whichever are chosen.

It covers contracts that pay the account value on death and at maturity, guaranteed for whole years. Lapses are the run's own: it has no lapse stress.

Upstream  : `table_sheets` and `policy_sheets` (the input sheets and the comparison), `ProjectionEngine` (the figures compared with) and
            `amw.runner.market_rates` (a scenario's rates).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps 1b to 1f, 2 to 2d, 6e and 6j; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assumptions.required_distributions import FIRST_AGES
from amw.assumptions.treasury import LONGEST_LAG_MONTHS
from amw.core import (
    RESERVE_TIMINGS, AssumptionType, Basis, CashFlow, MarketRates, Occupancy, PolicyValue, ReserveItem, ValuationMethod, coerce_model_points,
    policies_in_force,
)
from amw.projection import MygaProduct, Product, ProjectionEngine
from amw.projection.engine import rate_sensitive as lapse_rule
from amw.projection.engine.policy_values import NONFORFEITURE_SHARE, NONFORFEITURE_TENOR
from amw.projection.engine.terms import StandardProjectionLapse
from amw.projection.statutory import (
    ANNUITY_NONFORFEITURE_CAP, ANNUITY_NONFORFEITURE_REDUCTION, ANNUITY_NONFORFEITURE_ROUNDING, LOWER_ANNUITY_NONFORFEITURE_FLOOR_FROM,
    LOWEST_ANNUITY_NONFORFEITURE_RATE, LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021, NONFORFEITURE_ANNUAL_CHARGE,
)

from .input_map_policies import ANNUITY_RESERVE
from .policy_sheets import (
    Chosen, Measure, by_month_sheet, comparisons, engine_sheet, maturity_terms, own_or_table, policies_sheet, premium_terms, result_lines,
)
from .sheets import Book, Comparison, Grid, Listed, NotCovered, fill, tidy
from .step_sheets import TOP, Col, LineSheet, NamedCells, Part, StepSheet, Term
from .table_sheets import At, annual_reading, class_axes, components, interest_sheet, market_sheet, market_terms, rate_sheets

#: The model point columns the workbook reads, and what kind of figure each is.
POLICY_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("model_point_id", "text"), ("issue_date", "date"), ("valuation_date", "date"), ("duration_months", "integer"), ("date_of_birth", "date"),
    ("issue_age", "integer"), ("count", "number"), ("single_premium", "cents"), ("account_value", "cents"), ("guarantee_period_years", "integer"),
    ("renewal", "text"), ("credited_rate", "rate"), ("minimum_credited_rate", "rate"), ("has_mva", "integer"), ("market_rate_at_issue", "rate"),
    ("nonforfeiture_rate", "rate"), ("nonforfeiture_amount", "cents"), ("tax_qualified", "integer"), ("maturity_age", "integer"),
    ("annual_premium", "cents"), ("premium_mode", "integer"), ("premium_paying_years", "integer"), ("status", "text"), ("valuation_method", "text"),
    ("valuation_plan_type", "text"), ("valuation_interest_rate", "rate"),
)
DECREMENTS = {AssumptionType.MORTALITY: "Mortality", AssumptionType.LAPSE: "Lapse"}
CARVM = ValuationMethod.CARVM.value
#: The sheets that follow every valuation from its anniversary to maturity.
_CARVM_SHEETS = {"mva": "CARVM adjustment", "paid": "CARVM share paid", "av": "CARVM account value", "nf": "CARVM minimum",
                 "cash": "CARVM cash value", "keep": "CARVM keep", "part": "CARVM free share", "worth": "CARVM reserve"}
#: For each: what it has, how, its kind of figure, its formula, and the one of the anniversary it starts from where that differs.
_CARVM_STEPS = {
    "mva": ("The market value adjustment of a surrender at each anniversary.", "From Valuations, for the whole years left. None in a window.", "rate",
            "IF(AND({year.window}=0,{v.until}>{s}),INDEX({v.adjustments},{v.until}-{s}),0)", ""),
    "paid": ("What a surrender at each anniversary pays of the account value.",
             "1 less the surrender charge, times 1 plus the market value adjustment.",
             "factor", "(1-{year.charge_then})*(1+{mva})", ""),
    "av": ("The account value at each anniversary, by what is guaranteed ($).",
           "It grows at the credited rate to the end of the guarantee, and at the minimum rate after.", "cents",
           "IF({s}>Maturity_years,0,{av_above}*(1+IF({s_above}<{v.end},{v.credited},Minimum_rate)))", "{v.av}"),
    "nf": ("The minimum nonforfeiture amount at each anniversary ($).", "Less the yearly charge, with interest.", "cents",
           "IF(OR({s}>Maturity_years,{v.used}=0),0,({nf_above}-Minimum_charge)*(1+IF({s_above}<{v.end},{v.nf_rate},{v.nf_later})))", "{v.nf}"),
    "cash": ("The cash surrender value at each anniversary ($).",
             "The free share is taken without a charge or adjustment. Never below the minimum nonforfeiture amount.", "cents",
             "MAX({av}*({paid}+Free_share*MAX(1-{paid},0)),{nf},0)", ""),
    "keep": ("What the contract is worth at each anniversary to those who keep it for the year ($).",
             "Next year's account value for those who die and reserve for those who live, discounted a year. Read it upwards from maturity.", "cents",
             "IF({s}>=Maturity_years,0,Discount*({year.q}*{av_below}+(1-{year.q})*{worth_below}))", ""),
    "part": ("What the contract is worth at each anniversary to those who take the free share and keep the rest ($).",
             "The free share of the account value, and the other share of what keeping it is worth.", "cents",
             "IF({s}>=Maturity_years,0,Free_share*{av}+(1-Free_share)*{keep})", ""),
    "worth": ("The reserve at each anniversary: the most the policyholder can get ($).",
              "The largest of what a surrender pays, what keeping the contract is worth, and what taking the free share is worth.", "cents",
              "IF({s}>=Maturity_years,{av},MAX({cash},{keep},{part}))", ""),
}
#: What the lapse and withdrawal tables are by that the workbook works out for itself.
_WORKED_OUT = ("years_from_charge_expiry", "guarantee_status", "tax_qualified")
_BY_YEAR = "Policy years completed"
_HOW_TO = [
    "Reserve: choose a policy, an economic scenario and a number of months after the valuation date. Every sheet follows.",
    "Policies, Contract, Assumptions and the tables: change any figure on yellow.",
    "The Check sheet compares the chosen policy with the engine in every month, for the inputs as written.",
    "To follow the reserve of the chosen month, start from Exhibit: it has the two CARVM valuations the reserve is held between. To follow the whole "
    "calculation, read the sheets from Policy on in order.",
    "Policy years has a row for each policy year from issue, and Policy by month one for each month from the valuation date. On Valuations and the "
    "CARVM sheets each column is a valuation, two for each policy year, and on the CARVM sheets each row is an anniversary.",
]
_SOURCES = [
    "CARVM: Standard Valuation Law (NAIC Model #820) Section 5a; Actuarial Guideline XXXIII, also for the free withdrawals (Text 2.A).",
    "Minimum nonforfeiture amounts: Standard Nonforfeiture Law for Individual Deferred Annuities (Model #805) Section 4.",
    "Lapses: the standard projection of VM-22 Section 6.C.5. Required minimum distributions: 26 CFR 1.401(a)(9)-9(c).",
]


def write_annuity_reserve(path: Union[str, Path], model_points: pd.DataFrame, basis: Basis, markets: Mapping[str, MarketRates],
                          title: str = "Annuity reserves", month: int = 12, product: Optional[Product] = None) -> Path:
    """Write the workbook for these policies, and give back where it is. `basis` is the run's, with the statutory basis its reserves are held on, and
    `markets` has the market rates of each economic scenario by its name. It opens on the first policy and scenario, `month` months after the
    valuation date."""
    points = policies_in_force(coerce_model_points(model_points)).reset_index(drop=True)
    return _Reserve(Path(path), points, basis, dict(markets), product or MygaProduct(), title, month).write()


def _guarantees(points: pd.DataFrame) -> pd.Series:
    """Each policy's guarantee period in years, 0 where the file has none."""
    return pd.to_numeric(points.get("guarantee_period_years", pd.Series(0.0, index=points.index)), errors="coerce").fillna(0.0)


def _refuse_what_is_not_covered(points: pd.DataFrame, run: Basis, law: Basis, product: Product) -> None:
    terms, methods = product.policy_terms, set(points.get("valuation_method", pd.Series(dtype=object)).dropna()) | {law.valuation_method.value}
    if (terms is None or {terms.death_benefit, terms.surrender_value, terms.maturity_benefit} != {"account_value"} or not terms.nonforfeiture_minimum
            or terms.renewal_crediting is None or not isinstance(terms.dynamic_lapse, StandardProjectionLapse)):
        raise NotCovered("The workbook values deferred annuities that pay the account value on death and at maturity, never less than the minimum "
                         "nonforfeiture amount on a surrender, with a credited rate set again after the guarantee and lapses by VM-22's formula.")
    if not all(hasattr(b.provider, "library") for b in (run, law)):
        raise NotCovered("The workbook needs a run on an assumption set, as build_basis('best_estimate') gives.")
    if methods != {CARVM}:
        raise NotCovered("The workbook has one reserve method, CARVM.")
    if run.lapse_stress is not None:
        raise NotCovered("The workbook has no lapse stress: use the lapse multiple.")
    if (_guarantees(points) % 1 != 0).any():
        raise NotCovered("The workbook has guarantees of whole years.")


def _nonforfeiture_rate(treasury: str, floor: str) -> str:
    """The formula for Model #805's interest rate from the 5-year Treasury yield, and the least it can be (Step 6j)."""
    return f"MIN(Rate_cap,MAX({floor},ROUND({treasury}/Rate_step,0)*Rate_step-Rate_reduction))"


def _floor(year: str) -> str:
    """The formula for the least that rate can be when it is set in `year`."""
    return f"IF({year}>=Floor_from,Rate_floor,Rate_floor_before)"


def _treasury(month: str) -> str:
    """The formula for the 5-year Treasury yield of the month with that number: not a number where there is none."""
    return f'IFERROR(INDEX(Treasury_yields,MATCH({month},Treasury_months,0)),"none")'


class _Reserve:
    """Writes the workbook. It has `N` months from the valuation date, `Y` policy years from issue, and `V` valuations: two for each policy
    year."""

    def __init__(self, path: Path, points: pd.DataFrame, basis: Basis, markets: Mapping[str, MarketRates], product: Product, title: str,
                 month: int) -> None:
        self.law = basis.reserve_basis or basis
        _refuse_what_is_not_covered(points, basis, self.law, product)
        assert product.policy_terms is not None
        self.points, self.basis, self.markets, self.contract = points, basis, markets, product.policy_terms
        self.tenors = market_terms(markets)
        self.frames = {name: ProjectionEngine().project(points, replace(basis, market=market), product=product).frame
                       for name, market in markets.items()}
        self.N = int(max(frame["month"].max() for frame in self.frames.values())) + 1
        self.month = min(max(month, 0), self.N - 1)
        self.withdraws = basis.provider.has_rates(AssumptionType.PARTIAL_WITHDRAWAL)
        self.parts = {name: components(b.provider.library, b.provider.basis_kind, a, points.columns)
                      for name, b, a in (("q", basis, AssumptionType.MORTALITY), ("w", basis, AssumptionType.LAPSE),
                                         ("law", self.law, AssumptionType.MORTALITY),
                                         *([("part", basis, AssumptionType.PARTIAL_WITHDRAWAL)] if self.withdraws else []))}
        ends = [b.provider.last_table_age(AssumptionType.MORTALITY) + 1 for b in (basis, self.law)]
        self.Y = int(np.ceil((points["maturity_age"].fillna(max(ends)) - points["issue_age"]).max())) + 1
        self.V = 2 * (self.Y - 1)
        charges = self.contract.surrender_charges
        self.schedules = dict(charges) if isinstance(charges, Mapping) else {0: charges}
        self.longest = int(max(_guarantees(points).max(), *self.schedules, 1))
        library, statutory = basis.provider.library, self.law.provider.library
        self.book = Book(
            path, title,
            "Works out the statutory reserve of one deferred annuity at a time, from its terms, the rates and an economic scenario: what its account "
            "and cash values come to in every month, the greatest present value of the benefits the contract guarantees at each anniversary (CARVM), "
            "and what is held for the policies the run expects. It is Step 6e of docs/formula-map.md worked out again in Excel, and the Check "
            "sheet shows that the two agree.",
            _HOW_TO, [*[f"{what}: assumption set {lib.dir.name}. {lib.manifest.get('_note', '')}"
                        for what, lib in (("The run", library), ("The reserve", statutory))][:1 if library.dir == statutory.dir else 2], *_SOURCES],
            ANNUITY_RESERVE)

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        result = book.sheet("Reserve", "result", "The reserve of one policy. Choose it, a scenario and a month in the yellow cells.",
                            widths=(62, 34, 18, 18))
        by_month = book.sheet("By month", "result", "The chosen policy month by month: this workbook's figures, the engine's, and the differences.",
                              widths=(8, 12, *[16] * 21))
        self._inputs()
        self.chosen = Chosen(book, result, self.policies, self.points, self.N, self.month, self.rates.scenarios, next(iter(self.markets)),
                             terms=len(self.tenors))
        self.readings = self._readings()
        self._policy()
        self._terms()
        self.market = self._market()
        self.years = self._policy_years()
        self.monthly = self._by_month()
        self.valuations = self._valuations()
        self._carvm()
        self.exhibit = self._exhibit()
        measures = [Measure(key, what, column, kind, self.monthly.grids[key]) for key, what, column, kind in (
            ("lives", "Policies in force", Occupancy.ACTIVE.value, "lives"),
            ("account", "Account value in force ($)", PolicyValue.ACCOUNT_VALUE.value, "cents"),
            ("cash", "Cash surrender value in force ($)", PolicyValue.CASH_SURRENDER_VALUE.value, "cents"),
            ("paid", "Partial withdrawals ($)", CashFlow.PARTIAL_WITHDRAWAL.value, "cents"),
            ("reserve", "Reserve ($)", ReserveItem.ALR.value, "cents"),
            ("due", "Benefits due ($)", ReserveItem.DLR.value, "cents"), ("total", "Total reserve ($)", ReserveItem.TOTAL.value, "cents"))]
        engine = engine_sheet(book, measures, self.points, self.frames, self.N)
        self.compared = by_month_sheet(book, by_month, measures, engine, self.chosen, self.N, "Engine_column")
        self._result(result)
        book.check([*comparisons(measures, self.compared),
                    Comparison("The policy is valued by CARVM, and there is room for its months and policy years (0 = yes)", "1-Covered", "1")])
        return book.close()

    # -- inputs ---------------------------------------------------------------------------------------------------

    def _inputs(self) -> None:
        book, law = self.book, self.law.provider
        self.classes = [axis for axis in class_axes([table for tables, factors in self.parts.values() for table in (*tables, *factors)])
                        if axis not in _WORKED_OUT]
        columns = [*POLICY_COLUMNS, *((axis, "text") for axis in self.classes if axis not in dict(POLICY_COLUMNS))]
        self.policies = policies_sheet(
            book, self.points, columns, "Blank: a minimum credited rate or nonforfeiture rate is Model #805's; a nonforfeiture amount is built up "
            "from the single premium; a valuation rate is the one for the year of issue; a contract has a market value adjustment.",
            {"renewal": ["annual", "same_term"], "valuation_plan_type": ["A", "B", "C"]})
        self._contract()
        self._assumptions()
        self.rates = market_sheet(book, self.markets, self.N)
        self._past_yields()
        through = int(pd.to_datetime(self.points["valuation_date"], errors="coerce").dt.year.max()) + self.N // 12 + 1
        self.tables: Dict[str, List[Any]] = {
            "q": rate_sheets(book, "Mortality", "The run's annual mortality rates.", *self.parts["q"], through=through),
            "w": rate_sheets(book, "Lapse", "Annual surrender rates before what interest rates add: VM-22's Table 6.5 in the annuity set.",
                             *self.parts["w"], through=through)}
        if self.withdraws:
            self.tables["part"] = rate_sheets(book, "Withdrawal", "The share of the account value withdrawn a year.", *self.parts["part"],
                                              through=through)
        self._required_distributions()
        self.tables["law"] = rate_sheets(book, "Statutory mortality", "Annual mortality rates that reserves are worked out on.", *self.parts["law"],
                                         called="Statutory", through=through)
        interest = law.library.interest_by_issue_year(law.basis_kind)
        self.interest = None if interest is None else interest_sheet(book, "Valuation interest", interest)

    def _contract(self) -> None:
        """What the contract says: its surrender charges on a sheet of their own, and its other terms by name."""
        book, terms, adjustment = self.book, self.contract, self.contract.market_value_adjustment
        cells = NamedCells(book, "Contract", "input", "What the contract says, besides the surrender charges on the next sheet.",
                           headings=("Term", "Value", "Name", "What it does"))
        cells.part("Surrenders and withdrawals")
        cells.given("Expiry_window", "A window after a guarantee ends (1 = yes)", float(terms.expiry_window), "integer",
                    "A surrender in the month after a guarantee ends has no charge and no adjustment.")
        cells.given("Free_share", "Free withdrawals a year, of the account value", terms.free_withdrawal, "percent",
                    "They have no charge and no adjustment.")
        cells.part("Credited rate after the guarantee (Step 1c)")
        renewal = terms.renewal_crediting
        assert renewal is not None
        cells.given("Renewal_term", "Set again each year: the market rate at this term (years)", renewal.tenor_years, "number",
                    "A contract that renews for the same term has the market rate at the length of its guarantee.")
        cells.given("Renewal_spread", "Less", renewal.spread, "rate", "Never below the minimum credited rate.")
        cells.part("Market value adjustment (Step 1c)")
        cells.given("Adjustment_spread", "Added to the market rate", 0.0 if adjustment is None else adjustment.spread, "rate",
                    "The adjustment is ((1 + index rate) / (1 + market rate + this)) ^ years left - 1.")
        cells.given("Adjustment_term", "The market rate's term (years)", None if adjustment is None else adjustment.tenor_years, "number",
                    "Blank: the years left in the guarantee, and for the index rate of a new guarantee its length.")
        cells.part("Minimum nonforfeiture amount (Model #805 Section 4; Step 6j)")
        cells.given("Minimum_share", "Share of each premium", NONFORFEITURE_SHARE, "percent")
        cells.given("Minimum_charge", "Less, at the start of each policy year ($)", NONFORFEITURE_ANNUAL_CHARGE, "cents")
        cells.given("Rate_step", "Interest rate: the 5-year Treasury yield, to the nearer", ANNUITY_NONFORFEITURE_ROUNDING, "rate",
                    "The yield of the month before.")
        cells.given("Rate_reduction", "Less", ANNUITY_NONFORFEITURE_REDUCTION, "rate")
        cells.given("Rate_cap", "But no more than", ANNUITY_NONFORFEITURE_CAP, "rate")
        cells.given("Rate_floor", "And no less than", LOWEST_ANNUITY_NONFORFEITURE_RATE, "rate", "For a rate set from the year below on.")
        cells.given("Floor_from", "From this year on", LOWER_ANNUITY_NONFORFEITURE_FLOOR_FROM, "integer")
        cells.given("Rate_floor_before", "Before it, no less than", LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021, "rate")
        by_guarantee, rows = isinstance(terms.surrender_charges, Mapping), max(1, *(len(schedule) for schedule in self.schedules.values()))
        ws = book.sheet("Surrender charges", "input", "The surrender charge in each year of its schedule, as a share of the account value.",
                        "A column for each guarantee period. None after the last year." if by_guarantee else "", (24, *[12] * len(self.schedules)))
        book.headings(ws, TOP - 1, ["Year of the schedule", *(self.schedules if by_guarantee else ["Charge"])])
        charges, last = Grid(ws.name, TOP, 1, rows, len(self.schedules)), Grid(ws.name, TOP + rows + 1, 1, 1, len(self.schedules))
        years = Grid(ws.name, TOP, 0, rows)
        for k in range(rows):
            ws.write_number(TOP + k, 0, k + 1, book.format("integer"))
        book.values(ws, charges, [[schedule[k] if k < len(schedule) else 0.0 for schedule in self.schedules.values()] for k in range(rows)],
                    "percent")
        book.takes(ws.name, ws.name, charges)
        book.name("Surrender_charges", charges.block())
        book.name("Surrender_charge_years", last.block())
        if by_guarantee:
            book.name("Surrender_charge_guarantees", Grid(ws.name, TOP - 1, 1, 1, len(self.schedules)).block())
        ws.write_string(last.top, 0, "Years with a charge", book.format(bold=True))
        for j in range(len(self.schedules)):
            book.formula(ws, last.top, 1 + j, f"SUMPRODUCT(MAX(({charges.down(j)}>0)*{years.down()}))", book.format("integer"))
        book.lists(Listed("Years with a charge", "The last year of the schedule that has one.", last,
                          tidy(book.on(ws, f"SUMPRODUCT(MAX(({charges.down()}>0)*{years.down()}))")), "1e"))
        self.by_guarantee, self.charge_rows = by_guarantee, rows

    def _assumptions(self) -> None:
        run, law, multiple, rule = self.basis, self.law, self.basis.overlays, self.contract.dynamic_lapse
        assert isinstance(rule, StandardProjectionLapse)
        cells = NamedCells(self.book, "Assumptions", "input", "Multiples of the run's rates, VM-22's lapse formula, and how the reserve is held.",
                           headings=("Assumption", "Value", "Name", "What it does"))
        cells.part("The run")
        cells.given("Mortality_multiple", "Multiple of mortality", multiple.get(AssumptionType.MORTALITY, 1.0), "number", "Times each monthly rate.")
        cells.given("Improvement", "Faster improvement in mortality, a year", run.mortality_improvement, "percent",
                    "Rates in month t are times (1 - it)^(t/12).")
        cells.given("Lapse_multiple", "Multiple of lapse", multiple.get(AssumptionType.LAPSE, 1.0), "number",
                    "Times each monthly rate of the formula below.")
        cells.given("Withdrawal_multiple", "Multiple of partial withdrawals", multiple.get(AssumptionType.PARTIAL_WITHDRAWAL, 1.0), "number",
                    "Times the table's rate, before the free share caps it.")
        cells.part("Lapses: VM-22 Section 6.C.5 (Step 1f)")
        cells.given("Competitor_spread", "A competitor pays the Treasury rate and", rule.competitor_spread, "rate",
                    "At 5, 7 or 10 years for guarantees under 5, under 7, and longer. Under 2 years: the 5-year, or the 3-month rate if that is "
                    "higher.")
        cells.given("Buffer", "What it must pay over the credited rate before policyholders react", rule.buffer, "rate")
        cells.given("Market_factor", "Market factor", lapse_rule.MARKET_FACTOR, "number",
                    "Times the gap in percentage points to the power below, in points.")
        cells.given("Power_in_charges", "Power during the surrender charges", lapse_rule.POWER_IN_CHARGES, "number")
        cells.given("Power_after_charges", "Power after them", lapse_rule.POWER_AFTER_CHARGES, "number")
        cells.given("Loss_sensitivity", "Sensitivity to the loss on surrender", lapse_rule.LOSS_SENSITIVITY, "number",
                    "The market factor is times 1 less this times the share of the account value lost, and at least 0.")
        (low, first), (middle, second), (_, third) = lapse_rule.GMIR_FACTORS
        cells.given("Low_minimum", "A minimum credited rate is low up to", low, "rate")
        cells.given("Middle_minimum", "And in the middle up to", middle, "rate")
        for name, label, factor in (("Low_factor", "Table's rate times, for a low minimum rate", first),
                                    ("Middle_factor", "For one in the middle", second),
                                    ("High_factor", "For a higher one", third)):
            cells.given(name, label, factor, "number")
        cells.given("Lowest_lapse", "Lowest rate a year", rule.lowest, "percent")
        cells.given("Highest_lapse", "Highest rate a year", rule.highest, "percent")
        cells.part("The reserve (Step 6e)")
        cells.given("Reserve_timing", "Reserve between anniversaries", law.reserve_timing, "text",
                    "mean and mid_terminal: half of the reserves at both ends of the policy year. interpolated: in a straight line between them.",
                    RESERVE_TIMINGS)
        cells.given("Usual_rate", "Valuation rate where the table has none", law.discount.annual_rate, "rate",
                    "The Valuation interest sheet has the rates by year of issue.")
        cells.given("VM22_from", "First year of issue under VM-22", law.vm22_from_issue_year, "integer",
                    "CARVM is for earlier ones. Blank for never.")
        cells.given("VM22_exempt", "CARVM for later ones too (1 = yes)", float(law.annuity_pbr_exempt or law.vm22_exclusion_test_passed), "integer",
                    "The company is exempt, or its group of contracts passed the exclusion test.")

    def _past_yields(self) -> None:
        """The 5-year Treasury yield of every month there is one for. A month is numbered 12 x year + month - 1."""
        numbers = np.arange(12 * 1900, 12 * 2200)
        yields = self.basis.provider.past_treasury_rate(numbers, NONFORFEITURE_TENOR)
        known = np.flatnonzero(~np.isnan(yields))
        numbers, yields = numbers[known[0]: known[-1] + 1], yields[known[0]: known[-1] + 1]
        ws = self.book.sheet("Treasury yields", "input", "The 5-year Treasury yield by month, which Model #805's interest rate is set from.",
                             f"The last one published is held for {LONGEST_LAG_MONTHS} months: how far a contract may look back. Months are numbered "
                             "12 x year + month - 1.", (14, 14, 14))
        self.book.headings(ws, TOP - 1, ["Month", "Its number", "Yield"], figures=1)
        dates, months, rates = (Grid(ws.name, TOP, column, len(numbers)) for column in range(3))
        self.book.values(ws, dates, [pd.Timestamp(n // 12, n % 12 + 1, 1) for n in numbers], "date", "calc")
        self.book.values(ws, months, numbers, "integer", "calc")
        self.book.values(ws, rates, ["none" if np.isnan(y) else y for y in yields], "rate")
        self.book.name("Treasury_months", months.block())
        self.book.name("Treasury_yields", rates.block())
        self.book.takes(ws.name, ws.name, rates)
        ws.freeze_panes(TOP, 0)

    def _required_distributions(self) -> None:
        table = self.basis.provider.library.uniform_lifetime(self.basis.provider.basis_kind) if self.withdraws else None
        self.required = table is not None
        if table is not None:
            ws = self.book.sheet("Required distributions", "input",
                                 "The Uniform Lifetime Table: a tax-qualified contract pays out 1 / the period each year.",
                                 "From the age that the year of birth sets (Policy sheet).", (14, 20))
            ages = table.axes["attained_age"]
            attained, periods = Grid(ws.name, TOP, 0, len(ages)), Grid(ws.name, TOP, 1, len(ages))
            self.book.headings(ws, TOP - 1, ["Attained age", "Distribution period (years)"])
            self.book.values(ws, attained, ages.tolist(), "integer")
            self.book.values(ws, periods, np.asarray(table.values), "number")
            self.book.name("Distribution_ages", attained.block())
            self.book.name("Distribution_periods", periods.block())
            self.book.takes(ws.name, ws.name, Grid(ws.name, TOP, 0, len(ages), 2))

    # -- Step 1: how the rate tables are read ----------------------------------------------------------------------------

    def _readings(self):
        """The steps that read each table: what is worked out once for the policy, and the columns of `Policy years` (the reserve's mortality) and
        `Policy by month` (the rest)."""
        once = {"issue_age": "Issue_age", "issue_year": "Issue_year"}
        by_year = At({"attained_age": "{age}", "policy_year": "{t}+1", "calendar_year": "Issue_year+{t}"}, once)
        by_month = At({"attained_age": "{age}", "policy_year": "{years}+1", "calendar_year": "{calendar}", "years_from_charge_expiry": "{from_end}",
                       "guarantee_status": "{status}"}, once)
        out = {"q": annual_reading(self.tables["q"], "annual_q", "Mortality, a year", by_month),
               "w": annual_reading(self.tables["w"], "base", "Lapse table's rate, a year", by_month),
               "law": annual_reading(self.tables["law"], "q", "Mortality", by_year)}
        if self.withdraws:
            out["part"] = annual_reading(self.tables["part"], "taken", "Withdrawal table's share, a year", by_month)
        return out

    # -- the chosen policy --------------------------------------------------------------------------------------------

    def _policy(self) -> None:
        """The chosen policy's record, and what is worked out once for it (Steps 0, 1b to 1e, 2 and 6j). Each has a name, which the formulas of the
        next sheets use."""
        chosen = self.chosen
        cells = NamedCells(self.book, "Policy", "calculation", "The chosen policy: its record, and what follows from it once.",
                           "Each line has a name, which the formulas of the next sheets use.")
        add = cells.term
        cells.part("What it is")
        chosen.record(cells, "issue_age", "Issue_age", "Issue age", "integer")
        for axis in self.classes:
            chosen.record(cells, axis, axis.capitalize(), axis.replace("_", " ").capitalize(), "text")
        chosen.record(cells, "count", "Policies_now", "Policies in force at the valuation date", "number", "1")
        cells.part("How long it has been in force", "0")
        chosen.time_in_force(cells, "Sets the statutory mortality and the valuation rate.")
        cells.part("Its account", "2c")
        chosen.record(cells, "account_value", "Account_now", "Account value at the valuation date ($)", "cents", "0")
        chosen.record(cells, "single_premium", "Single_premium", "Single premium ($)", "cents", "0")
        add("Premium_now", "Of it, still to be paid on the valuation date ($)", "IF(Months_in_force=0,Single_premium,0)", "cents",
            "By a policy issued on that date. An older one has it in its account value.")
        cells.part("Its yearly premiums", "5b")
        premium_terms(cells, chosen)
        cells.part("Its rates", "1c, 6j")
        add("Yield_at_issue", "5-year Treasury yield the month before issue", _treasury("Issue_month-1"), "rate",
            "None where the sheet has no such month.")
        add("Floor_at_issue", "The least Model #805's rate can be at issue", _floor("Issue_year"), "rate")
        add("Law_rate_at_issue", "Model #805's rate at issue",
            f"IF(ISNUMBER(Yield_at_issue),{_nonforfeiture_rate('Yield_at_issue', 'Floor_at_issue')},0)", "rate",
            "The yield, rounded, less the reduction; between the floor and the cap. 0 without a yield.")
        chosen.record(cells, "minimum_credited_rate", "Minimum_rate", "Minimum credited rate", "rate", "Law_rate_at_issue",
                      "Model #805's rate at issue")
        chosen.record(cells, "credited_rate", "Own_credited_rate", "Credited rate the file gives", "rate", "0")
        add("Current_rate", "Credited rate at the valuation date", "MAX(Own_credited_rate,Minimum_rate)", "rate", "Never below the minimum.")
        chosen.record(cells, "nonforfeiture_rate", "Own_nonforfeiture_rate", "Nonforfeiture rate of its own", "rate", '"none"', "Model #805's")
        chosen.record(cells, "nonforfeiture_amount", "Own_nonforfeiture_amount", "Minimum nonforfeiture amount the file gives ($)", "cents", '"none"',
                      "built up from the single premium")
        cells.part("Its guarantee", "1e")
        chosen.record(cells, "guarantee_period_years", "Guarantee_years", "Guarantee period (years)", "integer", "0")
        chosen.record(cells, "renewal", "Renewal", "How it renews", "text", '"annual"', "a year at a time")
        add("Same_term", "Renews for the same term (1 = yes)", 'IF(LOWER(TRIM(Renewal))="same_term",1,0)', "integer", "Otherwise a year at a time.")
        add("Charge_column", "Column of its schedule on the Surrender charges sheet",
            "MATCH(Guarantee_years,Surrender_charge_guarantees,0)" if self.by_guarantee else "1")
        add("Charge_years", "Policy years the schedule has a charge for", "INDEX(Surrender_charge_years,Charge_column)")
        cells.part("Its market value adjustment", "1c")
        chosen.record(cells, "has_mva", "Adjustment_in_file", "Market value adjustment in the file (0 = none)", "integer", "1")
        add("Has_adjustment", "Has a market value adjustment (1 = yes)",
            "IF(Adjustment_in_file<>0,1,0)" if self.contract.market_value_adjustment is not None else "0", "integer")
        chosen.record(cells, "market_rate_at_issue", "Own_index_rate", "Market rate when the guarantee in force began", "rate", "0")
        add("Index_now", "Index rate at the valuation date", "IF(Has_adjustment=1,Own_index_rate,0)", "rate")
        if self.withdraws:
            cells.part("Its required distributions", "2d")
            chosen.record(cells, "tax_qualified", "Tax_qualified", "Tax-qualified (1 = yes)", "integer", "0")
            chosen.record(cells, "date_of_birth", "Birth_date", "Date of birth", "date", '""', "the year of issue less the issue age")
            add("Birth_year", "Year of birth", "IF(ISNUMBER(Birth_date),YEAR(Birth_date),Issue_year-Issue_age)")
            ages = "".join(f"IF(Birth_year<={last:.0f},{age}," if np.isfinite(last) else str(age) for last, age in FIRST_AGES)
            add("Distribution_age", "Age required distributions start at", ages + ")" * (len(FIRST_AGES) - 1), "integer", "By year of birth.")
        cells.part("Where its rates are, and factors that are the same every month", "1, 1f")
        for reading in self.readings.values():
            cells.terms(reading.terms)
        add("Minimum_factor", "VM-22's factor for the minimum credited rate",
            "IF(ROUND(Minimum_rate,10)<=Low_minimum,Low_factor,IF(ROUND(Minimum_rate,10)<=Middle_minimum,Middle_factor,High_factor))", "number",
            "Low, in the middle or high, by the limits on Assumptions.")
        cells.part("How long it lasts", "2")
        maturity_terms(cells, chosen, self.tables["q"][0].last_age, self.tables["law"][0].last_age)
        cells.part("How it is valued", "1d")
        chosen.record(cells, "valuation_method", "Own_method", "Reserve method of its own", "text", '""', "the usual one for its year of issue")
        add("Under_VM22", "Issued under VM-22 (1 = yes)", "IF(AND(ISNUMBER(VM22_from),VM22_exempt=0,Issue_year>=VM22_from),1,0)", "integer",
            "This platform does not value such a contract, unless CARVM still applies.")
        add("Is_CARVM", "Valued by CARVM (1 = yes)", f'IF(Own_method<>"",IF(Own_method="{CARVM}",1,0),1-Under_VM22)', "integer",
            "The policy's own method; else CARVM, but for one under VM-22.")
        add("Covered", "This workbook covers it (1 = yes)",
            f"IF(AND(Is_CARVM=1,MAX(Maturity_years,Run_maturity_years)<{self.Y},12*Run_maturity_years-Months_in_force<{self.N}),1,0)", "integer",
            f"It is valued by CARVM, and it matures within the {self.Y} policy years and {self.N} months that the sheets have rows for.")
        chosen.record(cells, "valuation_plan_type", "Own_plan_type", "Plan type of its own", "text", '""',
                      "by whether it has a market value adjustment")
        add("Plan_type", "Plan type", 'IF(Own_plan_type<>"",UPPER(TRIM(Own_plan_type)),IF(Has_adjustment=1,"B","C"))', "text",
            "The policy's own; else B with a market value adjustment, C without (Model #820 Section 4b).")
        chosen.record(cells, "valuation_interest_rate", "Own_valuation_rate", "Valuation rate of its own", "rate", '"none"', "the table's")
        if self.interest is not None:
            cells.terms(self.interest.terms())
        in_table = self.interest is not None and "valuation_rate" in self.interest.columns
        add("Valuation_rate", "Valuation interest rate", own_or_table("valuation_rate", in_table, "Usual_rate"), "rate",
            "The policy's own; else the one for its year of issue, plan type and guarantee; else the usual one.")
        add("Discount", "A year's discount at the valuation rate: v", "1/(1+Valuation_rate)", "factor")

    # -- market rates -----------------------------------------------------------------------------------------------------------

    def _terms(self) -> None:
        """Where each term that is read off the curve is on it: a line for each, with names for its place and its weight."""
        lines = [("3m", "3 months: a competitor's shortest guarantees", f"{lapse_rule.SHORT_TENORS[0]:g}"),
                 *[(f"{years:g}y", f"{years:g} years: a competitor's", f"{years:g}") for _, years in lapse_rule.COMPETITOR_TENORS],
                 ("law", "Model #805's interest rate", f"{NONFORFEITURE_TENOR:g}"),
                 ("renewal", "The contract's credited rate when it is set again", "IF(Same_term=1,Guarantee_years,Renewal_term)"),
                 ("index", "The index rate of a new guarantee", "IF(ISNUMBER(Adjustment_term),Adjustment_term,Guarantee_years)"),
                 *[(f"left_{n}", f"An adjustment with {n} {'year' if n == 1 else 'years'} left",
                    f"IF(ISNUMBER(Adjustment_term),Adjustment_term,{n})") for n in range(1, self.longest + 1)]]
        self.places = self.rates.places(self.book, "Terms", lines, "1c, 1f, 6j")

    def _market(self) -> StepSheet:
        """The chosen scenario's rates: the curve, then what is read off it."""
        K, R = len(self.tenors), self.rates.months
        notes = [f"{years:g}y" for _, years in lapse_rule.COMPETITOR_TENORS]
        limits = [lapse_rule.SHORT_GUARANTEE_YEARS, *[limit for limit, _ in lapse_rule.COMPETITOR_TENORS]]
        self.lengths = limits[:-1]
        said = [f"Under {limits[0]:g} years", *[f"{low:g} to {high - 1:g} years" for low, high in zip(limits, limits[1:-1])],
                f"{limits[-2]:g} years or more"]

        def at_term(key: str, heading: str, words: str = "") -> Col:
            return Col(f"at_{key}", heading, "rate", words or "On the line between the curve's terms around it, by the place and weight on Terms.",
                       self.places.rate(f"{{tenor1}}:{{tenor{K}}}", key), again=not words)
        pays = [f"MAX({{at_3m}},{{at_{notes[0]}}}+Competitor_spread)", *[f"{{at_{note}}}+Competitor_spread" for note in notes]]
        sheet = StepSheet(
            self.book, "Market", "The chosen scenario's market rates by month, and the rates that are read off them.",
            f"From month {R - 1} on they stay as they are in the last row." if R > 1 else "They stay as they are.", "Month", (
                Part("The chosen scenario's curve", "", tuple(
                    Col(f"tenor{k}", f"{years:.4g} years", "rate", "From Market rates: the scenario's own columns." if k == 1 else "",
                        f"INDEX(Market_rates,{{t}}+1,Market_columns_before+{k})", again=k > 1) for k, years in enumerate(self.tenors, start=1))),
                Part("Rates at the terms on the Terms sheet", "1c, 1f, 6j", (
                    at_term("3m", "3 months", "On the line between the curve's terms around it, by the place and weight on Terms."),
                    *[at_term(note, f"{years:g} years") for note, (_, years) in zip(notes, lapse_rule.COMPETITOR_TENORS)],
                    at_term("law", "Model #805: 5 years"), at_term("renewal", "Credited rate set again"), at_term("index", "New index rate"))),
                Part("What a competitor pays, by the length of its guarantee", "1f", tuple(
                    Col(f"rival{k}", label, "rate", ("The 5-year rate and the spread, or the 3-month rate if that is higher." if k == 1 else
                                                     f"The {notes[k - 2].removesuffix('y')}-year rate and the spread."), formula)
                    for k, (label, formula) in enumerate(zip(said, pays), start=1)))), R, width=12, height=44)
        sheet.write()
        first, last = sheet.grids["tenor1"], sheet.grids["rival1"]
        self.book.name("Market_curve", Grid(first.sheet, first.top, first.left, R, K).block())
        self.book.name("Competitor_rates", Grid(last.sheet, last.top, last.left, R, len(said)).block())
        return sheet

    # -- Steps 1b to 1f and 6j: each policy year -----------------------------------------------------------------------------------

    def _policy_years(self) -> StepSheet:
        """The guarantee in force in each policy year from issue, and the rates that go with it."""
        furthest, R = lapse_rule.FURTHEST_FROM_CHARGE_EXPIRY, self.rates.months
        column = ("".join(f"IF({{length}}<{limit:g},{k}," for k, limit in enumerate(self.lengths, start=1))
                  + str(len(self.lengths) + 1) + ")" * len(self.lengths))
        sheet = StepSheet(
            self.book, "Policy years", "Each policy year's guarantee, surrender charge and rates.",
            "A rate that is set when a guarantee starts holds to its end. Those that start by the valuation date have the policy's own.", _BY_YEAR, (
                Part("The guarantee in force", "1e", (
                    Col("start", "Month the year starts in", "integer", "Months after the valuation date: negative for a year that has begun.",
                        "12*{t}-Months_in_force"),
                    Col("number", "Number of the guarantee", "integer", "0 is the first. Each later one is for the same term, or for a year.",
                        "IF(Same_term=1,INT({t}/Guarantee_years),MAX({t}-Guarantee_years+1,0))"),
                    Col("first", "Policy years completed when it started", "integer",
                        "The year it is on for a yearly renewal; 0 for the first guarantee.",
                        "IF(Same_term=1,{number}*Guarantee_years,IF({t}<Guarantee_years,0,{t}))"),
                    Col("length", "Years it is for", "integer", "The guarantee period, or 1 once it renews yearly.",
                        "IF(OR(Same_term=1,{t}<Guarantee_years),Guarantee_years,1)"),
                    Col("end", "Policy years completed when it ends", "integer", "When it started, and the years it is for.", "{first}+{length}"),
                    Col("new", "Starts this year after an earlier one (1 = yes)", "integer", "It is not the first, and it starts now.",
                        "IF(AND({number}>=1,{first}={t}),1,0)"),
                    Col("window", "The year opens with a window (1 = yes)", "integer", "A guarantee longer than a year has just ended.",
                        "IF(AND(Expiry_window=1,{new}=1,OR(Same_term=1,{number}=1)),1,0)"))),
                Part("Surrender charge", "1e", (
                    Col("into", "Years of the schedule completed", "integer", "From the start of a guarantee for the same term, else from issue.",
                        "IF(Same_term=1,{t}-{first},{t})"),
                    Col("charge", "Surrender charge", "percent", "From Surrender charges, in the policy's column. None past the last year.",
                        f"IF({{into}}<{self.charge_rows},INDEX(Surrender_charges,{{into}}+1,Charge_column),0)"),
                    Col("charge_then", "On the anniversary it starts on", "percent", "None in a window.", "IF({window}=1,0,{charge})"))),
                Part("Credited rate and index rate", "1c", (
                    Col("sets", "New rates are set (1 = yes)", "integer", "A guarantee starts, at or after the valuation date.",
                        "IF(AND({new}=1,{start}>=0),1,0)"),
                    Col("market_row", "Row of Market then", "integer", "The month's row; past the last, the last one.",
                        f"MIN(MAX({{start}},0)+1,{R})"),
                    Col("offered", "Rate offered then", "rate", "The market rate at the contract's term less its spread; never below the minimum.",
                        "MAX(Minimum_rate,INDEX({market.at_renewal_all},{market_row})-Renewal_spread)"),
                    Col("credited", "Credited rate", "rate", "The one offered when a guarantee starts, else the year before's.",
                        "IF({sets}=1,{offered},{credited_before})", "IF({sets}=1,{offered},Current_rate)"),
                    Col("until", "Policy years an adjustment runs to", "integer", "To the end of the guarantee. 0: none applies.",
                        "IF(OR(Has_adjustment=0,AND(Same_term=0,{number}>=1)),0,{end})"),
                    Col("index", "Index rate", "rate", "The market rate when a guarantee for the same term starts, else the year before's.",
                        "IF(AND({sets}=1,Same_term=1),INDEX({market.at_index_all},{market_row}),{index_before})",
                        "IF(AND({sets}=1,Same_term=1),INDEX({market.at_index_all},{market_row}),Index_now)"))),
                Part("Interest rate of the minimum nonforfeiture amount", "6j", (
                    Col("set", "Policy years completed when it was set", "integer", "At issue, and when a guarantee for the same term starts.",
                        "IF(Same_term=1,{first},0)"),
                    Col("months_to_set", "Months after the valuation date then", "integer", "Negative for one that was set before it.",
                        "12*{set}-Months_in_force"),
                    Col("past", "Treasury yield the month before, if past", "rate", "From Treasury yields.", _treasury("Issue_month+12*{set}-1")),
                    Col("ahead", "Market rate then, if still to come", "rate", "From Market, at 5 years.",
                        f"INDEX({{market.at_law_all}},MIN(MAX({{months_to_set}},0)+1,{R}))"),
                    Col("yield", "5-year Treasury yield", "rate", "The market rate for one that is still to be set, else the past yield.",
                        "IF(AND({set}>0,{months_to_set}>0),{ahead},{past})"),
                    Col("floor", "The least the rate can be", "rate", "By the year it is set in.", _floor("Issue_year+{set}")),
                    Col("law", "Model #805's rate", "rate",
                        "The yield, rounded, less the reduction; between the floor and the cap. Without a yield, the minimum credited rate.",
                        f"IF(ISNUMBER({{yield}}),{_nonforfeiture_rate('{yield}', '{floor}')},Minimum_rate)"),
                    Col("nf", "Nonforfeiture rate", "rate", "The policy's own, else Model #805's.",
                        "IF(ISNUMBER(Own_nonforfeiture_rate),Own_nonforfeiture_rate,{law})"))),
                Part("Minimum nonforfeiture amount up to the valuation date", "6j", (
                    Col("passed", "Months of the year before that date", "integer", "From 0 to 12.", "MAX(0,MIN(12,Months_in_force-12*{t}))"),
                    Col("opening", "At the start of the year ($)", "cents", "What the year before came to.", "{built_before}",
                        "Minimum_share*Single_premium"),
                    Col("built", "At its end, or on that date ($)", "cents", "Less the yearly charge, with interest for those months.",
                        "IF({passed}>0,({opening}-Minimum_charge)*(1+{nf})^({passed}/12),{opening})"))),
                Part("For lapses", "1f", (
                    Col("completed", "Years of the schedule completed, for lapses", "integer",
                        "All of the guarantee that has just ended, in the year after it.",
                        "IF(AND(Same_term=1,{new}=1),{length},{into})"),
                    Col("from_end", "Years from the end of the surrender charges", "integer",
                        f"From -{furthest} to {furthest}: the lapse table's first and last.",
                        f"IF(Charge_years>0,MAX(-{furthest},MIN({furthest},{{completed}}-Charge_years)),{furthest})"),
                    Col("status", "Status of the guarantee", "integer",
                        f"{lapse_rule.ONE_YEAR_GUARANTEE}: a year or less. {lapse_rule.MULTI_YEAR_GUARANTEE}: longer. "
                        f"{lapse_rule.GUARANTEE_JUST_EXPIRED}: a longer one has just ended.",
                        f"IF(AND({{new}}=1,Guarantee_years>1,OR(Same_term=1,{{number}}=1)),{lapse_rule.GUARANTEE_JUST_EXPIRED},"
                        f"IF({{length}}>1,{lapse_rule.MULTI_YEAR_GUARANTEE},{lapse_rule.ONE_YEAR_GUARANTEE}))"),
                    Col("rival", "Column of Competitor_rates", "integer", "By the length of the guarantee.", column))),
                Part("The reserve's mortality", "1b, 1d", (
                    Col("age", "Attained age", "integer", "Issue age, and a year for each year completed.", "Issue_age+{t}"),
                    *self.readings["law"].columns))), self.Y, width=14, height=66, beside=(4, 66, 16, 24))
        sheet.write(market=self.market)
        sheet.grey_once("{t}>MAX(Maturity_years,Run_maturity_years)")
        sheet.beside((Term("Nonforfeiture_built", "Minimum nonforfeiture amount built up to the valuation date ($)",
                           f"IF(Months_in_force>0,INDEX({{built_all}},{self.Y}),0)", "cents"),
                      Term("Nonforfeiture_now", "Minimum nonforfeiture amount at the valuation date ($)",
                           "IF(ISNUMBER(Own_nonforfeiture_amount),Own_nonforfeiture_amount,Nonforfeiture_built)", "cents",
                           "The one the file gives, else what has been built up.")), "6j")
        return sheet

    # -- Steps 1 to 2d and 6e: each month --------------------------------------------------------------------------------------------

    def _withdrawal_columns(self) -> Tuple[Col, ...]:
        """The share of the account value that is withdrawn (Step 2d)."""
        if not self.withdraws:
            return (Col("share", "Share withdrawn, a year", "rate", "The run has no withdrawals.", "0"),)
        first = (*self.readings["part"].columns,
                 Col("limited", "No more than is free", "rate",
                     "Times the multiple; while there is a charge or an adjustment, at most the free share.",
                     "IF(OR({charge}>0,{left}>0),MIN({taken}*Withdrawal_multiple,Free_share),{taken}*Withdrawal_multiple)"))
        if not self.required:
            return (*first, Col("share", "Share withdrawn, a year", "rate", "At most all of it.", "MIN({limited},1)"))
        return (*first,
                Col("period", "Distribution period (years)", "number", "From Required distributions, at the attained age.",
                    "INDEX(Distribution_periods,MATCH(MAX({age},MIN(Distribution_ages)),Distribution_ages,1))"),
                Col("least", "Share that must be paid out", "rate",
                    "1 / that period for a tax-qualified contract, from its first distribution age on.",
                    "IF(AND(Tax_qualified<>0,{age}>=Distribution_age),1/{period},0)"),
                Col("share", "Share withdrawn, a year", "rate", "The larger of the two, and at most all of it.", "MIN(MAX({limited},{least}),1)"))

    def _by_month(self) -> StepSheet:
        """The policy's values, the policies in force and what is held for them."""
        ends, K = "12*Run_maturity_years", len(self.tenors)

        def of_year(key: str) -> str:
            return f"INDEX({{by_year.{key}_all}},{{row}})"
        paid_in = "{going}*IF(AND(MOD({since},Premium_step)=0,{years}<Premium_years),Annual_premium*Premium_step/12,0)"
        sheet = StepSheet(
            self.book, "Policy by month", "The account and cash value of the policy, the policies in force, and what is held for them.",
            "At the start of each month, before its premium and withdrawal. Deaths and lapses of a month are paid at its end.", "Month", (
                Part("Where the month is", "0", (
                    Col("m", "Months since issue", "integer", "Those at the valuation date, and the month's number.", "Months_in_force+{t}"),
                    Col("years", "Policy years completed", "integer", "Whole years since issue.", "INT({m}/12)"),
                    Col("since", "Months since the anniversary", "integer", "The months left over.", "MOD({m},12)"),
                    Col("going", "It has not ended (1 = yes)", "integer", "Up to and with the month it matures in.", f"IF({{m}}<={ends},1,0)"),
                    Col("row", "Row of Policy years", "integer", "The policy year's row; past the last, the last one.", f"MIN({{years}}+1,{self.Y})"),
                    Col("market_row", "Row of Market", "integer", "The month's row; past the last, the last one.",
                        f"MIN({{t}}+1,{self.rates.months})"),
                    Col("age", "Attained age", "integer", "Issue age, and a year for each year completed.", "Issue_age+{years}"),
                    Col("calendar", "Calendar year", "integer", "Months are numbered 12 x year + month - 1.", "INT((Valuation_month+{t})/12)"))),
                Part("Surrender charge and market value adjustment", "1c, 1e", (
                    Col("window", "In a window (1 = yes)", "integer", "The first month after a guarantee has ended, and the month after it.",
                        f"IF(AND({of_year('window')}=1,{{since}}<=1),1,0)"),
                    Col("charge", "Surrender charge", "percent", "The policy year's. None in a window.", f"IF({{window}}=1,0,{of_year('charge')})"),
                    Col("left", "Years left that an adjustment applies for", "factor", "To the policy year it runs to. None in a window.",
                        f"IF({{window}}=1,0,MAX({of_year('until')}-{{m}}/12,0))"),
                    Col("term", "Term of its market rate (years)", "factor", "The contract's own, else the years left.",
                        "IF(ISNUMBER(Adjustment_term),Adjustment_term,{left})"),
                    Col("place", "The curve's last term at or before it", "integer", "Its number, short of the very last.",
                        self.rates.place("{term}")),
                    Col("weight", "Weight on the next one's rate", "factor", "How far the term is on the way to it.",
                        self.rates.weight("{term}", "{place}")),
                    Col("now", "Market rate at that term", "rate", "On the line between the curve's two terms.",
                        "INDEX(Market_curve,{market_row},{place})*(1-{weight})+INDEX(Market_curve,{market_row},{place}+1)*{weight}"),
                    Col("index", "Index rate", "rate", "The policy year's.", of_year("index")),
                    Col("adjustment", "Market value adjustment", "rate", "((1 + index rate) / (1 + market rate + spread)) ^ years left - 1.",
                        "IF({left}>0,((1+{index})/(1+{now}+Adjustment_spread))^{left}-1,0)"))),
                Part("Withdrawal", "2d", self._withdrawal_columns()),
                Part("Values of each policy", "2c", (
                    Col("credited", "Credited rate", "rate", "The policy year's.", of_year("credited")),
                    Col("deposit", "Premium paid in ($)", "cents", "In a month that a premium is due in.", paid_in, f"{paid_in}+Premium_now"),
                    Col("withdrawal", "Withdrawal ($)", "cents", "A month's part of the yearly share, of the account with its premium.",
                        "({av}+{deposit})*(1-(1-{share})^(1/12))"),
                    Col("av", "Account value ($)", "cents", "The month before's with its premium, less its withdrawal, with a month's interest.",
                        "{going}*({av_before}+{deposit_before}-{withdrawal_before})*(1+{credited_before})^(1/12)", "Account_now"),
                    Col("nf_rate", "Nonforfeiture rate", "rate", "The policy year's.", of_year("nf")),
                    Col("fee", "Yearly charge ($)", "cents", "At the start of each policy year.", "IF({since}=0,Minimum_charge,0)"),
                    Col("nf", "Minimum nonforfeiture amount ($)", "cents",
                        "The month before's with a share of its premium, less its withdrawal and charge, with a month's interest.",
                        "{going}*({nf_before}+Minimum_share*{deposit_before}-{withdrawal_before}-{fee_before})*(1+{nf_rate_before})^(1/12)",
                        "Nonforfeiture_now"),
                    Col("csv", "Cash surrender value ($)", "cents",
                        "The account value less the charge, with the adjustment; never below the minimum.",
                        "MAX({av}*(1-{charge})*(1+{adjustment}),{nf},0)"))),
                Part("Deaths", "1, 1b", (
                    *self.readings["q"].columns,
                    Col("q", "Mortality", "rate", "A month's part of the yearly rate, times the multiple and faster improvement; at most 1.",
                        "MIN(1,(1-(1-{annual_q})^(1/12))*Mortality_multiple*(1-Improvement)^({t}/12))"))),
                Part("Surrenders, by VM-22's formula", "1f", (
                    Col("from_end", "Years from the end of the charges", "integer", "The policy year's.", of_year("from_end")),
                    Col("status", "Status of the guarantee", "integer", "The policy year's.", of_year("status")),
                    *self.readings["w"].columns,
                    Col("rival", "A competitor's rate", "rate", "From Market, for the length of the guarantee.",
                        f"INDEX(Competitor_rates,{{market_row}},{of_year('rival')})"),
                    Col("rising", "How far it is above the credited rate", "rate", "Beyond the buffer.", "MAX({rival}-Buffer-{credited},0)"),
                    Col("falling", "How far it is below", "rate", "The credited rate less the competitor's.", "MAX({credited}-{rival},0)"),
                    Col("power", "Power", "number", "By whether the charges are over.", "IF({from_end}<0,Power_in_charges,Power_after_charges)"),
                    Col("moves", "What the gap does", "factor", "Each gap in percentage points, to that power.",
                        "(100*{rising})^{power}-(100*{falling})^{power}"),
                    Col("kept", "Paid on a surrender, of the account value", "factor", "At the end of the month.",
                        "IF({av_after}>0,{csv_after}/{av_after},1)"),
                    Col("market", "Added by the market", "factor",
                        "The market factor, less for a loss on surrender. None while an adjustment applies.",
                        "IF({left}>0,0,Market_factor*{moves}/100*MAX(1-Loss_sensitivity*(1-{kept}),0))"),
                    Col("annual", "Surrender rate, a year", "rate",
                        "The table's rate times the minimum rate's factor, and the market's; between the limits.",
                        "MAX(Lowest_lapse,MIN(Highest_lapse,{base}*Minimum_factor+{market}))"),
                    Col("monthly", "In the month", "rate",
                        "A month's part. In the year after a longer guarantee: all of it in the first month, then none.",
                        f"IF({{status}}={lapse_rule.GUARANTEE_JUST_EXPIRED},IF({{since}}=0,{{annual}},0),1-(1-{{annual}})^(1/12))"),
                    Col("w", "Lapse", "rate", "Times the multiple; no more than those who do not die.",
                        "MIN(1-{q},{monthly}*IF({base}>0,Lapse_multiple,1))"))),
                Part("Policies in force", "2", (
                    Col("lives", "Policies in force", "lives", "Those of the month before who neither died nor lapsed. None once matured.",
                        f"IF({{m}}<{ends},{{lives_before}}*(1-{{q_before}}-{{w_before}}),0)", f"IF({{m}}<{ends},Policies_now,0)"),)),
                Part("Reserve, as a share of the account value", "6e", (
                    Col("F0", "At the last anniversary", "factor", "From Valuations: the one at the start of the policy year. 0 once matured.",
                        "IF({years}<MIN(Maturity_years,Run_maturity_years),INDEX(Valuation_shares,2*{years}+1),0)"),
                    Col("F1", "At the next one", "factor", "The one at its end.",
                        "IF({years}<MIN(Maturity_years,Run_maturity_years),INDEX(Valuation_shares,2*{years}+2),0)"),
                    Col("to_next", "Weight on the next one", "factor", "Half, or the share of the year gone when interpolated.",
                        'IF(Reserve_timing="interpolated",{since}/12,1/2)'),
                    Col("held", "Held", "factor", "Part of each, by that weight.", "(1-{to_next})*{F0}+{to_next}*{F1}"))),
                Part("For all policies in force", "2b, 6e", (
                    Col("account", "Account value in force ($)", "cents", "Of each, times the policies in force.", "{lives}*{av}"),
                    Col("cash", "Cash value in force ($)", "cents", "Of each, times the policies in force.", "{lives}*{csv}"),
                    Col("paid", "Partial withdrawals ($)", "cents", "Of each, times the policies in force.", "{lives}*{withdrawal}"),
                    Col("reserve", "Reserve ($)", "cents", "That share of the account value, and never below the cash value.",
                        "MAX({held}*{account},{cash})"),
                    Col("exits", "Due to deaths and lapses of the month before ($)", "cents",
                        "The account value on a death, the cash value on a lapse.",
                        "{lives_before}*({q_before}*{av}+{w_before}*{csv})", "0"),
                    Col("matured", "Due at maturity ($)", "cents", "The account value of those who have reached the maturity age.",
                        f"IF({{m}}={ends},{{lives_before}}*(1-{{q_before}}-{{w_before}})*{{av}},0)", f"IF({{m}}={ends},Policies_now*{{av}},0)"),
                    Col("due", "Benefits due ($)", "cents", "Both: due at the start of the month, and not yet paid.", "{exits}+{matured}"),
                    Col("total", "Total reserve ($)", "cents", "The reserve and the benefits due.", "{reserve}+{due}")))), self.N, width=14)
        sheet.write(by_year=self.years)
        sheet.grey_once("Months_in_force+{t}>12*Run_maturity_years")
        assert K == self.rates.terms.columns
        return sheet

    # -- Step 6e: CARVM ------------------------------------------------------------------------------------------------------------------

    def _valuations(self) -> LineSheet:
        """What each valuation starts from and what it comes to, then its market value adjustments: a column for each."""
        book, months, R = self.book, self.monthly, self.rates.months
        heads = [f"Policy year {j // 2 + 1}, at its {'end' if j % 2 else 'start'}" for j in range(self.V)]

        def of_year(key: str) -> str:
            return f"INDEX({{by_year.{key}_all}},{{year}})"
        sheet = LineSheet(
            book, "Valuations", "The CARVM valuations: two for each policy year, on the guarantee then in force.",
            "The one at the start of a year counts a guarantee that starts then. The one at its end does not count the next: it is not promised yet.",
            (
                Part("Which valuation it is", "6e", (
                    Col("year", "Policy year it is for", "integer", "Two for each.", ""),
                    Col("side", "On the anniversary that", "text", "The reserve in a month is held between the two.", ""),
                    Col("done", "Policy years completed then", "integer", "A year less when it is valued on the anniversary the year starts on.",
                        'IF({side}="starts it",{year}-1,{year})'),
                    Col("used", "The run comes to it (1 = yes)", "integer", "The policy year ends after the valuation date, and not after maturity.",
                        "IF(AND(12*{year}>Months_in_force,{year}<=MIN(Maturity_years,Run_maturity_years)),1,0)"),
                    Col("month", "Months after the valuation date", "integer", "0 for an anniversary that has passed.",
                        "MAX(12*{done}-Months_in_force,0)"),
                    Col("market_row", "Row of Market then", "integer", "The month's row; past the last, the last one.", f"MIN({{month}}+1,{R})"))),
                Part("What it starts from", "2c, 6e", (
                    Col("deposit", "Premium paid in that day ($)", "cents", "From Policy by month.",
                        "IF({used}=1,INDEX({months.deposit_all},{month}+1),0)"),
                    Col("av", "Account value then ($)", "cents", "From Policy by month, with that premium.",
                        "IF({used}=1,INDEX({months.av_all},{month}+1)+{deposit},0)"),
                    Col("nf", "Minimum nonforfeiture amount then ($)", "cents", "From Policy by month, with a share of that premium.",
                        "IF({used}=1,INDEX({months.nf_all},{month}+1)+Minimum_share*{deposit},0)"))),
                Part("What is guaranteed then", "1c, 1e, 6j", (
                    Col("credited", "Credited rate", "rate", "The policy year's.", of_year("credited")),
                    Col("end", "Guaranteed to this many policy years", "integer", "After them the contract pays its minimum rate.", of_year("end")),
                    Col("nf_rate", "Nonforfeiture rate to then", "rate", "The policy year's.", of_year("nf")),
                    Col("nf_later", "Nonforfeiture rate after them", "rate", "The lowest the law allows, where it is set again with a new guarantee.",
                        "IF(AND(Same_term=1,NOT(ISNUMBER(Own_nonforfeiture_rate))),Rate_floor,{nf_rate})"),
                    Col("index", "Index rate", "rate", "The policy year's.", of_year("index")),
                    Col("until", "Policy years an adjustment runs to", "integer", "The policy year's. 0: none applies.", of_year("until")))),
                Part("What it comes to", "6e", (
                    Col("worth", "Reserve: the greatest present value ($)", "cents", "From CARVM reserve, at the anniversary valued on.", ""),
                    Col("share", "As a share of the account value", "factor", "Held in the months around it, times the account value then.",
                        "IF({av}>0,{worth}/{av},0)")))), heads)
        ws = sheet.ws
        ws.set_row(TOP - 1, 28)
        self.ahead = {key: Grid(name, TOP, 2, self.Y, self.V) for key, name in _CARVM_SHEETS.items()}
        worth, adding = sheet.grids["worth"], self.ahead["worth"]
        for j in range(self.V):
            ws.write_number(sheet.grids["year"].top, 2 + j, j // 2 + 1, book.format("integer"))
            ws.write_string(sheet.grids["side"].top, 2 + j, "ends it" if j % 2 else "starts it", book.format(align="right"))
            book.formula(ws, worth.top, 2 + j, f"INDEX({adding.down(j)},{sheet.grids['done'].at(0, j)}+1)", book.format("cents"))
        book.lists(Listed("Reserve: the greatest present value ($)", "From CARVM reserve, at the anniversary valued on.", worth,
                          tidy(book.on(ws, f"INDEX({adding.down()},{sheet.grids['done'].at()}+1)")), "6e"))
        sheet.write(by_year=self.years, months=months)
        self._adjustments(sheet)
        book.name("Valuation_shares", sheet.grids["share"].block())
        self._grey_unused(ws, self.adjustments.top + self.longest - 1)
        return sheet

    def _adjustments(self, sheet: LineSheet) -> None:
        """Under the valuations: the market rate for an adjustment with each number of whole years left, and the adjustment itself (Step 1c)."""
        book, ws, line = self.book, sheet.ws, sheet.grids
        words = "Of that row's years, on the line between the curve's terms around it (Terms)."
        rates = Grid(sheet.name, sheet.title("Market rate then, by whole years left (Step 1c)", words), 2, self.longest, self.V)
        sheet.after += self.longest
        words = "((1 + index rate) / (1 + market rate + spread)) ^ years left - 1. None past the years left."
        self.adjustments = Grid(sheet.name, sheet.title("Market value adjustment, by whole years left (Step 1c)", words), 2, self.longest, self.V)
        for n in range(self.longest):
            place, weight = self.places.cells(f"left_{n + 1}")
            for block in (rates, self.adjustments):
                ws.write_number(block.top + n, 0, n + 1, book.format("integer", align="left"))
            for j in range(self.V):
                row, left = line["market_row"].at(0, j, fix="r"), Grid(sheet.name, self.adjustments.top + n, 0).at(fix="c")
                until, done, index = (line[key].at(0, j, fix="r") for key in ("until", "done", "index"))
                rate = f"INDEX(Market_curve,{row},{place})*(1-{weight})+INDEX(Market_curve,{row},{place}+1)*{weight}"
                adjustment = f"IF({left}<={until}-{done},((1+{index})/(1+{rates.at(n, j)}+Adjustment_spread))^{left}-1,0)"
                book.formula(ws, rates.top + n, 2 + j, rate, book.format("rate"))
                book.formula(ws, self.adjustments.top + n, 2 + j, adjustment, book.format("rate"))
                if n == j == 0:
                    book.lists(Listed("Market rate then, by whole years left", "On the line between the curve's terms around that term.", rates,
                                      tidy(book.on(ws, rate)), "1c"))
                    book.lists(Listed("Market value adjustment, by whole years left", words, self.adjustments, tidy(book.on(ws, adjustment)), "1c"))

    def _grey_unused(self, ws: Any, last_row: int) -> None:
        """Grey a valuation the run never comes to: of a policy year that ended by the valuation date or comes after maturity."""
        year = "INT((COLUMN()-1)/2)"                                                # columns C and D are policy year 1's
        unused = f"=OR(12*{year}<=Months_in_force,{year}>MIN(Maturity_years,Run_maturity_years))"
        ws.conditional_format(TOP - 2, 2, last_row, 1 + self.V,
                              {"type": "formula", "criteria": unused, "format": self.book.file.add_format({"font_color": "#BFBFBF"})})

    def _carvm(self) -> None:
        """The eight sheets with a column for each valuation and a row for each anniversary, from the one valued at on. In a formula `{key}` is the
        same cell of another of them, `{key_above}` and `{key_below}` the ones a year before and after, `{v.key}` a line of `Valuations`, and
        `{year.key}` a column of `Policy years`."""
        lines, years, book = self.valuations.grids, self.years.grids, self.book
        for key, name in _CARVM_SHEETS.items():
            holds, note, kind, rule, opening = _CARVM_STEPS[key]
            ws = book.sheet(name, "calculation", f"{holds} (Step 6e)", note, (10, 10, *[13] * self.V))
            book.headings(ws, TOP - 1, [_BY_YEAR, "Attained age", *["at its end" if j % 2 else "at its start" for j in range(self.V)]], figures=0)
            ws.set_row(TOP - 1, 40)
            for j in range(0, self.V, 2):
                ws.write_string(TOP - 2, 2 + j, f"Policy year {j // 2 + 1}", book.format(bold=True))
            for s in range(self.Y):
                ws.write_number(TOP + s, 0, s, book.format("integer"))
                book.formula(ws, TOP + s, 1, f"Issue_age+{Grid(name, TOP + s, 0).at(fix='c')}", book.format("integer"))

            def cell(s: int, j: int, called: str) -> str:
                front, _, what = called.rpartition(".")
                moved = -1 if what.endswith("_above") else 1 if what.endswith("_below") else 0
                what = what.removesuffix("_above").removesuffix("_below")
                if front == "year":
                    return years[what].at(s, fix="c")
                if front == "v":
                    if what == "adjustments":
                        return self.adjustments.at(0, j, fix="r") + ":" + self.adjustments.at(self.longest - 1, j, fix="r").split("!")[1]
                    return lines[what].at(0, j, fix="r")
                return Grid(name, TOP + s + moved, 0).at(fix="c") if what == "s" else self.ahead[what].at(s + moved, j)
            fmt = book.format(kind)
            for j in range(self.V):
                begins = j // 2 + j % 2
                for s in range(begins, self.Y):
                    text = opening if opening and s == begins else rule
                    book.formula(ws, TOP + s, 2 + j, fill(text, lambda called: cell(s, j, called)), fmt)
            shown = 1 if opening else 0
            book.lists(Listed(holds, note, Grid(name, TOP + shown, 2), tidy(book.on(ws, fill(rule, lambda called: cell(shown, 0, called)))), "6e",
                              tidy(book.on(ws, fill(opening, lambda called: cell(0, 0, called))))))
            book.name(name.replace(" ", "_"), self.ahead[key].block())
            self._grey_unused(ws, TOP + self.Y - 1)
            ws.freeze_panes(TOP, 2)

    def _exhibit(self) -> StepSheet:
        """The two valuations the chosen month's reserve is held between, with all their parts."""
        read = (("av", "Account value ($)", "cents", "From CARVM account value."),
                ("paid", "Paid on a surrender, of it", "factor", "From CARVM share paid."),
                ("nf", "Minimum nonforfeiture amount ($)", "cents", "From CARVM minimum."),
                ("cash", "Cash surrender value ($)", "cents", "From CARVM cash value."),
                ("keep", "Worth of keeping it ($)", "cents", "From CARVM keep."),
                ("part", "Worth of taking the free share ($)", "cents", "From CARVM free share: the rest is kept."),
                ("worth", "Reserve ($)", "cents", "From CARVM reserve: the largest of the last three."))

        def side(k: int, column: str) -> Tuple[Col, ...]:
            return (Col(f"in{k}", "It is between that anniversary and maturity (1 = yes)", "integer", "The rows the valuation has.",
                        f"IF(AND({{t}}>=Exhibit_year+{k},{{t}}<=Maturity_years),1,0)"),
                    *[Col(f"{key}{k}", heading, kind, words, f'IF({{in{k}}}=1,INDEX({_CARVM_SHEETS[key].replace(" ", "_")},{{t}}+1,{column}),"")')
                      for key, heading, kind, words in read],
                    Col(f"best{k}", "The best for the policyholder", "text", "Which of the values the reserve is.",
                        f'IF({{in{k}}}=0,"",IF({{t}}=Maturity_years,"it matures",IF({{worth{k}}}={{cash{k}}},"surrender",'
                        f'IF({{worth{k}}}={{keep{k}}},"keep it","take the free share"))))'))
        sheet = StepSheet(
            self.book, "Exhibit", "The two CARVM valuations behind the chosen month's reserve.",
            "The reserve at the top of each is the greatest present value of all the ways to leave the contract, worked back from maturity.",
            _BY_YEAR, (
                Part("The policy year", "1b", (Col("age", "Attained age", "integer", "Issue age, and a year for each year completed.",
                                                   "Issue_age+{t}"),
                                               Col("q", "Mortality", "rate", "From Policy years.", "{by_year.q}"))),
                Part("Valued on the anniversary the policy year starts on", "6e", side(0, "First_valuation")),
                Part("Valued on the anniversary it ends on", "6e", side(1, "First_valuation+1"))), self.Y, width=14, height=66,
            beside=(4, 74, 16, 20))
        sheet.write(by_year=self.years)
        sheet.beside((
            Term("Exhibit_year", "Policy years completed in the chosen month", f"MIN({self.monthly.find('years', 'Chosen_month')},{self.Y - 2})"),
            Term("First_valuation", "Number of the valuation at the start of that policy year", "2*Exhibit_year+1", "integer",
                 "There are two a year."),
            Term("Best_start", "Valued when the year starts: the surrender that sets it is after (policy years)",
                 'IFERROR(MATCH("surrender",{best0_all},0)-1,Maturity_years)'),
            Term("Best_end", "Valued when the year ends: the surrender that sets it is after (policy years)",
                 'IFERROR(MATCH("surrender",{best1_all},0)-1,Maturity_years)')), "6e")
        return sheet

    # -- the first sheet -------------------------------------------------------------------------------------------------------------------

    def _result(self, ws: Any) -> None:
        book, compared, at = self.book, self.compared, "Chosen_month"

        def now(key: str) -> str:
            return self.monthly.find(key, at)
        details: Sequence[Tuple[str, str, str]] = (
            ("Policies in force", now("lives"), "lives"), ("Account value of each ($)", now("av"), "cents"),
            ("Surrender charge", now("charge"), "percent"),
            ("Market value adjustment", now("adjustment"), "rate"), ("Minimum nonforfeiture amount of each ($)", now("nf"), "cents"),
            ("Cash surrender value of each ($)", now("csv"), "cents"), ("Credited rate", now("credited"), "rate"),
            ("Guaranteed to the end of policy year", self.years.find("end", now("years")), "integer"),
            ("Valuation interest rate", "Valuation_rate", "rate"),
            ("CARVM when the policy year starts, of the account value", now("F0"), "factor"),
            ("The surrender that sets it is after (policy years)", "Best_start", "integer"), ("CARVM when it ends", now("F1"), "factor"),
            ("The surrender that sets it is after (policy years)", "Best_end", "integer"),
            ("Held between them, of the account value", now("held"), "factor"))
        after = result_lines(book, ws, self.chosen.after, (
            ("Account value in force", "account", False), ("Cash surrender value in force", "cash", False), ("Reserve", "reserve", False),
            ("Benefits due: deaths and surrenders of the month before", "due", False), ("Total reserve", "total", True)), compared, details)
        dates = compared["total"].own
        assert dates is not None and all(compared[key].own is not None for key in ("account", "cash", "reserve"))
        months = f"'By month'!$B${dates.top + 1}:$B${dates.top + dates.rows}"
        book.lines(ws, f"A{after + 3}", "The chosen policy by month ($)", months,
                   [("Reserve", compared["reserve"].own.down()), ("Account value in force", compared["account"].own.down()),
                    ("Cash surrender value in force", compared["cash"].own.down())], "#,##0")


__all__ = ["write_annuity_reserve"]
