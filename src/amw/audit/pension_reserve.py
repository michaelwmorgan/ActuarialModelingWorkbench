"""
amw.audit.pension_reserve
=========================
**The statutory reserve of one pension certificate at a time in Excel: Steps P1 to P8 worked out again in live formulas, from the census up.**

Inputs : certificates in the model point layout; a best estimate `Basis` that holds statutory reserves, such as the `group_annuity` set's; the market
         rates of each economic scenario, which lump sums move with. The rates and the published tables are written out as input sheets.
Calc   : for the certificate, the month and the scenario chosen on the first sheet:

           - Dates and Certificate: its record, the form of the pension, the month it is expected to start in, and the valuation interest rate;
           - Plan annuity and Start of pension: what a pension that has not begun pays if it starts in each month;
           - Months, Run mortality and Reserve mortality: the pension's increases, and the chance that each life dies in each month;
           - Lives, Segment rates, Lump sum and Payments: who is alive in each month, and what they are paid;
           - Values in payment and Values before payment: the present value of the payments to come to whoever is alive, worked back from the end of
             life. Before the pension has begun it is the greater of starting now and waiting;
           - Reserve by month: the certificates in each state times the value of each.

Outputs: a workbook that ties to the engine in every month for every certificate in it and every scenario, whichever are chosen.

Upstream  : `table_sheets` and `policy_sheets` (the input sheets and the comparison), `ProjectionEngine` (the figures compared with),
            `amw.assumptions.pension` and `income_annuity` (the published tables) and `amw.runner.market_rates` (a scenario's rates).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps P1 to P8; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assumptions.income_annuity import JUMBO_CONSIDERATION, VALUATION_RATE_BUCKETS, published_valuation_rates
from amw.assumptions.pension import RETIREMENT_CATEGORIES, pbgc_tables
from amw.core import (
    AssumptionType, Basis, CashFlow, MarketRates, Occupancy, ReserveItem, ValuationMethod, coerce_model_points, months_in_force, policies_in_force,
    whole_months_between,
)
from amw.core.basis import DEFERRED_RETIREMENT_AGES
from amw.projection import Product, ProjectionEngine, PrtProduct
from amw.projection.engine.payout_streams import SEGMENT_TERMS

from .input_map_policies import PENSION_RESERVE
from .policy_sheets import (
    Chosen, Measure, by_month_sheet, comparisons, day_completed, engine_sheet, months_between, policies_sheet, result_lines,
)
from .sheets import Book, Comparison, Grid, Listed, NotCovered, tidy
from .step_sheets import TOP, Col, LineSheet, NamedCells, Part, StepSheet, Term
from .table_sheets import At, MarketSheet, annual_reading, class_axes, components, market_sheet, market_terms, rate_sheets

#: The model point columns the workbook reads, and what kind of figure each is.
CENSUS_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("model_point_id", "text"), ("issue_date", "date"), ("premium_date", "date"), ("valuation_date", "date"), ("duration_months", "integer"),
    ("issue_age", "number"), ("date_of_birth", "date"), ("gender", "text"), ("collar", "text"), ("count", "number"), ("member_status", "text"),
    ("benefit_monthly", "cents"), ("benefit_increase_rate", "rate"), ("benefit_start_date", "date"), ("certain_period_years", "number"),
    ("survivor_percentage", "percent"), ("joint_gender", "text"), ("joint_date_of_birth", "date"), ("married", "percent"),
    ("preretirement_survivor_percentage", "percent"), ("earliest_retirement_age", "number"), ("unreduced_retirement_age", "number"),
    ("normal_retirement_age", "number"), ("expected_retirement_age", "number"), ("early_retirement_reduction", "percent"),
    ("lump_sum_share", "percent"), ("single_premium", "cents"), ("contract_premium", "cents"), ("valuation_interest_rate", "rate"),
    ("valuation_method", "text"),
)
CRVM = ValuationMethod.CRVM.value
#: The months after retirement that the three IRS segment rates start in.
SEGMENT_MONTHS = (0, 60, 240)
#: The age the plan's annuity values are worked out from, unless a pension here can start earlier.
PLAN_FROM_AGE = 40
#: What the mortality tables are by that the workbook works out: how a life is paid (their `annuitant_type`), and its class.
_WORKED_OUT = ("annuitant_type", "gender", "collar")
#: The four lives that mortality is read for: a key, who it is, its `annuitant_type` and its gender, its age, and when there is no such life.
_LIVES = (("waiting", "the member before payment", "Waiting_as", "Gender", "age", "In_payment=1"),
          ("member", "the member in payment", "Paid_as", "Gender", "age", 'Status="certain_only"'),
          ("joint", "the joint annuitant or spouse while the member lives", '"retiree"', "Joint_gender", "joint_age", "With_joint=0"),
          ("survivor", "the joint annuitant or spouse after the member", '"survivor"', "Joint_gender", "joint_age", "With_joint=0"))
#: The whole months the workbook needs between two of the certificate's dates: a name, what they are, and the two dates.
_SPANS = (("Issue_to_valuation", "From issue to the valuation date", "Issue_date", "Valuation_date"),
          ("Birth_to_valuation", "From the member's birth to the valuation date", "Birth_date", "Valuation_date"),
          ("Joint_birth_to_valuation", "From the joint annuitant's or spouse's birth to the valuation date", "Joint_birth_date", "Valuation_date"),
          ("Valuation_to_start", "From the valuation date to the first payment", "Valuation_date", "Start_date"),
          ("Birth_to_purchase", "From the member's birth to the day it was bought", "Birth_date", "Bought"),
          ("Joint_birth_to_purchase", "From the joint annuitant's or spouse's birth to that day", "Joint_birth_date", "Bought"),
          ("Purchase_to_start", "From that day to the first payment", "Bought", "Start_date"))
#: The states a certificate can be in: a key, and who is alive.
_WAITING = (("wait_both", "Not yet in payment: the member and a spouse"), ("wait_alone", "Not yet in payment: the member alone"),
            ("wait_spouse", "Not yet in payment: a widowed spouse"))
_PAID = (("both", "In payment: the member and a joint annuitant"), ("member", "In payment: the member alone, or a beneficiary"),
         ("survivor", "In payment: a joint annuitant alone"), ("certain", "In payment: nobody, for the rest of the months certain"),
         ("spouse", "In payment: a spouse widowed before the pension began"))
_HOW_TO = [
    "Reserve: choose a certificate, an economic scenario and a number of months after the valuation date. Every sheet follows. Only lump sums go by "
    "the scenario.",
    "Policies, Assumptions and the tables: change any figure on yellow. A line of the Policies sheet is a certificate.",
    "The Check sheet compares the chosen certificate with the engine in every month, for the inputs as written.",
    "To follow the calculation, read the sheets from Dates on in order: the certificate's terms, the lives, what they are paid, and the values of "
    "the payments to come.",
    "Rows are months after the valuation date. The exceptions are Plan annuity, by the member's age, and Lump sum, by months after retirement.",
]
_SOURCES = [
    "The reserve: Standard Valuation Law (NAIC Model #820) Section 5.C(2), the present value of future guaranteed benefits for a contract with a "
    "single premium. No published rule says at which age to value a pension that has not begun: the Assumptions sheet has the choice.",
    "Valuation interest rates: NAIC Valuation Manual VM-V Section 1 and the rates the NAIC publishes under it.",
    "Expected retirement ages: the Pension Benefit Guaranty Corporation, 29 CFR 4044.55 to 4044.58.",
    "Lump sums: Internal Revenue Code Section 417(e)(3), on the IRS's unisex mortality and segment rates.",
]


def write_pension_reserve(path: Union[str, Path], model_points: pd.DataFrame, basis: Basis, markets: Optional[Mapping[str, MarketRates]] = None,
                          title: str = "Pension reserves", month: int = 12, product: Optional[Product] = None) -> Path:
    """Write the workbook for these certificates, and give back where it is. `basis` is the run's, with the statutory basis its reserves are held on,
    and `markets` has the market rates of each economic scenario by its name; without any, lump sums are worked out on the IRS rates as they are. It
    opens on the first certificate and scenario, `month` months after the valuation date."""
    points = policies_in_force(coerce_model_points(model_points)).reset_index(drop=True)
    return _Reserve(Path(path), points, basis, dict(markets or {}), product or PrtProduct(), title, month).write()


def _refuse_what_is_not_covered(points: pd.DataFrame, run: Basis, law: Basis, product: Product) -> None:
    methods = set(points.get("valuation_method", pd.Series(dtype=object)).dropna()) | {law.valuation_method.value}
    if product.payout_terms is None:
        raise NotCovered("The workbook values the certificates of a group annuity that pays pensions.")
    if not all(hasattr(b.provider, "library") for b in (run, law)) or run.provider.plan_basis() is None:
        raise NotCovered(
                         "The workbook needs a run on an assumption set with a plan_basis, as build_basis('best_estimate') gives for group "
                         "annuities.")
    if methods != {CRVM}:
        raise NotCovered("The workbook has one reserve method, the present value of future guaranteed benefits (CRVM).")
    if law.overlays or law.mortality_improvement:
        raise NotCovered("The workbook holds reserves on the statutory table as it is, with no multiple or faster improvement.")


def _numbers(points: pd.DataFrame, column: str, blank: float) -> np.ndarray:
    """A column of the census, with `blank` where it has nothing."""
    return pd.to_numeric(points.get(column, pd.Series(blank, index=points.index)), errors="coerce").fillna(blank).to_numpy(dtype=float)


def _last_start(points: pd.DataFrame) -> int:
    """The last month after the valuation date that any of the pensions can start in."""
    def dates(column: str) -> pd.Series:
        return pd.to_datetime(points[column] if column in points else pd.Series(pd.NaT, index=points.index), errors="coerce")
    valued, starts, born = dates("valuation_date"), dates("benefit_start_date"), dates("date_of_birth")
    age, first, known = 12.0 * _numbers(points, "issue_age", 0.0) + months_in_force(points), np.zeros(len(points)), born.notna().to_numpy()
    if known.any():
        age[known] = whole_months_between(born[known], valued[known])
    dated = starts.notna().to_numpy()
    if dated.any():
        first[dated] = whole_months_between(valued[dated], starts[dated])
    deferred = points["member_status"].astype("string").str.strip().str.lower().eq("deferred").to_numpy(dtype=bool)
    return int(max(np.where(dated, first, np.where(deferred, 12.0 * _numbers(points, "normal_retirement_age", 65.0) - age, 0.0)).max(), 0.0))


class _Reserve:
    """Writes the workbook. It has `N` months from the valuation date, to the end of the last life; `L` of them that a pension can start in; and `K`
    months after retirement for lump sums."""

    def __init__(self, path: Path, points: pd.DataFrame, basis: Basis, markets: Mapping[str, MarketRates], product: Product, title: str,
                 month: int) -> None:
        self.law = basis.reserve_basis or basis
        _refuse_what_is_not_covered(points, basis, self.law, product)
        assert product.payout_terms is not None
        if markets:
            market_terms(markets)
        self.points, self.basis, self.markets, self.blank, self.plan = points, basis, markets, product.payout_terms, basis.provider.plan_basis()
        runs = {name: replace(basis, market=market) for name, market in markets.items()} or {"": basis}
        self.frames = {name: ProjectionEngine().project(points, run, product=product).frame for name, run in runs.items()}
        self.N = int(max(frame["month"].max() for frame in self.frames.values())) + 2
        self.L = min(self.N, _last_start(points) + 61)                             # five years more than the pensions here need
        last_age = max(b.provider.last_table_age(AssumptionType.MORTALITY) for b in (basis, self.law))
        self.K = self.N + 12 * max(len(self.plan.mortality) - 1 - last_age, 0)
        self.plan_from = int(min(PLAN_FROM_AGE, _numbers(points, "earliest_retirement_age", PLAN_FROM_AGE).min()))
        self.month = min(max(month, 0), self.N - 1)
        self.parts = {name: components(b.provider.library, b.provider.basis_kind, AssumptionType.MORTALITY, [*points.columns, *_WORKED_OUT])
                      for name, b in (("run", basis), ("law", self.law))}
        library, statutory = basis.provider.library, self.law.provider.library
        self.book = Book(
            path, title,
            "Works out the statutory reserve of one pension certificate at a time, from the census record and the rates: when the pension starts, "
            "who is alive to be paid in every month, and the present value of the payments still to come at the interest rate set when the "
            "certificate was bought. It is Steps P1 to P8 of docs/formula-map.md worked out again in Excel, and the Check sheet shows that the "
            "two agree.",
            _HOW_TO, [*[f"{what}: assumption set {lib.dir.name}. {lib.manifest.get('_note', '')}"
                        for what, lib in (("The run", library), ("The reserve", statutory))][:1 if library.dir == statutory.dir else 2], *_SOURCES],
            PENSION_RESERVE)

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        result = book.sheet("Reserve", "result", "The statutory reserve of one certificate. Choose it, a scenario and a month in the yellow cells.",
                            widths=(62, 24, 18, 18))
        by_month = book.sheet("By month", "result",
                              "The chosen certificate month by month: this workbook's figures, the engine's, and the differences.",
                              widths=(8, 12, *[16] * 21))
        self._inputs()
        self.chosen = Chosen(book, result, self.policies, self.points, self.N, self.month, None if self.rates is None else self.rates.scenarios,
                             next(iter(self.markets), ""), "Certificate", len(market_terms(self.markets)) if self.markets else 0)
        self.readings = {basis: {life[0]: self._reading(basis, *life[:5]) for life in _LIVES} for basis in ("run", "law")}
        self._dates()
        self._certificate()
        self.plan_values = self._plan_annuity()
        self.starts = self._start_of_pension()
        self.months = self._months()
        self.mortality = {"run": self._mortality("run", "Run mortality", "The run's mortality: the chance that each life dies in each month.", "P4"),
                          "law": self._mortality("law", "Reserve mortality", "The reserve's: the statutory table, as it is.", "P7")}
        self.lives = self._lives()
        self._segment_rates()
        self._lump_sum()
        self.payments = self._payments()
        self.paid = self._values_in_payment()
        self.waiting = self._values_before_payment()
        self.reserve = self._reserve_by_month()
        own = {**self.lives.grids, **self.payments.grids, **self.reserve.grids}
        measures = [Measure(key, what, column, kind, own[key]) for key, what, column, kind in (
            ("in_waiting", "Certificates not yet in payment", Occupancy.DEFERRED.value, "lives"),
            ("to_member", "Certificates paying the member", Occupancy.IN_PAYMENT.value, "lives"),
            ("to_others", "Certificates paying a survivor or for months certain", Occupancy.SURVIVOR.value, "lives"),
            ("paid", "Pensions paid ($)", CashFlow.ANNUITY_PAYMENT.value, "cents"), ("reserve", "Reserve ($)", ReserveItem.ALR.value, "cents"),
            ("due", "Lump sums due ($)", ReserveItem.DLR.value, "cents"), ("total", "Total reserve ($)", ReserveItem.TOTAL.value, "cents"))]
        engine = engine_sheet(book, measures, self.points, self.frames, self.N)
        self.compared = by_month_sheet(book, by_month, measures, engine, self.chosen, self.N,
                                       "Policy_row" if self.rates is None else "Engine_column")
        self._result(result)
        book.check([*comparisons(measures, self.compared),
                    Comparison("The certificate is valued by the formula reserve, and there is room for its months (0 = yes)", "1-Covered", "1")])
        return book.close()

    # -- inputs ---------------------------------------------------------------------------------------------------

    def _inputs(self) -> None:
        book = self.book
        self.classes = [axis for axis in class_axes([table for tables, factors in self.parts.values() for table in (*tables, *factors)])
                        if axis not in _WORKED_OUT]
        columns = [*CENSUS_COLUMNS, *((axis, "text") for axis in self.classes if axis not in dict(CENSUS_COLUMNS))]
        self.policies = policies_sheet(
            book, self.points, columns, "A line for each certificate. The Certificate sheet says what a blank stands for.",
            {"member_status": ["retired", "deferred", "beneficiary", "certain_only"]})
        self._assumptions()
        self.rates: Optional[MarketSheet] = market_sheet(book, self.markets, self.N) if self.markets else None
        through = int(pd.to_datetime(self.points["valuation_date"], errors="coerce").dt.year.max()) + self.N // 12 + 1
        self.tables: Dict[str, List[Any]] = {
            "run": rate_sheets(book, "Mortality", "The run's annual mortality rates, by who is paid: employee before retirement, retiree in payment, "
                               "survivor for a joint annuitant after the member's death.", *self.parts["run"], through=through),
            "law": rate_sheets(book, "Statutory mortality", "Annual mortality rates that reserves are worked out on.", *self.parts["law"],
                               called="Statutory", through=through)}
        self._retirement_ages()
        self._plan_mortality()
        self._valuation_rates()

    def _assumptions(self) -> None:
        run, law, plan, blank = self.basis, self.law, self.plan, self.blank
        cells = NamedCells(self.book, "Assumptions", "input", "Multiples of the run's mortality, what a blank in the census stands for, what the "
                           "pension plan converts benefits on, and how the reserve is held.",
                           headings=("Assumption", "Value", "Name", "What it does"))
        cells.part("The run")
        cells.given("Mortality_multiple", "Multiple of mortality", run.overlays.get(AssumptionType.MORTALITY, 1.0), "number",
                    "Times each monthly rate.")
        cells.given("Improvement", "Faster improvement in mortality, a year", run.mortality_improvement, "percent",
                    "Rates in month t are times (1 - it)^(t/12).")
        cells.part("Where the census is blank (Step P1)")
        cells.given("Married_share", "Share of members not yet in payment who have a spouse", blank.married_share, "percent")
        cells.given("Spouse_gap", "Years a husband is older than his wife", blank.spouse_age_gap_years, "number")
        cells.given("Usual_preretirement_share", "Share of the pension paid to a spouse if the member dies before it begins",
                    blank.preretirement_survivor_share,
                    "percent", "50% is the least a plan may give (Internal Revenue Code Section 417(c)).")
        cells.part("What the plan converts a pension on")
        cells.given("Plan_interest", "Interest for an actuarially equivalent early pension (Step P3)", plan.equivalence_interest, "rate",
                    "For a pension whose early_retirement_reduction is blank. With the Plan mortality sheet.")
        for k, (rate, what) in enumerate(zip(plan.segment_rates, ("the first 5 years", "the next 15 years", "later years")), start=1):
            cells.given(f"Segment_{k}", f"IRS segment rate for payments in {what} (Step P6)", rate, "rate",
                        "For lump sums. The Lump sum sheet moves it with the scenario's market rates to the month of retirement." if self.markets else
                        "For lump sums.")
        cells.part("The reserve (Steps P7 and P8)")
        cells.given("Retirement_choice", "When a pension that has not begun starts", law.deferred_retirement_age, "text",
                    "greatest: whenever its present value is greatest. normal: at the normal retirement age. expected: when the run expects.",
                    DEFERRED_RETIREMENT_AGES)
        cells.given("Jumbo_from", "Contracts from this size have the valuation rate of the day ($)", JUMBO_CONSIDERATION, "cents",
                    "Smaller ones have the calendar quarter's (VM-V Section 1.B.2).")
        cells.given("VM22_from", "First year of issue under VM-22", law.vm22_from_issue_year, "integer",
                    "This reserve is for earlier ones. Blank for never.")
        cells.given("VM22_exempt", "This reserve for later ones too (1 = yes)", float(law.annuity_pbr_exempt or law.vm22_exclusion_test_passed),
                    "integer",
                    "The company is exempt, or the contract passed the exclusion test.")

    def _retirement_ages(self) -> None:
        """The PBGC's Table I (which pensions are low and high) and Tables II-A to II-C (expected ages), side by side."""
        limits, ages, earliest, unreduced = pbgc_tables()
        book, (_, rows, columns), left = self.book, ages.shape, 6
        ws = book.sheet("Retirement ages", "input", "The PBGC's tables of when a member who can choose is expected to retire.",
                        "The pension's size and the year the member reaches the unreduced age give the category; the earliest and the unreduced "
                        "ages, the expected age.", (22, 16, 16, 3, 10, 10, 14, *[9] * columns))
        ws.write_string(TOP - 2, 0, "Table I: monthly pensions", book.format(bold=True))
        ws.write_string(TOP - 2, left, "Tables II-A to II-C: expected age, by unreduced age", book.format(bold=True))
        book.headings(ws, TOP - 1, ["Unreduced age reached in", "Low: under ($)", "High: over ($)"], figures=1)
        years, sizes = Grid(ws.name, TOP, 0, len(limits)), Grid(ws.name, TOP, 1, len(limits), 2)
        book.values(ws, years, limits.index.tolist(), "integer")
        book.values(ws, sizes, limits[["low_below", "high_above"]].to_numpy(), "number")
        book.name("Size_years", years.block())
        book.name("Size_limits", sizes.block())
        book.takes("Pension sizes", "Retirement ages: Table I", sizes)
        book.headings(ws, TOP - 1, ["Category", "Earliest age", "To look up", *range(unreduced, unreduced + columns)], left - 2, figures=3)
        kinds = [(name, earliest + i) for name in RETIREMENT_CATEGORIES for i in range(rows)]
        keys, expected = Grid(ws.name, TOP, left, len(kinds)), Grid(ws.name, TOP, left + 1, len(kinds), columns)
        book.name("Expected_age_rows", keys.block())
        book.name("Expected_ages", expected.block())
        book.takes("Expected ages", "Retirement ages: Tables II-A to II-C", expected)
        for r, (name, age) in enumerate(kinds):
            ws.write_string(TOP + r, left - 2, name)
            ws.write_number(TOP + r, left - 1, age, book.format("integer"))
        book.values(ws, keys, [f"{name}|{age}" for name, age in kinds], "text", "calc")
        shown = book.format("integer", "input", align="right")
        for r, row in enumerate(ages.reshape(-1, columns)):
            for k, age in enumerate(row):
                book.value(ws, TOP + r, left + 1 + k, "none" if np.isnan(age) else age, shown)
        self.age_ends = (earliest, earliest + rows - 1), (unreduced, unreduced + columns - 1)
        ws.freeze_panes(TOP, 0)

    def _plan_mortality(self) -> None:
        ws = self.book.sheet("Plan mortality", "input", "Annual mortality rates the plan converts pensions on: the IRS's unisex table for lump sums.",
                             widths=(14, 14))
        rates = Grid(ws.name, TOP, 1, len(self.plan.mortality))
        self.book.headings(ws, TOP - 1, ["Attained age", "Rate"], figures=0)
        self.book.values(ws, Grid(ws.name, TOP, 0, rates.rows), np.arange(rates.rows), "integer")
        self.book.values(ws, rates, self.plan.mortality, "rate")
        self.book.name("Plan_mortality", rates.block())
        self.book.takes(ws.name, ws.name, rates)
        ws.freeze_panes(TOP, 0)

    def _valuation_rates(self) -> None:
        """The NAIC's rates by quarter, the table of valuation rate buckets, and the rates by day on a sheet of their own."""
        book, letters = self.book, list("ABCD")
        ws = book.sheet("Valuation interest", "input",
                        "The NAIC's highest valuation rates by calendar quarter of purchase (VM-V Section 1), and which column a certificate takes.",
                        "Its age when bought (the younger life's, for a joint form) and its reference period give the bucket.",
                        (12, *[10] * 4, 3, 16, *[12] * 4))
        quarters, days = (published_valuation_rates(by) for by in ("quarter", "day"))
        book.headings(ws, TOP - 1, ["Quarter", *letters], figures=1)
        named, by_quarter = Grid(ws.name, TOP, 0, len(quarters)), Grid(ws.name, TOP, 1, len(quarters), 4)
        book.values(ws, named, quarters.index.tolist())
        book.values(ws, by_quarter, quarters[letters].to_numpy(), "rate")
        book.name("Rate_letters", Grid(ws.name, TOP - 1, 1, 1, 4).block())
        book.name("Rate_quarters", named.block())
        book.name("Rates_by_quarter", by_quarter.block())
        book.takes("Rates by quarter", "Valuation interest: rates by quarter", by_quarter)
        ws.write_string(TOP - 2, 6, "Bucket, by age from, and by reference period of more than so many years", book.format(bold=True))
        book.headings(ws, TOP - 1, ["Age from", 0, 5, 10, 15], 6, figures=0)
        ages, buckets = Grid(ws.name, TOP, 6, 4), Grid(ws.name, TOP, 7, 4, 4)
        book.values(ws, ages, [0, 70, 80, 90], "integer")
        book.name("Bucket_ages", ages.block())
        book.name("Bucket_years", Grid(ws.name, TOP - 1, 7, 1, 4).block())
        book.name("Rate_buckets", buckets.block())
        book.takes("Rate buckets", "Valuation interest: valuation rate buckets", buckets)
        for i, row in enumerate(VALUATION_RATE_BUCKETS):
            for j, bucket in enumerate(row):
                book.value(ws, TOP + i, 7 + j, str(bucket), book.format("text", "input", align="right"))
        ws.write_string(TOP + 5, 6, "With no life left, the last row.", book.format(italic=True))
        ws.freeze_panes(TOP, 0)
        ws = book.sheet("Rates by day", "input", "The NAIC's highest valuation rates by day of purchase, for a jumbo contract (VM-V Section 1).",
                        widths=(12, *[10] * 4))
        book.headings(ws, TOP - 1, ["Day", *letters], figures=1)
        named, by_day = Grid(ws.name, TOP, 0, len(days)), Grid(ws.name, TOP, 1, len(days), 4)
        book.values(ws, named, pd.to_datetime(days.index).to_series().tolist(), "date")
        book.values(ws, by_day, days[letters].to_numpy(), "rate")
        book.name("Rate_days", named.block())
        book.name("Rates_by_day", by_day.block())
        book.takes(ws.name, ws.name, by_day)
        ws.freeze_panes(TOP, 0)

    # -- Step P4: how the mortality tables are read ------------------------------------------------------------------------

    def _reading(self, basis: str, key: str, who: str, paid_as: str, gender: str, age: str):
        """The steps that read a life's annual rate: what is worked out once for it, and the columns of the mortality sheets."""
        at = At({"attained_age": f"{{months.{age}}}", "calendar_year": "{months.year}"}, {"annuitant_type": paid_as, "gender": gender}, f"_{key}")
        what = "Mortality" if basis == "run" else "Statutory mortality"
        return annual_reading(self.tables[basis], f"annual_{key}", f"{what} of {who}", at)

    # -- Steps 0, P1, P2 and P8: the chosen certificate --------------------------------------------------------------------

    def _dates(self) -> None:
        """Its dates, then the whole months between them: a line for each pair, with the same formulas in all of them."""
        book = self.book
        ws = book.sheet("Dates", "calculation", "The chosen certificate's dates, and the whole months between them.",
                        "Each date, and each number of months, has a name, which the formulas of the next sheets use.",
                        (66, 18, 18, 18, 20, 20, 20, 16, 28))
        book.headings(ws, TOP - 1, ["Date", "Value", "Name", "How"])
        ws.write_string(TOP - 1, 1, "Value", book.figure_heading)
        given = (("Issue_date", "Issue date", "issue_date"), ("Valuation_date", "Valuation date", "valuation_date"),
                 ("Premium_date", "Day the premium was paid", "premium_date"), ("Birth_date", "The member's date of birth", "date_of_birth"),
                 ("Joint_birth_date", "The joint annuitant's or spouse's", "joint_date_of_birth"),
                 ("Start_date", "Day of the first payment", "benefit_start_date"))
        lines = [*[(name, label, self.chosen.filled(column, '""'), f"Policies sheet, column {column}. Blank: not known.")
                   for name, label, column in given],
                 ("Bought", "Day it was bought", "IF(ISNUMBER(Premium_date),Premium_date,Issue_date)",
                  "The day of the premium; else the issue date.")]
        for row, (name, label, formula, how) in enumerate(lines, start=TOP):
            cell = Grid(ws.name, row, 1)
            ws.write_string(row, 0, label)
            book.formula(ws, row, 1, formula, book.format("date", align="right"))
            ws.write_string(row, 2, name)
            ws.write_string(row, 3, how)
            book.name(name, cell.at(fix="rc"))
            book.lists(Listed(label, how, cell, tidy(formula), "P1", name=name))
        top = TOP + len(lines) + 2
        book.headings(ws, top - 1, ["Whole months between two dates (Step 0)", "From", "To", "Both are known (1 = yes)", "From month to month",
                                    "Day a month is complete on", "The last is not complete (1 = yes)", "Whole months"], figures=1)
        book.headings(ws, top - 1, ["Name"], 8)
        ws.set_row(top - 1, 28)
        for row, (name, label, start, end) in enumerate(_SPANS, start=top):
            first, last, known, months, day, short, whole = (Grid(ws.name, row, column) for column in range(1, 8))
            ws.write_string(row, 0, label)
            steps = ((first, start, "date", "", ""), (last, end, "date", "", ""),
                     (known, f"IF(AND(ISNUMBER({first.at()}),ISNUMBER({last.at()})),1,0)", "integer", "Both dates are known (1 = yes)", ""),
                     (months, f"IF({known.at()}=1,{months_between(first.at(), last.at())},0)", "integer", "From month to month",
                      "From the month of the first date to the month of the other: negative when that comes first."),
                     (day, f"IF({known.at()}=1,{day_completed(first.at(), last.at())},0)", "integer", "Day a month is complete on",
                      "The day of the first date, or the last day of the other's month when that is shorter."),
                     (short, f"IF({known.at()}=1,IF({day.at()}>DAY({last.at()}),1,0),0)", "integer", "The last month is not complete (1 = yes)",
                      "The other date is before that day of its month."),
                     (whole, f'IF({known.at()}=1,{months.at()}-{short.at()},"none")', "integer", "Whole months between two dates",
                      "None without both dates."))
            for cell, formula, kind, heading, words in steps:
                book.formula(ws, row, cell.left, formula, book.format(kind, align="right"))
                if row == top and heading:
                    book.lists(Listed(heading, words, cell, tidy(book.on(ws, formula)), "0"))
            ws.write_string(row, 8, name)
            book.name(name, whole.at(fix="rc"))

    def _certificate(self) -> None:
        """Its record, and what is worked out once for it. Each has a name, which the formulas of the next sheets use."""
        chosen = self.chosen
        cells = NamedCells(self.book, "Certificate", "calculation", "The chosen certificate: its record, and what follows from it once.",
                           "Each line has a name, which the formulas of the next sheets use.")
        add = cells.term

        def letter(name: str, column: str, label: str) -> None:
            chosen.record(cells, column, f"{name}_in_file", f"{label}, as the file has it", "text", '""', "not known")
            add(f"{name}_letter", "Its first letter", f"LEFT(UPPER(TRIM({name}_in_file)),1)", "text")
        cells.part("Who it pays", "P1")
        chosen.record(cells, "member_status", "Status_in_file", "What it is, as the file has it", "text")
        add("Status", "What it is", "LOWER(TRIM(Status_in_file))", "text",
            "retired; deferred: not in payment yet; beneficiary: the survivor of a member who has died; certain_only: no life is left.")
        chosen.record(cells, "count", "Certificates_now", "Certificates it stands for", "number", "1")
        letter("Gender", "gender", "The member's gender")
        add("Gender", "The member", 'IF(Gender_letter="F","Female",IF(Gender_letter="M","Male",IF(Status="certain_only","Female",NA())))', "text",
            "An error when it is not known, unless no life is left.")
        letter("Joint_gender", "joint_gender", "The joint annuitant's or spouse's gender")
        add("Joint_gender", "The joint annuitant or spouse",
            'IF(Joint_gender_letter="F","Female",IF(Joint_gender_letter="M","Male",IF(Gender="Female","Male","Female")))', "text",
            "Blank: the other sex.")
        chosen.record(cells, "collar", "Collar_in_file", "Collar, as the file has it", "text", '"all"', "all")
        add("Collar", "Collar", 'IF(LOWER(TRIM(Collar_in_file))="unknown","all",LOWER(TRIM(Collar_in_file)))', "text",
            "blue: hourly paid or union; white; all: not known.")
        for axis in self.classes:
            chosen.record(cells, axis, axis.capitalize(), axis.replace("_", " ").capitalize(), "text")
        cells.part("How long it has been in force, and ages", "0, P1")
        chosen.record(cells, "duration_months", "Duration_months", "Months in force, for a certificate without both dates", "integer", "0")
        add("Months_in_force", "Months since it was issued", "IF(ISNUMBER(Issue_to_valuation),MAX(0,Issue_to_valuation),Duration_months)", "integer",
            "From Dates; without both dates, as the file gives.")
        add("Valuation_month", "Number of the month of valuation", "12*YEAR(Valuation_date)+MONTH(Valuation_date)-1", "integer",
            "Months are numbered 12 x year + month - 1.")
        add("Issue_month", "Number of the month of issue",
            "IF(ISNUMBER(Issue_date),12*YEAR(Issue_date)+MONTH(Issue_date)-1,Valuation_month-Duration_months)",
            "integer", "Without an issue date, the months in force before the valuation date.")
        add("Issue_year", "Year of issue", "INT(Issue_month/12)")
        chosen.record(cells, "issue_age", "Issue_age", "Issue age", "number", "0")
        add("Age_now", "The member's age (months)", "IF(ISNUMBER(Birth_to_valuation),Birth_to_valuation,12*Issue_age+Months_in_force)", "integer",
            "Whole months from the date of birth; without one, from the issue age.")
        add("Age_gap", "Months the joint annuitant or spouse is older, without a date of birth", 'IF(Gender="Female",12*Spouse_gap,-12*Spouse_gap)',
            "number",
            "A husband is so many years older than his wife (Assumptions).")
        add("Joint_age_now", "The joint annuitant's or spouse's age (months)",
            "IF(ISNUMBER(Joint_birth_to_valuation),Joint_birth_to_valuation,ROUND(Age_now+Age_gap,0))", "integer",
            "Whole months from the date of birth; without one, by that gap.")
        self._what_it_pays(cells)
        self._when_it_starts(cells)
        self._how_it_is_valued(cells)
        cells.part("Where its rates are, and factors that are the same every month", "P4")
        for readings in self.readings.values():
            for reading in readings.values():
                cells.terms(reading.terms)
        cells.part("Whether this workbook has room for it", "P8")
        add("Last_age", "Last age of the mortality table: the run", self.tables["run"][0].last_age)
        add("Statutory_last_age", "Last age of the mortality table: the reserve", self.tables["law"][0].last_age)
        add("Youngest_now", "Age of the youngest life (months)", "IF(With_joint>0,MIN(Age_now,Joint_age_now),Age_now)")
        add("Life_ends", "Months until nobody can be alive", 'IF(Status="certain_only",0,12*(MAX(Last_age,Statutory_last_age)+1)-Youngest_now)',
            "integer",
            "To a year past the last age of either table.")
        add("Certain_ends", "Months until no payment can be certain", "MAX(Certain_end,IF(In_payment=1,0,Latest_month+Certain_months))", "integer",
            "Wherever a pension that has not begun starts.")
        add("Covered", "This workbook covers it (1 = yes)", f"IF(AND(Is_CRVM=1,MAX(Life_ends,Certain_ends)<{self.N},Latest_month<{self.L}),1,0)",
            "integer",
            f"It is valued by this reserve, and its months are within the {self.N} rows of the sheets by month ({self.L} for a pension yet to "
            "start).")

    def _what_it_pays(self, cells: NamedCells) -> None:
        """Steps P1 and P3: the pension, who it goes on to, and the shares before it begins."""
        add, chosen = cells.term, self.chosen
        cells.part("What it pays", "P1, P3")
        add("Is_deferred", "Not in payment yet, and the member has still to retire (1 = yes)", 'IF(Status="deferred",1,0)')
        chosen.record(cells, "benefit_monthly", "Pension_now", "Pension ($ a month)", "cents", "0")
        chosen.record(cells, "benefit_increase_rate", "Increase_rate", "Increase every January 1", "rate", "0")
        add("Due_later", "Payments fall due in the month after (1 = yes)", "IF(DAY(Valuation_date)>1,1,0)", "integer",
            "A month's payment is due on the 1st: month 0's on the first one on or after the valuation date.")
        chosen.record(cells, "survivor_percentage", "Survivor_percentage", "Share that goes on to a joint annuitant, in the file", "percent", "0")
        add("Survivor_share", "Share that goes on to the joint annuitant", 'IF(OR(Status="retired",Status="deferred"),Survivor_percentage,0)',
            "percent",
            "None once the member has died.")
        chosen.record(cells, "certain_period_years", "Certain_years", "Years certain", "number", "0")
        add("Certain_months", "Months certain", "ROUND(12*Certain_years,0)", "integer", "Paid from the first payment on, whoever is alive.")
        chosen.record(cells, "married", "Married", "Share with a spouse, before payment", "percent", "Married_share",
                      "the usual share on Assumptions")
        add("With_joint", "Share of the certificates with a joint annuitant or spouse alive now",
            "IF(Survivor_share>0,1,IF(Is_deferred=0,0,IF(ISNUMBER(Joint_birth_date),1,Married)))", "percent",
            "In payment, only a joint annuitant counts. Before it, a spouse does too: one named in the census, or the share above.")
        chosen.record(cells, "preretirement_survivor_percentage", "Preretirement_percentage", "Share to a spouse widowed before the pension begins",
                      "percent",
                      "Usual_preretirement_share", "the usual share on Assumptions")
        add("Preretirement_share", "Share paid to a spouse if the member dies before the first payment",
            "IF(Is_deferred=1,Preretirement_percentage,Survivor_share)", "percent", "A retired member's goes on as the joint form says.")
        chosen.record(cells, "lump_sum_share", "Lump_sum_percentage", "Share who take a lump sum, in the file", "percent", "0")
        add("Lump_sum_share", "Share of retiring members who take a lump sum", "IF(Is_deferred=1,Lump_sum_percentage,0)", "percent")
        add("Paid_as", "Mortality of the member in payment", 'IF(Status="beneficiary","survivor","retiree")', "text")
        add("Waiting_as", "And before payment", 'IF(Is_deferred=1,"employee",Paid_as)', "text")

    def _when_it_starts(self, cells: NamedCells) -> None:
        """Step P2: the month of the first payment, and the months it could be in."""
        add, chosen = cells.term, self.chosen
        (first, last), (first_unreduced, last_unreduced) = self.age_ends
        cells.part("When it starts, in months after the valuation date", "P2")
        add("In_payment", "In payment now (1 = yes)", "IF(Is_deferred=1,0,IF(ISNUMBER(Valuation_to_start),IF(Valuation_to_start>0,0,1),1))",
            "integer",
            "The member has retired, and the first payment, when its date is known, is not still to come.")
        add("Has_choice", "The member can still choose when (1 = yes)", "IF(AND(Is_deferred=1,NOT(ISNUMBER(Start_date))),1,0)", "integer",
            "The member has still to retire, and no date is settled.")
        chosen.record(cells, "normal_retirement_age", "Normal_age", "Normal retirement age", "number", "65")
        chosen.record(cells, "unreduced_retirement_age", "Unreduced_age", "Earliest age with no reduction", "number", "Normal_age", "the normal age")
        chosen.record(cells, "earliest_retirement_age", "Earliest_age", "Earliest age", "number", "Unreduced_age", "the unreduced age")
        add("Unreduced_year", "Year the member reaches the unreduced age", "INT((Valuation_month+12*Unreduced_age-Age_now)/12)")
        add("Size_row", "Row of Table I for that year", "MATCH(MAX(Unreduced_year,MIN(Size_years)),Size_years,1)", "integer",
            "On Retirement ages; past the last year, the last row.")
        add("Pension_size", "Size of the pension for that year",
            'IF(Pension_now<INDEX(Size_limits,Size_row,1),"low",IF(Pension_now<=INDEX(Size_limits,Size_row,2),"medium","high"))', "text",
            "Table I: low under the first limit, high over the second.")
        add("Age_to_choose_from", "Earliest age it can still start at", "MAX(Earliest_age,INT(Age_now/12+0.5))", "number",
            "The member's age now, to the nearest year, if later.")
        add("Table_row", "Row of Tables II-A to II-C",
            f'MATCH(Pension_size&"|"&MAX({first},MIN({last},INT(Age_to_choose_from+0.5))),Expected_age_rows,0)',
            "integer", f"By the pension's size and that age, to the nearest year, from {first} to {last}.")
        add("Table_column", "Column of Tables II-A to II-C",
            f"MAX({first_unreduced},MIN({last_unreduced},INT(Unreduced_age+0.5)))-{first_unreduced - 1}",
            "integer", f"By the unreduced age, to the nearest year, from {first_unreduced} to {last_unreduced}.")
        add("Table_age", "Expected age there", "INDEX(Expected_ages,Table_row,Table_column)", "number")
        add("Law_expected_age", "Expected age by the tables",
            "MAX(Age_to_choose_from,MIN(Unreduced_age,IF(ISNUMBER(Table_age),Table_age,Age_to_choose_from)))", "number",
            "Kept between the earliest and the unreduced age. Without one, the earliest.")
        chosen.record(cells, "expected_retirement_age", "Expected_age", "Age the member is expected to start it at", "number", "Law_expected_age",
                      "the age by the tables")
        for name, label in (("Earliest", "earliest"), ("Normal", "normal"), ("Expected", "expected"), ("Unreduced", "unreduced")):
            add(f"Months_to_{label}", f"Months until the member reaches the {label} age", f"ROUND(12*{name}_age,0)-Age_now", "integer",
                "Negative when it is past.")
        for name, label, months in (("Earliest_month", "The first month it can start in", "Months_to_earliest"),
                                    ("Latest_month", "The last month it can start in", "Months_to_normal")):
            add(name, label, f"IF(In_payment=1,0,IF(Has_choice=1,MAX({months},0),Valuation_to_start))", "integer",
                "0 for a pension in payment; the month settled, when there is no choice.")
        add("First_month", "Month of the first payment",
            "IF(Has_choice=1,MAX(Earliest_month,MIN(Latest_month,Months_to_expected)),IF(ISNUMBER(Valuation_to_start),Valuation_to_start,0))",
            "integer",
            "Expected, when the member can choose. Negative when it is past.")
        add("Retirement_month", "Month of retirement for a lump sum", "MAX(First_month,0)")
        add("Certain_end", "First month whose payment depends on a life", "MAX(First_month+Certain_months,0)")
        add("Unreduced_month", "Month the unreduced age is reached", "IF(Has_choice=1,Months_to_unreduced,0)", "integer",
            "0 when there is no choice left: the pension is payable in full.")
        chosen.record(cells, "early_retirement_reduction", "Early_reduction", "Reduction for each year before it", "percent", '"none"',
                      "the actuarially equivalent amount, on the plan's interest and mortality")

    def _how_it_is_valued(self, cells: NamedCells) -> None:
        """Step P8: the valuation interest rate, set when the certificate was bought."""
        add, chosen = cells.term, self.chosen
        cells.part("How it is valued", "1d, P8")
        chosen.record(cells, "valuation_method", "Own_method", "Reserve method of its own", "text", '""', "the usual one for its year of issue")
        add("Under_VM22", "Issued under VM-22 (1 = yes)", "IF(AND(ISNUMBER(VM22_from),VM22_exempt=0,Issue_year>=VM22_from),1,0)", "integer",
            "This platform does not value such a contract, unless the formula reserve still applies.")
        add("Is_CRVM", "Valued by this reserve (1 = yes)", f'IF(Own_method<>"",IF(Own_method="{CRVM}",1,0),1-Under_VM22)', "integer",
            "The certificate's own method; else this one, but for one under VM-22.")
        chosen.record(cells, "single_premium", "Single_premium", "Its premium ($)", "cents", "0")
        add("Bought_now", "Bought on the valuation date (1 = yes)", "IF(AND(Months_in_force=0,Single_premium>0),1,0)", "integer",
            "Then nothing is held in month 0: its premium is still to be paid.")
        add("Age_bought", "The member's age when it was bought (months)", "IF(ISNUMBER(Birth_to_purchase),Birth_to_purchase,12*Issue_age)")
        add("Joint_age_bought", "The joint annuitant's age then (months)",
            "IF(ISNUMBER(Joint_birth_to_purchase),Joint_birth_to_purchase,ROUND(Age_bought+Age_gap,0))")
        add("Initial_age", "Age the rate goes by", "INT(IF(Survivor_share>0,MIN(Age_bought,Joint_age_bought),Age_bought)/12)", "integer",
            "The younger life's, for a joint form.")
        add("First_from_purchase", "Months from then to the first payment",
            "IF(ISNUMBER(Purchase_to_start),Purchase_to_start,IF(Is_deferred=1,MAX(INT(12*Normal_age-Age_bought),0),0))", "integer",
            "Without a date, a deferred pension's is at the normal retirement age.")
        add("Reference_months", "Reference period (months)",
            "IF(First_from_purchase>0,First_from_purchase,MAX(First_from_purchase+Certain_months-1,0))", "integer",
            "To the last payment that is certain; for a deferred pension to the first one, since the member must live to it.")
        add("Reference_years", "Reference period, to the nearest year", "INT(Reference_months/12+0.5)")
        add("Bucket_row", "Row of the valuation rate buckets", 'IF(Status="certain_only",4,MATCH(Initial_age,Bucket_ages,1))', "integer",
            "By that age; the last row when no life is left.")
        add("Bucket_column", "Column of the valuation rate buckets", "MATCH(MAX(Reference_years-0.5,0),Bucket_years,1)", "integer",
            "By the reference period: more than so many years.")
        add("Rate_bucket", "Valuation rate bucket", "INDEX(Rate_buckets,Bucket_row,Bucket_column)", "text", "VM-V Tables 1.C-1 and 1.C-2.")
        add("Rate_column", "Column of the published rates for it", "MATCH(Rate_bucket,Rate_letters,0)")
        chosen.record(cells, "contract_premium", "Contract_premium", "Premium of the whole contract ($)", "cents", "0")
        add("Is_jumbo", "A jumbo contract (1 = yes)", "IF(Contract_premium>=Jumbo_from,1,0)", "integer", "It has the rate of the day.")
        add("Quarter_bought", "Quarter it was bought in", 'IF(ISNUMBER(Bought),YEAR(Bought)&"Q"&INT((MONTH(Bought)+2)/3),"none")', "text")
        add("Rate_of_quarter", "The NAIC's rate of that quarter",
            'IFERROR(INDEX(Rates_by_quarter,MATCH(Quarter_bought,Rate_quarters,0),Rate_column),"none")',
            "rate", "None: bought before 2018, or after the last rates here.")
        add("Rate_of_day", "The NAIC's rate of that day", 'IFERROR(INDEX(Rates_by_day,MATCH(Bought,Rate_days,0),Rate_column),"none")', "rate",
            "None where the sheet has no such day.")
        add("Published_rate", "The NAIC's rate for it", "IF(Is_jumbo=1,Rate_of_day,Rate_of_quarter)", "rate",
            "Of the day for a jumbo contract, else of the quarter.")
        chosen.record(cells, "valuation_interest_rate", "Valuation_rate", "Valuation interest rate", "rate", "Published_rate",
                      "the NAIC's. It never changes")
        add("Monthly_discount", "A month's discount at that rate", "(1+Valuation_rate)^(-1/12)", "factor")
        add("Window_last", "Last month the reserve lets the pension start in", 'IF(Retirement_choice="expected",MAX(First_month,0),Latest_month)',
            "integer",
            "By the choice on Assumptions, for a pension that has not begun.")
        add("Window_first", "First month the reserve lets it start in", 'IF(Retirement_choice="greatest",Earliest_month,Window_last)', "integer",
            "Any month from the earliest one on when the greatest value is held, else that month alone.")

    # -- Step P3: a pension that has not begun -----------------------------------------------------------------------------------------

    @staticmethod
    def _dies(key: str, age: str, rows: int, who: str) -> Tuple[Col, Col]:
        """The plan's mortality at an attained age: the yearly rate, and a month's part of it."""
        return (Col(f"yearly_{key}", f"{who}: mortality, a year", "rate", "From Plan mortality; 100% past the last age.",
                    f"IF({{{age}}}>={rows},1,MIN(INDEX(Plan_mortality,{{{age}}}+1),1))"),
                Col(f"dies_{key}", f"{who}: in the month", "rate", "A month's part of the yearly rate.", f"1-(1-{{yearly_{key}}})^(1/12)"))

    def _plan_annuity(self) -> StepSheet:
        """The value of 1 a month for life from each age in months, on what the plan converts pensions on."""
        first, rows = self.plan_from, len(self.plan.mortality)
        sheet = StepSheet(
            self.book, "Plan annuity", "What the plan says 1 a month for life is worth from each age: for actuarially equivalent early pensions.",
            "Worked back from the last age: this month's 1, and next month's value for those who live, with a month's interest.",
            f"Months after age {first}", (Part("On the plan's interest and mortality", "P3", (
                Col("age", "Attained age", "integer", "Whole years.", f"{first}+INT({{t}}/12)"), *self._dies("life", "age", rows, "A life"),
                Col("value", "Value of 1 a month ($)", "factor", "1 now, and next month's value for those who live.",
                    "1+Plan_discount*(1-{dies_life})*{value_after}"))),),
            12 * (rows - first) + 1, width=20, height=44, beside=(4, 50, 16, 20))
        sheet.write()
        sheet.beside((Term("Plan_discount", "A month's discount at the plan's interest", "(1+Plan_interest)^(-1/12)", "factor"),), "P3")
        return sheet

    def _start_of_pension(self) -> StepSheet:
        """What the pension is if it starts in each month."""
        start, last = 12 * self.plan_from, self.plan_values.rows - 1

        def value(age: str) -> str:
            return f"IF({{equivalent}}=1,INDEX({{plan.value_all}},MAX(0,MIN({age}-{start},{last}))+1),0)"
        sheet = StepSheet(
            self.book, "Start of pension", "What a pension that has not begun pays if it starts in each month.",
            "Less for each year before the unreduced age: by the plan's reduction, or to the same value on the plan's basis.", "Month", (
                Part("A pension that starts early", "P3", (
                    Col("age", "The member's age (months)", "integer", "Now, and a month for each.", "Age_now+{t}"),
                    Col("early", "Months before the unreduced age", "integer", "None from it on.", "MAX(Unreduced_month-{t},0)"),
                    Col("equivalent", "Reduced to the same value (1 = yes)", "integer", "It is early, and the file gives no reduction.",
                        "IF(AND({early}>0,NOT(ISNUMBER(Early_reduction))),1,0)"),
                    Col("then", "Plan's value of 1 a month from the unreduced age ($)", "factor", "From Plan annuity, at that age.",
                        value("{age}+{early}")),
                    Col("now", "And from this month's age ($)", "factor", "From Plan annuity.", value("{age}")),
                    Col("factor", "Share of the pension payable", "factor",
                        "All of it when not early; else to the same value, or less the reduction.",
                        "IF({early}=0,1,IF({equivalent}=1,(1+Plan_interest)^(-{early}/12)*{then}/{now},MAX(1-Early_reduction*{early}/12,0)))"),
                    Col("pension", "Pension if it starts this month ($ a month)", "cents", "That share of the pension.", "Pension_now*{factor}"))),),
            self.L, height=66, width=18)
        sheet.write(plan=self.plan_values)
        sheet.grey_once("OR(In_payment=1,{t}<Earliest_month,{t}>Latest_month)")
        return sheet

    # -- Step P4: lives ---------------------------------------------------------------------------------------------------------------

    def _months(self) -> StepSheet:
        """What goes by the calendar and by age."""
        sheet = StepSheet(
            self.book, "Months", "What goes by the calendar and by age.", "", "Month", (
                Part("The calendar", "P3", (
                    Col("year", "Calendar year", "integer", "Months are numbered 12 x year + month - 1.", "INT((Valuation_month+{t})/12)"),
                    Col("januaries", "January 1sts passed", "integer", "From the valuation date to the day the month's payment is due.",
                        "INT((Valuation_month+Due_later+{t})/12)-INT(Valuation_month/12)"),
                    Col("increase", "Pension's increases since the valuation date", "factor", "One on each January 1.",
                        "(1+Increase_rate)^{januaries}"))),
                Part("Ages", "P1", (
                    Col("age", "The member's attained age", "integer", "Whole years.", "INT((Age_now+{t})/12)"),
                    Col("joint_age", "The joint annuitant's or spouse's", "integer", "Whole years.", "INT((Joint_age_now+{t})/12)")))),
            self.N, height=54, width=18)
        sheet.write()
        return sheet

    def _mortality(self, basis: str, name: str, holds: str, step: str) -> StepSheet:
        """A basis's mortality for each of the four lives: the steps that read its yearly rate, then the chance of dying in the month."""
        parts, last = [], "Last_age" if basis == "run" else "Statutory_last_age"
        for k, (key, who, _, _, age, none) in enumerate(_LIVES):
            month = f"1-(1-{{annual_{key}}})^(1/12)"
            if basis == "run":
                month = f"MIN(1,({month})*Mortality_multiple*(1-Improvement)^({{t}}/12))"
            words = ("A month's part of the yearly rate" + (", times the multiple and faster improvement" if basis == "run" else "")
                     + ". 100% past the last age, or where there is no such life.")
            columns = (*self.readings[basis][key].columns,
                       Col(key, "In the month", "rate", words, f"IF(OR({none},{{months.{age}}}>{last}),1,{month})"))
            parts.append(Part(who[0].upper() + who[1:], step, tuple(replace(column, again=k > 0) for column in columns)))
        sheet = StepSheet(self.book, name, holds, "100%: past the last age of the table, or this certificate has no such life.", "Month", parts,
                          self.N,
                          height=92, width=16)
        sheet.write(months=self.months)
        return sheet

    def _lives(self) -> StepSheet:
        """The certificates in each state at the start of each month, after that month's retirements."""
        sheet = StepSheet(
            self.book, "Lives", "Who is alive in each month: the certificates in each state, after the month's retirements and before its payment.",
            "Members retire at the start of a month; deaths are during it, at the run's rates (Run mortality).", "Month", (
                Part("Before payment: at the start of the month", "P4", (
                    Col("open_both", "The member and a spouse", "lives", "Both lived through the month before.",
                        "{wait_both_before}*(1-{run.waiting_before})*(1-{run.joint_before})", "(1-In_payment)*Certificates_now*With_joint"),
                    Col("open_alone", "The member alone", "lives", "The member lived; and those whose spouse died.",
                        "{wait_alone_before}*(1-{run.waiting_before})+{wait_both_before}*(1-{run.waiting_before})*{run.joint_before}",
                        "(1-In_payment)*Certificates_now*(1-With_joint)"),
                    Col("widowed", "Spouses widowed in the month before", "lives", "The member died and the spouse lived.",
                        "{wait_both_before}*{run.waiting_before}*(1-{run.joint_before})", "0"),
                    Col("open_spouse", "Widowed spouses not yet paid", "lives", "Those who lived; and new ones, until the pension could start.",
                        "{wait_spouse_before}*(1-{run.survivor_before})+IF({t}>=Earliest_month,0,{widowed})", "0"))),
                Part("What happens then", "P4, P5", (
                    Col("retires", "Members retire this month (1 = yes)", "integer", "In the month of the first payment.",
                        "IF(AND(In_payment=0,{t}=First_month),1,0)"),
                    Col("cash_both", "Take a lump sum, with a spouse", "lives", "The share who do.", "{open_both}*{retires}*Lump_sum_share"),
                    Col("cash_alone", "Take a lump sum, without", "lives", "The share who do.", "{open_alone}*{retires}*Lump_sum_share"),
                    Col("starts_both", "Start a pension for two lives", "lives", "The rest, when the pension goes on to a joint annuitant.",
                        "IF(Survivor_share>0,{open_both},0)*{retires}*(1-Lump_sum_share)"),
                    Col("starts_alone", "Start one for the member alone", "lives", "The rest of the others.",
                        "({open_alone}+IF(Survivor_share>0,0,{open_both}))*{retires}*(1-Lump_sum_share)"),
                    Col("new_spouse", "Spouses whose own pension starts", "lives",
                        "When widowed, or in the first month the member's could have started.",
                        "IF(In_payment=1,0,IF({t}>=Earliest_month,{widowed},0)+IF({t}=Earliest_month,{open_spouse},0))"),
                    Col("offered", "Pension if it starts this month ($ a month)", "cents", "From Start of pension.",
                        "IF({t}<=Latest_month,INDEX({starts.pension_all},{t}+1),0)"))),
                Part("Left before payment", "P4", (
                    Col("wait_both", "The member and a spouse", "lives", "All, until members retire.", "{open_both}*(1-{retires})"),
                    Col("wait_alone", "The member alone", "lives", "All, until members retire.", "{open_alone}*(1-{retires})"),
                    Col("wait_spouse", "A widowed spouse", "lives", "All, until their own pension starts.",
                        "IF(AND(In_payment=0,{t}=Earliest_month),0,{open_spouse})"))),
                Part("In payment", "P4", (
                    Col("both", "The member and a joint annuitant", "lives", "Both lived; and new pensions.",
                        "{both_before}*(1-{run.member_before})*(1-{run.joint_before})+{starts_both}",
                        "In_payment*Certificates_now*With_joint+{starts_both}"),
                    Col("member", "The member alone, or a beneficiary", "lives",
                        "The member lived; those whose joint annuitant died; and new pensions.",
                        "{member_before}*(1-{run.member_before})+{both_before}*(1-{run.member_before})*{run.joint_before}+{starts_alone}",
                        'IF(Status="certain_only",0,In_payment*Certificates_now*(1-With_joint))+{starts_alone}'),
                    Col("survivor", "A joint annuitant alone", "lives", "The joint annuitant lived; and those whose member died.",
                        "{survivor_before}*(1-{run.survivor_before})+{both_before}*{run.member_before}*(1-{run.joint_before})", "0"),
                    Col("last_died", "Pensions whose last life died in the month before", "lives",
                        "The member alone, both lives, or the joint annuitant.",
                        "{member_before}*{run.member_before}+{both_before}*{run.member_before}*{run.joint_before}"
                        "+{survivor_before}*{run.survivor_before}", "0"),
                    Col("certain", "Nobody: months certain", "lives", "Until the months certain are over.",
                        "IF({t}<Certain_end,{certain_before}+{last_died},0)",
                        'IF(Status="certain_only",Certificates_now,0)'),
                    Col("spouse", "A spouse widowed before it began", "lives", "Those who lived; and new ones.",
                        "{spouse_before}*(1-{run.survivor_before})+{new_spouse}", "{new_spouse}"),
                    Col("spouse_new", "New pensions to them ($ a month)", "cents", "Their share of the pension if it had started.",
                        "{new_spouse}*Preretirement_share*{offered}"),
                    Col("spouse_pension", "Their pensions ($ a month)", "cents", "Of those who lived, with any increase; and new ones.",
                        "{spouse_pension_before}*(1-{run.survivor_before})*{months.increase}/{months.increase_before}+{spouse_new}",
                        "{spouse_new}"))),
                Part("All", "P4", (
                    Col("in_waiting", "Not yet in payment", "lives", "The three before payment.", "{wait_both}+{wait_alone}+{wait_spouse}"),
                    Col("to_member", "Paying the member", "lives", "None when the member has died.", 'IF(Status="beneficiary",0,{both}+{member})'),
                    Col("to_others", "Paying a survivor, or for months certain", "lives", "The others in payment.",
                        '{survivor}+{certain}+{spouse}+IF(Status="beneficiary",{both}+{member},0)')))), self.N, height=66)
        sheet.write(run=self.mortality["run"], starts=self.starts, months=self.months)
        return sheet

    # -- Steps P5 and P6: what is paid ----------------------------------------------------------------------------------------------------

    def _segment_rates(self) -> None:
        """The three IRS segment rates a lump sum is worked out on: as they are, or moved with the market to the month of retirement."""
        lines = [Col("number", "Number of the segment", "integer", "In the order of the payments.", ""),
                 Col("from", "First month after retirement it is for", "integer", "The first 5 years, the next 15, and later.", ""),
                 Col("given", "IRS rate", "rate", "From Assumptions.", "CHOOSE({number},Segment_1,Segment_2,Segment_3)")]
        if self.rates is not None:
            R = self.rates.months

            def market(row: str) -> str:
                first, second = (f"INDEX(Market_rates,{row},Market_columns_before+{{place}}{more})" for more in ("", "+1"))
                return f"{first}*(1-{{weight}})+{second}*{{weight}}"
            lines += [Col("term", "Term it goes by (years)", "number", "The market rate at this term moves it.", ""),
                      Col("place", "The curve's last term at or before it", "integer", "Its number, short of the very last.",
                          self.rates.place("{term}")),
                      Col("weight", "Weight on the next one's rate", "factor", "How far the term is on the way to it.",
                          self.rates.weight("{term}", "{place}")),
                      Col("today", "Market rate at the valuation date", "rate", "On the line between the curve's two terms.", market("1")),
                      Col("row", "Row of Market rates at retirement", "integer", "The month's row; past the last, the last one.",
                          f"MIN(Retirement_month+1,{R})"),
                      Col("later", "Market rate at retirement", "rate", "On the same line.", market("{row}")),
                      Col("used", "Rate used", "rate", "The IRS rate, and by how much the market rate has moved.", "{given}+{later}-{today}")]
        else:
            lines.append(Col("used", "Rate used", "rate", "The IRS rate as it is.", "{given}"))
        sheet = LineSheet(self.book, "Segment rates", "The interest rates that lump sums are worked out on.",
                          "The IRS segment rates move with the scenario's market rates to the month of retirement." if self.rates is not None else "",
                          (
                              Part("For payments in", "P6", tuple(lines)),), ["The first 5 years", "The next 15 years", "Later years"], width=18)
        for k in range(3):
            for key, value, kind in (("number", k + 1, "integer"), ("from", SEGMENT_MONTHS[k], "integer"), ("term", SEGMENT_TERMS[k], "number")):
                if key in sheet.grids:
                    sheet.ws.write_number(sheet.grids[key].top, 2 + k, value, self.book.format(kind))
        sheet.write()
        self.book.name("Segment_from", sheet.grids["from"].block())
        self.book.name("Segment_rates", sheet.grids["used"].block())

    def _lump_sum(self) -> None:
        """The present value, on the IRS's basis, of 1 a month from the month of retirement."""
        rows = len(self.plan.mortality)
        sheet = StepSheet(
            self.book, "Lump sum",
            "What a lump sum pays for each 1 a month of pension: its present value at retirement on the IRS's mortality and rates.",
            "The smallest amount a US plan may pay.", "Months after", (
                Part("The member", "P6", (
                    Col("age", "Attained age", "integer", "Whole years, from retirement on.", "INT((Age_now+Retirement_month+{t})/12)"),
                    *self._dies("member", "age", rows, "The member"),
                    Col("alive", "Alive", "factor", "Lives to the month's payment.", "{alive_before}*(1-{dies_member_before})", "1"))),
                Part("The spouse", "P6", (
                    Col("joint_age", "The spouse's attained age", "integer", "Whole years, from retirement on.",
                        "INT((Joint_age_now+Retirement_month+{t})/12)"),
                    *self._dies("spouse", "joint_age", rows, "The spouse"),
                    Col("joint_alive", "The spouse is alive", "factor", "Lives to the month's payment.",
                        "{joint_alive_before}*(1-{dies_spouse_before})", "1"))),
                Part("What each payment is worth", "P6", (
                    Col("rate", "Segment rate", "rate", "From Segment rates, for the month.", "INDEX(Segment_rates,MATCH({t},Segment_from,1))"),
                    Col("discount", "Discount", "factor", "At that rate, from retirement.", "(1+{rate})^(-{t}/12)"),
                    Col("januaries", "January 1sts since retirement", "integer", "To the day the month's payment is due.",
                        "INT((Retirement_due+{t})/12)-INT(Retirement_due/12)"),
                    Col("growth", "Pension's increases since retirement", "factor", "One on each January 1.", "(1+Increase_rate)^{januaries}"),
                    Col("pays_alone", "Paid to a member alone", "factor", "Certain, or while the member lives.", "IF({t}<Certain_months,1,{alive})"),
                    Col("pays_both", "Paid to a member with a spouse", "factor", "Certain; while the member lives; then the survivor's share.",
                        "IF({t}<Certain_months,1,{alive}+Survivor_share*(1-{alive})*{joint_alive})"),
                    Col("worth_alone", "Present value: a member alone ($)", "factor", "What is paid, with increases, discounted.",
                        "{pays_alone}*{growth}*{discount}"),
                    Col("worth_both", "Present value: with a spouse ($)", "factor", "What is paid, with increases, discounted.",
                        "{pays_both}*{growth}*{discount}")))), self.K, height=66, width=14, beside=(4, 56, 16, 20))
        sheet.write()
        sheet.beside((
            Term("Retirement_due", "Number of the month the first payment is due in", "Valuation_month+Due_later+Retirement_month"),
            Term("Lump_alone", "For 1 a month: a member alone ($)", "SUM({worth_alone_all})", "factor", "The sum of what each payment is worth."),
            Term("Lump_both", "For 1 a month: a member with a spouse ($)", "SUM({worth_both_all})", "factor",
                 "The sum of what each payment is worth.")), "P6")
        sheet.grey_once("Lump_sum_share=0")

    def _payments(self) -> StepSheet:
        """The pension in each month, and what is paid to whom."""
        sheet = StepSheet(
            self.book, "Payments", "What the certificates are paid each month.", "At the start of the month.", "Month", (
                Part("The pension", "P3", (
                    Col("pension", "Pension of one certificate ($)", "cents", "The share payable, with increases to the month.",
                        "Pension_now*Start_factor*{months.increase}"),)),
                Part("What is paid", "P5", (
                    Col("pay_member", "To members ($)", "cents", "The pension, to those alive with or without a joint annuitant.",
                        "{pension}*({lives.both}+{lives.member})"),
                    Col("pay_survivor", "To joint annuitants after the member ($)", "cents", "All of it in the months certain, then their share.",
                        "{pension}*{lives.survivor}*IF({t}<Certain_end,1,Survivor_share)"),
                    Col("pay_certain", "For months certain, nobody alive ($)", "cents", "The pension.", "{pension}*{lives.certain}"),
                    Col("pay_spouse", "To spouses widowed before it began ($)", "cents", "Their own pensions.", "{lives.spouse_pension}"),
                    Col("paid", "Pensions paid ($)", "cents", "The four of them.", "{pay_member}+{pay_survivor}+{pay_certain}+{pay_spouse}"))),
                Part("Lump sums", "P6", (
                    Col("lump", "Lump sums ($)", "cents", "The value of 1 a month (Lump sum) times the pension, to those who take one.",
                        "{pension}*({lives.cash_alone}*Lump_alone+{lives.cash_both}*Lump_both)"),))),
            self.N, height=54, width=17, beside=(4, 74, 14, 20))
        sheet.write(months=self.months, lives=self.lives)
        sheet.beside((Term("Start_factor", "Share of the pension payable when it starts, less increases before then",
                           "IF(In_payment=1,1,INDEX({starts.factor_all},First_month+1)/INDEX({months.increase_all},First_month+1))", "factor",
                           "From Start of pension. All of it for a pension in payment."),), "P3", starts=self.starts, months=self.months)
        return sheet

    # -- Step P7: the present value of the payments to come -----------------------------------------------------------------------------------

    def _values_in_payment(self) -> StepSheet:
        """The value of 1 a month to whoever is alive, worked back from the end of life; and what a pension that starts later needs."""
        def next_month(both: str, member: str, survivor: str, nobody: str = "") -> List[str]:
            """What each of the three states is worth in the next month, by who dies in this one: `nobody`, or nothing, once the last of them has."""
            alive = (f"(1-{{x}})*((1-{{y}})*{both}+{{y}}*{member})+{{x}}*(1-{{y}})*{survivor}", f"(1-{{x}})*{member}", f"(1-{{z}})*{survivor}")
            return [f"{one}+{last}*{nobody}" if nobody else one for one, last in zip(alive, ("{x}*{y}", "{x}", "{z}"))]
        two, one, left = next_month("{both_after}", "{member_after}", "{survivor_after}", "{certain_after}")
        life_two, life_one, life_left = next_month("{life_both_after}", "{life_member_after}", "{life_survivor_after}")
        sheet = StepSheet(
            self.book, "Values in payment",
            "The present value of a pension of 1 a month at each month, before that month's payment, by who is alive.",
            "Read it upwards from the end of life: this month's payment, and next month's values times the chance of each. For each 1 of the pension "
            "then.", "Month", (
                Part("Who dies in the month", "P7", (
                    Col("x", "The member", "rate", "From Reserve mortality.", "{law.member}"),
                    Col("y", "The joint annuitant while the member lives", "rate", "From Reserve mortality.", "{law.joint}"),
                    Col("z", "The joint annuitant after the member", "rate", "From Reserve mortality.", "{law.survivor}"))),
                Part("Timing", "P7", (
                    Col("sure", "The payment is certain (1 = yes)", "integer", "For a pension that starts in month First_month.",
                        "IF({t}<Certain_end,1,0)"),
                    Col("rises", "The pension rises before the next payment (1 = yes)", "integer", "That one is due in January.",
                        "IF(MOD(Valuation_month+Due_later+{t}+1,12)=0,1,0)"),
                    Col("step", "Brings next month's value back", "factor", "A month's discount, and any increase.",
                        "Monthly_discount*(1+Increase_rate)^{rises}"))),
                Part("With the months certain, for a pension that starts in month First_month", "P7", (
                    Col("both", "The member and a joint annuitant", "factor", "1, and next month's value by who dies.", f"1+{{step}}*({two})"),
                    Col("member", "The member alone", "factor", "1, and next month's value by whether the member dies.", f"1+{{step}}*({one})"),
                    Col("survivor", "A joint annuitant alone", "factor", "The share, or 1 while certain, and next month's value.",
                        f"IF({{sure}}=1,1,Survivor_share)+{{step}}*({left})"),
                    Col("certain", "Nobody", "factor", "1 while certain, and next month's value.", "IF({sure}=1,1+{step}*{certain_after},0)"),
                    Col("spouse", "A widowed spouse's own", "factor", "1, and next month's value while the spouse lives.",
                        "1+{step}*(1-{z})*{spouse_after}"))),
                Part("For life only", "P7", (
                    Col("life_both", "Life only: the member and a joint annuitant", "factor", "As above, with nothing certain.",
                        f"1+{{step}}*({life_two})"),
                    Col("life_member", "Life only: the member alone", "factor", "As above, with nothing certain.", f"1+{{step}}*{life_one}"),
                    Col("life_survivor", "Life only: a joint annuitant alone", "factor", "As above, with nothing certain.",
                        f"Survivor_share+{{step}}*{life_left}"))),
                Part("Value on the valuation date", "P7", (
                    Col("discount", "Of 1 then", "factor", "With the increases to then.", "{discount_before}*{step_before}", "1"),
                    Col("annuity", "Of 1 a month until then", "factor", "The sum of those before it.", "{annuity_before}+{discount_before}", "0"))),
                Part("Chance, from the valuation date", "P7", (
                    Col("alive", "The member lives to it", "factor", "Through each month before.", "{alive_before}*(1-{x_before})", "1"),
                    Col("joint_alive", "The joint annuitant lives to it, at a retiree's rates", "factor", "Through each month before.",
                        "{joint_alive_before}*(1-{y_before})", "1"),
                    Col("survivor_alive", "And at a survivor's rates", "factor", "Through each month before.",
                        "{survivor_alive_before}*(1-{z_before})", "1"),
                    Col("widowed", "Widowed by then, over the chance of living on at a survivor's rates", "factor",
                        "Those before; and the member dies in the month before, with the joint annuitant alive.",
                        "{widowed_before}+IF({survivor_alive}>0,{alive_before}*{x_before}*{joint_alive}/{survivor_alive},0)", "0")))), self.N,
            height=92)
        sheet.write(law=self.mortality["law"])
        return sheet

    def _values_before_payment(self) -> StepSheet:
        """The value of a pension that has not begun: in every month it could start, the greater of starting now and waiting."""
        def then(key: str, name: str, heading: str, kind: str = "factor") -> Col:
            return Col(key, heading, kind, "From Values in payment, in that row.", f"INDEX({{paid.{name}_all}},{{row}})")

        def value(who: str) -> str:
            return (f"IF({{t}}>Window_last,0,IF({{t}}=Window_last,{{now_{who}}},"
                    f"IF({{allowed}}=1,MAX({{now_{who}}},{{later_{who}}}),{{later_{who}}})))")

        def month(who: str) -> str:
            return (f"IF({{t}}>Window_last,0,IF(OR({{t}}=Window_last,AND({{allowed}}=1,{{now_{who}}}>={{later_{who}}})),"
                    f"{{t}},{{start_{who}_after}}))")
        sheet = StepSheet(
            self.book, "Values before payment", "The present value of a pension that has not begun, at each month, for one certificate.",
            "Read it upwards from the last month it can start in. In each month the reserve lets it start, the greater of starting now and waiting.",
            "Month", (
                Part("The month", "P7", (
                    Col("open", "It has not begun and can still start (1 = yes)", "integer", "Up to the last month it can start in.",
                        "IF(AND(In_payment=0,{t}<=Latest_month),1,0)"),
                    Col("allowed", "The reserve lets it start (1 = yes)", "integer", "By the choice on Assumptions.",
                        "IF(AND({t}>=Window_first,{t}<=Window_last),1,0)"),
                    Col("row", "Row of Values in payment after the months certain", "integer", "If it starts this month.",
                        "{open}*({t}+Certain_months)+1"))),
                Part("Then, from the valuation date", "P7", (
                    then("then_annuity", "annuity", "Then: 1 a month until it"), then("then_discount", "discount", "Then: value of 1"),
                    then("then_alive", "alive", "Then: the member lives to it"), then("then_joint", "joint_alive", "Then: the joint annuitant does"),
                    then("then_survivor", "survivor_alive", "Then: at a survivor's rates"), then("then_widowed", "widowed", "Then: widowed"))),
                Part("Then, 1 a month for life to", "P7", (
                    then("then_two", "life_both", "Then: the member and a spouse"), then("then_one", "life_member", "Then: the member alone"),
                    then("then_left", "life_survivor", "Then: a joint annuitant alone"))),
                Part("If it starts this month: 1 a month", "P7", (
                    Col("certainly", "Certain payments", "factor", "1 a month from now until then, valued now.",
                        "{open}*({then_annuity}-{paid.annuity})/{paid.discount}"),
                    Col("value_then", "Value now of 1 then", "factor", "Over the value of 1 now.", "{open}*{then_discount}/{paid.discount}"),
                    Col("p_member", "The member lives to then", "factor", "Over the chance of living to now.",
                        "IF({open}*{paid.alive}>0,{then_alive}/{paid.alive},0)"),
                    Col("p_joint", "The joint annuitant does", "factor", "Over the chance of living to now.",
                        "IF({open}*{paid.joint_alive}>0,{then_joint}/{paid.joint_alive},0)"),
                    Col("both_now", "Both live to now", "factor", "From the valuation date.", "{open}*{paid.alive}*{paid.joint_alive}"),
                    Col("p_widowed", "Only the joint annuitant lives to then, at a survivor's rates", "factor",
                        "Widowed from now to then, and living on.",
                        "IF({both_now}>0,{then_survivor}*({then_widowed}-{paid.widowed})/{both_now},0)"),
                    Col("one_both", "Is worth to the member and a spouse", "factor",
                        "What is certain, and what is for life after it by who is alive.",
                        "{certainly}+{value_then}*({p_member}*({p_joint}*{then_two}+(1-{p_joint})*{then_one})+{p_widowed}*{then_left})"),
                    Col("one_alone", "Is worth to the member alone", "factor", "What is certain, and what is for life after it.",
                        "{certainly}+{value_then}*{p_member}*{then_one}"))),
                Part("Starting now is worth", "P7", (
                    Col("now_both", "Now: the member and a spouse ($)", "cents", "The pension if it starts, times that.",
                        "{starts.pension}*{one_both}"),
                    Col("now_alone", "Now: the member alone ($)", "cents", "The pension if it starts, times that.", "{starts.pension}*{one_alone}"))),
                Part("Who dies in the month", "P7", (
                    Col("x", "The member", "rate", "From Reserve mortality.", "{law.waiting}"),
                    Col("y", "The spouse", "rate", "From Reserve mortality.", "{law.joint}"),
                    Col("z", "A widowed spouse", "rate", "From Reserve mortality.", "{law.survivor}"))),
                Part("Waiting is worth", "P7", (
                    Col("later_both", "Later: the member and a spouse ($)", "cents", "Next month's values by who dies, discounted.",
                        "Monthly_discount*((1-{x})*((1-{y})*{wait_both_after}+{y}*{wait_alone_after})+{x}*(1-{y})*{wait_spouse_after})"),
                    Col("later_alone", "Later: the member alone ($)", "cents", "Next month's value while the member lives, discounted.",
                        "Monthly_discount*(1-{x})*{wait_alone_after}"))),
                Part("Its value", "P7", (
                    Col("wait_both", "The member and a spouse ($)", "cents",
                        "Starting now in the last month; the greater where it may start; else waiting.",
                        value("both")),
                    Col("wait_alone", "The member alone ($)", "cents", "The same.", value("alone")),
                    Col("wait_spouse", "A widowed spouse ($)", "cents",
                        "Their own pension from the first month it could start; until then, next month's value.",
                        "{open}*IF({t}>=Earliest_month,Preretirement_share*{starts.pension}*{paid.spouse},"
                        "Monthly_discount*(1-{z})*{wait_spouse_after})"))),
                Part("Month the value has it start in", "P7", (
                    Col("start_both", "The member and a spouse", "integer", "This one, when starting now is worth as much; else next month's.",
                        month("both")),
                    Col("start_alone", "The member alone", "integer", "The same.", month("alone"))))), self.L, height=66)
        sheet.write(paid=self.paid, starts=self.starts, law=self.mortality["law"])
        sheet.grey_once("OR(In_payment=1,{t}>Latest_month)")
        return sheet

    def _reserve_by_month(self) -> StepSheet:
        """The certificates in each state times the value of each."""
        def heading(label: str) -> str:
            who = label.split(": ")[1]
            return f"{who[0].upper()}{who[1:]} ($)"
        waits = tuple(Col(f"of_{key}", heading(label), "cents", "Lives times Values before payment.",
                          f"{{lives.{key}}}*IF({{t}}<=Latest_month,INDEX({{waiting.{key}_all}},{{t}}+1),0)") for key, label in _WAITING)
        pays = tuple(Col(f"of_{key}", heading(label), "cents", "Lives, times the pension, times Values in payment.",
                         f"{{lives.{key}}}*{{payments.pension}}*{{paid.{key}}}") for key, label in _PAID[:-1])
        held = "+".join(f"{{of_{key}}}" for key, _ in (*_WAITING, *_PAID))
        sheet = StepSheet(
            self.book, "Reserve by month",
            "The reserve at the start of each month, before its payment: the certificates in each state times the value of each.",
            "A certificate bought on the valuation date holds nothing in month 0: its premium is still to be paid.", "Month", (
                Part("Not yet in payment", "P7", waits),
                Part("In payment", "P7", (*pays, Col("of_spouse", heading(_PAID[-1][1]), "cents", "Their pensions times Values in payment.",
                                                     "{lives.spouse_pension}*{paid.spouse}"))),
                Part("All", "P7", (
                    Col("reserve", "Reserve ($)", "cents", "The eight of them.", held, f"IF(Bought_now=1,0,{held})"),
                    Col("due", "Lump sums due ($)", "cents", "From Payments.", "{payments.lump}", "IF(Bought_now=1,0,{payments.lump})"),
                    Col("total", "Total reserve ($)", "cents", "The reserve and the lump sums due.", "{reserve}+{due}")))), self.N, height=66,
            width=16)
        sheet.write(lives=self.lives, waiting=self.waiting, payments=self.payments, paid=self.paid)
        return sheet

    # -- the first sheet -------------------------------------------------------------------------------------------------------------------

    def _result(self, ws: Any) -> None:
        book, compared, at = self.book, self.compared, "Chosen_month"

        def starts(who: str) -> str:
            return f'IF({self.lives.find(f"wait_{who}", at)}=0,"-",(Age_now+{self.waiting.find(f"start_{who}", at)})/12)'
        details: Sequence[Tuple[str, str, str]] = (
            ("Pension of one certificate, once it is paid ($ a month)", self.payments.find("pension", at), "cents"),
            ("Month of the first payment (negative: before the valuation date)", "First_month", "integer"),
            ("Valuation interest rate", "Valuation_rate", "rate"),
            ("Not yet in payment: the reserve has a member with a spouse retire at age", starts("both"), "number"),
            ("And one alone at age", starts("alone"), "number"))
        row = result_lines(book, ws, self.chosen.after, (
            ("Pensions paid in the month", "paid", False), ("Reserve before they are paid", "reserve", False), ("Lump sums due", "due", False),
            ("Total reserve", "total", True)), compared, details) + 2
        book.headings(ws, row, ["Who is alive at that date", "Certificates", "Value of each ($)", "Reserve ($)"], figures=1)
        for k, (key, label) in enumerate((*_WAITING, *_PAID), start=1):
            ws.write_string(row + k, 0, label)
            book.formula(ws, row + k, 1, self.lives.find(key, at), book.format("lives"))
            book.formula(ws, row + k, 2, f"IF(B{row + k + 1}>0,D{row + k + 1}/B{row + k + 1},0)", book.format("cents"))
            book.formula(ws, row + k, 3, self.reserve.find(f"of_{key}", at), book.format("cents"))
        held = compared["reserve"].own
        assert held is not None
        months = f"'By month'!$B${held.top + 1}:$B${held.top + held.rows}"
        book.lines(ws, f"A{row + 12}", "Reserve of the chosen certificate by month ($)", months, [("Reserve", held.down())], "#,##0", every=10)


__all__ = ["write_pension_reserve"]
