"""
amw.audit.whole_life_reserve
============================
**The statutory reserve of one whole life policy at a time in Excel: Step 6 for life insurance worked out again in live formulas.**

Inputs : policies in the model point layout and a best estimate `Basis` that holds statutory reserves, such as the `life` set's. Its mortality and
         lapse rates, the CSO tables and valuation rates by year of issue, and what the law sets are written out as input sheets.
Calc   : for the policy and month chosen on the first sheet:

           - Policy: its record, and what follows from it once: months in force, how long it lasts, its reserve method and interest rates;
           - Rates: the policy's rates for each policy year, on the run's tables and on the table of its year of issue;
           - Net premium: present values a year at a time from issue, the net premium by the policy's method (CRVM, net level or preliminary
             term) with its expense allowance, and the terminal reserve at each anniversary; then the same with the premium charged wherever it
             is less, for the deficiency reserve;
           - Cash value: the minimum cash value at each anniversary, by the adjusted premium method;
           - Reserve by month: the run's lives; the mean, mid-terminal or interpolated reserve for each policy, or for one issued under VM-20
             the net premium reserve with its floors; the deficiency reserve, the deferred premium asset and the benefits due.

Outputs: a workbook that ties to the engine in every month for every policy in it, whichever is chosen.

It covers level face amounts and premiums. Lapses are the run's own: it has no lapse stress.

Upstream  : `table_sheets` and `policy_sheets` (the input sheets and the comparison) and `ProjectionEngine` (the figures compared with).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps 1b, 1d, 2, 2b, 6d and 6g to 6i; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd

from amw.core import (
    RESERVE_TIMINGS, AssumptionType, Basis, BasisKind, GenerationalTable, Occupancy, PolicyValue, RateTable, ReserveItem, ValuationMethod,
    coerce_model_points, policies_in_force,
)
from amw.projection import Product, ProjectionEngine, WholeLifeProduct
from amw.projection.statutory import (
    CRVM_CAP_PREMIUM_YEARS, NONFORFEITURE_FACE_ALLOWANCE, NONFORFEITURE_PREMIUM_ALLOWANCE, NONFORFEITURE_PREMIUM_CAP, NONFORFEITURE_RATE_MULTIPLE,
    PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR, PRELIMINARY_TERM_YEARS, VALUATION_MANUAL_OPERATIVE_YEAR,
)

from .input_map_policies import WHOLE_LIFE_RESERVE
from .policy_sheets import (
    Chosen, Measure, by_month_sheet, comparisons, engine_sheet, maturity_terms, own_or_table, policies_sheet, premium_terms, result_lines,
)
from .sheets import Book, Comparison, Grid, NotCovered
from .step_sheets import TOP, Col, NamedCells, Part, StepSheet, Term
from .table_sheets import At, annual_reading, class_axes, components, first_age, interest_sheet, rate_sheets

#: The model point columns the workbook reads, and what kind of figure each is.
POLICY_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("model_point_id", "text"), ("issue_date", "date"), ("valuation_date", "date"), ("duration_months", "integer"), ("issue_age", "integer"),
    ("count", "number"), ("face_amount", "cents"), ("annual_premium", "cents"), ("premium_mode", "integer"), ("premium_paying_years", "integer"),
    ("status", "text"), ("maturity_age", "integer"), ("valuation_method", "text"), ("valuation_interest_rate", "rate"),
    ("nonforfeiture_rate", "rate"),
)
DECREMENTS = {AssumptionType.MORTALITY: "Mortality", AssumptionType.LAPSE: "Lapse"}
CRVM, NPR = ValuationMethod.CRVM.value, ValuationMethod.VM20_NPR.value
#: The reserve methods the workbook has, as a policy file gives them.
METHODS = (CRVM, NPR, *[method.value for method in PRELIMINARY_TERM_YEARS])
_HOW_TO = [
    "Reserve: choose a policy, and a number of months after the valuation date. Every sheet follows.",
    "Policies, Assumptions and the tables: change any figure on yellow. A policy can be given its own valuation method and interest rates.",
    "The Check sheet compares the chosen policy with the engine in every month, for the inputs as written.",
    "To follow the calculation, read the sheets from Policy to Reserve by month in order. Rates, Net premium and Cash value have a row for each "
    "policy year from issue; Reserve by month has one for each month from the valuation date.",
]
_SOURCES = [
    "Net premiums, CRVM and deficiency reserves: Standard Valuation Law (NAIC Model #820) Sections 5 and 8; Model #830 Section 5B.",
    "Minimum cash values: Standard Nonforfeiture Law for Life Insurance (Model #808) Section 5c; Valuation Manual VM-02.",
    "Net premium reserve for policies issued under the Valuation Manual: VM-20 Section 3.",
]


def write_whole_life_reserve(path: Union[str, Path], model_points: pd.DataFrame, basis: Basis, title: str = "Whole life reserves", month: int = 12,
                             product: Optional[Product] = None) -> Path:
    """Write the workbook for these policies, and give back where it is. `basis` is the run's, with the statutory basis its reserves are
    held on. It opens on the first policy, `month` months after the valuation date."""
    points = policies_in_force(coerce_model_points(model_points)).reset_index(drop=True)
    return _Reserve(Path(path), points, basis, product or WholeLifeProduct(), title, month).write()


def _refuse_what_is_not_covered(points: pd.DataFrame, run: Basis, law: Basis, product: Product) -> None:
    terms, methods = product.policy_terms, set(points.get("valuation_method", pd.Series(dtype=object)).dropna()) | {law.valuation_method.value}
    whole_life = "face_amount", "nonforfeiture_minimum", "face_amount"
    if terms is None or (terms.death_benefit, terms.surrender_value, terms.maturity_benefit) != whole_life:
        raise NotCovered(
                         "The workbook values whole life insurance: the face amount on death and at the maturity age, and the minimum cash value on "
                         "a lapse.")
    if not all(hasattr(b.provider, "library") for b in (run, law)) or BasisKind(law.kind) is not BasisKind.STATUTORY:
        raise NotCovered("The workbook needs a run that holds statutory reserves, on an assumption set, as build_basis('best_estimate') gives.")
    if run is not law and BasisKind(run.kind) is BasisKind.STATUTORY:
        raise NotCovered("The workbook works out cash values on the basis the reserves are held on, and this run has two statutory ones.")
    if not methods <= set(METHODS):
        raise NotCovered(f"The workbook has these reserve methods: {', '.join(METHODS)}.")
    if run.lapse_stress is not None:
        raise NotCovered("The workbook has no lapse stress: use the lapse multiple.")


class _Reserve:
    """Writes the workbook. It has `N` months from the valuation date and `Y` policy years from issue."""

    def __init__(self, path: Path, points: pd.DataFrame, basis: Basis, product: Product, title: str, month: int) -> None:
        self.law = basis.reserve_basis or basis
        _refuse_what_is_not_covered(points, basis, self.law, product)
        self.points, self.basis = points, basis
        self.engine = ProjectionEngine().project(points, basis, product=product).frame
        self.N = int(self.engine["month"].max()) + 1
        self.month = min(max(month, 0), self.N - 1)
        self.parts = {name: components(b.provider.library, b.provider.basis_kind, a, points.columns)
                      for name, b, a in (("q", basis, AssumptionType.MORTALITY), ("w", basis, AssumptionType.LAPSE),
                                         ("law", self.law, AssumptionType.MORTALITY))}
        if any(isinstance(table, GenerationalTable) for table in self.parts["q"][0]):
            raise NotCovered("The workbook reads the run's mortality by policy year, not by calendar year as a generational table needs.")
        # Room for any issue age the tables have, so that a policy can be changed to a younger one.
        youngest = min(int(points["issue_age"].min()), *(first_age(table) for name in ("q", "law") for table in self.parts[name][0]
                                                         if not isinstance(table, RateTable) or "attained_age" in table.axes))
        oldest = max(points["maturity_age"].fillna(0).max(), *(b.provider.last_table_age(AssumptionType.MORTALITY) + 1 for b in (basis, self.law)))
        self.Y = int(oldest - youngest) + 1
        library, statutory = basis.provider.library, self.law.provider.library
        self.book = Book(
            path, title,
            "Works out the statutory reserve of one whole life policy at a time, from its terms and the rates: net premiums and terminal reserves a "
            "year at a time from issue, minimum cash values, and what is held in every month for the lives the run expects. It is Step 6 of "
            "docs/formula-map.md worked out again in Excel, and the Check sheet shows that the two agree.",
            _HOW_TO, [*[f"{what}: assumption set {lib.dir.name}. {lib.manifest.get('_note', '')}"
                        for what, lib in (("The run", library), ("The reserve", statutory))][:1 if library.dir == statutory.dir else 2], *_SOURCES],
            WHOLE_LIFE_RESERVE)

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        result = book.sheet("Reserve", "result", "The reserve of one policy. Choose it, and a month, in the yellow cells.", widths=(58, 34, 18, 18))
        by_month = book.sheet("By month", "result", "The chosen policy month by month: this workbook's figures, the engine's, and the differences.",
                              widths=(8, 12, *[16] * 21))
        self._inputs()
        self.chosen = Chosen(book, result, self.policies, self.points, self.N, self.month)
        self.readings = self._readings()
        self._policy()
        self.rates = self._rates()
        self.premium = self._net_premium()
        self.cash = self._cash_value()
        self.held = self._by_month()
        measures = [Measure(key, what, column, kind, self.held.grids[key]) for key, what, column, kind in (
            ("lives", "Policies in force", Occupancy.ACTIVE.value, "lives"), ("basic", "Basic reserve ($)", ReserveItem.ALR.value, "cents"),
            ("deficiency", "Deficiency reserve ($)", ReserveItem.DEFICIENCY.value, "cents"),
            ("due", "Benefits due ($)", ReserveItem.DLR.value, "cents"), ("total", "Total reserve ($)", ReserveItem.TOTAL.value, "cents"),
            ("deferred", "Deferred premium asset ($)", ReserveItem.DEFERRED_PREMIUM.value, "cents"),
            ("surrender", "Cash value in force ($)", PolicyValue.CASH_SURRENDER_VALUE.value, "cents"))]
        engine = engine_sheet(book, measures, self.points, {"": self.engine}, self.N)
        self.compared = by_month_sheet(book, by_month, measures, engine, self.chosen, self.N)
        self._result(result)
        book.check([*comparisons(measures, self.compared),
                    Comparison("The policy has a reserve method of this workbook, and there is room for its policy years (0 = yes)", "1-Covered",
                               "1")])
        return book.close()

    # -- inputs ---------------------------------------------------------------------------------------------------

    def _inputs(self) -> None:
        book, law = self.book, self.law.provider
        self.classes = class_axes([table for tables, factors in self.parts.values() for table in (*tables, *factors)])
        columns = [*POLICY_COLUMNS, *((axis, "text") for axis in self.classes if axis not in dict(POLICY_COLUMNS))]
        self.policies = policies_sheet(book, self.points, columns, "A blank premium paying period is for as long as the policy lasts; a blank method "
                                       "or rate is the one the Assumptions sheet gives for its year of issue.",
                                       {"status": ["active", "paid_up"], "valuation_method": METHODS})
        self._assumptions()
        self.tables = {
            "q": rate_sheets(book, "Mortality", "The run's annual mortality rates.", *self.parts["q"]),
            "w": rate_sheets(book, "Lapse", "The run's annual lapse rates, by policy year.", *self.parts["w"]),
            "law": rate_sheets(book, "Statutory mortality", "Annual mortality rates that reserves and cash values are worked out on.",
                               *self.parts["law"], called="Statutory")}
        interest = law.library.interest_by_issue_year(law.basis_kind)
        self.interest = None if interest is None else interest_sheet(book, "Valuation interest", interest)

    def _assumptions(self) -> None:
        run, law, multiple = self.basis, self.law, self.basis.overlays
        cells = NamedCells(self.book, "Assumptions", "input", "Multiples of the run's rates, and how reserves and cash values are worked out.",
                           headings=("Assumption", "Value", "Name", "What it does"))
        cells.part("The run")
        cells.given("Mortality_multiple", "Multiple of mortality", multiple.get(AssumptionType.MORTALITY, 1.0), "number", "Times each monthly rate.")
        cells.given("Improvement", "Faster improvement in mortality, a year", run.mortality_improvement, "percent",
                    "Rates in month t are times (1 - it)^(t/12).")
        cells.given("Lapse_multiple", "Multiple of lapse", multiple.get(AssumptionType.LAPSE, 1.0), "number", "Times each monthly rate.")
        cells.part("The reserve")
        cells.given("Usual_method", "Reserve method", law.valuation_method.value, "text", "For a policy whose file does not name its own.", METHODS)
        cells.given("Reserve_timing", "Reserve between anniversaries", law.reserve_timing, "text",
                    "mean: half of the reserves at both ends of the policy year and the year's net premium. mid_terminal: half of the two, and the "
                    "net premium not yet earned. interpolated: in a straight line between them, and the same.", RESERVE_TIMINGS)
        cells.given("Immediate_claims", "Death claims valued as paid at once (1 = yes)", float(law.immediate_payment_of_claims), "integer",
                    "The value at the end of the year of a claim paid on death is i / ln(1 + i). VM-20's reserve always does this.")
        cells.given("Usual_rate", "Valuation rate where the table has none", law.discount.annual_rate, "rate",
                    "The Valuation interest sheet has the rates by year of issue.")
        cells.given("VM20_from", "First year of issue under VM-20", law.vm20_from_issue_year, "integer",
                    "CRVM becomes VM-20's net premium reserve from this year of issue on. Blank for never.")
        cells.given("PBR_exempt", "Exempt from VM-20 (1 = yes)", float(law.life_pbr_exempt), "integer", "The Life PBR Exemption keeps CRVM.")
        cells.given("Cap_premium_years", "CRVM allowance: premium years of the plan that caps it", CRVM_CAP_PREMIUM_YEARS, "integer",
                    "Model #820 Section 5: the net level premium of a 19 year premium whole life plan issued a year later.")
        cells.part("Minimum cash values")
        cells.given("Rate_multiple", "Nonforfeiture rate, as a multiple of the valuation rate", NONFORFEITURE_RATE_MULTIPLE, "percent",
                    "Model #808 Section 5c; VM-02 Section 3. To the nearer 1/4%. Used where the table has no rate.")
        cells.given("Rate_floor", "Lowest nonforfeiture rate before the Valuation Manual", PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR, "percent",
                    "Model #808 Section 5c.")
        cells.given("Manual_from", "First year of issue under the Valuation Manual", VALUATION_MANUAL_OPERATIVE_YEAR, "integer")
        for name, label, value in (("Allowance_face", "Expense allowance: share of the face amount", NONFORFEITURE_FACE_ALLOWANCE),
                                   ("Allowance_premium", "Expense allowance: share of the net level premium", NONFORFEITURE_PREMIUM_ALLOWANCE),
                                   ("Allowance_cap", "That premium counts for no more than this share of the face amount",
                                    NONFORFEITURE_PREMIUM_CAP)):
            cells.given(name, label, value, "percent", "Model #808 Section 5c: the first year's allowance in the adjusted premiums.")
        listed = Grid(cells.ws.name, TOP, 5, len(METHODS))
        self.book.headings(cells.ws, TOP - 1, ["Reserve methods this workbook has"], listed.left)
        self.book.values(cells.ws, listed, METHODS, "text", "calc")
        self.book.name("Reserve_methods", listed.block())
        cells.ws.set_column(listed.left, listed.left, 44)

    # -- Step 1: how the rate tables are read ----------------------------------------------------------------------------

    def _readings(self):
        """The steps that read each table: what is worked out once for the policy, and the columns of `Rates`. The reserve's mortality is read twice:
        for the policy, and for one issued a year later, whose net premium caps CRVM's expense allowance."""
        once = {"issue_age": "Issue_age", "issue_year": "Issue_year"}
        year = {"attained_age": "{age}", "policy_year": "{t}+1", "calendar_year": "Issue_year+{t}"}
        later = {**year, "attained_age": "{age}+1", "calendar_year": "Issue_year+{t}+1"}
        return {"q": annual_reading(self.tables["q"], "q", "Run mortality", At(year, once)),
                "w": annual_reading(self.tables["w"], "w", "Run lapse", At(year, once)),
                "law": annual_reading(self.tables["law"], "law", "Statutory mortality", At(year, once)),
                "next": annual_reading(self.tables["law"], "next", "Statutory mortality, issued a year later",
                                       At(later, {**once, "issue_age": "Issue_age+1"}, "_later"))}

    # -- the chosen policy --------------------------------------------------------------------------------------------

    def _policy(self) -> None:
        """The chosen policy's record, and what is worked out once for it (Steps 0, 1d, 2 and 5b). Each has a name, which the formulas of the next
        sheets use."""
        chosen = self.chosen
        cells = NamedCells(self.book, "Policy", "calculation", "The chosen policy: its record, and what follows from it once.",
                           "Each line has a name, which the formulas of the next sheets use.")
        add = cells.term
        cells.part("What it is")
        chosen.record(cells, "issue_age", "Issue_age", "Issue age", "integer")
        for axis in self.classes:
            chosen.record(cells, axis, axis.capitalize(), axis.replace("_", " ").capitalize(), "text")
        chosen.record(cells, "count", "Policies_now", "Policies in force at the valuation date", "number", "1")
        chosen.record(cells, "face_amount", "Face", "Face amount ($)", "cents", "0")
        cells.part("How long it has been in force", "0")
        chosen.time_in_force(cells, "Sets the mortality table, the interest rates and whether VM-20 applies.")
        cells.part("Its premiums", "5b")
        premium_terms(cells, chosen)
        add("Gross_premium", "Premium charged a year, for $1 of face", 'IF(AND(Face>0,Annual_premium>0),Annual_premium/Face,"none")', "factor",
            "A policy with no annual premium has none to compare with the net premium.")
        cells.part("Where its rates are, and factors that are the same every year", "1")
        for reading in self.readings.values():
            cells.terms(reading.terms)
        cells.part("How long it lasts", "2")
        maturity_terms(cells, chosen, self.tables["q"][0].last_age, self.tables["law"][0].last_age)
        add("Paying_years", "Policy years with a premium", "MIN(Premium_years,Maturity_years)")
        cells.part("Its reserve method", "1d")
        chosen.record(cells, "valuation_method", "Own_method", "Reserve method of its own", "text", '""', "the usual one for its year of issue")
        add("Under_VM20", "Issued under VM-20 (1 = yes)", "IF(AND(ISNUMBER(VM20_from),PBR_exempt=0,Issue_year>=VM20_from),1,0)", "integer",
            "From VM-20's first year of issue on, unless the company is exempt.")
        add("Usual_for_year", "The usual method for its year of issue", f'IF(AND(Usual_method="{CRVM}",Under_VM20=1),"{NPR}",Usual_method)', "text",
            "VM-20's net premium reserve takes the place of CRVM.")
        add("Method", "Reserve method", 'IF(Own_method<>"",Own_method,Usual_for_year)', "text", "The policy's own, else the usual one.")
        add("Is_NPR", "VM-20's net premium reserve (1 = yes)", f'IF(Method="{NPR}",1,0)')
        add("Is_CRVM", "A CRVM expense allowance (1 = yes)", f'IF(OR(Method="{CRVM}",Is_NPR=1),1,0)', "integer",
            "VM-20's net premium reserve has one too.")
        terms = {years: method.value for method, years in PRELIMINARY_TERM_YEARS.items()}
        add("Preliminary_term", "Years of preliminary term", f'IF(Method="{terms[1]}",1,IF(Method="{terms[2]}",2,0))')
        add("Covered", "This workbook covers it (1 = yes)",
            f"IF(AND(ISNUMBER(MATCH(Method,Reserve_methods,0)),Maturity_years<{self.Y},Run_maturity_years<{self.Y}),1,0)", "integer",
            f"Its method is one of those listed on Assumptions, and it matures within the {self.Y} policy years that the sheets have rows for.")
        self._interest_rates(cells)

    def _interest_rates(self, cells: NamedCells) -> None:
        """The rates that the reserve and the cash value are worked out at: the policy's own, else those for its year of issue (Step 1d)."""
        chosen, add = self.chosen, cells.term
        cells.part("Its interest rates", "1d")
        add("Guarantee_years", "Years its interest rate is guaranteed", "Maturity_years", "integer", "For life insurance, the years to maturity.")
        chosen.record(cells, "valuation_interest_rate", "Own_valuation_rate", "Valuation rate of its own", "rate", '"none"', "the table's")
        chosen.record(cells, "nonforfeiture_rate", "Own_nonforfeiture_rate", "Nonforfeiture rate of its own", "rate", '"none"', "the table's")
        in_table = () if self.interest is None else self.interest.columns
        if self.interest is not None:
            cells.terms(self.interest.terms())
        add("Valuation_rate", "Valuation interest rate", own_or_table("valuation_rate", "valuation_rate" in in_table, "Usual_rate"), "rate",
            "The policy's own; else the one for its year of issue; else the usual one.")
        add("Rounded_rate", "The multiple of it that the law gives, to the nearer 1/4%",
            "ROUND(INT(Rate_multiple*Valuation_rate/0.0025+0.5+0.000000001)*0.0025,6)", "rate", "Model #808 Section 5c: 125% of the valuation rate.")
        add("Rate_by_law", "That, no lower than the floor before the Valuation Manual",
            "IF(Issue_year<Manual_from,MAX(Rate_floor,Rounded_rate),Rounded_rate)", "rate")
        add("Nonforfeiture_rate", "Nonforfeiture interest rate",
            own_or_table("nonforfeiture_rate", "nonforfeiture_rate" in in_table, "Rate_by_law"), "rate",
            "The policy's own; else the one for its year of issue; else the law's.")
        add("Discount", "A year's discount at the valuation rate: v", "1/(1+Valuation_rate)", "factor")
        add("Claims_factor", "Value at the end of the year of a death claim of 1: c",
            "IF(AND(OR(Is_NPR=1,Immediate_claims=1),Valuation_rate>0),Valuation_rate/LN(1+Valuation_rate),1)", "factor",
            "i / ln(1 + i) when claims are paid at once, 1 when they are paid at the end of the year.")

    # -- Steps 1 to 1d: rates by policy year ---------------------------------------------------------------------------------

    def _rates(self) -> StepSheet:
        read = self.readings
        sheet = StepSheet(self.book, "Rates", "The chosen policy's annual rates in each policy year from issue.",
                          "A row is read across: the rates of each table, then the one the policy takes.", "Policy years completed", (
                              Part("Age", "0", (Col("age", "Attained age", "integer", "Issue age, and a year for each year completed.",
                                                    "Issue_age+{t}"),)),
                              Part("The run's mortality", "1b", tuple(read["q"].columns)), Part("The run's lapses", "1", tuple(read["w"].columns)),
                              Part("The reserve's mortality", "1d", tuple(read["law"].columns)),
                              Part("The reserve's mortality for a policy issued a year later, at an age a year higher", "6d",
                                   tuple(read["next"].columns))), self.Y)
        sheet.write()
        sheet.grey_once("{t}>=MAX(Maturity_years,Run_maturity_years)")
        return sheet

    # -- Steps 6d and 6h: net premiums and terminal reserves ----------------------------------------------------------------------

    def _net_premium(self) -> StepSheet:
        """Present values a year at a time backwards from maturity, for $1 of face, then the net premium and what is left of the values once the
        premiums still to come are taken off."""
        def benefits(q: str, value: str, matures: str) -> str:
            return f"IF({{t}}>={matures},1,Discount*(Claims_factor*{{{q}}}+(1-{{{q}}})*{{{value}_after}}))"

        def with_next(own: str, q: str, value: str) -> str:
            """This year's part, and next year's value for those who live, discounted a year."""
            return f"{own}+Discount*(1-{{{q}}})*{{{value}_after}}"
        sheet = StepSheet(
            self.book, "Net premium", "Present values at each anniversary, for $1 of face: benefits, premiums and the terminal reserve.",
            "Read it upwards from maturity: a value is this year's part, and next year's value for those who live, discounted a year.",
            "Policy years completed", (
                Part("What benefits and premiums are worth", "6d", (
                    Col("q", "Mortality", "rate", "The reserve's rate for the policy year, from Rates.", "{rates.law}"),
                    Col("A", "Benefits to come", "factor", "Paid on a death in the year, else next year's value. $1 at maturity.",
                        benefits("q", "A", "Maturity_years")),
                    Col("a", "$1 a year while premiums are payable", "factor", "$1 now, and next year's value for those who live. 0 once paid up.",
                        f"IF({{t}}<Paying_years,{with_next('1', 'q', 'a')},0)"))),
                Part("For a plan of 19 premiums issued a year later, which caps CRVM's allowance", "6d", (
                    Col("q1", "Issued a year later: mortality", "rate", "From Rates.", "{rates.next}"),
                    Col("A1", "Issued a year later: benefits", "factor", "As for the policy, with a year less to maturity.",
                        benefits("q1", "A1", "Maturity_years-1")),
                    Col("a1", "Issued a year later: $1 a year for 19 years", "factor", "As for the policy, for the plan's own years of premiums.",
                        f"IF({{t}}<MIN(Cap_premium_years,Maturity_years-1),{with_next('1', 'q1', 'a1')},0)"))),
                Part("The net premium, and the reserve with it", "6d", (
                    Col("cost", "Cost of the year's claims", "factor", "v c q: the net premium of a year of preliminary term.",
                        "Discount*Claims_factor*{q}"),
                    Col("net", "Net premium", "factor", "The cost of the year's claims in a preliminary term; then the later net premium, less "
                        "CRVM's allowance in the first year. 0 once paid up.",
                        "IF({t}>=Paying_years,0,IF({t}<Term_years,{cost},Later_net_premium-IF({t}=0,Expense_allowance,0)))"),
                    Col("nets", "Net premiums to come", "factor", "This year's, and next year's value for those who live.",
                        with_next("{net}", "q", "nets")),
                    Col("V", "Terminal reserve", "factor", "Benefits to come less net premiums to come, never below 0.",
                        "IF({t}>Maturity_years,0,MAX({A}-{nets},0))"))),
                Part("With the premium charged where it is less: for the deficiency reserve", "6h", (
                    Col("least", "The net premium, or the premium charged if less", "factor", "The lesser of the two.",
                        "IF(ISNUMBER(Gross_premium),MIN({net},Gross_premium),{net})"),
                    Col("leasts", "Those to come", "factor", "This year's, and next year's value for those who live.",
                        with_next("{least}", "q", "leasts")),
                    Col("G", "Terminal reserve with them", "factor", "Benefits to come less those premiums to come, never below 0.",
                        "IF({t}>Maturity_years,0,MAX({A}-{leasts},0))")))), self.Y, beside=(4, 74, 18, 24))
        sheet.write(rates=self.rates)
        sheet.grey_once("{t}>Maturity_years")
        after = "INDEX({%s_all},Renewal_from+1)"
        sheet.beside((
            Term("Level_net_premium", "Net level premium: benefits at issue / $1 a year at issue", "IF({a}>0,{A}/{a},0)", "factor"),
            Term("Renewal_from", "Policy years before the renewal net premium starts: the preliminary term, 1 for CRVM", "MAX(Preliminary_term,1)"),
            Term("Benefits_then", "Benefits to come then", after % "A", "factor"), Term("Premiums_then", "$1 a year then", after % "a", "factor"),
            Term("Renewal_net_premium", "Renewal net premium: benefits then / $1 a year then", "IF(Premiums_then>0,Benefits_then/Premiums_then,0)",
                 "factor"),
            Term("Cap_net_premium", "Net level premium of the plan issued a year later", 'IF({a1}>0,{A1}/{a1},"none")', "factor"),
            Term("First_year_cost", "Cost of the first year's claims", "{cost}", "factor"),
            Term("Expense_allowance", "CRVM expense allowance: the lesser of the renewal net premium and the cap, less that cost",
                 "IF(AND(Is_CRVM=1,Paying_years>1),MAX(MIN(Renewal_net_premium,Cap_net_premium)-First_year_cost,0),0)", "factor"),
            Term("Modified_net_premium", "CRVM net premium: (benefits at issue + allowance) / $1 a year at issue",
                 "IF({a}>0,({A}+Expense_allowance)/{a},0)", "factor"),
            Term("Term_years", "Years in which the net premium is the cost of the year's claims",
                 "IF(AND(Is_CRVM=0,Preliminary_term>0,Paying_years>Preliminary_term),Preliminary_term,0)", "integer",
                 "The preliminary term, when premiums go on after it."),
            Term("Later_net_premium", "The net premium after them",
                 "IF(Is_CRVM=1,Modified_net_premium,IF(Term_years>0,Renewal_net_premium,Level_net_premium))", "factor",
                 "CRVM's, the renewal one after a preliminary term, or the level one.")), "6d")
        return sheet

    # -- Step 6g: minimum cash values ----------------------------------------------------------------------------------------------

    def _cash_value(self) -> StepSheet:
        sheet = StepSheet(
            self.book, "Cash value", "The minimum cash value at each anniversary, for $1 of face: the adjusted premium method.",
            "The reserve's mortality at the nonforfeiture rate, with claims paid at the end of the year. Read it upwards from maturity.",
            "Policy years completed", (
                Part("The adjusted premium method", "6g", (
                    Col("q", "Mortality", "rate", "The reserve's rate for the policy year, from Rates.", "{rates.law}"),
                    Col("A", "Benefits to come", "factor", "Paid on a death in the year, else next year's value. $1 at maturity.",
                        "IF({t}>=Maturity_years,1,({q}+(1-{q})*{A_after})/(1+Nonforfeiture_rate))"),
                    Col("a", "$1 a year while premiums are payable", "factor", "$1 now, and next year's value for those who live. 0 once paid up.",
                        "IF({t}<Paying_years,1+(1-{q})*{a_after}/(1+Nonforfeiture_rate),0)"),
                    Col("C", "Cash value", "factor", "Benefits to come less adjusted premiums to come, never below 0.",
                        "IF({t}>Maturity_years,0,MAX({A}-Adjusted_premium*{a},0))"))),), self.Y, width=18, beside=(4, 74, 18, 28))
        sheet.write(rates=self.rates)
        sheet.grey_once("{t}>Maturity_years")
        sheet.beside((
            Term("Nonforfeiture_net_premium", "Net level premium: benefits at issue / $1 a year at issue", "IF({a}>0,{A}/{a},0)", "factor"),
            Term("First_allowance", "First year's expense allowance",
                 "IF({a}>0,Allowance_face+Allowance_premium*MIN(Nonforfeiture_net_premium,Allowance_cap),0)", "factor",
                 "A share of the face amount, and of the net level premium up to its cap."),
            Term("Adjusted_premium", "Adjusted premium: (benefits at issue + allowance) / $1 a year at issue",
                 "IF({a}>0,({A}+First_allowance)/{a},0)",
                 "factor")), "6g")
        return sheet

    # -- Steps 2, 2b, 6d, 6h and 6i: what is held in each month --------------------------------------------------------------------------

    def _by_month(self) -> StepSheet:
        """The run's lives, and the reserve for each of them from the two anniversaries around the month."""

        def anniversary(column: str, later: int = 0) -> str:
            """A figure of `Net premium` at the last anniversary, or a year later; 0 once the policy has matured."""
            return f"IF({{valued}}=0,0,INDEX({{premium.{column}_all}},{{years}}+{1 + later}))"

        def cash_then(later: int) -> str:
            return f"IF({{valued}}=0,1,INDEX({{cash.C_all}},{{years}}+{1 + later}))"

        def between(first: str, last: str, net: str) -> str:
            return f"(1-{{to_next}})*{{{first}}}+{{to_next}}*{{{last}}}+{{with_net}}*{{{net}}}"
        between_words = "Part of each anniversary's reserve, by the weight on the next one, and the share of the year's premium held with it."
        sheet = StepSheet(
            self.book, "Reserve by month", "The run's policies in force, the reserve for each, and what is held for them all.",
            "At the start of each month, before its premium. For $1 of face up to the reserve between anniversaries, then in dollars.", "Month", (
                Part("Where the month is", "0", (
                    Col("years", "Policy years completed", "integer", "Whole years since issue.", "INT((Months_in_force+{t})/12)"),
                    Col("since", "Months since the anniversary", "integer", "The months left over.", "MOD(Months_in_force+{t},12)"),
                    Col("covered", "Not matured yet: the run (1 = yes)", "integer", "Before the maturity age of the run.",
                        "IF({years}<Run_maturity_years,1,0)"),
                    Col("valued", "Not matured yet: the reserve (1 = yes)", "integer", "Before the maturity age of the reserve.",
                        "IF({years}<Maturity_years,1,0)"))),
                Part("The run's lives", "1, 2", (
                    Col("annual_q", "Mortality, a year", "rate", "The run's rate for the policy year, from Rates.",
                        "IF({covered}=0,0,INDEX({rates.q_all},{years}+1))"),
                    Col("annual_w", "Lapse, a year", "rate", "The run's rate for the policy year, from Rates.",
                        "IF({covered}=0,0,INDEX({rates.w_all},{years}+1))"),
                    Col("q", "Mortality", "rate", "A month's part of the yearly rate, times the multiple and faster improvement; at most 1.",
                        "MIN(1,(1-(1-{annual_q})^(1/12))*Mortality_multiple*(1-Improvement)^({t}/12))"),
                    Col("w", "Lapse", "rate", "A month's part of the yearly rate, times the multiple; no more than those who do not die.",
                        "MIN(1-{q},(1-(1-{annual_w})^(1/12))*Lapse_multiple)"),
                    Col("lives", "Policies in force", "lives", "Those of the month before who neither died nor lapsed. None once matured.",
                        "{covered}*{lives_before}*(1-{q_before}-{w_before})", "{covered}*Policies_now"))),
                Part("Cash value of each", "6g", (
                    Col("C0", "Cash value at the last anniversary", "factor", "For $1 of face, from Cash value. 1 once matured.", cash_then(0)),
                    Col("C1", "Cash value at the next", "factor", "For $1 of face, a year later.", cash_then(1)),
                    Col("cash", "Cash value of each ($)", "cents", "In a straight line between the two anniversaries, times the face amount.",
                        "Face*((1-{since}/12)*{C0}+{since}/12*{C1})"))),
                Part("Weights between two anniversaries, by the timing chosen", "6d", (
                    Col("into", "Months since the last premium", "integer", "Since the last date a premium was due.", "MOD({since},Premium_step)"),
                    Col("unearned", "Share of the year's premium paid but not yet earned", "factor", "The months left of the last premium's term.",
                        "IF({into}>0,(Premium_step-{into})/12,0)"),
                    Col("to_next", "Weight on the next anniversary's reserve", "factor", "Half, or the share of the year gone when interpolated.",
                        'IF(Reserve_timing="interpolated",{since}/12,1/2)'),
                    Col("with_net", "Share of the year's net premium held with it", "factor",
                        "Half for a mean reserve, else the part not yet earned.",
                        'IF(Reserve_timing="mean",1/2,{unearned})'))),
                Part("Reserve for $1 of face", "6d", (
                    Col("V0", "Terminal reserve at the last anniversary", "factor", "From Net premium. 0 once matured.", anniversary("V")),
                    Col("V1", "Terminal reserve at the next", "factor", "A year later.", anniversary("V", 1)),
                    Col("net", "Net premium of the year", "factor", "From Net premium.", anniversary("net")),
                    Col("held", "Reserve", "factor", between_words, between("V0", "V1", "net")))),
                Part("The same with the premium charged where it is less", "6h", (
                    Col("G0", "At the last anniversary", "factor", "From Net premium. 0 once matured.", anniversary("G")),
                    Col("G1", "At the next", "factor", "A year later.", anniversary("G", 1)),
                    Col("least", "Premium of the year", "factor", "The net premium, or the premium charged if less.", anniversary("least")),
                    Col("heldG", "Reserve with it", "factor", between_words, between("G0", "G1", "least")))),
                Part("For each policy", "6d, 6h, 6i", (
                    Col("later", "Share of the year's premium still to fall due", "factor",
                        "The premiums left in the policy year, for a mean reserve only.",
                        'IF(Reserve_timing="mean",(12/Premium_step-ROUNDUP({since}/Premium_step,0))*Premium_step/12,0)'),
                    Col("asset", "Deferred premium asset ($)", "cents", "That share of the year's premium.", "{later}*{least}*Face"),
                    Col("insurance", "VM-20 floor: cost of insurance to the next premium ($)", "cents",
                        "The reserve's mortality rate for that part of a year.",
                        "IF({valued}=0,0,Face*INDEX({rates.law_all},{years}+1)*Premium_step/12)"),
                    Col("npr", "VM-20 net premium reserve ($)", "cents",
                        "The reserve less the deferred premium, no less than the cash value or the cost of insurance; then with the deferred "
                        "premium.", "{asset}+MAX({held}*Face-{asset},{cash},{insurance})"),
                    Col("each", "Basic reserve of each ($)", "cents", "VM-20's for a policy issued under it, else the reserve times the face amount.",
                        "IF({valued}=0,0,IF(Is_NPR=1,{npr},{held}*Face))"),
                    Col("short", "Deficiency reserve of each ($)", "cents",
                        "By how much the reserve is more with the premium charged. None under VM-20.",
                        "IF(Is_NPR=1,0,MAX({heldG}-{held},0)*Face)"))),
                Part("For all policies in force", "6, 6h, 6i", (
                    Col("basic", "Basic reserve ($)", "cents", "Of each, times the policies in force.", "{each}*{lives}"),
                    Col("deficiency", "Deficiency reserve ($)", "cents", "Of each, times the policies in force.", "{short}*{lives}"),
                    Col("deferred", "Deferred premium asset ($)", "cents", "Of each, times the policies in force.", "{asset}*{lives}"),
                    Col("exits", "Due to deaths and lapses of the month before ($)", "cents",
                        "The face amount on a death and the cash value on a lapse.",
                        "{lives_before}*({q_before}*Face+{w_before}*{cash})", "0"),
                    Col("matured", "Due at the maturity age ($)", "cents", "The face amount for those who have reached it.",
                        "(1-{covered})*{lives_before}*(1-{q_before}-{w_before})*Face", "(1-{covered})*Policies_now*Face"),
                    Col("due", "Benefits due ($)", "cents", "Both: due at the start of the month, and not yet paid.", "{exits}+{matured}"),
                    Col("total", "Total reserve ($)", "cents", "Basic and deficiency reserves, and benefits due.", "{basic}+{deficiency}+{due}"),
                    Col("surrender", "Cash value in force ($)", "cents", "Of each, times the policies in force.", "{cash}*{lives}")))), self.N)
        sheet.write(rates=self.rates, premium=self.premium, cash=self.cash)
        sheet.grey_once("Months_in_force+{t}>12*Run_maturity_years")
        return sheet

    # -- the first sheet -------------------------------------------------------------------------------------------------------------------

    def _result(self, ws) -> None:
        book, compared, held, at, premium = self.book, self.compared, self.held, "Chosen_month", self.premium
        after = result_lines(book, ws, self.chosen.after, (
            ("Basic reserve", "basic", False), ("Deficiency reserve", "deficiency", False),
            ("Benefits due: deaths and lapses of the month before", "due", False), ("Total reserve", "total", True),
            ("Less the deferred premium asset", "deferred", False), ("Reserve net of it", "{c}16-{c}17", True)), compared, (
                ("Policies in force", held.find("lives", at), "lives"), ("Basic reserve for each ($)", held.find("each", at), "cents"),
                ("Cash value of each ($)", held.find("cash", at), "cents"), ("Reserve method", "Method", "text"),
                ("Year of issue", "Issue_year", "integer"),
                ("Valuation interest rate", "Valuation_rate", "rate"), ("Nonforfeiture interest rate", "Nonforfeiture_rate", "rate"),
                ("Net level premium a year ($)", "Level_net_premium*Face", "cents"),
                ("First year's expense allowance ($)", "Expense_allowance*Face", "cents"),
                ("Net premium in the first year ($)", f"{premium.grids['net'].at(0)}*Face", "cents"),
                ("Net premium in the second year ($)", f"{premium.grids['net'].at(1)}*Face", "cents"),
                ("Premium charged a year ($)", "Annual_premium", "cents")))
        dates = compared["total"].own
        months = f"'By month'!$B${dates.top + 1}:$B${dates.top + dates.rows}"
        book.lines(ws, f"A{after + 3}", "The chosen policy's reserve and cash value by month ($)", months,
                   [("Total reserve", compared["total"].own.down()), ("Cash value in force", compared["surrender"].own.down())], "#,##0")


__all__ = ["write_whole_life_reserve"]
