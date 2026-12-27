"""
amw.audit.ltc
=============
**A seriatim long-term care projection in Excel: Steps 0 to 5 worked out again in live formulas.**

Inputs : policies in the model point layout and a best estimate `Basis`. `ltc_inputs` writes both out as input sheets, with monthly claim
         recovery and claim mortality rates as tables of their own.
Calc   : every policy has three sheets with its number (`ltc_lives`), a row for each year or month and a column for each step:

           - `Rates`: its yearly rates by policy year;
           - `Claims`: how one claim that begins runs off, by claim month;
           - `Lives`: active lives are rolled forward; each month's new claims are carried along the curve their two claim rates imply; lives who
             recover rejoin the active lives and claim again with what is left of their benefits; benefits, premiums and expenses follow.

         Then the main results of every policy side by side, and their totals.
Outputs: a workbook that ties to the engine month by month and policy by policy. Change a policy, a rate or a multiple and the whole projection
         follows.

Lives who have drawn benefits are kept apart from those who have not, because a later claim has a smaller pool left (Step 4b). That covers every
policy but one kind: a pool restored after a spell off claim, on a policy whose elimination period is served once or with a multiple on claims
made again, needs a third group. The `Policy terms` sheet names such a policy.

Upstream  : `ltc_inputs` (the input sheets), `ltc_lives` (each policy's sheets) and `ProjectionEngine` (the figures the `Check` sheet compares
            with).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps 0 to 5; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Union

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, AssumptionType, Basis, CashFlow, Occupancy, coerce_model_points, months_in_force, policies_in_force
from amw.projection import LTCProduct, ProjectionEngine

from .input_map_policies import LTC_PROJECTION
from .ltc_inputs import LtcInputs
from .ltc_lives import FOR_LIFE, OF_A_PROJECTION, Projection, claims_and_lives, numbered, on_claim_parts, policy_terms, rates_sheet
from .policy_sheets import Record
from .sheets import Book, Comparison, Grid, NotCovered, largest
from .step_sheets import TOP, CaseCells, Col, Part, StepSheet

#: The main results of every policy, side by side by month: the key of the column on its sheet of lives, the sheet, and the kind of figure.
SERIATIM = (("active", "Active lives", "lives"), ("on_claim", "Lives on claim", "lives"), ("premiums", "Premiums", "cents"),
            ("benefits", "Benefits", "cents"))
#: What the workbook and the engine are compared on: a key, the heading, the engine's column, the kind of figure, what it is and its formula.
RESULTS = (
    ("active", "Active lives", Occupancy.ACTIVE.value, "lives", "All policies.", "{all_active.total}"),
    ("claim", "Lives on claim", Occupancy.CLAIM.value, "lives", "All policies.", "{all_on_claim.total}"),
    ("premiums", "Premiums", CashFlow.PREMIUM.value, "cents", "All policies.", "{all_premiums.total}"),
    ("benefits", "Benefits", CashFlow.BENEFIT.value, "cents", "All policies.", "{all_benefits.total}"),
    ("commissions", "Commissions", CashFlow.COMMISSION.value, "cents", "A share of premiums.", "Commission_rate*{premiums}"),
    ("maintenance", "Maintenance expenses", CashFlow.MAINT_EXPENSE.value, "cents", "For each life in force, on claim or not.",
     "({active}+{claim})*{time.expense}"),
    ("claim_expenses", "Claim expenses", CashFlow.CLAIM_EXPENSE.value, "cents", "A share of benefits.", "Claim_expense_rate*{benefits}"),
    ("net", "Net cash flow", CashFlow.NET_CASH_FLOW.value, "cents", "Premiums less benefits and the three expenses.",
     "{premiums}-{benefits}-{commissions}-{maintenance}-{claim_expenses}"))
#: What is compared policy by policy, over the whole projection: the heading, the engine's column and the key on its sheet of lives.
BY_POLICY = (("Premiums", CashFlow.PREMIUM.value, "premiums"), ("Benefits", CashFlow.BENEFIT.value, "benefits"),
             ("Net cash flow", CashFlow.NET_CASH_FLOW.value, "net"))
#: What each life in force brings in and costs in a month (Step 5): the last columns of a policy's sheet of lives.
CASH_FLOWS = Part("Cash flows ($)", "5", (
    Col("benefit", "Benefit a month of each life ($)", "cents", "It grows every policy year with the inflation rider.",
        "Monthly_benefit*(1+Benefit_growth)^{years}"),
    Col("benefits", "Benefits ($)", "cents", "To each life being paid.", "{paid}*{benefit}"),
    Col("premiums", "Premiums ($)", "cents", "From active lives, in the months they are due and while they are payable. They are waived on claim.",
        "IF(AND(MOD(Months_since_anniversary+{t},Premium_step)=0,{years}<Premium_years),{active}*Annual_premium*Premium_step/12,0)"),
    Col("expenses", "Maintenance expenses ($)", "cents", "For each life in force, on claim or not: Time has the month's expense.",
        "({active}+{on_claim})*{time.expense}"),
    Col("net", "Net cash flow ($)", "cents", "Premiums less commissions, benefits with the expense of settling them, and maintenance expenses.",
        "{premiums}*(1-Commission_rate)-{benefits}*(1+Claim_expense_rate)-{expenses}")))
_HOW_TO = [
    "Policies: type or paste over the policies on file. Set a count to 0 to leave one out. For more policies than there are rows, build the workbook "
    "again (python -m amw.audit).",
    "Mortality, Lapse and Incidence tables: annual rates, and the factors they are multiplied by.",
    "Claim recovery and Claim mortality: the monthly chance that a life on claim recovers, or dies, by claim month. They are separate tables, so "
    "either can be changed alone.",
    "Assumptions: interest, expenses, and a multiple for each assumption to test a sensitivity.",
    "Read the results on Summary, Totals (by month) and By policy; Active lives to Benefits have every policy by month. The Check sheet compares "
    "them with the engine's results for the inputs as written, so after you change an input it shows what the change does.",
    "To follow the calculation, take one policy: its column on Policy terms, then its sheets Rates, Claims and Lives, which have its number. A month "
    "is one row of Lives, worked out from left to right. The formulas of every policy are the same.",
]


def write_ltc_projection(path: Union[str, Path], model_points: pd.DataFrame, basis: Basis, title: str = "Long-term care projection") -> Path:
    """Write the workbook for these policies on a best estimate `basis`, and give back where it is.

    A policy takes about 35 formulas for every month to the last maturity, so a file is for a few policies, not a block."""
    return _Projection(Path(path), policies_in_force(coerce_model_points(model_points)).reset_index(drop=True), basis, title).write()


def _refuse_what_is_not_covered(points: pd.DataFrame, basis: Basis) -> None:
    if (points.get("product", pd.Series("ltc", index=points.index)).astype(str) != "ltc").any():
        raise NotCovered("The workbook projects long-term care policies (product 'ltc') only.")
    if basis.lapse_stress is not None or basis.overlays.get(AssumptionType.RECOVERY, 1.0) != 1.0:
        raise NotCovered(
                         "The workbook has no lapse stress and no multiple on the share of terminations that recover: use the lapse, claim recovery "
                         "and claim mortality multiples.")


class _Projection:
    """Writes the workbook. Its size is `P` policies, `N` months and `D` claim months."""

    def __init__(self, path: Path, points: pd.DataFrame, basis: Basis, title: str) -> None:
        _refuse_what_is_not_covered(points, basis)
        self.points, self.basis = points, basis
        self.engine = ProjectionEngine().project(points, basis, product=LTCProduct()).frame
        self.P, self.N = len(points), int(self.engine["month"].max()) + 1
        self.years = int(months_in_force(points).max() + self.N) // MONTHS_PER_YEAR + 1
        library = basis.provider.library
        self.book = Book(
            path, title,
            "Projects each long-term care policy month by month: active lives, claims, recoveries, premiums, benefits and expenses. It is the "
            "calculation of amw.projection (Steps 0 to 5 of docs/formula-map.md) worked out again in Excel, and the Check sheet shows that the "
            "two agree.",
            _HOW_TO,
            [f"Assumption set: {library.dir.name} ({basis.provider.basis_kind.replace('_', ' ')}). " + str(library.manifest.get("_note", ""))],
            LTC_PROJECTION)

    def write(self) -> Path:
        """The results first, then the inputs, then each policy's calculation, then the check."""
        book, numbers = self.book, range(1, self.P + 1)
        summary = book.sheet("Summary", "result", "Present values, and the projection in two charts.", widths=(44, 18, 18, 18))
        totals = self._totals()
        by_policy = book.sheet("By policy", "result",
                               "Each policy's results over the whole projection: this workbook's, the engine's, and the differences.",
                               widths=[17] * 13)
        together = {f"all_{key}": StepSheet(
            book, sheet, f"{sheet} of every policy by month.", "From the policies' sheets of lives.", "Month", (
                Part("All policies", "", (Col("total", "Total", kind, "All of them.", f"SUM({{policy_1}}:{{policy_{self.P}}})"),)),
                Part("Each policy", "", tuple(Col(f"policy_{k}", f"Policy {k}", kind, "", f"{{lives_{k}.{key}}}", again=k > 1) for k in numbers))),
            self.N, height=20, kind="result") for key, sheet, kind in SERIATIM}
        self.inputs = LtcInputs(book, self.points, self.basis)
        self.D = self._claim_months_tracked()
        terms = self._policy_terms()
        time = self._time()
        lives = {f"lives_{k}": self._a_policy(k, terms, time) for k in numbers}
        for sheet in together.values():
            sheet.write(**lives)
            for k in numbers:
                book.formula(sheet.ws, TOP - 2, 1 + k, f"Policy_id_{k}", book.format("text", align="right", italic=True))
        totals.write(time=time, **together)
        comparisons = [Comparison(f"{label}, by month", largest(totals.whole(f"apart_{key}")), largest(totals.whole(f"their_{key}")))
                       for key, label, *_ in RESULTS]
        comparisons += self._by_policy(by_policy, lives, time)
        self._summary(summary, totals)
        comparisons.append(Comparison("Policies whose terms this workbook does not cover (see Policy terms)",
                                      f'{self.P}-COUNTIF({self.covered.block()},"yes")', "1"))
        book.check(comparisons)
        return book.close()

    def _claim_months_tracked(self) -> int:
        """How many claim months are laid out: as far as any policy's benefits run."""
        p = self.points
        window = p["elimination_period_months"].fillna(0.0) + p["benefit_period_months"].fillna(np.inf)
        begun = p["claim_duration_months"].where(p["status"].astype(str).str.lower() == "claim", 0).fillna(0)
        return int(min(self.inputs.claim_months + 1, np.minimum(window, self.N + begun).max()))

    # -- each policy ----------------------------------------------------------------

    def _policy_terms(self) -> CaseCells:
        """Every policy's terms, and whether this workbook covers them."""
        cells = CaseCells(self.book, "Policy terms", "Every policy's record, and what follows from it once.",
                          "A policy has a column. In the formulas of its own sheets a term's name ends in the policy's number: Months_left_3 is "
                          "policy 3's.",
                          [f"Policy {k}" for k in range(1, self.P + 1)])
        cells.numbers("Policy_row", "Its line of the Policies sheet", "Counted from the first policy.")
        policy_terms(cells, Record(), [self.inputs])
        cells.part("Whether this workbook covers it")
        cells.term("Third_group", "It needs a third group of lives (1 = yes)",
                   f"IF(AND(Restored_after<{FOR_LIFE},OR(Later_elimination<>Elimination,Reclaim_multiple<>1)),1,0)", "integer",
                   "Its pool can be restored, and a later claim has another elimination period or incidence than a first one.")
        cells.term("Has_months", "This workbook has the months it needs (1 = yes)", f"IF(Months_left<={self.N},1,0)", "integer", f"It has {self.N}.")
        cells.term("Claim_months_needed", "Claim months it needs", f"MIN(First_benefits_end,Claim_table_months+1,{self.N}+Open_claim_began)")
        cells.term("Has_claim_months", "This workbook has them (1 = yes)", f"IF(Claim_months_needed<={self.D},1,0)", "integer", f"It has {self.D}.")
        cells.term("Covered", "Covered by this workbook", 'IF(Third_group=1,"no: restored pool",IF(Has_months*Has_claim_months=0,"no: more months '
                   'needed","yes"))', "text", "A policy that stands for none is left out of the results either way.")
        self.covered = Grid(cells.ws.name, cells.row - 1, 3, 1, self.P)
        return cells

    def _time(self) -> StepSheet:
        """What goes by the month alone: its date, the expense of a policy and the discount factor."""
        sheet = StepSheet(self.book, "Time", "What is the same for every policy in a month.", "", "Month", (
            Part("The month", "0", (
                Col("date", "Date", "date", "The first policy's valuation date, and so many months.", "EDATE(INDEX(Policies_valuation_date,1),{t})"),
                Col("years", "Projection years completed", "integer", "Whole years since the valuation date.", "INT({t}/12)"))),
            Part("Expense and discount", "5", (
                Col("expense", "Expense of a policy in force ($)", "cents", "A twelfth of the yearly expense, with inflation from its own dollars.",
                    "Expense_per_policy/12*(1+Expense_inflation)^(Expense_years+{years})"),
                Col("discount", "Discount factor", "factor", "To the valuation date.", "(1+Interest)^(-{t}/12)")))), self.N, width=20)
        sheet.write()
        return sheet

    def _a_policy(self, k: int, terms: CaseCells, time: StepSheet) -> StepSheet:
        """Policy `k`'s sheets. Gives back the last of them, with its lives and cash flows."""
        names = terms.own(k, *OF_A_PROJECTION, *numbered("Weight", self.inputs))

        def said(what: str) -> str:
            """What the `Read me` sheet says of a sheet that every policy has: once, for all of them."""
            return f"{what} Policy 1's; the others have the same sheet with their own number." if k == 1 else ""
        rates = rates_sheet(self.book, f"Rates {k}", f"Policy {k}: its rates in each policy year from issue.", self.inputs, self.years, names,
                            said("Rates in each policy year from issue."))
        _, (lives,) = claims_and_lives(
            self.book, f"Claims {k}", f"Policy {k}: how one claim that begins runs off, by claim month.", self.inputs, names, self.D,
            [Projection(f"Lives {k}", f"Policy {k}: its lives and cash flows, month by month.", self.N, names)], rates,
            (*on_claim_parts(self.D), CASH_FLOWS), (said("How one claim that begins runs off, by claim month."),
                                                    said("Lives and cash flows, month by month.")), time=time)
        return lives

    # -- results and the engine's --------------------------------------------------------

    def _totals(self) -> StepSheet:
        """All policies together by month: this workbook's results, the engine's, and the differences."""
        theirs = self.engine.groupby("month")[[column for _, _, column, *_ in RESULTS]].sum()
        sheet = StepSheet(
            self.book, "Totals", "All policies together, by month: this workbook's results, the engine's, and the differences.", "", "Month", (
                Part("This workbook ($, lives)", "5", (
                    Col("date", "Date", "date", "From Time.", "{time.date}"),
                    *(Col(key, label, kind, words, formula) for key, label, _, kind, words, formula in RESULTS),
                    Col("discount", "Discount factor", "factor", "From Time.", "{time.discount}"),
                    Col("value", "Present value of net", "cents", "Discounted to the valuation date.", "{net}*{discount}"))),
                Part("The engine", "", tuple(Col(f"their_{key}", label, kind, "", "") for key, label, _, kind, *_ in RESULTS)),
                Part("Difference", "", tuple(Col(f"apart_{key}", label, "tiny", "", f"{{{key}}}-{{their_{key}}}", again=k > 0)
                                             for k, (key, label, *_) in enumerate(RESULTS)))), self.N, height=30, kind="result")
        for key, _, column, kind, *_ in RESULTS:
            for t, figure in enumerate(theirs[column]):
                sheet.ws.write_number(TOP + t, sheet.grids[f"their_{key}"].left, float(figure), self.book.format(kind, "engine"))
        return sheet

    def _by_policy(self, ws: Any, lives: Any, time: StepSheet) -> List[Comparison]:
        book, labels = self.book, [label for label, *_ in BY_POLICY] + ["Present value of net"]
        ours, theirs, apart = (Grid("By policy", TOP, start, self.P, 4) for start in (1, 5, 9))
        for grid, what in ((ours, "This workbook ($)"), (theirs, "The engine ($)"), (apart, "Difference")):
            ws.write_string(TOP - 2, grid.left, what, book.format(bold=True))
        book.headings(ws, TOP - 1, ["Policy", *labels * 3], figures=1)
        engine, net = self.engine, CashFlow.NET_CASH_FLOW.value
        value = engine[net] * (1.0 + self.basis.discount.annual_rate) ** (-engine["month"] / 12.0)
        figures = engine.assign(value=value).groupby("model_point_id", sort=False)[[*[column for _, column, _ in BY_POLICY], "value"]].sum()
        for i, name in enumerate(self.points["model_point_id"].astype(str)):
            own = lives[f"lives_{i + 1}"]
            book.formula(ws, TOP + i, 0, f"Policy_id_{i + 1}")
            for j, (_, _, key) in enumerate(BY_POLICY):
                book.formula(ws, TOP + i, 1 + j, f"SUM({own.whole(key)})", book.format("cents"))
            book.formula(ws, TOP + i, 4, f"SUMPRODUCT({own.whole('net')}*{time.whole('discount')})", book.format("cents"))
            for j, figure in enumerate(figures.loc[name]):
                ws.write_number(TOP + i, theirs.left + j, float(figure), book.format("cents", "engine"))
                book.formula(ws, TOP + i, apart.left + j, f"{ours.at(i, j)}-{theirs.at(i, j)}", book.format("tiny"))
        ws.freeze_panes(TOP, 1)
        return [Comparison(f"{label}, by policy", largest(apart.down(j)), largest(theirs.down(j))) for j, label in enumerate(labels)]

    def _summary(self, ws: Any, totals: StepSheet) -> None:
        book, dates = self.book, totals.whole("date")
        ws.write_string(3, 0, "Do the results tie to the engine?", book.format(bold=True))
        book.formula(ws, 3, 1, "Check!E4", book.format(bold=True, align="right"))
        book.headings(ws, 5, ["All policies ($)", "Present value", "Undiscounted", "In the first 12 months"], figures=1)
        for row, (key, label, *_) in enumerate(RESULTS[2:], start=6):
            ws.write_string(row, 0, label)
            for j, formula in enumerate((f"SUMPRODUCT({totals.whole(key)}*{totals.whole('discount')})", f"SUM({totals.whole(key)})",
                                         f"SUM({totals.grids[key].down(0, 0, min(11, self.N - 1))})")):
                book.formula(ws, row, 1 + j, formula, book.format("dollars"))
        book.lines(ws, "A15", "Premiums and benefits by month ($)", dates, [(label, totals.whole(key)) for key, label, *_ in RESULTS[2:4]], "#,##0")
        book.lines(ws, "A34", "Active lives, and lives on claim", dates, [(label, totals.whole(key)) for key, label, *_ in RESULTS[:2]], "#,##0.0")


__all__ = ["write_ltc_projection"]
