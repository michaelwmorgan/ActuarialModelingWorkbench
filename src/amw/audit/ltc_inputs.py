"""
amw.audit.ltc_inputs
====================
**The input sheets of the long-term care workbooks: policies, assumptions and rate tables.**

Inputs : policies in the model point layout, and a `Basis` whose assumption set has the tables.
Calc   : none. Tables are written out as the set has them. A set that gives claims as a continuance table and a recovery share has the two
         monthly rates they come to written out instead, so that recovery and death can always be changed apart.
Outputs: the sheets `Policies`, `Assumptions`, the mortality, lapse and incidence tables, `Claim kinds`, `Claim recovery` and `Claim
         mortality`; and `LtcInputs`, which says what the tables are by. Every table, list of labels and assumption has a name, by which
         formulas read it. A workbook with a second basis has a second set of the sheets, with its name before theirs.

Upstream  : `amw.assumptions`, through the basis; `table_sheets` and `policy_sheets`, which lay tables and policies out.
Downstream: `ltc_lives`, whose steps read these sheets, for the workbooks `ltc` and `ltc_reserve`.
Back-trace: `docs/formula-map.md` Steps 0 to 3a; `docs/guide.md`.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_rowcol_to_cell

from amw.core import CLAIM_DURATION, DISABLED_AGE, AssumptionType, Basis, RateTable, band_containing

from .policy_sheets import policies_sheet
from .sheets import Book, Grid, NotCovered, as_name
from .step_sheets import TOP, NamedCells
from .table_sheets import CALLED, Labels, SheetTable, class_axes, components, joined, lay_out, longest_axis

#: The model point columns the workbook reads, and what kind of figure each is.
POLICY_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("model_point_id", "text"), ("issue_date", "date"), ("valuation_date", "date"), ("duration_months", "integer"), ("issue_age", "integer"),
    ("gender", "text"), ("underwriting_class", "text"), ("count", "number"), ("premium_mode", "integer"), ("annual_premium", "cents"),
    ("premium_paying_years", "integer"), ("benefit_monthly", "cents"), ("elimination_period_months", "integer"), ("benefit_period_months", "integer"),
    ("inflation_rider", "percent"), ("status", "text"), ("claim_duration_months", "integer"), ("elimination_once_per_lifetime", "integer"),
    ("benefit_restoration_months", "integer"), ("maturity_age", "integer"),
)
#: The rates by age and policy year: the start of the names of their sheets and cells.
DECREMENTS = {AssumptionType.MORTALITY: "Mortality", AssumptionType.LAPSE: "Lapse", AssumptionType.INCIDENCE: "Incidence"}


class LtcInputs:
    """Writes the input sheets for `points` on `basis`, and holds what is on them.

    `policy` has the cells of each model point column, `tables` the rates and factors of each decrement, `lists` the labels that the claim
    tables are by, and `classes` the policy columns that any table is by. `bands` is the number of age bands of the claim tables, and
    `claim_months` the number of claim months they have rates for.

    A statutory basis laid out `beside` the run's shares its `Policies` sheet, has claim costs, and has `of` before the names of its sheets and
    cells. `cash_flows` is `False` for a workbook of lives and reserves only, which has no expenses. `more` names further model point columns to
    lay out, and `methods` are the reserve methods that a policy whose file names none can be valued by."""

    def __init__(self, book: Book, points: pd.DataFrame, basis: Basis, of: str = "", beside: Optional["LtcInputs"] = None,
                 cash_flows: bool = True, more: Sequence[str] = (), methods: Sequence[str] = ()) -> None:
        self.book, self.points, self.basis, self.of, self.more, self.methods = book, points, basis, of, more, methods
        self.library, self.kind = basis.provider.library, basis.provider.basis_kind
        self.claims = basis.provider.claim_tables()
        self._from_ages = np.asarray(self.claims.continuance.axes.get(DISABLED_AGE, [0]))
        self.bands = len(self._from_ages)
        self.claim_months = len(self.claims.continuance.axes[CLAIM_DURATION]) - 1                    # months with a rate
        self.claim_axes = [name for name in self.claims.continuance.axes if name not in (CLAIM_DURATION, DISABLED_AGE)]
        self._cost_table = self._table_of_claim_costs() if beside is not None else None
        self.policy = self._policies() if beside is None else beside.policy
        self._assumptions(cash_flows)
        self.tables: Dict[AssumptionType, List[SheetTable]] = {a: self._rate_tables(a) for a in DECREMENTS}
        self.lists, self.cost_lists = self._claim_kinds()
        self._claim_rates()
        self.costs = self._claim_costs(self._cost_table) if self._cost_table is not None else None
        read = [t for a in DECREMENTS for tables in self._components(a) for t in tables]
        self.classes = [axis for axis in dict.fromkeys([*class_axes(read), *self.claim_axes, *self.cost_lists]) if axis in self.policy]

    def named(self, name: str) -> str:
        """The name of one of this basis's cells."""
        return f"{self.of}_{name[0].lower()}{name[1:]}" if self.of else name

    def _sheet(self, name: str) -> str:
        """The name of one of this basis's sheets."""
        return f"{self.of} {name[0].lower()}{name[1:]}" if self.of else name

    # -- policies and assumptions --------------------------------------------

    def _policies(self) -> Dict[str, Grid]:
        columns = [*POLICY_COLUMNS, *((name, "text") for name in self.more if name in self.points)]
        by = [axis for a in DECREMENTS for t in self._components(a)[1] for axis in t.axes]
        columns += [(name, "text") for name in dict.fromkeys(by) if name in self.points and name not in dict(columns)]
        out = policies_sheet(self.book, self.points, columns,
                             "A blank benefit period is for life; a blank premium paying period is to the end; a blank restoration period is never.",
                             {"status": ["active", "claim"]})
        return out

    def _assumptions(self, cash_flows: bool) -> None:
        basis, expense, multiple, A = self.basis, self.basis.policy_expense, self.basis.overlays, AssumptionType
        cells = NamedCells(self.book, self._sheet("Assumptions"), "input",
                           f"Interest, {'expenses ' if cash_flows else ''}and a multiple for each assumption.",
                           headings=("Assumption", "Value", "Name", "What it does"))

        def given(name: str, label: str, value: float, kind: str, does: str) -> None:
            cells.given(self.named(name), label, float(value), kind, does)

        def a_multiple(name: str, label: str, a: AssumptionType, does: str) -> None:
            given(name, label, multiple.get(a, 1.0), "number", does)
        cells.part("Interest")
        given("Interest", "Interest rate for present values", basis.discount.annual_rate, "percent",
              "A flow in month t is worth (1 + interest)^(-t/12) today.")
        cells.part("Active lives", "1")
        a_multiple("Mortality_multiple", "Multiple of active life mortality", A.MORTALITY, "Times each monthly rate.")
        given("Improvement", "Faster improvement in active life mortality, a year", basis.mortality_improvement, "percent",
              "Rates in month t are times (1 - it)^(t/12).")
        a_multiple("Lapse_multiple", "Multiple of lapse", A.LAPSE, "Times each monthly rate.")
        a_multiple("Incidence_multiple", "Multiple of claim incidence", A.INCIDENCE, "Times each monthly rate.")
        a_multiple("Reclaim_multiple", "Multiple of incidence for lives who have had benefits before", A.RECLAIM,
                   "On top of the multiple of incidence.")
        last_age = basis.provider.last_table_age(A.MORTALITY)
        given("Last_age", "Last age of the mortality table", 999.0 if last_age is None else last_age, "integer",
              "Coverage ends the year after it, unless the policy has a maturity age.")
        cells.part("Claims", "3a")
        a_multiple("Recovery_multiple", "Multiple of claim recovery", A.CLAIM_RECOVERY, "Times each monthly claim recovery rate.")
        a_multiple("Claim_mortality_multiple", "Multiple of claim mortality", A.CLAIM_MORTALITY, "Times each monthly claim mortality rate.")
        if self.methods:
            cells.part("The reserve", "6b")
            cells.given("Usual_method", "Reserve method", basis.valuation_method.value, "text", "For a policy whose file does not name its own.",
                        self.methods)
        if not cash_flows:
            return
        a_multiple("Payment_multiple", "Multiple of payments and lives on claim", A.CONTINUANCE,
                   "Scales what claims pay without changing who recovers.")
        cells.part("Expenses", "5")
        valued = pd.to_datetime(self.points["valuation_date"], errors="coerce").dt.year
        before = 0 if expense is None or expense.base_year is None else int(valued.iloc[0]) - expense.base_year
        for name, label, value, kind, does in (
                ("Expense_per_policy", "Expense a policy, a year ($)", "per_policy", "cents", "For each policy in force, on claim or not."),
                ("Expense_inflation", "Inflation of the expense a policy", "inflation", "percent", "Each projection year."),
                ("Commission_rate", "Renewal commissions and premium taxes", "share_of_premium", "percent", "Share of premium."),
                ("Claim_expense_rate", "Expense of settling claims", "share_of_claims", "percent", "Share of benefits paid.")):
            given(name, label, 0.0 if expense is None else getattr(expense, value), kind, does)
        given("Expense_years", "Years from the expense's own dollars to the valuation date", before, "integer",
              "0 when it is in dollars of the valuation date.")

    # -- rates by age and policy year ------------------------------------------

    def _components(self, a: AssumptionType) -> Tuple[List[RateTable], List[RateTable]]:
        """An assumption's tables of rates and the factors that apply to these policies."""
        parts, factors = components(self.library, self.kind, a, self.points.columns)
        if not all(isinstance(t, RateTable) for t in parts):
            raise NotCovered(f"{a.value}: the workbook lays out tables of rates, not {type(parts[0]).__name__}.")
        return parts, factors

    def _rate_tables(self, a: AssumptionType) -> List[SheetTable]:
        base, factors = self._components(a)
        return lay_out(self.book, self._sheet(f"{DECREMENTS[a]} table"),
                       f"Annual {a.value} rates, then the factors they are multiplied by. No product goes above 100%.", base, factors)

    # -- claim tables, by kind of claim ------------------------------------------------

    def _table_of_claim_costs(self) -> RateTable:
        """The table of claim costs that a statutory reserve on active lives is worked out with (Step 6c)."""
        base, _ = self._components(AssumptionType.CLAIM_COST)
        if len(base) > 1:
            raise NotCovered("The workbook lays out one table of claim costs, not several multiplied together.")
        return base[0]

    def _claim_kinds(self) -> Tuple[Dict[str, Labels], Dict[str, Labels]]:
        """The labels the claim recovery and claim mortality tables are by, then those of the claim costs. Their headings read them, so a label is
        changed in one place."""
        name = self._sheet("Claim kinds")
        ws = self.book.sheet(name, "input", "What the claim tables are by. Their column headings follow these labels.",
                             "A policy takes the age band it is disabled in, and the elimination and benefit period nearest to its own (the lower of "
                             "a tie). A benefit period of 9999 is for life.", (44, 36, *[12] * 12))
        costs = {} if self._cost_table is None else {a: v for a, v in self._cost_table.axes.items() if a != longest_axis(self._cost_table)}
        rates = {DISABLED_AGE: self._from_ages, **{a: self.claims.continuance.axes[a] for a in self.claim_axes}}
        out: List[Dict[str, Labels]] = []
        row = TOP - 1
        for title, start, axes in (("Claim recovery and claim mortality", "Claim", rates), ("Claim costs", "Cost", costs)):
            lists: Dict[str, Labels] = {}
            if axes:
                ws.write_string(row - 1, 0, title, self.book.format(bold=True))
                ws.write_string(row - 1, 1, "Name", self.book.format(bold=True))
            for axis, labels in axes.items():
                months = axis.endswith("_months")
                called = self.named("Age_bands" if axis == DISABLED_AGE else f"{start}_{CALLED.get(axis, axis)}")
                cells = Grid(name, row, 2, 1, len(labels))
                ws.write_string(row, 0, _in_words(axis))
                ws.write_string(row, 1, called)
                self.book.values(ws, cells, labels.tolist(), "integer" if months or axis == DISABLED_AGE else "text")
                self.book.name(called, cells.block())
                if months and len(labels) > 1:
                    row += 1
                    ws.write_string(row, 0, "    half way to the next one")
                    ws.write_string(row, 1, f"{called}_halfway")
                    for j in range(len(labels) - 1):
                        self.book.formula(ws, row, 2 + j, f"({cells.at(0, j)}+{cells.at(0, j + 1)})/2", self.book.format("number"))
                    self.book.name(f"{called}_halfway", Grid(name, row, 2, 1, len(labels) - 1).block())
                lists[axis] = Labels(called, cells, months)
                row += 2
            out.append(lists)
            row += 1
        ws.write_string(row, 0, "claim months the claim tables have rates for")
        ws.write_string(row, 1, self.named("Claim_table_months"))
        self.book.formula(ws, row, 2, f"MAX({as_name(self._sheet('Claim recovery'))}_months)+1", self.book.format("integer"))
        self.book.name(self.named("Claim_table_months"), Grid(name, row, 2).at(fix="rc"))
        self.book.takes(name, name, Grid(name, TOP - 1, 2, row - TOP, max(len(labels) for labels in (*rates.values(), *costs.values()))))
        return out[0], out[1]

    def _by_kind(self, sheet: str, holds: str, down: str, rows: Sequence, lists: Dict[str, Labels], axes: Mapping[str, np.ndarray],
                 rates: Callable[[Sequence[Mapping]], np.ndarray], own: str = "input") -> SheetTable:
        """A table with a column for each kind: every combination of the labels in `lists`, the last moving fastest. Its cells have the sheet's
        name."""
        names, ws = list(lists), self.book.sheet(sheet, "input", holds)
        picks = np.stack([axis.ravel() for axis in np.meshgrid(*[np.arange(len(axes[n])) for n in names], indexing="ij")], axis=1)
        kinds = [{axis: axes[axis].tolist()[k] for axis, k in zip(names, pick)} for pick in picks]
        ws.set_column(0, 0, 26)
        ws.set_column(1, len(kinds), 11)
        for i, axis in enumerate(names):
            ws.write_string(TOP - 2 + i, 0, _in_words(axis), self.book.format(bold=True))
            for j, pick in enumerate(picks):
                self.book.formula(ws, TOP - 2 + i, 1 + j, lists[axis].cells.at(0, int(pick[i]), "rc"), self.book.format(align="right"))
        key_row = TOP - 2 + len(names)
        ws.write_string(key_row, 0, "Kind", self.book.format(bold=True))
        for j in range(len(kinds)):
            self.book.formula(ws, key_row, 1 + j, joined([xl_rowcol_to_cell(TOP - 2 + i, 1 + j) for i in range(len(names))]))
        self.book.headings(ws, key_row + 1, [_in_words(down).capitalize(), *["rate"] * len(kinds)])
        labels, cells = Grid(sheet, key_row + 2, 0, len(rows)), Grid(sheet, key_row + 2, 1, len(rows), len(kinds))
        self.book.values(ws, labels, list(rows), "integer", own)
        self.book.values(ws, cells, rates(kinds), "rate")
        ws.freeze_panes(key_row + 2, 1)
        heads = Grid(sheet, key_row, 1, 1, len(kinds))
        last: Dict[str, str] = {}
        out = SheetTable(cells, labels, down, heads, tuple(names), last=last, text_labels=True, name=as_name(sheet))
        last[down] = f"MAX({out.rows})"
        for called, block in ((out.name, cells), (out.rows, labels), (out.columns, heads)):
            self.book.name(called, block.block())
        self.book.takes(sheet, sheet, cells)
        return out

    def _claim_costs(self, table: RateTable) -> SheetTable:
        """The table of claim costs, by attained age down and every other thing it is by across."""
        down = longest_axis(table)
        return self._by_kind(self._sheet("Claim cost"),
                             "The expected cost of claims a month for each active life, per $1 of monthly benefit, for each kind of policy (Claim "
                             "kinds).", down, table.axes[down].tolist(), self.cost_lists, table.axes,
                             lambda kinds: np.stack([table.lookup(**{down: table.axes[down], **kind}) for kind in kinds], axis=1))

    def _claim_rates(self) -> None:
        """The two claim tables, with a column for each kind of claim, the same ones on both."""
        axes = {DISABLED_AGE: self._from_ages, **{a: self.claims.continuance.axes[a] for a in self.claim_axes}}
        for name, what in (("recovery", "recovers"), ("mortality", "dies")):
            self._by_kind(self._sheet(f"Claim {name}"),
                          f"The monthly chance that a life on claim {what} in each claim month, for each kind of claim (Claim kinds).",
                          CLAIM_DURATION, range(self.claim_months), self.lists, axes,
                          lambda kinds, what=what: self._rates_by_kind(kinds)[what], "calc")

    def _rates_by_kind(self, kinds: Sequence[Mapping]) -> Dict[str, np.ndarray]:
        """Monthly recovery and death rates, `(claim months x kinds)`: the set's own two tables, or what its continuance table and
        recovery share come to (a claim that ends in the month recovers with that share, and otherwise dies)."""
        months = np.arange(self.claim_months)

        def read(table: RateTable, kind: Mapping, at: np.ndarray = months) -> np.ndarray:
            named = {axis: kind[axis] for axis in table.axes if axis != CLAIM_DURATION}
            if DISABLED_AGE in named:
                own = table.axes[DISABLED_AGE]
                named[DISABLED_AGE] = own[int(band_containing(own, np.array([named[DISABLED_AGE]]))[0])]
            return table.lookup(**named, **{CLAIM_DURATION: at})
        if {"claim_recovery", "claim_mortality"} <= set(self.library.assumptions(self.kind)):
            own = {what: self.library.table(self.kind, name) for what, name in (("recovers", "claim_recovery"), ("dies", "claim_mortality"))}
            return {what: np.stack([read(table, kind) for kind in kinds], axis=1) for what, table in own.items()}
        still_open = np.stack([read(self.claims.continuance, kind, np.arange(self.claim_months + 1)) for kind in kinds], axis=1)
        ends = 1.0 - np.divide(still_open[1:], still_open[:-1], out=np.zeros(still_open[1:].shape), where=still_open[:-1] > 0.0)
        share = np.zeros(ends.shape)
        if self.claims.recovery_share is not None:
            share = np.stack([read(self.claims.recovery_share, kind) for kind in kinds], axis=1)
        return {"recovers": ends * share, "dies": ends * (1.0 - share)}


def _in_words(axis: str) -> str:
    return {DISABLED_AGE: "disabled from age", CLAIM_DURATION: "claim month"}.get(axis, axis.replace("_", " "))


__all__ = ["DECREMENTS", "LtcInputs", "POLICY_COLUMNS"]
