"""
amw.audit.policy_sheets
=======================
**What the workbooks of policies share: the policy file, the policy that is chosen, its terms by name, and the comparison with the engine.**

Inputs : policies in the model point layout; the engine's results for them, by month.
Calc   : none of its own. It writes the formulas for what the policy file's columns come to in every one of these workbooks: the chosen policy's
         figure in a column, and its months in force.
Outputs: - `policies_sheet`: the policies, a row for each;
         - `Chosen`: the same for the policy that an actuary picks on the first sheet, with the cells that a month and a scenario are picked in;
         - `Record`: how the other sheets refer to a policy's line of the file, and the lines for its months in force;
         - `engine_sheet`, `by_month_sheet` and `result_lines`: the engine's results, and this workbook's beside them.

Upstream  : `sheets`, `step_sheets`, `table_sheets`.
Downstream: `ltc_inputs`, `ltc_lives`, `ltc`, `ltc_reserve`, `whole_life_reserve`, `annuity_reserve`, `pension_reserve`.
Back-trace: `docs/formula-map.md` Step 0; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_rowcol_to_cell

from .sheets import Book, Comparison, Grid, Listed, as_name, largest, tidy
from .step_sheets import NamedCells
from .table_sheets import NO_LIMIT, TOP


# -- the policy file ------------------------------------------------------------------------------------------------------------------------

def policies_sheet(book: Book, points: pd.DataFrame, columns: Sequence[Tuple[str, str]], note: str,
                   choices: Optional[Mapping[str, Sequence[str]]] = None) -> Dict[str, Grid]:
    """The policies as their file has them. `columns` are the ones the workbook reads, each with the kind of figure it is; one the file does not
    have is left blank, to be filled in. `choices`: what a column's cells can be picked from."""
    ws = book.sheet("Policies", "input", "The policies, in the platform's model point layout (docs/data-dictionary.md).", note,
                    [max(12, len(name) + 2) for name, _ in columns])
    book.headings(ws, TOP - 1, [name for name, _ in columns])
    out = {}
    for j, (name, kind) in enumerate(columns):
        out[name] = Grid("Policies", TOP, j, len(points))
        book.name(f"Policies_{as_name(name)}", out[name].block())
        book.takes(f"Policies.{name}", f"Policies: {name}", out[name])
        values = points[name] if name in points else pd.Series(np.nan, index=points.index)
        if kind == "date":
            values = pd.to_datetime(values, errors="coerce")
        book.values(ws, out[name], [None if pd.isna(v) else v for v in values], kind)
    for name, of in (choices or {}).items():
        column = out[name].left
        ws.data_validation(TOP, column, TOP + len(points) - 1, column, {"validate": "list", "source": list(of)})
    ws.freeze_panes(TOP, 1)
    return out


def months_between(start: str, end: str) -> str:
    """The formula for the months from the month of one date to the month of another (Step 0)."""
    return f"12*(YEAR({end})-YEAR({start}))+MONTH({end})-MONTH({start})"


def day_completed(start: str, end: str) -> str:
    """The formula for the day of the month of `end` on which a month since `start` is complete (Step 0): the same day of the month, or the month's
    last when it is shorter."""
    return f"MIN(DAY({start}),DAY(EOMONTH({end},0)))"


class Record:
    """How formulas read a policy's line of the `Policies` sheet: the one whose number is in the cell named `Policy_row`."""

    def of(self, column: str) -> str:
        """The policy's figure in a column of its file."""
        return f"INDEX(Policies_{column},Policy_row)"

    def filled(self, column: str, blank: str) -> str:
        """The same, or `blank` where the file has none."""
        return f'IF({self.of(column)}="",{blank},{self.of(column)})'

    def record(self, cells: Any, column: str, name: str, label: str, kind: str, blank: Optional[str] = None, means: str = "") -> None:
        """A line of `cells` with the policy's figure in a column of its file: with `blank` where the file has none, which `means` something in
        words."""
        cells.term(name, label, self.of(column) if blank is None else self.filled(column, blank), kind,
                   f"Policies sheet, column {column}." + (f" Blank: {means or blank}." if blank is not None else ""))

    def time_in_force(self, cells: Any, issue_year: str = "") -> None:
        """The lines for the policy's dates and its whole months in force at the valuation date (Step 0), and its year of issue, for which
        `issue_year` says what it sets."""
        self.record(cells, "issue_date", "Issue_date", "Issue date", "date", '""', "not known")
        self.record(cells, "valuation_date", "Valuation_date", "Valuation date", "date", '""', "not known")
        self.record(cells, "duration_months", "Duration_months", "Months in force, for a policy without both dates", "integer", "0")
        cells.term("Has_dates", "Both dates are known (1 = yes)", "IF(AND(ISNUMBER(Issue_date),ISNUMBER(Valuation_date)),1,0)")
        cells.term("Months_between", "Months from the month of issue to the month of valuation",
                   f"IF(Has_dates=1,{months_between('Issue_date', 'Valuation_date')},0)")
        cells.term("Day_completed", "Day of the month that a month in force is complete on",
                   f"IF(Has_dates=1,{day_completed('Issue_date', 'Valuation_date')},0)", "integer",
                   "The issue day, or the last day of the month of valuation when that month is shorter.")
        cells.term("Last_not_complete", "The last month is not complete (1 = yes)", "IF(Has_dates=1,IF(Day_completed>DAY(Valuation_date),1,0),0)",
                   "integer", "The valuation date is before that day.")
        cells.term("Months_in_force", "Months in force at the valuation date",
                   "IF(Has_dates=1,MAX(0,Months_between-Last_not_complete),Duration_months)",
                   "integer", "Whole months. A policy without both dates has the months its file gives.")
        if issue_year:
            cells.term("Valuation_month", "Number of the month of valuation", "12*YEAR(Valuation_date)+MONTH(Valuation_date)-1", "integer",
                       "Months are numbered 12 x year + month - 1.")
            cells.term("Issue_month", "Number of the month of issue",
                       "IF(ISNUMBER(Issue_date),12*YEAR(Issue_date)+MONTH(Issue_date)-1,Valuation_month-Duration_months)", "integer",
                       "Without an issue date, the months in force before the valuation date.")
            cells.term("Issue_year", "Year of issue", "INT(Issue_month/12)", "integer", issue_year)

    def date(self, month: str) -> str:
        """The date so many months after the valuation date."""
        return f"EDATE({self.of('valuation_date')},{month})"


class Chosen(Record):
    """The policy and the month chosen on a workbook's first sheet, in the cells named `Chosen_policy` and `Chosen_month`, and the economic
    scenario in `Chosen_scenario` when there are any. `Policy_row` is where the policy is on every sheet with a row for each, and
    `Scenario_number` which scenario it is. The sheet is free from the row `after` on."""

    def __init__(self, book: Book, ws: Any, policies: Mapping[str, Grid], points: pd.DataFrame, months: int, month: int,
                 scenarios: Optional[Grid] = None, scenario: str = "", called: str = "Policy", terms: int = 0) -> None:
        """`scenarios` is where the scenarios' names are listed, `scenario` the one it opens on, `called` what a policy is called, and `terms` how
        many terms the market rates of each scenario are at."""
        names, row = policies["model_point_id"], 4
        book.choice(ws, row, called, str(points["model_point_id"].iloc[0]), "text", "Chosen_policy", "=" + names.block())
        if scenarios is not None:
            row += 1
            book.choice(ws, row, "Economic scenario", scenario, "text", "Chosen_scenario", "=" + scenarios.block())
        row += 1
        book.choice(ws, row, f"Months after the valuation date (0 to {months - 1})", month, "integer", "Chosen_month")
        ws.data_validation(row, 1, row, 1, {"validate": "integer", "criteria": "between", "minimum": 0, "maximum": months - 1})
        ws.write_string(row + 1, 0, "Which is", book.format(bold=True))
        book.formula(ws, row + 1, 1, self.date("Chosen_month"), book.format("date", bold=True))
        found = [("Policy_row", f"Row of the {called.lower()} on the sheets with a row for each", f"MATCH(Chosen_policy,{names.block()},0)")]
        if scenarios is not None:
            found.append(("Scenario_number", "Number of the scenario", f"MATCH(Chosen_scenario,{scenarios.block()},0)"))
            found += [("Market_columns_before", "Columns of Market rates before that scenario's", f"(Scenario_number-1)*{terms}"),
                      ("Engine_column", f"Column of the engine's results for that scenario and {called.lower()}",
                       f"(Scenario_number-1)*{len(points)}+Policy_row")]
        for k, (name, label, formula) in enumerate(found):
            cell = Grid(ws.name, row + 2 + k, 1)
            ws.write_string(cell.top, 0, label)
            book.formula(ws, cell.top, 1, formula, book.format("integer"))
            book.name(name, cell.at(fix="rc"))
            book.lists(Listed(label, "", cell, tidy(formula), name=name))
        self.after = row + 3 + len(found)


# -- sheets of named cells, and of steps -----------------------------------------------------------------------------------------------------

def maturity_terms(cells: NamedCells, chosen: Chosen, run_ends: str, law_ends: str) -> None:
    """The lines for how many policy years it lasts (Step 2): on the run's mortality table and on the reserve's, whose last ages are given."""
    chosen.record(cells, "maturity_age", "Maturity_age", "Maturity age", "integer", '"none"', "a year past the last age of the mortality table")
    for name, called, what, ends, least in (("Run_maturity_years", "Run_last_age", "the run", run_ends, 0),
                                            ("Maturity_years", "Statutory_last_age", "the reserve", law_ends, 1)):
        cells.term(called, f"Last age of the mortality table: {what}", ends)
        cells.term(name, f"Policy years until it matures: {what}",
                   f"MAX({least},ROUNDUP(IF(ISNUMBER(Maturity_age),Maturity_age,{called}+1)-Issue_age,0))", "integer",
                   "From issue to its maturity age.")


def own_or_table(column: str, in_table: bool, otherwise: str) -> str:
    """The formula for an interest rate (Step 1d): the policy's own, named `Own_<column>`; else the one for its year of issue, `Table_<column>`, when
    there is a table; else `otherwise`."""
    then = f"IF(ISNUMBER(Table_{column}),Table_{column},{otherwise})" if in_table else otherwise
    return f"IF(ISNUMBER(Own_{column}),Own_{column},{then})"


def premium_terms(cells: NamedCells, chosen: Chosen) -> None:
    """The lines for the premium charged each year, how often it is paid and for how long (Step 5b)."""
    chosen.record(cells, "annual_premium", "Annual_premium", "Premium charged a year ($)", "cents", "0")
    chosen.record(cells, "premium_mode", "Premiums_a_year", "Premiums paid each year", "integer", "12")
    chosen.record(cells, "premium_paying_years", "Paying_term", "Years premiums are payable, as it was issued", "integer", str(NO_LIMIT),
                  f"{NO_LIMIT}, for as long as the policy lasts")
    chosen.record(cells, "status", "Status", "Status", "text", '"active"', "active")
    cells.term("Premium_step", "Months between premiums", "12/Premiums_a_year")
    cells.term("Premium_years", "Years premiums are payable",
               'IF(LOWER(TRIM(Status))="paid_up",MIN(Paying_term,INT(Months_in_force/12)),Paying_term)', "integer",
               "A paid-up policy has paid for the years so far, and pays no more.")


# -- the comparison with the engine ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Measure:
    """Something the engine has for every policy and month: its key here, what it is, the engine's column and the kind of figure. `own` is where
    this workbook has it for the chosen policy; without one, the engine's alone is shown."""

    key: str
    what: str
    column: str
    kind: str = "cents"
    own: Optional[Grid] = None


def engine_sheet(book: Book, measures: Sequence[Measure], points: pd.DataFrame, frames: Mapping[str, pd.DataFrame], months: int) -> Dict[str, Grid]:
    """The engine's results for every policy in every month, so that any of them can be compared. `frames` has them by scenario (one, named
    anything, when there is no choice of scenario); a measure's columns run through the policies of the first scenario, then of the next."""
    ids, P = points["model_point_id"], len(points) * len(frames)
    ws = book.sheet("Engine", "check", "The engine's results for every policy in every month, for comparison only.",
                    widths=(8, *[14] * (len(measures) * P)))
    out: Dict[str, Grid] = {}
    several = len(frames) > 1
    if several:
        ws.write_string(2, 0, "The policies of the first scenario, then those of the next, for each result.", book.format(italic=True))
    for k, measure in enumerate(measures):
        grid = out[measure.key] = Grid("Engine", TOP, 1 + k * P, months, P)
        ws.write_string(TOP - 2, grid.left, measure.what, book.format(bold=True))
        book.headings(ws, TOP - 1, [*(["Month"] if k == 0 else []), *[policy for _ in frames for policy in ids.astype(str)]],
                      0 if k == 0 else grid.left)
        # nothing is held once a policy has ended
        figures = [frame.pivot(index="month", columns="model_point_id", values=measure.column)[ids].reindex(range(months), fill_value=0.0)
                   for frame in frames.values()]
        book.values(ws, grid, np.concatenate([f.to_numpy() for f in figures], axis=1), measure.kind, "engine")
    for t in range(months):
        ws.write_number(TOP + t, 0, t, book.format("integer"))
    ws.freeze_panes(TOP, 1)
    return out


@dataclass(frozen=True)
class Compared:
    """A measure's columns on the `By month` sheet."""

    engine: Grid
    own: Optional[Grid] = None
    difference: Optional[Grid] = None


def by_month_sheet(book: Book, ws: Any, measures: Sequence[Measure], engine: Mapping[str, Grid], chosen: Chosen, months: int,
                   which: str = "Policy_row") -> Dict[str, Compared]:
    """Each measure for the chosen policy month by month: this workbook's, the engine's and the difference. `which` is the formula for the
    policy's column among the engine's."""
    heads: List[str] = []
    out: Dict[str, Compared] = {}
    for measure in measures:
        left = 2 + len(heads)
        ws.write_string(TOP - 2, left, measure.what, book.format(bold=True))
        columns = ["This workbook", "The engine", "Difference"] if measure.own is not None else ["The engine"]
        cells = [Grid(ws.name, TOP, left + j, months) for j in range(len(columns))]
        out[measure.key] = Compared(cells[1], cells[0], cells[2]) if measure.own is not None else Compared(cells[0])
        heads += columns
    book.headings(ws, TOP - 1, ["Month", "Date", *heads])
    for t in range(months):
        row, at = TOP + t, xl_rowcol_to_cell(TOP + t, 0, False, True)
        ws.write_number(row, 0, t, book.format("integer"))
        book.formula(ws, row, 1, chosen.date(at), book.format("date"))
        for measure in measures:
            to = out[measure.key]
            if measure.own is not None:
                book.formula(ws, row, to.own.left, measure.own.at(t), book.format(measure.kind))
            book.formula(ws, row, to.engine.left, f"INDEX({engine[measure.key].across(t, fix='c')},1,{which})", book.format(measure.kind, "engine"))
            if measure.own is not None:
                book.formula(ws, row, to.difference.left, f"{to.own.at(t)}-{to.engine.at(t)}", book.format("tiny"))
    ws.freeze_panes(TOP, 2)
    return out


def result_lines(book: Book, ws: Any, top: int, lines: Sequence[Tuple[str, str, bool]], compared: Mapping[str, Compared],
                 details: Sequence[Tuple[str, str, str]]) -> int:
    """The first sheet from the row `top` on: whether the workbook ties; then this workbook's figures at the chosen month, the engine's and the
    differences; then what they are made of. `lines` has a label for each figure, its measure's key (or a formula in which `{c}` stands for the
    column), and whether it is a total. `details` has a label, a formula and a kind of figure. Gives back the row after them."""
    ws.write_string(top, 0, "Does it tie to the engine?", book.format(bold=True))
    book.formula(ws, top, 1, "Check!E4", book.format(bold=True, align="right"))
    book.headings(ws, top + 2, ["At that date ($)", "This workbook", "The engine", "Difference"], figures=1)
    row = top + 3
    for label, key, total in lines:
        ws.write_string(row, 0, label, book.format(bold=total))
        for column, letter, role in ((1, "B", "calc"), (2, "C", "engine")):
            if "{c}" in key:
                formula = key.replace("{c}", letter)
            else:
                grid = compared[key].own if column == 1 else compared[key].engine
                formula = f"INDEX({grid.block()},Chosen_month+1)"
            book.formula(ws, row, column, formula, book.format("cents", "total" if total else role))
        book.formula(ws, row, 3, f"B{row + 1}-C{row + 1}", book.format("tiny"))
        row += 1
    book.headings(ws, row + 2, ["What it is made of", ""], figures=1)
    row += 3
    for label, formula, kind in details:
        ws.write_string(row, 0, label)
        book.formula(ws, row, 1, formula, book.format(kind, align="right"))
        row += 1
    return row


def comparisons(measures: Sequence[Measure], compared: Mapping[str, Compared]) -> List[Comparison]:
    """The lines of the `Check` sheet for the measures this workbook works out."""
    return [Comparison(f"{m.what}, by month", largest(compared[m.key].difference.down()), largest(compared[m.key].engine.down()))
            for m in measures if m.own is not None]


__all__ = ["Chosen", "Compared", "Measure", "Record", "by_month_sheet", "comparisons", "day_completed", "engine_sheet", "maturity_terms",
           "months_between", "own_or_table", "policies_sheet", "premium_terms", "result_lines"]
