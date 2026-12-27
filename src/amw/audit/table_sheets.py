"""
amw.audit.table_sheets
======================
**Rate tables as input sheets, and the formulas that read them.**

Inputs : the tables of an assumption set: rates and factors by any columns; published mortality that is select and ultimate, generational, or
         chosen by year of issue; valuation interest rates by year of issue. And the market rates of each economic scenario.
Calc   : none. A table is written out as the set has it. A generational table by age and year also has a sheet that multiplies its yearly
         improvement up from the base year.
Outputs: the sheets, and for each table an object whose `reading` gives the steps that find its rate: what is worked out once for a policy,
         such as the column for its class, and a column for each step that changes with its age or policy year. It is told what stands for
         each thing the table is by (`At`), so the same table can be read for any policy, year or month. The cells of a table, and its
         labels, have names.

Upstream  : `amw.assumptions`, through a basis's provider.
Downstream: `ltc_inputs`, and the reserve workbooks for one policy at a time.
Back-trace: `docs/formula-map.md` Steps 1, 1b and 1d; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, ClassVar, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.core import (
    AssumptionType, GenerationalTable, ImprovementScale, IssueYearTable, MarketRates, MultiplicativeRateTable, RateTable, SelectUltimateTable,
)

from .sheets import Book, Grid, Listed, NotCovered, as_name, tidy
from .step_sheets import TOP, Col, Term

#: What a cell says where a published table has no rate: a formula that needs it then shows an error, not a rate of 0.
NO_RATE = "no rate"
#: How a limit that a table leaves blank is written out: a year of issue, or a guarantee of so many years.
NO_LIMIT = 9999
#: What a table can be by, besides the columns of the policy file.
BY_TIME = {"attained_age", "policy_year"}
#: The other things the engine knows of a policy and month, which a factor is not laid out by.
_OTHER_TIME = {"calendar_year", "issue_year", "completed_policy_years", "months_since_anniversary", "policy_duration_months"}

#: What a table is by, as a name of its labels gives it.
CALLED = {"attained_age": "ages", "policy_year": "years", "elimination_period_months": "elimination", "benefit_period_months": "benefit_period",
          "underwriting_class": "class", "smoker_status": "smoker", "annuitant_type": "kind",
          "claim_duration_months": "months"}

#: What a factor is by, as its table's name gives it.
_BY = {**CALLED, "attained_age": "age", "issue_age": "age", "policy_year": "year", "benefit_period_months": "benefit"}


@dataclass(frozen=True)
class At:
    """What stands for each thing a table is by in the formulas that read it. `once` are the ones that are the same for a policy in every row, by
    the names of their cells: a column of the policy file it does not have goes by its own name. `row` are cells of the row, as `{key}`. `later`
    is put after the names of what is worked out once, to tell a second reading of the same table from the first."""

    row: Mapping[str, str]
    once: Mapping[str, str] = field(default_factory=dict)
    later: str = ""

    def __call__(self, axis: str) -> str:
        return self.row.get(axis) or self.once.get(axis) or axis.capitalize()

    def is_once(self, *axes: str) -> bool:
        """Whether a policy is always read at the same one."""
        return not any(axis in self.row for axis in axes)


@dataclass
class Reading:
    """The steps that read a table: terms worked out once for a policy, and the columns of a sheet with a row for each month or policy year. The
    last column has the rate; a factor that is the same in every row is the last term instead, and has no column."""

    terms: List[Term] = field(default_factory=list)
    columns: List[Col] = field(default_factory=list)


def joined(parts: Sequence[str], as_text: bool = True) -> str:
    """The formula of a kind's name: its labels with a bar between them."""
    return '&"|"&'.join(parts) + ('&""' if as_text and len(parts) == 1 else "")


@dataclass(frozen=True)
class Labels:
    """The labels of one thing a table is by, in the cells called `name`. A policy is read at its own, or for a number of months at the nearest one
    (the lower of a tie): the points half way between them are in the cells `<name>_halfway`."""

    name: str
    cells: Grid
    by_nearest: bool = False

    def read(self, value: str) -> str:
        """The formula for the label that `value` is read at."""
        if not self.by_nearest:
            return value
        return self.name if self.cells.columns == 1 else f"INDEX({self.name},1+SUMPRODUCT(({value}>{self.name}_halfway)*1))"


@dataclass(frozen=True)
class SheetTable:
    """A table of rates or factors as it is laid out: its cells, its row and column labels, and what each is by. A column that is by more than one
    thing has their labels joined; its label is text in any case when `text_labels`. `last` has the last label of each number it is by, for a table of
    rates."""

    cells: Grid
    row_labels: Grid
    row_axis: str
    column_labels: Optional[Grid] = None
    column_axes: Tuple[str, ...] = ()
    factor: bool = False
    last: Mapping[str, str] = field(default_factory=dict)
    text_labels: bool = False
    name: str = ""

    @property
    def rows(self) -> str:
        """The name of its row labels."""
        return f"{self.name.removesuffix('_rates')}_{CALLED.get(self.row_axis, self.row_axis)}" if not self.factor else f"{self.name}_rows"

    @property
    def columns(self) -> str:
        """The name of its column labels."""
        return f"{self.name.removesuffix('_rates')}_classes" if not self.factor else f"{self.name}_columns"

    def _wanted(self, axis: str, at: At) -> str:
        """The label to find: the last one for a number past it, in a table of rates."""
        return f"MIN({at(axis)},{self.last[axis]})" if axis in self.last else at(axis)

    def reading(self, key: str, heading: str, at: At) -> Reading:
        """Its rate, in a column `key`. A number past the last label takes the last row of a table of rates; a label that a factor's table does
        not have is a factor of 1."""
        out = Reading()
        places = [f"MATCH({self._wanted(self.row_axis, at)},{self.rows},0)"]
        if self.column_labels is not None:
            places.append(f"MATCH({joined([self._wanted(axis, at) for axis in self.column_axes], self.text_labels)},{self.columns},0)")
        once = [at.is_once(self.row_axis), *([at.is_once(*self.column_axes)] if self.column_labels is not None else [])]
        if self.factor and all(once):
            out.terms.append(Term(f"{self.name.replace('_by_', '_factor_')}{at.later}", heading,
                                  f"IFERROR(INDEX({self.name},{','.join(places)}),1)",
                                  "factor", "From the policy's row of that table; 1 when the table does not have it."))
            return out
        for k, (word, labels, axes) in enumerate((("row", self.rows, (self.row_axis,)), ("column", self.columns, self.column_axes))):
            if k < len(places) and once[k]:
                name = f"{self.name.removesuffix('_rates')}_{word}{at.later}"
                out.terms.append(Term(name, f"{heading}: the policy's {word} of {self.name}",
                                      places[k] if not self.factor else f'IFERROR({places[k]},"none")', "integer",
                                      f"By {' and '.join(axis.replace('_', ' ') for axis in axes)}, among {labels}."))
                places[k] = name
        if len(once) == 2 and not any(once) and not self.factor:                 # both change from row to row: a column for each
            for k, (word, labels) in enumerate((("row", self.rows), ("column", self.columns))):
                out.columns.append(Col(f"{key}_{word}", f"{heading}: {word}", "integer", f"Its place in {labels}.", places[k]))
            places = [f"{{{key}_row}}", f"{{{key}_column}}"]
        found, by = f"INDEX({self.name},{','.join(places)})", " and ".join(axis.replace("_", " ") for axis in (self.row_axis, *self.column_axes))
        out.columns.append(Col(key, heading, "factor" if self.factor else "rate", f"Read from {self.name}, by {by}."
                               + (" Past the last label, the last row." if self.last else "")
                               + (" 1 where the table has none." if self.factor else ""),
                               f"IFERROR({found},1)" if self.factor else found))
        return out

    @property
    def last_age(self) -> str:
        """The formula for the last age it has a rate for."""
        return self.last["attained_age"]


@dataclass(frozen=True)
class SelectUltimateSheet:
    """Select and ultimate mortality on one sheet: select rates by class and issue age down and policy year across, then ultimate rates by
    attained age down and class across."""

    factor: ClassVar[bool] = False
    keys: Grid
    select: Grid
    ages: Grid
    heads: Grid
    ultimate: Grid
    class_axes: Tuple[str, ...]
    name: str = ""

    def reading(self, key: str, heading: str, at: At) -> Reading:
        """The select rate, or the ultimate one past the select years and at an issue age that has none; 0 past the last age."""
        kind, name, later = [at(axis) for axis in self.class_axes], self.name, at.later
        out = Reading([Term(f"{name}_select_row{later}", f"{heading}: the policy's row of {name}_select",
                            f'IFERROR(MATCH({joined([*kind, at("issue_age")])},{name}_select_rows,0),"none")', "integer",
                            f"By {', '.join(axis.replace('_', ' ') for axis in self.class_axes)} and issue age: none when the table has no such "
                            "row.")])
        column = ""
        if kind:
            out.terms.append(Term(f"{name}_column", f"{heading}: the policy's column of {name}_ultimate", f"MATCH({joined(kind)},{name}_classes,0)",
                                  "integer", "By " + ", ".join(axis.replace("_", " ") for axis in self.class_axes) + "."))
            column = f",{name}_column"
        ended = f"{at('attained_age')}>MAX({name}_ages)"
        out.columns += [
            Col(f"{key}_select", f"{heading}: select rate", "rate",
                f"The policy's row of {name}_select, in the column of its policy year. None past the select years.",
                f'IFERROR(INDEX({name}_select,{name}_select_row{later},{at("policy_year")}),"none")'),
            Col(f"{key}_ultimate", f"{heading}: ultimate rate", "rate", f"{name}_ultimate at the attained age. 0 past its last age.",
                f"IF({ended},0,INDEX({name}_ultimate,MATCH({at('attained_age')},{name}_ages,0){column}))"),
            Col(key, heading, "rate", "The select rate where there is one, else the ultimate rate. 0 past the last age.",
                f"IF({ended},0,IF(ISNUMBER({{{key}_select}}),{{{key}_select}},{{{key}_ultimate}}))")]
        return out

    @property
    def last_age(self) -> str:
        return f"MAX({self.name}_ages)" if self.name else f"MAX({self.ages.block()})"


@dataclass(frozen=True)
class GenerationalSheet:
    """Generational mortality: the base year's rates, and either yearly improvement by age, or the share of the base year's rate that improvement by
    age and year leaves in each calendar year (its trend)."""

    factor: ClassVar[bool] = False
    base: SheetTable
    name: str
    decimals: Optional[int]
    scale_axes: Tuple[str, ...]
    ends: Optional[Tuple[int, int]] = None          # the first and last age of a scale by age and year: one beyond them takes the nearest one's

    def row(self, key: str, at: At, heading: str) -> Col:
        """The row of the base table for an age: the last one for an age past it."""
        return Col(key, f"{heading}: row", "integer", f"The age's place in {self.base.rows}; past the last age, the last row.",
                   f"MATCH({self.base._wanted('attained_age', at)},{self.base.rows},0)")

    def base_rate(self, key: str, at: At, heading: str, row: str) -> Reading:
        """The base year's rate in that row, in the column for the policy's class."""
        name, axes = f"{self.name}_column{at.later}", self.base.column_axes
        found = Col(key, f"{heading}: base rate", "rate", f"{self.base.name} in that row, in the policy's column: the rate of the base year.",
                    f"INDEX({self.base.name},{{{row}}}" + (f",{name})" if axes else ")"))
        term = Term(name, f"{heading}: the policy's column of {self.base.name}",
                    f"MATCH({joined([at(axis) for axis in axes], False)},{self.base.columns},0)",
                    "integer", "By " + ", ".join(axis.replace("_", " ") for axis in axes) + ".")
        return Reading([term] if axes else [], [found])

    def improved(self, key: str, at: At, heading: str, row: str) -> Reading:
        """By how much a year mortality improves at that age, or the share of the base year's rate that is left in the calendar year."""
        kind, words = [at(axis) for axis in self.scale_axes], ", ".join(axis.replace("_", " ") for axis in self.scale_axes)
        if self.ends is None:
            name = f"{self.name}_improvement"
            term = Term(f"{name}_column{at.later}", f"{heading}: the policy's column of {name}", f"MATCH({joined(kind)},{name}_classes,0)", "integer",
                        f"By {words}.")
            return Reading([term] if kind else [], [Col(key, f"{heading}: improvement a year", "rate", f"{name} in that row.",
                                                        f"INDEX({name},{{{row}}}" + (f",{term.name})" if kind else ")"))])
        first, last = self.ends
        age = f"MAX({first},MIN({last},{at('attained_age')}))"
        place = f"MATCH({joined([*kind, age], not kind)},{self.name}_trend_rows,0)"
        return Reading([], [
            Col(f"{key}_row", f"{heading}: row of the trend", "integer", f"By {words + ' and ' if words else ''}age, from {first} to {last}.", place),
            Col(key, f"{heading}: share left of the base rate", "factor", f"{self.name}_trend in that row, in the calendar year's column.",
                f"INDEX({self.name}_trend,{{{key}_row}},MAX(0,{at('calendar_year')}-{self.name}_base_year)+1)")])

    def rate(self, key: str, at: At, heading: str, base: str, better: str) -> Col:
        """The base rate, improved from the base year to the calendar year: rounded where the table's rates are, and at most 1."""
        improved = f"{{{base}}}*" + (f"(1-{{{better}}})^({at('calendar_year')}-{self.name}_base_year)" if self.ends is None else f"{{{better}}}")
        words = "The base rate improved to the calendar year"
        if self.decimals is None:
            return Col(key, heading, "rate", f"{words}; at most 1.", f"MIN(1,{improved})")
        to = 1000 * 10 ** self.decimals
        return Col(key, heading, "rate", f"{words}, to {self.decimals} decimals per thousand; at most 1.", f"MIN(1,INT({improved}*{to}+0.5)/{to})")

    def reading(self, key: str, heading: str, at: At) -> Reading:
        """The base rate, improved from the base year to the calendar year."""
        base, better = self.base_rate(f"{key}_base", at, heading, f"{key}_row"), self.improved(f"{key}_better", at, heading, f"{key}_row")
        return Reading([*base.terms, *better.terms],
                       [self.row(f"{key}_row", at, heading), *base.columns, *better.columns,
                        self.rate(key, at, heading, f"{key}_base", f"{key}_better")])

    @property
    def last_age(self) -> str:
        return self.base.last_age


@dataclass(frozen=True)
class IssueYearSheets:
    """Mortality chosen by year of issue: for each table, the cells with the first and the last year of issue it is for. A list of them has a name
    for the first years and one for the last ones."""

    factor: ClassVar[bool] = False
    bands: Tuple[Tuple[str, str, Any], ...]
    name: str = ""

    def reading(self, key: str, heading: str, at: At) -> Reading:
        """The rate on every table, then the one of the table for the policy's year of issue. There is none, but an error, when no table is for it."""
        firsts, lasts, year = f"{self.name}_first_years", f"{self.name}_last_years", at("issue_year")
        place = f"MATCH({year},{firsts},1)"
        out = Reading([Term(f"{self.name}_table", f"{heading}: the number of the table for its year of issue",
                            f"IF({year}<=INDEX({lasts},{place}),{place},NA())", "integer", f"The last table that starts by then, in {firsts}.")])
        for k, (_, _, table) in enumerate(self.bands, start=1):
            own = table.reading(f"{key}_{k}", f"{heading}, table {k}", at)
            out.terms += own.terms
            out.columns += own.columns
        picked = ",".join(f"{{{key}_{k}}}" for k in range(1, len(self.bands) + 1))
        out.columns.append(Col(key, heading, "rate", "The rate of the table for the policy's year of issue.", f"CHOOSE({self.name}_table,{picked})"))
        return out

    @property
    def last_age(self) -> str:
        return f"MAX({','.join(table.last_age for _, _, table in self.bands)})"


def annual_reading(tables: Sequence[Any], key: str, heading: str, at: At) -> Reading:
    """Step 1: an assumption's annual rate in a column `key`: its tables of rates multiplied together, then each factor, and no more than 1 after
    each. Factors that are the same in every row are multiplied together once, with the most that the rate can then be."""
    rates, factors, out = [table for table in tables if not table.factor], [table for table in tables if table.factor], Reading()
    alone = len(rates) == 1 and not factors
    read = []
    for k, table in enumerate(rates, start=1):
        own = table.reading(key if alone else f"{key}_table{k if len(rates) > 1 else ''}", heading if alone else f"{heading}: table rate", at)
        out.terms += own.terms
        out.columns += own.columns
        read.append(f"{{{own.columns[-1].key}}}")
    if alone:
        return out
    steps: List[Tuple[str, str,
                      str]] = []                                      # the factor of each step, the most the rate can be after it, and words
    together: List[str] = []

    def add_together() -> None:
        """One step for the factors so far that are the same in every row."""
        if together:
            name = f"{tables[0].name.removesuffix('_rates')}_factors{at.later}{len(steps) or ''}"
            out.terms.append(Term(name, f"{heading}: those factors multiplied together", "*".join(together), "factor"))
            most, cap = "1", "1"
            if len(together) > 1:
                for factor in together[1:]:
                    cap = f"MIN(1,{factor}*{cap})" if cap != "1" else f"MIN(1,{factor})"
                most = name.replace("_factors", "_most")
                out.terms.append(Term(most, f"{heading}: the most the rate can be after them", cap, "factor",
                                      "1 after the first factor. Each later one multiplies what is left, and it is at most 1 again."))
            steps.append((name, most, "Times the factors that are the same in every year, "
                          + ("and at most what the caps after each leave." if most != "1" else "and at most 1.")))
            together.clear()
    for table in factors:
        by = f"{key}_x{len(steps) + 1}"
        own = table.reading(by, f"{heading}: factor by {' and '.join(axis.replace('_', ' ') for axis in (table.row_axis, *table.column_axes))}", at)
        out.terms += own.terms
        if own.columns:
            add_together()
            out.columns += own.columns
            steps.append((f"{{{own.columns[-1].key}}}", "1", "Times that factor, and at most 1."))
        else:
            together.append(own.terms[-1].name)
    add_together()
    before = "*".join(read)
    for k, (factor, most, words) in enumerate(steps, start=1):
        last = k == len(steps)
        now = key if last else f"{key}_after{k}"
        out.columns.append(Col(now, heading if last else f"{heading}: after that factor", "rate", words, f"MIN({before}*{factor},{most})"))
        before = f"{{{now}}}"
    return out


# -- what an assumption is made of -----------------------------------------------------------------------------------------------------------

def components(library: Any, kind: str, a: AssumptionType, columns: Collection[str]) -> Tuple[List[Any], List[RateTable]]:
    """An assumption's tables of rates (more than one when they are multiplied together), and the factors that apply: those by
    something the policies have (`columns` of their file)."""
    base, has = library.table(kind, a.value), set(columns) | BY_TIME
    factors = [t for t in library.modifiers(kind, a.value) if set(t.axes) <= has | _OTHER_TIME]
    by_other = sorted({axis for t in factors for axis in t.axes} - has)
    if by_other:
        raise NotCovered(f"{a.value}: the workbook has no factor by {by_other}.")
    return list(base.components) if isinstance(base, MultiplicativeRateTable) else [base], factors


def class_axes(tables: Sequence[Any]) -> List[str]:
    """What the tables are by that is a column of the policy file."""
    timing = BY_TIME | _OTHER_TIME | {"issue_age"}
    return list(dict.fromkeys(axis for table in tables for axis in table.axes if axis not in timing))


def first_age(table: Any) -> int:
    """The youngest age a mortality table has a rate for."""
    if isinstance(table, IssueYearTable):
        return min(first_age(own) for _, _, own in table.bands)
    ages = table.ultimate_ages if isinstance(table, SelectUltimateTable) else getattr(table, "base", table).axes["attained_age"]
    return int(np.min(np.asarray(ages, dtype=float)))


# -- laying tables out ------------------------------------------------------------------------------------------------------------------------

def lay_out(book: Book, name: str, holds: str, base: Sequence[RateTable], factors: Sequence[RateTable], called: str = "") -> List[SheetTable]:
    """Tables side by side on one sheet, with their labels. Their names start with `called`: the sheet's name, without one."""
    called = called or as_name(name.removesuffix(" table").removesuffix(" factors"))
    ws = book.sheet(name, "input", holds)
    ws.set_column(0, 200, 12)
    out, left = [], 0
    for table, factor in [(t, i > 0) for i, t in enumerate(base)] + [(t, True) for t in factors]:
        own = f"{called}_by_{'_'.join(_BY.get(axis, axis) for axis in table.axes)}" if factor else f"{called}_rates"
        if any(one.name == own for one in out):                                  # a second factor by the same things
            own += f"_{len(out)}"
        out.append(_place(book, ws, table, factor, left, Path(table.name).stem.replace("_", " ") + (": factor" if factor else ": rate"), own))
        left += out[-1].cells.columns + 2
    if out:
        book.takes(name, name, Grid(name, TOP, 0, max(one.cells.rows for one in out), left - 2))
    ws.freeze_panes(TOP, 0)
    return out


def _place(book: Book, ws: Any, table: RateTable, factor: bool, left: int, title: str, name: str) -> SheetTable:
    """One table on a sheet from column `left` on. Its cells are named `name`, which its title gives too."""
    values, down, across, across_labels = two_ways(table)
    ws.write_string(TOP - 2, left, f"{title} ({name})", book.format(bold=True))
    book.headings(ws, TOP - 1, [down, *(across_labels or ["factor" if factor else "rate"])], left)
    rows, columns = values.shape
    labels, cells = Grid(ws.name, TOP, left, rows), Grid(ws.name, TOP, left + 1, rows, columns)
    book.values(ws, labels, table.axes[down].tolist())
    book.values(ws, cells, values if factor else _said(values), "factor" if factor else "rate")
    heads = Grid(ws.name, TOP - 1, left + 1, 1, columns) if across else None
    last = {} if factor else {axis: f"{table.axes[axis].max():.15g}" for axis in across if is_number(table.axes[axis])}
    if not factor and is_number(table.axes[down]):
        last[down] = ""
    out = SheetTable(cells, labels, down, heads, across, factor, last, name=name)
    last.update({axis: f"MAX({out.rows if axis == down else out.columns})" for axis in last if axis == down or len(across) == 1})
    book.name(name, cells.block())
    book.name(out.rows, labels.block())
    if heads is not None:
        book.name(out.columns, heads.block())
    return out


def rate_sheets(book: Book, name: str, holds: str, base: Sequence[Any], factors: Sequence[RateTable], called: str = "",
                through: int = 0) -> List[Any]:
    """An assumption's tables, published ones on sheets of their own (`<name>`, then what else they need) and the rest side by side. The names of
    their cells start with `called`: `name`, without one. `through` is the last calendar year that rates are read in."""
    published, called = (SelectUltimateTable, GenerationalTable, IssueYearTable), called or as_name(name)
    if all(isinstance(table, RateTable) for table in base):
        return list(lay_out(book, f"{name} table", holds, base, factors, called))
    if len(base) > 1 or not isinstance(base[0], published):
        raise NotCovered(f"{name}: the workbook lays out tables of rates or one published table, not {type(base[0]).__name__}.")
    out = [_lay_out_published(book, f"{name} table", holds, base[0], called, through)]
    if factors:
        out += lay_out(book, f"{name} factors", f"What the {name[0].lower()}{name[1:]} rates are multiplied by. No product goes above 100%.", [],
                       factors, called)
    return out


def _lay_out_published(book: Book, name: str, holds: str, table: Any, called: str, through: int, note: str = "") -> Any:
    if isinstance(table, SelectUltimateTable):
        return _select_and_ultimate(book, name, holds, table, called, note)
    if isinstance(table, GenerationalTable):
        return _generational(book, name, holds, table, called, through, note)
    word, bands = name.removesuffix(" table"), []
    ws = book.sheet(f"{word} tables", "input", "Which table is for policies issued in which years.",
                    f"The first and last years are included. {NO_LIMIT} is for no limit.", (8, 40, 20, 20))
    book.headings(ws, TOP - 1, ["No.", "Table", "First year of issue", "Last year of issue"])
    firsts, lasts = Grid(ws.name, TOP, 2, len(table.bands)), Grid(ws.name, TOP, 3, len(table.bands))
    book.name(f"{called}_first_years", firsts.block())
    book.name(f"{called}_last_years", lasts.block())
    book.takes(ws.name, ws.name, Grid(ws.name, TOP, 2, len(table.bands), 2))
    for k, (first, last, own) in enumerate(table.bands):
        sheet = f"{word} {_span(first, last)}"
        if isinstance(own, IssueYearTable) or not isinstance(own, (SelectUltimateTable, GenerationalTable)):
            raise NotCovered(f"{name}: by year of issue, the workbook lays out published tables, not {type(own).__name__}.")
        ws.write_number(TOP + k, 0, k + 1, book.format("integer"))
        ws.write_url(TOP + k, 1, f"internal:'{sheet}'!A1", book.format(font_color="#1F4E79", underline=1), sheet)
        book.values(ws, Grid(ws.name, TOP + k, 2, 1, 2), [0 if first is None else first, NO_LIMIT if last is None else last], "integer")
        laid_out = _lay_out_published(book, sheet, holds, own, f"{called}_{k + 1}", through,
                                      f"Table {k + 1}: for policies issued in the years that the sheet {ws.name} gives.")
        bands.append((firsts.at(k, fix="rc"), lasts.at(k, fix="rc"), laid_out))
    return IssueYearSheets(tuple(bands), called)


def _span(first: Optional[int], last: Optional[int]) -> str:
    """How a sheet's name gives the years of issue it is for."""
    if first is None:
        return "all years" if last is None else f"to {last}"
    return f"from {first}" if last is None else f"{first}-{last}"


def _classes(classes: Mapping[str, np.ndarray]) -> List[Tuple[Tuple[int, ...], str]]:
    """Every combination of the class labels: where it is in the table's arrays, and its name."""
    places = product(*[range(len(labels)) for labels in classes.values()])
    return [(place, "|".join(str(labels[k]) for labels, k in zip(classes.values(), place))) for place in places]


def _select_and_ultimate(book: Book, name: str, holds: str, table: SelectUltimateTable, called: str, note: str) -> SelectUltimateSheet:
    """The select rates, then the ultimate ones to their right. A select rate the table leaves blank is a formula that takes the ultimate one."""
    kinds, years = _classes(table.classes), table.select_period
    ws = book.sheet(name, "input", holds, note, (24, *[10] * years, 3, 12, *[12] * len(kinds)))
    rows = [(place, kind, i) for place, kind in kinds for i in range(len(table.select_issue_ages)) if not np.isnan(table.select[place][i]).all()]
    ages, issue_ages, right = table.ultimate_ages, table.select_issue_ages, years + 2
    out = SelectUltimateSheet(Grid(name, TOP, 0, len(rows)), Grid(name, TOP, 1, len(rows), years), Grid(name, TOP, right, len(ages)),
                              Grid(name, TOP - 1, right + 1, 1, len(kinds)), Grid(name, TOP, right + 1, len(ages), len(kinds)), tuple(table.classes),
                              called)
    for word, cells in (("select", out.select), ("select_rows", out.keys), ("ultimate", out.ultimate), ("ages", out.ages), ("classes", out.heads)):
        book.name(f"{called}_{word}", cells.block())
    book.takes(name, name, Grid(name, TOP, 0, max(len(rows), len(ages)), right + 1 + len(kinds)))
    ws.write_string(TOP - 2, 0, f"Select rates, by policy year ({called}_select)", book.format(bold=True))
    ws.write_string(TOP - 2, right, f"Ultimate rates ({called}_ultimate)", book.format(bold=True))
    book.headings(ws, TOP - 1, [f"{'|'.join([*table.classes, 'issue age'])}".replace("_", " "), *range(1, years + 1)])
    book.headings(ws, TOP - 1, ["attained age", *[kind or "rate" for _, kind in kinds]], right)
    book.values(ws, out.keys, [f"{kind}|{issue_ages[i]:g}" if kind else f"{issue_ages[i]:g}" for _, kind, i in rows])
    book.values(ws, out.ages, ages.tolist(), "integer")
    ultimate = np.array([[table.ultimate[place][j] for place, _ in kinds] for j in range(len(ages))])
    book.values(ws, out.ultimate, _said(ultimate), "rate")
    own, borrowed = book.format("rate", "input"), book.format("rate")
    column_of, row_of = {place: j for j, (place, _) in enumerate(kinds)}, {float(age): j for j, age in enumerate(ages)}
    for r, (place, _, i) in enumerate(rows):
        for k in range(years):
            rate, attained = table.select[place][i, k], float(issue_ages[i]) + k
            if not np.isnan(rate):
                ws.write_number(TOP + r, 1 + k, float(rate), own)
            elif attained in row_of:
                book.formula(ws, TOP + r, 1 + k, out.ultimate.at(row_of[attained], column_of[place]), borrowed)
    ws.freeze_panes(TOP, 1)
    return out


def _generational(book: Book, name: str, holds: str, table: GenerationalTable, called: str, through: int, note: str) -> GenerationalSheet:
    """The base year's rates and the improvement scale beside them, or on a sheet of its own when it is by age and year."""
    if not isinstance(table.base, RateTable) or longest_axis(table.base) != "attained_age":
        raise NotCovered(f"{name}: the workbook lays out a base table by age, not {type(table.base).__name__}.")
    ws, scale = book.sheet(name, "input", holds, note, widths=[14] * 24), _by_what_matters(table.scale)
    ws.write_string(3, 0, "Base year")
    year = Grid(name, 3, 1)
    book.values(ws, year, [table.base_year], "integer")
    book.name(f"{called}_base_year", year.at(fix="rc"))
    base = _place(book, ws, table.base, False, 0, f"Rates in {table.base_year}", f"{called}_rates")
    kinds, axes = _classes(scale.classes), tuple(scale.classes)
    book.takes(name, name, Grid(name, TOP, 0, base.cells.rows, base.cells.left + base.cells.columns + (1 + len(kinds) if scale.years is None else 0)))
    ws.freeze_panes(TOP, 0)
    if scale.years is not None:
        return _improvement_by_year(book, name, table, scale, base, called, kinds, through)
    ages, left = table.base.axes["attained_age"], base.cells.left + base.cells.columns + 1
    if scale.ages[-1] > ages[-1]:
        raise NotCovered(f"{name}: its improvement scale goes on past the last age of its rates.")
    cells, own, borrowed = Grid(name, TOP, left, len(ages), len(kinds)), book.format("rate", "input"), book.format("rate")
    ws.write_string(TOP - 2, left, f"Improvement a year, at the same ages ({called}_improvement)", book.format(bold=True))
    book.headings(ws, TOP - 1, [kind or "rate" for _, kind in kinds], left)
    row_of = {float(age): r for r, age in enumerate(ages)}
    for r, age in enumerate(ages):
        nearest = float(np.clip(age, scale.ages[0], scale.ages[-1]))
        for k, (place, _) in enumerate(kinds):
            if nearest == age:
                ws.write_number(TOP + r, left + k, float(scale.rates[place][int(np.flatnonzero(scale.ages == nearest)[0])]), own)
            else:                                                               # an age the scale does not have takes the nearest one's
                book.formula(ws, TOP + r, left + k, cells.at(row_of[nearest], k, fix="r"), borrowed)
    book.name(f"{called}_improvement", cells.block())
    if axes:
        book.name(f"{called}_improvement_classes", Grid(name, TOP - 1, left, 1, len(kinds)).block())
    return GenerationalSheet(base, called, table.round_per_thousand, axes)


def _by_what_matters(scale: ImprovementScale) -> ImprovementScale:
    """The scale without the classes that make no difference to it: Scale MP-2021 is by gender alone, whatever else its base table is by."""
    rates, classes = scale.rates, dict(scale.classes)
    for axis in list(classes):
        place = list(classes).index(axis)
        first = np.take(rates, 0, axis=place)
        if np.array_equal(rates, np.broadcast_to(np.expand_dims(first, place), rates.shape), equal_nan=True):
            rates = first
            del classes[axis]
    return ImprovementScale(scale.name, rates, scale.ages, years=scale.years, classes=classes)


def _improvement_by_year(book: Book, name: str, table: GenerationalTable, scale: ImprovementScale, base: SheetTable, called: str,
                         kinds: Sequence[Tuple[Tuple[int, ...], str]], through: int) -> GenerationalSheet:
    """The scale from the year after the base year on, then what it leaves of the base year's rate in each later year to `through`."""
    assert scale.years is not None
    if scale.years[0] > table.base_year + 1:
        raise NotCovered(f"{name}: its improvement scale starts after the base year.")
    since, word = np.flatnonzero(scale.years > table.base_year), name.removesuffix(" table")
    years = range(table.base_year, max(through, int(scale.years[-1])) + 1)
    keys = [(place, i, f"{kind}|{age:g}" if kind else f"{age:g}") for place, kind in kinds for i, age in enumerate(scale.ages)]
    yearly = book.sheet(f"{word} improvement", "input", "By how much mortality improves in each calendar year, by class and age.",
                        "A year after the last one here has the last one's improvement.", (18, *[9] * len(since)))
    total = book.sheet(f"{word} trend", "calculation", "The share of the base year's rate that is left in each calendar year.",
                       "The year before's, times 1 less the year's improvement. A year after the scale's last one has that one's improvement.",
                       (18, *[11] * len(years)))
    rows = Grid(yearly.name, TOP, 0, len(keys))
    rates, left = Grid(yearly.name, TOP, 1, len(keys), len(since)), Grid(total.name, TOP, 1, len(keys), len(years))
    book.headings(yearly, TOP - 1, ["class|age", *scale.years[since].tolist()])
    book.headings(total, TOP - 1, ["class|age", *years])
    book.values(yearly, rows, [key for _, _, key in keys])
    book.values(yearly, rates, np.stack([scale.rates[place][i, since] for place, i, _ in keys]), "rate")
    book.takes(yearly.name, yearly.name, rates)

    def share(r: int, k: int) -> str:
        """What is left in a year: `k` years after the base year."""
        improves = rates.at(r, k - 1) if k <= rates.columns else rates.at(r, rates.columns - 1, fix="c")
        return f"{left.at(r, k - 1)}*(1-{improves})"
    for r in range(len(keys)):
        book.formula(total, TOP + r, 0, rows.at(r, fix="c"))
        total.write_number(TOP + r, 1, 1.0, book.format("factor"))
        for k in range(1, len(years)):
            book.formula(total, TOP + r, 1 + k, share(r, k), book.format("factor"))
    book.name(f"{called}_trend", left.block())
    book.name(f"{called}_trend_rows", Grid(total.name, TOP, 0, len(keys)).block())
    if len(years) > 1:
        book.lists(Listed("Share left of the base year's rate", "The year before's, times 1 less the year's improvement.", Grid(total.name, TOP, 2),
                          tidy(book.on(total, share(0, 1))), "1b"))
    for ws in (yearly, total):
        ws.freeze_panes(TOP, 1)
    return GenerationalSheet(base, called, table.round_per_thousand, tuple(scale.classes), (int(scale.ages[0]), int(scale.ages[-1])))


@dataclass(frozen=True)
class InterestSheet:
    """Interest rates by year of issue and how long the rate is guaranteed (Step 1d). The chosen policy takes the row its year of issue is
    in with the shortest guarantee that is at least its own. The sheet marks the rows it is in, by the cells named `Issue_year`,
    `Guarantee_years` and, for annuities, `Plan_type`."""

    columns: Mapping[str, Grid]
    covers: Grid

    def terms(self) -> List[Term]:
        """The row for the chosen policy, and its rates there: `Table_valuation_rate` and, when the table has them, `Table_nonforfeiture_rate`."""
        out = [Term("Interest_row", "Row of the Valuation interest sheet for the policy",
                    'IF(COUNT(Interest_covers)=0,"none",MATCH(MIN(Interest_covers),Interest_covers,0))', "integer",
                    "Of the rows for its year of issue, the one with the shortest guarantee that is at least its own.")]
        for column in self.columns:
            found = f"INDEX(Interest_{column}s,Interest_row)"
            out.append(Term(f"Table_{column}", f"{column.replace('_', ' ').capitalize()} in that row", f'IF(ISNUMBER({found}),{found},"none")',
                            "rate",
                            "None when no row is for the policy, or the row has none."))
        return out


def interest_sheet(book: Book, name: str, table: pd.DataFrame) -> InterestSheet:
    """The set's interest rates by year of issue, with a last column that marks the rows for the chosen policy."""
    labels = {"first_issue_year": "First year of issue", "last_issue_year": "Last year of issue",
              "max_guarantee_years": "Guaranteed for up to (years)",
              "plan_type": "Plan type", "valuation_rate": "Valuation rate", "nonforfeiture_rate": "Nonforfeiture rate"}
    kinds = {"plan_type": "text", "valuation_rate": "rate", "nonforfeiture_rate": "rate"}
    given = [column for column in labels if column in table]
    ws = book.sheet(name, "input", "Interest rates by year of issue, and by how long the policy guarantees them.",
                    f"A policy takes the row for its year of issue with the shortest guarantee that is at least its own. {NO_LIMIT} is for no limit.",
                    [16] * (len(given) + 1))
    book.headings(ws, TOP - 1, [*[labels[column] for column in given], "Covers the chosen policy: its limit"])
    ws.set_row(TOP - 1, 44)
    table = table.sort_values(["first_issue_year", *(["plan_type"] if "plan_type" in table else []), "max_guarantee_years"], kind="stable")
    columns: Dict[str, Grid] = {}
    for j, column in enumerate(given):
        columns[column] = Grid(name, TOP, j, len(table))
        values = table[column]
        if column not in kinds:
            values = values.replace(np.inf, np.nan).fillna(0 if column == "first_issue_year" else NO_LIMIT)
        book.values(ws, columns[column], values.tolist(), kinds.get(column, "integer"))
    covers = Grid(name, TOP, len(given), len(table))

    def covering(i: int) -> str:
        first, last, limit = (columns[c].at(i, fix="c") for c in ("first_issue_year", "last_issue_year", "max_guarantee_years"))
        plan = f",{columns['plan_type'].at(i, fix='c')}=Plan_type" if "plan_type" in columns else ""
        return f'IF(AND(Issue_year>={first},Issue_year<={last},Guarantee_years<={limit}{plan}),{limit},"")'
    for i in range(len(table)):
        book.formula(ws, TOP + i, covers.left, covering(i), book.format("integer"))
    ws.freeze_panes(TOP, 0)
    book.name("Interest_covers", covers.block())
    book.takes(name, name, Grid(name, TOP, 0, len(table), len(given)))
    rates = {column: grid for column, grid in columns.items() if column in kinds and column != "plan_type"}
    for column, grid in rates.items():
        book.name(f"Interest_{column}s", grid.block())
    book.lists(Listed("Covers the chosen policy: its limit",
                      "The guarantee the row is for, when the policy's year of issue and its own guarantee are within the row's limits; else blank.",
                      covers, tidy(book.on(ws, covering(0))), "1d", name="Interest_covers"))
    return InterestSheet(rates, covers)


# -- market rates --------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketSheet:
    """The market rates of every economic scenario, side by side on one sheet: by month after the valuation date down and by term across. The
    cell named `Scenario_number` says which scenario is read."""

    cells: Grid
    terms: Grid                                     # the terms in years, over the first scenario's rates
    scenarios: Grid                                 # the scenarios' names

    @property
    def months(self) -> int:
        """How many months of rates there are. The last one's hold from then on."""
        return self.cells.rows

    def place(self, years: str) -> str:
        """The formula for which term of the curve is the last one at or before `years`, short of the very last."""
        return f"MIN(MATCH(MAX({years},MIN(Market_terms)),Market_terms,1),{self.terms.columns - 1})"

    @staticmethod
    def weight(years: str, place: str) -> str:
        """The weight on the next term's rate, so that rates between two terms are on the line between them, and level past the ends."""
        return f"MAX(0,MIN(1,({years}-INDEX(Market_terms,{place}))/(INDEX(Market_terms,{place}+1)-INDEX(Market_terms,{place}))))"

    def places(self, book: Book, name: str, lines: Sequence[Tuple[str, str, str]], step: str) -> "Places":
        """A sheet with where each term is on the curve. `lines` has a key for each, what it is for and the formula of its years."""
        ws = book.sheet(name, "calculation", "Where each term is on the market rate curve, whose rates are at the terms on the Market rates sheet.",
                        "The rate at a term is on the straight line between the two terms around it.", (54, 14, 24, 24, 20, 20))
        book.headings(ws, TOP - 1, ["What it is for", "Term (years)", "The curve's last term at or before it (its number)",
                                    "Weight on the next one's rate"], figures=1)
        book.headings(ws, TOP - 1, ["Name of the place", "Name of the weight"], 4)
        keys = {}
        for row, (key, label, years) in enumerate(lines, start=TOP):
            keys[key], (term, place, weight) = row, (Grid(name, row, column) for column in (1, 2, 3))
            ws.write_string(row, 0, label)
            steps = ((term, years, "number", "Term", "The years it is for."),
                     (place, self.place(term.at()), "integer", "Place on the curve",
                      "The curve's last term at or before it, short of the very last."),
                     (weight, self.weight(term.at(), place.at()), "factor", "Weight on the next one's rate", "How far the term is on the way to it."))
            for cell, formula, kind, heading, words in steps:
                book.formula(ws, row, cell.left, formula, book.format(kind))
                if row == TOP:
                    book.lists(Listed(heading, words, cell, tidy(book.on(ws, formula)), step))
            for column, cell in ((4, place), (5, weight)):
                called = f"{'Place' if column == 4 else 'Weight'}_{key}"
                ws.write_string(row, column, called)
                book.name(called, cell.at(fix="rc"))
        ws.freeze_panes(TOP, 0)
        return Places(name, keys)

@dataclass(frozen=True)
class Places:
    """Where terms are on the curve: each has a cell with its place, one with its weight on the next term, and names for both."""

    sheet: str
    row_of: Mapping[str, int]

    @staticmethod
    def rate(curve: str, key: str) -> str:
        """The formula for the rate at a term, on the line between two of the row of cells `curve`."""
        return f"INDEX({curve},Place_{key})*(1-Weight_{key})+INDEX({curve},Place_{key}+1)*Weight_{key}"

    def cells(self, key: str) -> Tuple[str, str]:
        """The cells of a term's place and weight, for formulas that are copied to the right."""
        return tuple(Grid(self.sheet, self.row_of[key], column).at(fix="c") for column in (2, 3))


def market_terms(markets: Mapping[str, MarketRates]) -> Tuple[float, ...]:
    """The terms, in years, that the scenarios' rates are at: the same in all of them, and two or more."""
    terms = {tuple(market.tenor_years.tolist()) for market in markets.values()}
    if len(terms) != 1 or len(min(terms)) < 2:
        raise NotCovered("The workbook needs market rates at two terms or more, at the same terms in every scenario.")
    return terms.pop()


def market_sheet(book: Book, markets: Mapping[str, MarketRates], months: int) -> MarketSheet:
    """The rates of each scenario by its name, for as many of the `months` as they still change in."""
    def changing(rates: np.ndarray) -> int:
        moves = np.flatnonzero((np.diff(rates[:months], axis=0) != 0.0).any(axis=1))
        return int(moves[-1]) + 2 if len(moves) else 1
    terms, rows, name = market_terms(markets), max(changing(market.rates) for market in markets.values()), "Market rates"
    K = len(terms)
    ws = book.sheet(name, "input", "Annual market rates by month after the valuation date and by term in years, for each economic scenario.",
                    "The last month's rates hold from then on.", (8, *[10] * (K * len(markets))))
    book.headings(ws, TOP - 1, ["Month"])
    for k, (scenario, market) in enumerate(markets.items()):
        ws.write_string(TOP - 2, 1 + k * K, scenario, book.format(bold=True))
        book.headings(ws, TOP - 1, terms, 1 + k * K, figures=0)
        book.values(ws, Grid(name, TOP, 1 + k * K, rows, K), market.rates[np.minimum(np.arange(rows), len(market.rates) - 1)], "rate")
    for t in range(rows):
        ws.write_number(TOP + t, 0, t, book.format("integer"))
    scenarios = Grid(name, TOP, 2 + K * len(markets), len(markets))
    book.headings(ws, TOP - 1, ["The scenarios"], scenarios.left)
    book.values(ws, scenarios, list(markets), "text", "calc")
    ws.set_column(scenarios.left, scenarios.left, 24)
    ws.freeze_panes(TOP, 1)
    book.name("Market_rates", Grid(name, TOP, 1, rows, K * len(markets)).block())
    book.name("Market_terms", Grid(name, TOP - 1, 1, 1, K).block())
    book.takes(name, name, Grid(name, TOP, 1, rows, K * len(markets)))
    return MarketSheet(Grid(name, TOP, 1, rows, K * len(markets)), Grid(name, TOP - 1, 1, 1, K), scenarios)


# -- helpers -------------------------------------------------------------------------------------------------------------------------------------

def longest_axis(table: RateTable) -> str:
    """What a table has most labels of."""
    return max(table.axes, key=lambda axis: len(table.axes[axis]))


def two_ways(table: RateTable) -> Tuple[np.ndarray, str, Tuple[str, ...], List]:
    """A table's rates by row and column. What it has most labels of goes down and everything else across; the last item is the label of each
    column, which joins them when there is more than one thing."""
    down = longest_axis(table)
    across = tuple(name for name in table.axes if name != down)
    rates = np.moveaxis(table.values, list(table.axes).index(down), 0).reshape(len(table.axes[down]), -1)
    if len(across) < 2:
        return rates, down, across, [label for name in across for label in table.axes[name].tolist()]
    labels = [[v if isinstance(v, str) else f"{v:.15g}" for v in table.axes[name].tolist()] for name in across]
    return rates, down, across, ["|".join(kind) for kind in product(*labels)]


def _said(rates: np.ndarray) -> np.ndarray:
    """Rates to write out, with words where the table has none."""
    return np.where(np.isnan(rates), NO_RATE, rates.astype(object))


def is_number(labels: np.ndarray) -> bool:
    return np.asarray(labels).dtype.kind in "iuf"


__all__ = ["At", "BY_TIME", "CALLED", "GenerationalSheet", "InterestSheet", "IssueYearSheets", "Labels", "MarketSheet", "NO_LIMIT", "NO_RATE",
           "Reading",
           "SelectUltimateSheet", "SheetTable", "TOP", "annual_reading", "class_axes", "components", "first_age", "interest_sheet", "is_number",
           "joined",
           "lay_out", "longest_axis", "market_sheet", "market_terms", "rate_sheets", "two_ways"]
