"""
amw.audit.step_sheets
=====================
**How a calculation is laid out so that it can be followed: one step in each cell, with what it does beside it in words.**

Inputs : the steps a workbook module gives, each with its formula and its words.
Calc   : none of its own.
Outputs: - `NamedCells`: a sheet with a line for each thing worked out once: what it is, its value, the name formulas use for it, and how
           it is worked out; `CaseCells`: the same for several policies side by side;
         - `StepSheet`: a sheet with a row for each month or policy year and a column for each step. Its formula is the same in every
           row, and a line above the heading says what it does;
         - `LineSheet`: the same on its side: a line for each step, with what it does beside it, and a column for each case.

         They put their steps on the `Formula list`, and what can be changed on the `Input map`.

Upstream  : `sheets`.
Downstream: `table_sheets` (the steps that read a rate table), `policy_sheets`, and the workbooks for one policy at a time.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from xlsxwriter.utility import xl_col_to_name, xl_rowcol_to_cell

from .sheets import Book, Grid, Listed, fill, renamed, tidy, with_step

#: The first row with figures on every sheet of rates, policies, months or years.
TOP = 6

#: The rows `[2:5]` of a column that a formula reads, or the row `[2]`; with a `$` they are held in place.
_ROWS = re.compile(r"\[(\$?)(\d+)(?::(\d+))?\]$")
#: What the end of a key says about where its cell is.
_ENDING = re.compile(r"_(?:(\d+)_before|before|after|all|so_far)$")
#: A formula: the same in every row, or, where a range grows or moves from row to row, what gives the one of a row.
Formula = Union[str, Callable[[int], str]]


@dataclass(frozen=True)
class Term:
    """Something worked out once: the name of its cell, what it is, its formula, its kind of figure, and how it is worked out."""

    name: str
    label: str
    formula: str
    kind: str = "integer"
    how: str = ""

    def renamed(self, names: Mapping[str, str]) -> "Term":
        """The same with the names in `names` for its own, and for those it reads."""
        return replace(self, name=names.get(self.name, self.name), formula=renamed(self.formula, names))


@dataclass(frozen=True)
class Given:
    """An input with a line of its own: the name of its cell, what it is, its value, its kind of figure, what it does, and what it can be picked
    from."""

    name: str
    label: str
    value: Any
    kind: str
    how: str = ""
    choices: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Col:
    """A step with a column of its own. In its formula `{key}` is the cell of the same row in the column of that key, `{key_before}` and
    `{key_after}` the ones a row up and a row down, `{key_3_before}` the one three rows up, `{key_all}` the whole column, `{key_so_far}` the column
    down to this row, `{key[2:5]}` its rows 2 to 5, counted from 0, `{key[$2]}` its row 2 held in place as the formula is copied, and `{t}` the
    number of the row. A sheet's name in front, as in `{rates.key}`, reads another sheet. `first` is the formula of an opening row (the one
    numbered 0, unless `StepSheet` says others), where it differs: none leaves it empty. A column with no formula has values of its own
    (`StepSheet.fill_in`), and a row for which a function gives none has an empty cell. `again` is the step of the column before it once more, at
    another term or age: the `Formula list` has it once. A formula that works on whole ranges is an `array`. `width` is for a column that is not as
    wide as the others. `shows` is the row, counted from 0, whose formula the `Formula list` has, where the first is no good example of them: that
    of a sum which takes in more in each row, say."""

    key: str
    heading: str
    kind: str
    words: str
    formula: Formula
    first: Optional[Formula] = None
    again: bool = False
    array: bool = False
    width: Optional[float] = None
    shows: int = 0


@dataclass(frozen=True)
class Part:
    """Columns side by side under a title, and the engine's step they do (`docs/formula-map.md`)."""

    title: str
    step: str
    columns: Tuple[Col, ...]

    def renamed(self, names: Mapping[str, str]) -> "Part":
        """The same with the names in `names` for those that its formulas read."""
        def one(formula: Formula) -> Formula:
            return renamed(formula, names) if isinstance(formula, str) else lambda row: renamed(formula(row), names)
        return replace(self, columns=tuple(replace(column, formula=one(column.formula), first=None if column.first is None else one(column.first))
                                           for column in self.columns))


@dataclass(frozen=True)
class Columns:
    """Cells of other kinds of sheet, such as the columns of an input table, that the formulas of a `StepSheet` read by key as they read another
    `StepSheet`. A block of several columns stands for its cells in the same row."""

    grids: Mapping[str, Grid]


class NamedCells:
    """A sheet with a line for each term or assumption: what it is, its value in a cell with a name, that name, and how it is worked out."""

    def __init__(self, book: Book, name: str, kind: str, holds: str, note: str = "",
                 headings: Sequence[str] = ("Term", "Value", "Name", "How")) -> None:
        self.book, self.ws, self.row = book, book.sheet(name, kind, holds, note, (72, 28, 32, 110)), TOP
        self.names: List[str] = []
        self._title = self._step = ""
        book.headings(self.ws, TOP - 1, list(headings))
        self.ws.write_string(TOP - 1, 1, headings[1], book.figure_heading)
        self.ws.freeze_panes(TOP, 0)

    def part(self, title: str, step: str = "") -> None:
        """A heading over the lines that follow, and the engine's step they do."""
        self.row += self.row > TOP
        self.ws.write_string(self.row, 0, with_step(title, step), self.book.format(bold=True))
        self.row, self._title, self._step = self.row + 1, title, step

    def _line(self, name: str, label: str, how: str) -> Grid:
        cell = Grid(self.ws.name, self.row, 1)
        self.ws.write_string(self.row, 0, label)
        self.ws.write_string(self.row, 2, name)
        self.ws.write_string(self.row, 3, how)
        self.book.name(name, cell.at(fix="rc"))
        self.names.append(name)
        self.row += 1
        return cell

    def term(self, name: str, label: str, formula: str, kind: str = "integer", how: str = "") -> None:
        """One that is worked out."""
        cell = self._line(name, label, how)
        self.book.formula(self.ws, cell.top, 1, formula, self.book.format(kind, align="right"))
        self.book.lists(Listed(label, how, cell, tidy(self.book.on(self.ws, formula)), self._step, name=name, part=self._title))

    def terms(self, terms: Sequence[Term]) -> None:
        """Those of them that are not here yet."""
        for one in terms:
            if one.name not in self.names:
                self.term(one.name, one.label, one.formula, one.kind, one.how)

    def given(self, name: str, label: str, value: Any, kind: str, how: str = "", choices: Sequence[str] = ()) -> None:
        """One that is an input. `choices`: what it can be picked from."""
        cell = self._line(name, label, how)
        self.book.value(self.ws, cell.top, 1, value, self.book.format(kind, "input", align="right"))
        self.book.takes(name, label, cell)
        if choices:
            self.ws.data_validation(cell.top, 1, cell.top, 1, {"validate": "list", "source": list(choices)})

    def givens(self, inputs: Sequence[Given]) -> None:
        """Several of them."""
        for one in inputs:
            self.given(one.name, one.label, one.value, one.kind, one.how, one.choices)


class CaseCells:
    """The same for several cases side by side, such as the policies of a file: a line for each term and a column for each case. The name of a
    case's cell is the term's and the number of the case (`Months_left_3`), and its formula reads its own terms by those names."""

    def __init__(self, book: Book, name: str, holds: str, note: str, cases: Sequence[str]) -> None:
        self.book, self.ws, self.row = book, book.sheet(name, "calculation", holds, note, (64, 74, 30, *[18] * len(cases))), TOP
        self.cases, self._title, self._step = len(cases), "", ""
        self.names: List[str] = []
        book.headings(self.ws, TOP - 1, ["Term", "How", "Name, before the policy's number"])
        book.headings(self.ws, TOP - 1, cases, 3, figures=0)
        self.ws.freeze_panes(TOP, 1)

    part = NamedCells.part
    terms = NamedCells.terms

    def own(self, case: int, *later: str) -> Dict[str, str]:
        """The names of a case's own cells, by the term: those written so far, and those in `later`, which other sheets have."""
        return {name: f"{name}_{case}" for name in (*self.names, *later)}

    def _line(self, name: str, label: str, how: str) -> Grid:
        self.ws.write_string(self.row, 0, label)
        self.ws.write_string(self.row, 1, how)
        self.ws.write_string(self.row, 2, name)
        self.names.append(name)
        return Grid(self.ws.name, self.row, 3, 1, self.cases)

    def numbers(self, name: str, label: str, how: str) -> None:
        """The number of each case, counted from 1."""
        cells = self._line(name, label, how)
        for k in range(self.cases):
            self.ws.write_number(self.row, 3 + k, k + 1, self.book.format("integer"))
            self.book.name(f"{name}_{k + 1}", cells.at(0, k, "rc"))
        self.row += 1

    def term(self, name: str, label: str, formula: str, kind: str = "integer", how: str = "") -> None:
        """One that is worked out for each case."""
        cells = self._line(name, label, how)
        for k in range(self.cases):
            of_case = renamed(formula, self.own(k + 1))
            self.book.formula(self.ws, self.row, 3 + k, of_case, self.book.format(kind, align="right"))
            self.book.name(f"{name}_{k + 1}", cells.at(0, k, "rc"))
            if k == 0:
                self.book.lists(Listed(label, how, Grid(self.ws.name, self.row, 3), tidy(self.book.on(self.ws, of_case)), self._step,
                                       name=f"{name}_1", part=self._title))
        self.row += 1


class StepSheet:
    """A calculation sheet: a row for each month or policy year, numbered in its first column, and a column for each step. The numbers go up from
    `start`, or down to it on a sheet that `counts_down`. A column's `first` formula goes into the rows whose numbers are in `opening`. `listed`
    is what the `Read me` sheet says of it (`Book.sheet`): the steps of a sheet that is not listed are not on the `Formula list` either. `frozen` is
    how many columns stay in view."""

    def __init__(self, book: Book, name: str, holds: str, note: str, counts: str, parts: Sequence[Part], rows: int, width: float = 15,
                 height: int = 54, beside: Sequence[float] = (), kind: str = "calculation", start: int = 0, counts_down: bool = False,
                 listed: Optional[str] = None, frozen: int = 1, opening: Sequence[int] = (0,)) -> None:
        self.book, self.name, self.rows, self.parts, self.is_listed = book, name, rows, tuple(parts), listed != ""
        self.numbers = [start + (rows - 1 - row if counts_down else row) for row in range(rows)]
        self.opens = {row for row, number in enumerate(self.numbers) if number in opening}
        self.columns = [column for part in parts for column in part.columns]
        self.ws = book.sheet(name, kind, holds, note, (10, *[column.width or width for column in self.columns], *beside), listed)
        self.grids = {column.key: Grid(name, TOP, 1 + j, rows) for j, column in enumerate(self.columns)}
        self.number = Grid(name, TOP, 0, rows)
        book.headings(self.ws, TOP - 1, [counts, *[column.heading for column in self.columns]], figures=0)
        for column in self.columns:
            if column.kind == "label":
                self.ws.write_string(TOP - 1, self.grids[column.key].left, column.heading, book.heading)
        lines = max(-(-len(column.words) // int(1.4 * (column.width or width))) for column in self.columns)
        self.ws.set_row(TOP - 2, 11.5 * (lines + 1))
        self.ws.set_row(TOP - 1, height)
        for part in parts:
            first = self.grids[part.columns[0].key].left
            self.ws.write_string(TOP - 3, first, with_step(part.title, part.step), book.format(bold=True))
            said = ""
            for column in part.columns:                                          # the same words stand over the first of a row of columns only
                self.ws.write_string(TOP - 2, self.grids[column.key].left, "" if column.words == said else column.words, book.words)
                said = column.words
        self.ws.freeze_panes(TOP, frozen)

    def together(self, key: str, first: str, last: str) -> None:
        """Give the columns from `first` to `last` a key of their own, by which a formula reads them as one block."""
        left, right = self.grids[first].left, self.grids[last].left
        self.grids[key] = Grid(self.name, TOP, left, self.rows, right - left + 1)

    def _reader(self, name: str, others: Mapping[str, Union["StepSheet", Columns]]) -> Callable[[int], str]:
        """What a `{name}` stands for in the formula of a row."""
        sheet, _, key = name.rpartition(".")
        table, rows = others[sheet] if sheet else self, _ROWS.search(key)
        key = key[:rows.start()] if rows else key
        found = _ENDING.search(key)
        ending, key = (found[0], key[:found.start()]) if found else ("", key)
        grid = table.number if key == "t" and isinstance(table, StepSheet) else table.grids[key]
        front = grid.prefix if sheet else ""
        letter, last, top = xl_col_to_name(grid.left), xl_col_to_name(grid.left + grid.columns - 1), grid.top + 1
        if rows:
            held, end = rows[1], rows[3] or rows[2]
            cells = f"{front}{held}{letter}{held}{top + int(rows[2])}"
            return lambda row: cells if last == letter and end == rows[2] else f"{cells}:{held}{last}{held}{top + int(end)}"
        if ending == "_all":
            return lambda row: f"{front}${letter}${top}:${last}${top + grid.rows - 1}"
        if ending == "_so_far":
            return lambda row: f"{front}{letter}${top}:{last}{top + row}"
        moved = top + (1 if ending == "_after" else 0 if not found else -int(found[1] or 1))
        if grid.columns > 1:
            return lambda row: f"{front}{letter}{moved + row}:{last}{moved + row}"
        return lambda row: f"{front}{letter}{moved + row}"

    def fill_in(self, key: str, values: Sequence[Any]) -> None:
        """The values of a column that has no formula of its own; one that starts with = is a formula all the same."""
        fmt, cells = self.book.format(next(column.kind for column in self.columns if column.key == key)), self.grids[key]
        for row, value in enumerate(values):
            if isinstance(value, str) and value.startswith("="):
                self.ws.write_formula(cells.top + row, cells.left, "=" + tidy(value[1:]), fmt)
            else:
                self.book.value(self.ws, cells.top + row, cells.left, value, fmt)

    def write(self, **others: Union["StepSheet", Columns]) -> None:
        """Fill in every row. `others` are the sheets that formulas read, by the names they use for them."""
        for row, number in enumerate(self.numbers):
            self.ws.write_number(TOP + row, 0, number, self.book.format("integer"))
        for part in self.parts:
            for column in part.columns:
                if column.formula == "":
                    continue
                fmt = self.book.format(column.kind, align="right") if column.kind == "text" else self.book.format(column.kind)
                read: Dict[str, Callable[[int], str]] = {}

                def at(row: int, text: str) -> str:
                    return fill(text, lambda name: (read.get(name) or read.setdefault(name, self._reader(name, others)))(row))
                rules = [None if rule is None else tidy(rule) if isinstance(rule, str) else rule for rule in (column.formula, column.first)]
                shown: Dict[bool, str] = {}                                              # what the `Formula list` has: a row's, and an opening row's
                for row in range(self.rows):
                    opens = row in self.opens and rules[1] is not None
                    rule = rules[opens]
                    text = at(row, rule if isinstance(rule, str) else tidy(rule(row)))
                    if not text:
                        continue
                    if column.array:
                        self.ws.write_array_formula(TOP + row, self.grids[column.key].left, TOP + row, self.grids[column.key].left, f"{{={text}}}",
                                                    fmt)
                    else:
                        self.ws.write_formula(TOP + row, self.grids[column.key].left, "=" + text, fmt)
                    if opens not in shown or row == column.shows:
                        shown[opens] = text
                        first = row if not opens or len(shown) == 1 else first
                if self.is_listed and not column.again and shown:
                    self.book.lists(Listed(column.heading, column.words, Grid(self.name, TOP + first, self.grids[column.key].left),
                                           shown.get(False, ""), part.step, shown.get(True, ""), part=part.title))

    def find(self, key: str, row: str) -> str:
        """A column's figure in the row numbered by the formula `row`."""
        return f"INDEX({self.grids[key].block()},{row}+1)"

    def whole(self, key: str) -> str:
        """The whole column that a formula of another sheet calls `{sheet.key_all}`."""
        return self.grids[key.removesuffix("_all")].block()

    def grey_once(self, over: str) -> None:
        """Grey the rows for which the formula `over` is true, in which `{t}` stands for the row's number: those after the policy has ended."""
        rule = "=" + over.format(t=xl_rowcol_to_cell(TOP, 0, False, True))
        self.ws.conditional_format(TOP, 0, TOP + self.rows - 1, len(self.columns),
                                   {"type": "formula", "criteria": rule, "format": self.book.file.add_format({"font_color": "#BFBFBF"})})

    def beside(self, terms: Sequence[Term], step: str, top: int = 0, **others: Union["StepSheet", Columns]) -> None:
        """Terms worked out from the columns, to the right of them from the row `top` on: what each is, its value and its name. `{key}` in a
        formula is the first cell of a column. `others` are the other sheets that formulas read."""
        left = 2 + len(self.columns)
        self.book.headings(self.ws, TOP - 1 + top, ["Worked out from these columns", "Value", "Name"], left)
        self.ws.write_string(TOP - 1 + top, left + 1, "Value", self.book.figure_heading)
        for k, one in enumerate(terms):
            row, cell = TOP + top + k, Grid(self.name, TOP + top + k, left + 1)
            formula = fill(one.formula, lambda name: self._reader(name, others)(0))
            self.ws.write_string(row, left, one.label)
            self.ws.write_string(row, left + 2, one.name)
            self.book.formula(self.ws, row, left + 1, formula, self.book.format(one.kind))
            self.book.name(one.name, cell.at(fix="rc"))
            if self.is_listed:
                self.book.lists(Listed(one.label, one.how, cell, tidy(formula), step, name=one.name,
                                       part="Worked out from these columns"))


class DatedSheet(StepSheet):
    """A sheet of steps with `amounts` to the right of them, each in a column for every year-end, `dates` of them. In an amount's formula `{key}` is
    a step of the row, or another amount in the row at the same date; `{date}` is the year-end and `{no}` its number, which stands above it. The name
    `Year_end_list` has to exist. `numbered` are the numbers above the first amount."""

    def __init__(self, book: Book, name: str, holds: str, note: str, counts: str, parts: Sequence[Part], amounts: Sequence[Part], rows: int,
                 dates: int, start: int = 1, width: float = 14, frozen: int = 1, listed: Optional[str] = None,
                 opening: Sequence[int] = (0,)) -> None:
        self.dated = [(part.step, column) for part in amounts for column in part.columns]
        self.places = dates
        super().__init__(book, name, holds, f"{note} The number above a date is that of its year-end.".strip(), counts, parts, rows, width=width,
                         height=66, beside=[14] * (len(self.dated) * dates), start=start, listed=listed, frozen=frozen, opening=opening)
        left, date = 1 + len(self.columns), book.format("date", bold=True, bottom=1, bg_color="#E8EDF0", valign="top", align="right")
        for k, (step, column) in enumerate(self.dated):
            cells = self.grids[column.key] = Grid(name, TOP, left + k * dates, rows, dates)
            self.ws.write_string(TOP - 3, cells.left, f"{with_step(column.heading, step)}. {column.words}", book.format(bold=True))
            for d in range(dates):
                self.ws.write_number(TOP - 2, cells.left + d, d + 1, book.format("integer", font_color="#595959", valign="bottom"))
                self.ws.write_formula(TOP - 1, cells.left + d, f"=INDEX(Year_end_list, {xl_rowcol_to_cell(TOP - 2, cells.left + d)})", date)
        self.numbered = Grid(name, TOP - 2, left, 1, dates)

    def _in_a_row(self, name: str, others: Mapping[str, Union[StepSheet, Columns]]) -> Callable[[int, int], str]:
        """What a `{name}` stands for in an amount's formula, by row and date."""
        if name in ("no", "date"):
            return lambda row, left: f"{xl_col_to_name(left)}${TOP - 1 + (name == 'date')}"
        sheet, _, key = name.rpartition(".")
        if not sheet and key in {column.key for _, column in self.dated}:
            first = self.grids[key]
            return lambda row, left: f"{xl_col_to_name(first.left + (left - 1 - len(self.columns)) % self.places)}{TOP + 1 + row}"
        grid = self.number if key == "t" else (others[sheet] if sheet else self).grids[key]
        front, letter, last = grid.prefix if sheet else "", xl_col_to_name(grid.left), xl_col_to_name(grid.left + grid.columns - 1)
        if grid.columns > 1:
            return lambda row, left: f"{front}${letter}{TOP + 1 + row}:${last}{TOP + 1 + row}"
        return lambda row, left: f"{front}${letter}{TOP + 1 + row}"

    def write(self, **others: Union[StepSheet, Columns]) -> None:
        """Fill in the steps, then the amounts at every date."""
        super().write(**others)
        for step, column in self.dated:
            assert isinstance(column.formula, str)
            cells, text, fmt = self.grids[column.key], tidy(column.formula), self.book.format(column.kind)
            read: Dict[str, Callable[[int, int], str]] = {}

            def at(row: int, left: int) -> str:
                return fill(text, lambda name: (read.get(name) or read.setdefault(name, self._in_a_row(name, others)))(row, left))
            for row in range(self.rows):
                for left in range(cells.left, cells.left + self.places):
                    self.ws.write_formula(TOP + row, left, "=" + at(row, left), fmt)
            if self.is_listed:
                self.book.lists(Listed(column.heading, column.words, cells, at(0, cells.left), step))


class LineSheet:
    """A calculation sheet with a line for each step and a column for each case, such as a valuation. What a step does stands beside it, in the
    second column. In a formula `{key}` is the cell of the same column in the line of that key; a sheet's name in front reads another sheet."""

    def __init__(self, book: Book, name: str, holds: str, note: str, parts: Sequence[Part], heads: Sequence[str], width: float = 13) -> None:
        self.book, self.name, self.parts, self.columns = book, name, tuple(parts), len(heads)
        self.ws = book.sheet(name, "calculation", holds, note, (54, 72, *[width] * len(heads)))
        book.headings(self.ws, TOP - 1, ["Step", "What it does"])
        book.headings(self.ws, TOP - 1, heads, 2, figures=0)
        self.ws.freeze_panes(TOP, 2)
        self.grids: Dict[str, Grid] = {}
        self.after = TOP
        for part in parts:
            self.title(with_step(part.title, part.step))
            for column in part.columns:
                self.grids[column.key] = Grid(name, self.after, 2, 1, self.columns)
                self.ws.write_string(self.after, 0, column.heading)
                self.ws.write_string(self.after, 1, column.words, book.words)
                self.after += 1

    def title(self, text: str, words: str = "") -> int:
        """A title on the next free line, with a blank one before it. Gives back the row after it."""
        self.after += self.after > TOP
        self.ws.write_string(self.after, 0, text, self.book.format(bold=True))
        self.ws.write_string(self.after, 1, words, self.book.words)
        self.after += 1
        return self.after

    def write(self, **others: StepSheet) -> None:
        """Fill in every line that has a formula. `others` are the sheets that formulas read, by the names they use for them."""
        for part in self.parts:
            for line in part.columns:
                if line.formula:
                    grid = self.grids[line.key]

                    def at(j: int) -> str:
                        def cell(name: str) -> str:
                            sheet, _, key = name.rpartition(".")
                            return others[sheet].whole(key) if sheet else self.grids[key].at(0, j)
                        return fill(line.formula, cell)
                    for j in range(self.columns):
                        self.book.formula(self.ws, grid.top, grid.left + j, at(j),
                                          self.book.format(line.kind, align="right") if line.kind == "text" else self.book.format(line.kind))
                    self.book.lists(Listed(line.heading, line.words, Grid(self.name, grid.top, grid.left), tidy(self.book.on(self.ws, at(0))),
                                           part.step, part=part.title))


__all__ = ["CaseCells", "Col", "Columns", "DatedSheet", "Given", "LineSheet", "NamedCells", "Part", "StepSheet", "TOP", "Term"]
