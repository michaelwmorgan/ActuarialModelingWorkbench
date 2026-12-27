"""
amw.audit.sheets
================
**What every workbook of this package shares: its look, how its formulas are written, and the sheets that document and check it.**

Inputs : what a workbook module writes: tables, steps with their formulas, notes. And where its inputs enter the engine (`input_map`).
Calc   : none. Each number a workbook works out is an Excel formula written by its own module. `Grid` turns a block of cells into the
         references those formulas use, `fill` puts them in place of the names in a formula, and `tidy` spaces it out.
Outputs: an .xlsx file. It opens with four sheets that document it:

           - Read me: what the workbook does, how to use it and trace it, and what each sheet holds;
           - Input map: every input, where it is set and the line of code where it enters the engine;
           - Formula list: every step once, with its sheet and part, what it does in words, its formula and its step in the engine;
           - Engine steps: the lines of the engine's code for each of those steps.

         It ends with a `Check` sheet that compares its results with the engine's. Cells to change are blue on yellow, formulas are
         black, and figures that come from the engine, for comparison only, are grey.

Upstream  : the workbook modules of `amw.audit` (`ltc`, `bonds` and the others); `input_map` and `engine_code`.
Downstream: Excel, which works the formulas out when it opens the file; `recalculate`, which has them worked out again and reads the
            `Check` sheet.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import xlsxwriter
from xlsxwriter.exceptions import FileCreateError
from xlsxwriter.utility import xl_rowcol_to_cell
from xlsxwriter.worksheet import Worksheet

from .engine_code import engine_steps
from .input_map import Entry, find

#: A result ties to the engine's when their largest difference is no more than this share of it.
TIES_WITHIN = 1e-9
#: The most lines a `Check` sheet can have: `recalculate` reads that many.
CHECK_LINES = 200

#: Number formats by kind of figure. A dash is a zero.
NUMBERS = {
    "dollars": '#,##0;(#,##0);"-"', "cents": '#,##0.00;(#,##0.00);"-"', "millions": '#,##0.00,,;(#,##0.00,,);"-"',
    "lives": '#,##0.000000;-#,##0.000000;"-"', "rate": '0.0000%;-0.0000%;"-"', "percent": '0.0%;-0.0%;"-"', "factor": '0.000000;-0.000000;"-"',
    "number": '#,##0.00;-#,##0.00;"-"', "integer": "0", "date": "yyyy-mm-dd", "text": "General", "label": "General", "tiny": '0.0E+00;-0.0E+00;"-"',
}
_ROLES: Dict[str, Dict[str, Any]] = {
    "calc": {}, "input": {"font_color": "#0000FF", "bg_color": "#FFF9DB"}, "engine": {"font_color": "#7F7F7F"},
    "total": {"bold": True, "top": 1},
}
_LINES = ("#1F4E79", "#C55A11", "#2E7D32")
_LINK = {"font_color": "#1F4E79", "underline": 1}
_HOW_TO_TRACE = (
    "Each sheet of steps says above every heading what its column does. The formula is the same down a column, except where it has to differ: a "
    "first row that starts from an opening value, rows for different businesses, sets of blocks or stages, and sums that take in more months row "
    "by row.",
    "Select a cell and press Ctrl+[ to go to the cells it reads, and F5 then Enter to come back. Formulas > Evaluate Formula works it out piece by "
    "piece.",
    "A name in a formula is a cell or a table: pick it from the box to the left of the formula bar to go there.",
    "Formula list has every step once, with its step in the engine; Engine steps has the lines of code that do that step; Input map says where each "
    "input is set, and where it enters the engine.",
)
_TABS = {"input": "#F2C230", "calculation": "#9DB2BF", "result": "#2E7D32", "check": "#7F7F7F"}


class NotCovered(ValueError):
    """A workbook has no place for something it was given. Nothing is written."""


class _Sheet(Worksheet):
    """A worksheet that takes formulas as they come. The writer would look in each for some thirty newer functions that need a prefix
    in the file: these workbooks use none of them, and looking takes most of the time."""

    def _prepare_formula(self, formula: str, expand_future_functions: bool = False) -> str:
        return formula.lstrip("{=").rstrip("}")


# -- how formulas are written ------------------------------------------------------------------------------------------------------------------

_TEXT_COMMA_OR_SIGN = re.compile(r"""("[^"]*"|'[^']*')|,\s*|(?<=[\w)}%"\]])(?<![0-9]E)\s*(<=|>=|<>|[=<>+\-*/&])\s*""")
_NAME = re.compile(r"\{([\w.]+(?:\[\$?\d+(?::\d+)?\])?)\}")
_PLACE_TEXT_OR_WORD = re.compile(r"""\{[^}]*\}|"[^"]*"|\b[A-Z]\w*""")


def tidy(formula: str) -> str:
    """A formula with a space after each comma and on both sides of each sign, but not inside text or the name of a sheet."""
    def spaced(found: re.Match) -> str:
        return found[1] or (f" {found[2]} " if found[2] else ", ")
    return _TEXT_COMMA_OR_SIGN.sub(spaced, formula)


def as_name(text: str) -> str:
    """Words as the name of a cell can have them."""
    return re.sub(r"\W+", "_", text)


def with_step(title: str, step: str) -> str:
    """A title with the engine's step, or steps, after it."""
    return f"{title} (Step{'s' if ',' in step else ''} {step})" if step else title


def fill(formula: str, cell: Callable[[str], str]) -> str:
    """A formula with each `{name}` replaced by the cell of that name."""
    return _NAME.sub(lambda found: cell(found[1]), formula)


def renamed(formula: str, names: Mapping[str, str]) -> str:
    """A formula that reads other cells for some of its names: `names` has the new name for each."""
    return _PLACE_TEXT_OR_WORD.sub(lambda found: names.get(found[0], found[0]), formula)


@dataclass(frozen=True)
class Grid:
    """A block of cells, one unless `rows` and `columns` say more, to refer to in formulas. Rows and columns count from 0 at
    its top left cell.

    A reference keeps its row or its column in place when the formula is copied if `fix` has an
    "r" or a "c" in it."""

    sheet: str
    top: int
    left: int
    rows: int = 1
    columns: int = 1

    @property
    def prefix(self) -> str:
        """Its sheet's name, as a formula of another sheet has it."""
        return (self.sheet if self.sheet.isalnum() else f"'{self.sheet}'") + "!"

    def at(self, row: int = 0, column: int = 0, fix: str = "") -> str:
        """One cell."""
        return self.prefix + xl_rowcol_to_cell(self.top + row, self.left + column, "r" in fix, "c" in fix)

    def across(self, row: int, first: int = 0, last: Optional[int] = None, fix: str = "") -> str:
        """Part of a row, `first` to `last` included (by default all of it). `fix` of "f" holds only the
        first column, so that the range grows as the formula is copied to the right."""
        end = self.columns - 1 if last is None else last
        start = xl_rowcol_to_cell(self.top + row, self.left + first, "r" in fix, "c" in fix or "f" in fix)
        return f"{self.prefix}{start}:{xl_rowcol_to_cell(self.top + row, self.left + end, 'r' in fix, 'c' in fix)}"

    def down(self, column: int = 0, first: int = 0, last: Optional[int] = None) -> str:
        """Part of a column, `first` to `last` included (by default all of it), held in place."""
        return self.block(first, column, last, column)

    def so_far(self, row: int, column: int = 0) -> str:
        """A column from its top down to `row`: the range grows as the formula is copied down."""
        return (self.prefix + xl_rowcol_to_cell(self.top, self.left + column, True, True) + ":"
                + xl_rowcol_to_cell(self.top + row, self.left + column, False, True))

    def block(self, first_row: int = 0, first_column: int = 0, last_row: Optional[int] = None, last_column: Optional[int] = None) -> str:
        """A rectangle, held in place: by default all of it."""
        end_row, end_column = self.rows - 1 if last_row is None else last_row, self.columns - 1 if last_column is None else last_column
        return (self.prefix + xl_rowcol_to_cell(self.top + first_row, self.left + first_column, True, True) + ":"
                + xl_rowcol_to_cell(self.top + end_row, self.left + end_column, True, True))


@dataclass(frozen=True)
class Listed:
    """A line of the `Formula list`: a step, what it does, its formula in one of its cells, that cell, the engine's step, the formula it opens
    with when that differs, the name of its cell when it has one, and the title of the part of its sheet that it is in."""

    heading: str
    words: str
    cell: Grid
    formula: str
    step: str = ""
    opening: str = ""
    name: str = ""
    part: str = ""


@dataclass(frozen=True)
class Taken:
    """An input of a workbook: its key in the input map, what it is called here, and its cells."""

    key: str
    label: str
    cells: Grid


def largest(cells: str) -> str:
    """The formula for the largest figure of a range, whatever its sign."""
    return f"MAX(MAX({cells}),-MIN({cells}))"


@dataclass(frozen=True)
class Comparison:
    """A line of the `Check` sheet: what is compared, and formulas for the largest difference from the
    engine's figures and for the size of what is compared. A size under `least` counts as `least`: more than
    1 for dollars that are the difference of large amounts, which rounding can leave a trace of."""

    what: str
    difference: str
    size: str
    least: float = 1.0


class Book:
    """A workbook being written.

    Parameters
    ----------
    path
        Where to write it.
    title, purpose
        What the `Read me` sheet says it is.
    how_to
        How to use it: a line for each step.
    sources
        Where its rules and numbers come from: a line for each.
    inputs
        Where each of its inputs is set and enters the engine (`input_map`).
    """

    def __init__(self, path: Union[str, Path], title: str, purpose: str, how_to: Sequence[str], sources: Sequence[str] = (),
                 inputs: Sequence[Entry] = ()) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = xlsxwriter.Workbook(str(self.path), {"default_format_properties": {"font_name": "Arial", "font_size": 10}})
        self.title, self.purpose, self.how_to, self.sources = title, purpose, list(how_to), list(sources)
        self._formats: Dict[Tuple, Any] = {}
        self._sheets: List[Tuple[str, str, str]] = []
        self._read_me = self.file.add_worksheet("Read me", worksheet_class=_Sheet)
        self._entries, self._taken, self._listed = tuple(inputs), [], []
        self._input_map = self.sheet("Input map", "check", "Every input of this workbook: where it is set, and where it enters the engine.",
                                     "The files are in src/amw, unless they start with inputs. The line numbers are those of the engine that wrote "
                                     "this workbook. An input that enters at several lines has a row for each.", (50, 27, 34, 60, 60, 92, 10))
        self._formula_list = self.sheet("Formula list", "check",
                                        "Every step of this workbook once: what it does, its formula and its step in the engine.",
                                        "Each step's link goes to the cell whose formula is shown. The other cells of its column do the same "
                                        "step for their own rows.", (24, 40, 46, 26, 72, 100, 60, 9))
        self._engine_steps = self.sheet("Engine steps", "check", "The lines of the engine's code that do each step this workbook works out again.",
                                        "The files are in src/amw. docs/formula-map.md has the formulas.", (9, 110, 52, 44))

    # -- formats -----------------------------------------------------------

    def format(self, kind: str = "text", role: str = "calc", **more: Any) -> Any:
        """The format of a figure of this `kind` (`NUMBERS`) in this `role` (input, calc, engine, total)."""
        key = (kind, role, tuple(sorted(more.items())))
        if key not in self._formats:
            self._formats[key] = self.file.add_format({"num_format": NUMBERS[kind], **_ROLES[role], **more})
        return self._formats[key]

    @property
    def heading(self) -> Any:
        """The format of a column heading."""
        return self.format("text", "calc", bold=True, bottom=1, bg_color="#E8EDF0", text_wrap=True, valign="top")

    @property
    def figure_heading(self) -> Any:
        """The format of the heading of a column of figures."""
        return self.format("text", "calc", bold=True, bottom=1, bg_color="#E8EDF0", text_wrap=True, valign="top", align="right")

    # -- sheets ------------------------------------------------------------

    def sheet(self, name: str, kind: str, holds: str, note: str = "", widths: Sequence[float] = (), listed: Optional[str] = None) -> Worksheet:
        """A new sheet: its `kind` (input, calculation, result or check) colours the tab, and `holds` is what
        the `Read me` sheet and its own first line say it has. `listed` is what the `Read me` sheet says instead: nothing, for one of several
        sheets that are alike."""
        ws = self.file.add_worksheet(name, worksheet_class=_Sheet)
        ws.set_tab_color(_TABS[kind])
        ws.hide_gridlines(2)
        ws.write_string(0, 0, name, self.format("text", bold=True, font_size=13))
        ws.write_string(1, 0, holds, self.format("text", italic=True, font_color="#595959"))
        if note:
            ws.write_string(2, 0, note, self.format("text", italic=True, font_color="#595959"))
        for column, width in enumerate(widths):
            ws.set_column(column, column, width)
        if listed != "":
            self._sheets.append((name, kind, listed or holds))
        return ws

    def headings(self, ws: Worksheet, row: int, labels: Sequence[Any], left: int = 0, figures: Optional[int] = None) -> None:
        """A row of column headings. From the column `figures` on they stand to the right, over the figures below them."""
        for column, label in enumerate(labels):
            ws.write(row, left + column, label, self.heading if figures is None or column < figures else self.figure_heading)

    @property
    def words(self) -> Any:
        """The format of what a column does, over its heading."""
        return self.format("text", "calc", text_wrap=True, italic=True, font_color="#595959", valign="top", font_size=8)

    def lists(self, step: Listed) -> None:
        """Add a step to the `Formula list`."""
        self._listed.append(step)

    def takes(self, key: str, label: str, cells: Grid) -> None:
        """Say that cells are an input: the `Input map` then has where it is set and where it enters the engine."""
        self._taken.append(Taken(key, label, cells))

    def name(self, name: str, cells: str) -> None:
        """Give cells a name to use in formulas."""
        self.file.define_name(name, "=" + cells)

    def choice(self, ws: Worksheet, row: int, label: str, value: Any, kind: str, name: str, source: Any = None) -> None:
        """A cell to change, with its label before it and a name for formulas. `source`: what it can be chosen from."""
        ws.write_string(row, 0, label, self.format("text", bold=True))
        cell = Grid(ws.name, row, 1)
        self.values(ws, cell, [value], kind)
        self.name(name, cell.at(fix="rc"))
        self.takes(name, label, cell)
        if source is not None:
            ws.data_validation(row, 1, row, 1, {"validate": "list", "source": source})

    def values(self, ws: Worksheet, grid: Grid, values: Any, kind: str = "text", role: str = "input") -> None:
        """Fill a block with numbers or text; a missing value leaves its cell empty."""
        cells, fmt = np.asarray(values, dtype=object).reshape(grid.rows, grid.columns), self.format(kind, role)
        for i in range(grid.rows):
            for j in range(grid.columns):
                self.value(ws, grid.top + i, grid.left + j, cells[i, j], fmt)

    def formula(self, ws: Worksheet, row: int, column: int, text: str, fmt: Any = None) -> None:
        """One formula, spaced out. A reference to a cell of the same sheet loses the sheet's name."""
        ws.write_formula(row, column, "=" + tidy(self.on(ws, text)), fmt or self.format())

    @staticmethod
    def on(ws: Worksheet, text: str) -> str:
        """A formula as it is written on a sheet: without that sheet's own name."""
        return text.replace((ws.name if ws.name.isalnum() else f"'{ws.name}'") + "!", "")

    @staticmethod
    def value(ws: Worksheet, row: int, column: int, value: Any, fmt: Any) -> None:
        """One number, text or date."""
        if value is None or value is pd.NaT or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            ws.write_blank(row, column, None, fmt)
        elif isinstance(value, (pd.Timestamp, np.datetime64)):
            ws.write_datetime(row, column, pd.Timestamp(value).to_pydatetime(), fmt)
        elif isinstance(value, str):
            ws.write_string(row, column, value, fmt)
        else:
            ws.write_number(row, column, float(value), fmt)

    def lines(self, ws: Worksheet, at: str, title: str, dates: str, series: Sequence[Tuple[str, str]], numbers: str, by_date: bool = True,
              every: int = 5) -> None:
        """A chart of up to three `series` (a name and its cells) by date, labelled `every` so many years, or by month number, at the
        cell `at`."""
        chart = self.file.add_chart({"type": "line"})
        for (name, cells), colour in zip(series, _LINES):
            chart.add_series({"name": name, "categories": "=" + dates, "values": "=" + cells, "line": {"color": colour, "width": 1.75}})
        chart.set_title({"name": title, "name_font": {"size": 11}, "overlay": False})
        axis = {"date_axis": True, "num_format": "yyyy", "major_unit": every,
                "major_unit_type": "years"} if by_date else {"interval_unit": 12, "interval_tick": 12, "name": "Month"}
        chart.set_x_axis({**axis, "line": {"color": "#BFBFBF"}, "label_position": "low"})
        chart.set_y_axis({"num_format": numbers, "major_gridlines": {"visible": True, "line": {"color": "#E3E3E3"}}, "line": {"none": True}})
        chart.set_legend({"position": "bottom"} if len(series) > 1 else {"none": True})
        chart.set_size({"width": 860, "height": 340})
        ws.insert_chart(at, chart)

    def bars(self, ws: Worksheet, at: str, title: str, names: str, series: Sequence[Tuple[str, str]]) -> None:
        """A chart of up to three `series` side by side for each of `names`, in millions, at the cell `at`."""
        chart = self.file.add_chart({"type": "column"})
        for (name, cells), colour in zip(series, _LINES):
            chart.add_series({"name": name, "categories": "=" + names, "values": "=" + cells, "fill": {"color": colour}, "gap": 80})
        chart.set_title({"name": title, "name_font": {"size": 11}, "overlay": False})
        chart.set_x_axis({"text_axis": True, "line": {"color": "#BFBFBF"}, "label_position": "low"})
        chart.set_y_axis({"num_format": "#,##0.0,,", "major_gridlines": {"visible": True, "line": {"color": "#E3E3E3"}}, "line": {"none": True}})
        chart.set_legend({"position": "bottom"})
        chart.set_size({"width": 640, "height": 320})
        ws.insert_chart(at, chart)

    # -- the end -----------------------------------------------------------

    def check(self, comparisons: Sequence[Comparison]) -> None:
        """The `Check` sheet: each comparison with the engine, and whether all of them tie."""
        ws = self.sheet("Check", "check", "How far the results of this workbook are from the engine's.",
                        "The engine's figures are for the inputs as this file was written. Change an input and the differences show what the change "
                        "does.", (70, 18, 20, 16, 12))
        if len(comparisons) > CHECK_LINES:
            raise ValueError(f"A Check sheet has {CHECK_LINES} lines at most, and this one would have {len(comparisons)}.")
        self.headings(ws, 5, ["What is compared", "Largest difference", "Size of what is compared", "Share of it", "Result"])
        share = Grid("Check", 6, 3, len(comparisons))
        for i, one in enumerate(comparisons):
            row = 6 + i
            ws.write_string(row, 0, one.what)
            ws.write_formula(row, 1, "=" + tidy(one.difference), self.format("tiny"))
            ws.write_formula(row, 2, "=" + tidy(one.size), self.format("cents"))
            ws.write_formula(row, 3, f"={xl_rowcol_to_cell(row, 1)}/MAX({xl_rowcol_to_cell(row, 2)},{one.least:g})", self.format("tiny"))
            ws.write_formula(row, 4, f'=IF({xl_rowcol_to_cell(row, 3)}<={TIES_WITHIN},"ties","differs")', self.format("text", bold=True))
        ws.write_string(3, 0, "All of them", self.format("text", bold=True))
        ws.write_formula(3, 3, f"=MAX({share.down()})", self.format("tiny", bold=True))
        ws.write_formula(3, 4, f'=IF(D4<={TIES_WITHIN},"ties","differs")', self.format("text", bold=True))
        for text, colour in (("ties", "#C6EFCE"), ("differs", "#FFC7CE")):
            ws.conditional_format(3, 4, 6 + len(comparisons), 4,
                                  {"type": "cell", "criteria": "==", "value": f'"{text}"', "format": self.file.add_format({"bg_color": colour})})

    def close(self) -> Path:
        """Write the sheets that document the workbook, and the file."""
        self._write_input_map()
        self._write_formula_list()
        self._write_engine_steps()
        self._write_read_me()
        try:
            self.file.close()
        except FileCreateError as error:
            raise PermissionError(f"{self.path} could not be written. If it is open in another program, close it there first.") from error
        return self.path

    def _write_input_map(self) -> None:
        """A row for each input, and one more for each further place it enters the engine at: there its words are grey."""
        ws, wrap = self._input_map, self.format("text", text_wrap=True, valign="top")
        grey, link = self.format("text", text_wrap=True, valign="top",
                                 font_color="#A6A6A6"), self.format("text", valign="top", text_wrap=True, **_LINK)
        code = self.format("text", valign="top", text_wrap=True, font_name="Consolas", font_size=9)
        self.headings(ws, 5, ["Input", "Its name", "Its cells", "Where it is set", "Where it enters the engine", "The line there", "Step"])
        row = 6
        for one in self._taken:
            entry, cells = find(self._entries, one.key), one.cells
            words, name = one.label if "*" in entry.key else entry.what, one.key.split(".")[-1]
            at = cells.at() if cells.rows * cells.columns == 1 else cells.block().replace("$", "")
            set_in = entry.set_in.replace("`", "") + (f". {entry.set_at.where}" if entry.set_at else "")
            for k, (where, line) in enumerate([(place.where, place.code) for place in entry.places] or [("", "")]):
                fmt = grey if k else wrap
                for column, text in ((0, words), (1, name), (3, set_in), (6, entry.step)):
                    ws.write_string(row, column, text, fmt)
                ws.write_url(row, 2, f"internal:{at}", fmt if k else link, at)
                ws.write_string(row, 4, where, wrap)
                ws.write_string(row, 5, line, code)
                ws.set_row(row, 13.5 * max(-(-len(text) // room) for text, room in ((words, 52), (name, 28), (at, 36), (set_in, 64), (where, 64),
                                                                                   (line, 92), (entry.step, 10), (" ", 1))))
                row += 1
        ws.freeze_panes(6, 1)
        ws.autofilter(5, 0, row - 1, 6)

    def _write_formula_list(self) -> None:
        ws, look = self._formula_list, {"valign": "top", "text_wrap": True}
        wrap, link = self.format("text", **look), self.format("text", **look, **_LINK)
        code = self.format("text", **look, font_name="Consolas", font_size=9)
        self.headings(ws, 5, ["Sheet", "Part of the sheet", "Step", "Its name", "What it does", "Formula", "In its first row, when that differs",
                              "Engine step"])
        for row, one in enumerate(self._listed, start=6):
            ws.write_string(row, 0, one.cell.sheet, wrap)
            ws.write_string(row, 1, one.part, wrap)
            ws.write_url(row, 2, f"internal:{one.cell.at()}", link, one.heading)
            ws.write_string(row, 3, one.name, wrap)
            ws.write_string(row, 4, one.words, wrap)
            ws.write_string(row, 5, "=" + one.formula, code)
            if one.opening:
                ws.write_string(row, 6, "=" + one.opening, code)
            ws.write_string(row, 7, one.step, wrap)
            ws.set_row(row, 13.5 * max(1, *(-(-len(text) // room) for text, room in ((one.part, 46), (one.heading, 52), (one.name, 28),
                                                                                     (one.words, 84), (one.formula, 101), (one.opening, 60)))))
        ws.freeze_panes(6, 3)
        ws.autofilter(5, 0, 5 + len(self._listed), 7)

    def _write_engine_steps(self) -> None:
        """The comments in the engine's code that say which step a line is, for the steps of the `Formula list` and the `Input map`."""
        ws, wrap = self._engine_steps, self.format("text", text_wrap=True, valign="top")
        texts = [*[one.step for one in self._listed], *[find(self._entries, one.key).step for one in self._taken]]
        steps = {step for text in texts for step in re.split(r"[ ,]+", text) if step}
        self.headings(ws, 5, ["Step", "What it does", "Where", "Function"])
        for row, line in enumerate((one for one in engine_steps() if one.step in steps), start=6):
            for column, text in enumerate((line.step, line.words, line.where, line.function)):
                ws.write_string(row, column, text, wrap)
        ws.freeze_panes(6, 1)

    def _write_read_me(self) -> None:
        ws, bold, wrap = self._read_me, self.format("text", bold=True, valign="top"), self.format("text", text_wrap=True, valign="top")
        ws.hide_gridlines(2)
        ws.set_column(0, 0, 30)
        ws.set_column(1, 1, 110)
        ws.write_string(0, 0, self.title, self.format("text", bold=True, font_size=15))
        ws.merge_range(1, 0, 1, 1, self.purpose, wrap)
        ws.set_row(1, 15 * (1 + len(self.purpose) // 135))
        row = 3
        for heading, lines in (("How to use it", self.how_to), ("How to trace a figure", _HOW_TO_TRACE), ("Sources", self.sources)):
            if lines:
                ws.write_string(row, 0, heading, bold)
                for line in lines:
                    ws.write_string(row, 1, line, wrap)
                    ws.set_row(row, 14 * (1 + len(line) // 118))
                    row += 1
                row += 1
        ws.write_string(row, 0, "Colours", bold)
        for text, role in (("A number or text you can change", "input"), ("A formula", "calc"),
                           ("A figure from the engine, for comparison", "engine")):
            ws.write_string(row, 1, text, self.format("text", role))
            row += 1
        row += 1
        self.headings(ws, row, ["Sheet", "What it holds"])
        for name, _, holds in self._sheets:
            row += 1
            ws.write_url(row, 0, f"internal:'{name}'!A1", self.format("text", **_LINK), name)
            ws.write_string(row, 1, holds, wrap)


__all__ = ["Book", "CHECK_LINES", "Comparison", "Grid", "Listed", "NotCovered", "TIES_WITHIN", "as_name", "fill", "largest", "renamed", "tidy",
           "with_step"]
