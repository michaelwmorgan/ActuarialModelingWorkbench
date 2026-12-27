"""
amw.audit.company_sheets
========================
**The sheets that the workbooks of a whole company share: the lists to choose from, amounts by block and year-end, and the comparison with the
engine.**

Inputs : a company's blocks, scenarios and year-ends (`Dates`), and the engine's tables for each block and the company.
Calc   : in Excel, the workbook's figures less the engine's for the scenario chosen.
Outputs: - `lists_sheet`: the sheet `Lists`, and `place_terms`, the numbers of what is chosen from it;
         - `input_table`: a sheet with a row for each block, scenario and year-end;
         - `engine_sheet` and `difference_sheet`: the sheets `Engine` and `Difference`, and their lines of the `Check` sheet.

Upstream  : `sheets`, `step_sheets`.
Downstream: `capital`, `us_capital`, `bermuda_capital`, `statements` and `dividends`.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .sheets import Book, Comparison, Grid, largest
from .step_sheets import TOP, Col, Columns, Part, StepSheet, Term


@dataclass(frozen=True)
class Dates:
    """The blocks, scenarios and year-ends of a workbook, in the order of its lists; `months` are the year-ends as months of the projection."""

    blocks: Sequence[str]
    scenarios: Sequence[str]
    dates: Sequence[pd.Timestamp]
    months: np.ndarray

    @property
    def by_block(self) -> int:
        """The rows of one block in a table with a row for each block, scenario and year-end."""
        return len(self.scenarios) * len(self.dates)


# ---------------------------------------------------------------------------
# What is chosen from
# ---------------------------------------------------------------------------

def lists_sheet(book: Book, lists: Sequence[Tuple[str, str, Sequence[Any], str]]) -> None:
    """The sheet `Lists`: what the choices are picked from. Each list has a heading, the name formulas use for it, its values and their kind."""
    ws = book.sheet("Lists", "calculation",
                    "What the choices are picked from. A number of a scenario, a year-end or a block counts down these lists.",
                    widths=(6, *[28] * len(lists)))
    book.headings(ws, TOP - 1, ["No.", *[heading for heading, _, _, _ in lists]])
    for i in range(max(len(values) for _, _, values, _ in lists)):
        ws.write_number(TOP + i, 0, i + 1, book.format("integer"))
    for j, (_, name, values, kind) in enumerate(lists):
        cells = Grid("Lists", TOP, 1 + j, len(values))
        book.values(ws, cells, values, kind, "calc")
        book.name(name, cells.block())
        ws.write_string(TOP - 2, 1 + j, name, book.words)
    ws.freeze_panes(TOP, 1)


def place_terms(chosen: Sequence[Tuple[str, str, str, str]]) -> List[Term]:
    """What the choices stand for in the tables: the number of each of `chosen`, given as its name, what it is, the name of the choice and the list it
    is on; then how many scenarios and year-ends there are, and the rows of a block that come before the scenario chosen."""
    return [
        *(Term(name, what, f"MATCH({choice},{listed},0)", how="Its place on Lists.") for name, what, choice, listed in chosen),
        Term("Scenarios", "How many scenarios there are", "COUNTA(Scenario_list)", how="Counted on Lists."),
        Term("Year_ends", "How many year-ends there are", "COUNT(Year_end_list)", how="Counted on Lists."),
        Term("Scenario_start", "Rows of a block before the scenario chosen", "(Scenario_no-1)*Year_ends",
             how="An input table has a row for each year-end of each scenario: those of the scenarios before it.")]


def input_table(book: Book, sheet: str, holds: str, note: str, of: Dates, columns: Sequence[Tuple[str, str]], rows: Mapping[str, pd.DataFrame],
                left_out: Sequence[str] = (), who: str = "Block") -> Columns:
    """An input sheet with a row for each block, scenario and year-end, and a column for each of `columns`: the engine's and its heading. The input
    map has an entry for each, but for those in `left_out`. A figure a block does not have is left empty."""
    ws = book.sheet(sheet, "input", holds, note, (22, 16, 13, *[17] * len(columns)))
    book.headings(ws, TOP - 1, [who, "Scenario", "Year-end", *[heading for _, heading in columns]], figures=3)
    ws.set_row(TOP - 1, 54)
    keys = [[block, scenario, date] for block in of.blocks for scenario in of.scenarios for date in of.dates]
    book.values(ws, Grid(sheet, TOP, 0, len(keys), 2), [k[:2] for k in keys], role="calc")
    book.values(ws, Grid(sheet, TOP, 2, len(keys)), [k[2] for k in keys], "date", role="calc")
    grids = {name: Grid(sheet, TOP, 3 + j, len(keys)) for j, (name, _) in enumerate(columns)}
    nothing = np.full(of.by_block, np.nan)
    for name, heading in columns:
        found = [rows[block][name].to_numpy(dtype=float) if name in rows[block] else nothing for block in of.blocks]
        book.values(ws, grids[name], np.concatenate(found), "dollars")
        if name not in left_out:
            book.takes(f"{sheet}.{name}", f"{sheet}: {heading}", grids[name])
    ws.freeze_panes(TOP, 3)
    return Columns(grids)


# ---------------------------------------------------------------------------
# Compared with the engine
# ---------------------------------------------------------------------------

def engine_sheet(book: Book, who: str, of: Dates, columns: Sequence[Tuple[Col, str]], frames: Sequence[pd.DataFrame]) -> Columns:
    """The sheet `Engine`: the engine's figures for each of `of.blocks` at every year-end of every scenario, from its table in `frames`. `columns` are
    the workbook's steps, each with the engine's name for it."""
    ws = book.sheet("Engine", "check", f"The engine's figures for each {who.lower()}, at every year-end of every scenario.",
                    widths=(34, 16, 13, *[17] * len(columns)))
    ws.set_row(TOP - 1, 66)
    book.headings(ws, TOP - 1, [who, "Scenario", "Year-end", *[column.heading for column, _ in columns]], figures=2)
    keys = [[name, scenario, date] for name in of.blocks for scenario in of.scenarios for date in of.dates]
    book.values(ws, Grid("Engine", TOP, 0, len(keys), 2), [k[:2] for k in keys], role="engine")
    book.values(ws, Grid("Engine", TOP, 2, len(keys)), [k[2] for k in keys], "date", "engine")
    grids: Dict[str, Grid] = {}
    for j, (column, name) in enumerate(columns):
        values: Any = pd.concat([frame[name] for frame in frames], ignore_index=True)
        if column.kind != "text":
            values = values.to_numpy(dtype=float)
            values = np.where(np.isposinf(values), 0.0, values)                                    # nothing is required: the workbook's ratio is 0
        elif values.dtype == bool:
            values = np.where(values, "yes", "no")
        grids[column.key] = Grid("Engine", TOP, 3 + j, len(keys))
        book.values(ws, grids[column.key], values, column.kind, "engine")
    ws.freeze_panes(TOP, 3)
    return Columns(grids)


def difference_sheet(book: Book, who: str, of: Dates, same: Sequence[Tuple[StepSheet, Col]], engine: Columns, least: float = 1.0) -> List[Comparison]:
    """The sheet `Difference`: the figures of `same`, each a sheet and one of its columns, less the engine's for the scenario chosen. Those sheets
    have the rows of this one first: each of `of.blocks` at every year-end. Gives back a line of the `Check` sheet for each column; amounts under
    `least` dollars count as `least`."""
    sheets = {sheet: f"sheet{i}" for i, sheet in enumerate(dict.fromkeys(sheet for sheet, _ in same))}
    D = len(of.dates)
    n, seen = len(of.blocks) * D, set()

    def difference(sheet: StepSheet, one: Col) -> Col:
        own, theirs, text = f"{{{sheets[sheet]}.{one.key}}}", f"INDEX({{engine.{one.key}_all}},{{row}})", one.kind == "text"
        again = (sheet, text) in seen
        seen.add((sheet, text))
        if text:
            return Col(one.key, one.heading, "tiny", "0 when both say the same, else 1.", f"IF({own}={theirs},0,1)", again=again)
        return Col(one.key, one.heading, "tiny", f"The figure on {sheet.name} - the engine's, in the row given.", f"{own}-{theirs}", again=again)
    apart = StepSheet(book, "Difference", f"The workbook's figures less the engine's, for the scenario chosen: each {who.lower()} at every year-end.",
                      "", "No.", (
        Part("The row", "", (
            Col("who", who, "label", "", "", width=34), Col("no", "No. of the year-end", "integer", "", "", width=11),
            Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,{no})", width=13),
            Col("row", "Row of Engine", "integer", f"Of the {who.lower()}, the scenario chosen and the year-end.",
                "INT(({t}-1)/Year_ends)*Scenarios*Year_ends+Scenario_start+{no}"))),
        Part("Differences", "", tuple(difference(sheet, column) for sheet, column in same))), n, width=17, height=66, kind="check", start=1, frozen=4)
    apart.fill_in("who", [name for name in of.blocks for _ in of.dates])
    apart.fill_in("no", [d + 1 for _ in of.blocks for d in range(D)])
    apart.write(engine=engine, **{key: sheet for sheet, key in sheets.items()})
    return [Comparison(column.heading, largest(apart.whole(column.key)),
                       "1" if column.kind == "text" else largest(sheet.grids[column.key].block(0, 0, n - 1)),
                       least if column.kind == "dollars" else 1.0) for sheet, column in same]


__all__ = ["Dates", "difference_sheet", "engine_sheet", "input_table", "lists_sheet", "place_terms"]
