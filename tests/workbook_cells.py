"""
Where the figures of a workbook are, by their column headings or by the label of their line, for the tests that change or read one; and what in it is
hard to follow.
"""

from __future__ import annotations

import re
import zipfile
from collections import Counter
from functools import lru_cache
from html import unescape
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from openpyxl import load_workbook

#: The row of the headings on every sheet of these workbooks. The figures start on the next one.
HEADINGS = 6
#: The longest a formula of these workbooks is, with its spaces, and how deep its brackets go: a reviewer has to follow it.
LONGEST, DEEPEST = 160, 4
#: The one sheet with a longer formula, which looks at every coupon date still to come at once. The sheet explains it.
_LET_OFF = "Lowest if called"
_FORMULA = re.compile(r'<c r="([A-Z]+[0-9]+)"[^>]*><f[^>]*>([^<]*)</f>')


@lru_cache(maxsize=16)
def _columns(workbook: Path, sheet: str) -> Dict[str, str]:
    """The letter of each heading's column: of the last one, where two are alike."""
    book = load_workbook(workbook, read_only=True)
    try:
        heads = next(book[sheet].iter_rows(min_row=HEADINGS, max_row=HEADINGS))
        return {cell.value: cell.column_letter for cell in heads if cell.value is not None}
    finally:
        book.close()


@lru_cache(maxsize=16)
def _lines(workbook: Path, sheet: str) -> Dict[str, int]:
    """The row of each label in a sheet's first column, below its title: of the first one, where two are alike."""
    book = load_workbook(workbook, read_only=True)
    try:
        found: Dict[str, int] = {}
        for row, (label,) in enumerate(book[sheet].iter_rows(min_row=4, max_col=1, values_only=True), start=4):
            found.setdefault(label, row)
        return found
    finally:
        book.close()


def line_cell(workbook: Path, sheet: str, label: str, column: str = "B") -> str:
    """The cell in a column of the line with this label in the sheet's first column."""
    return f"{sheet}!{column}{_lines(workbook, sheet)[label]}"


def policy_cell(workbook: Path, column: str, policy: int = 0) -> str:
    """The cell of the `Policies` sheet with this column of the policy file, for the policy so many rows down."""
    return f"Policies!{_columns(workbook, 'Policies')[column]}{HEADINGS + 1 + policy}"


def column_cells(workbook: Path, sheet: str, heading: str, rows: int) -> str:
    """The first `rows` cells under a heading."""
    letter = _columns(workbook, sheet)[heading]
    return f"{sheet}!{letter}{HEADINGS + 1}:{letter}{HEADINGS + rows}"


def _depth(formula: str) -> int:
    """How deep the brackets of a formula go, outside its texts."""
    deep = deepest = 0
    for sign in re.sub(r'"[^"]*"', "", formula):
        deep += (sign == "(") - (sign == ")")
        deepest = max(deepest, deep)
    return deepest


def _unclear_steps(workbook: Path) -> List[str]:
    """The lines of a workbook's `Formula list` whose step says something twice, or that cannot be told from another line: the same sheet, part of
    it, step, name and words."""
    book = load_workbook(workbook, read_only=True)
    try:
        lines = [line for line in book["Formula list"].iter_rows(min_row=HEADINGS + 1, max_col=5, values_only=True) if line[0]]
    finally:
        book.close()
    said = [str(step).split(": ") for _, _, step, _, _ in lines]
    twice = [line for line, parts in zip(lines, said) if len(set(parts)) < len(parts)]
    alike = [line for line, times in Counter(lines).items() if times > 1]
    return [f"{workbook.name} Formula list: {line}" for line in (*twice, *alike)]


def hard_to_follow(workbook: Path) -> List[str]:
    """The cells of a workbook whose formula is longer than `LONGEST` characters or deeper than `DEEPEST` brackets, and the unclear lines of its
    `Formula list`."""
    found = _unclear_steps(workbook)
    with zipfile.ZipFile(workbook) as file:
        sheets = re.findall(r'<sheet name="([^"]+)"', file.read("xl/workbook.xml").decode("utf-8"))
        for number, sheet in enumerate(map(unescape, sheets), start=1):
            for cell, text in _FORMULA.findall(file.read(f"xl/worksheets/sheet{number}.xml").decode("utf-8")):
                formula = unescape(text)
                if sheet != _LET_OFF and (len(formula) > LONGEST or _depth(formula) > DEEPEST):
                    found.append(f"{workbook.name} {sheet}!{cell} ({len(formula)} characters, {_depth(formula)} deep): {formula}")
    return found


def numbers(cells: np.ndarray) -> np.ndarray:
    """The numbers of a range that was read, without its empty cells."""
    return pd.to_numeric(pd.Series(np.ravel(cells))).dropna().to_numpy()
