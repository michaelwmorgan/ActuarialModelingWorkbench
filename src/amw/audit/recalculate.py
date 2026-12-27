"""
amw.audit.recalculate
=====================
**Works a workbook out and reads its `Check` sheet.**

Inputs : a workbook of this package; optionally cells to change first, and cells to read.
Calc   : none of its own. Excel does the work when it is installed, in a hidden window of its own that
         leaves any workbook you have open alone. Elsewhere the `formulas` library does, which is slow: it
         suits the small workbooks of the tests.
Outputs: `Recalculated`: the `Check` sheet as a table, whether everything ties, and the cells asked for.
         Excel also saves the file with its results, unless inputs were changed, so that it opens at once
         and programs that do not calculate can read it.

Upstream  : the workbooks (`write_ltc_projection` and the others).
Downstream: `python -m amw.audit`, which reports whether each workbook ties; the tests, which change inputs
            and compare with a new engine run.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import unescape

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_cell_to_rowcol, xl_rowcol_to_cell

from .sheets import CHECK_LINES

_CHECK_COLUMNS = ["what", "difference", "size", "share", "result"]

#: What Excel is told to do. It reads its orders from a file and prints what it finds, both as JSON.
_EXCEL_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$job = Get-Content -Raw -Encoding UTF8 -LiteralPath $env:AMW_WORKBOOK_JOB | ConvertFrom-Json
$excel = New-Object -ComObject Excel.Application
function Set-Cell($one) {
    $cell = $book.Worksheets.Item($one.sheet).Range($one.cells)
    if ($one.value -is [string]) { $cell.Value2 = [string]$one.value } else { $cell.Value2 = [double]$one.value }
}
try {
    $excel.Visible = $false; $excel.DisplayAlerts = $false; $excel.EnableEvents = $false; $excel.AskToUpdateLinks = $false
    $book = $excel.Workbooks.Open($job.path, 0, (-not $job.save))
    if ($job.change.Count -gt 0) {
        $excel.Calculation = -4135
        foreach ($one in $job.change) { Set-Cell $one }
    }
    $excel.Calculate()
    $errors = @()
    foreach ($sheet in $book.Worksheets) {
        try { $bad = $sheet.UsedRange.SpecialCells(-4123, 16); $errors += ($sheet.Name + '!' + $bad.Cells(1, 1).Address($false, $false)) } catch { }
        $circle = $sheet.CircularReference
        if ($null -ne $circle) { $errors += ($sheet.Name + '!' + $circle.Address($false, $false) + ' (refers to itself)') }
    }
    $read = @()
    foreach ($one in $job.read) {
        $values = New-Object System.Collections.ArrayList
        foreach ($value in $book.Worksheets.Item($one.sheet).Range($one.cells).Value2) { [void]$values.Add($value) }
        $read += ,@{ values = $values }
    }
    if ($job.save) { $excel.Calculation = -4105; $book.Save() }
    $tried = @()
    foreach ($trial in $job.trials) {
        $excel.Calculation = -4135
        foreach ($one in $trial.change) { Set-Cell $one }
        $excel.Calculate()
        $tried += [string]$book.Worksheets.Item('Check').Range('E4').Value2
    }
    $book.Close($false)
    @{ errors = $errors; read = $read; tried = $tried } | ConvertTo-Json -Depth 5 -Compress
} finally {
    $excel.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($excel)
}
"""


@dataclass(frozen=True)
class Recalculated:
    """A workbook worked out again: its `Check` sheet, what the sheet says of all its lines together, the first cell on each sheet
    that has an error or refers to itself, the cells asked for, what did the work, and what the sheet says after each trial."""

    path: Path
    check: pd.DataFrame
    verdict: str
    errors: List[str]
    cells: Dict[str, Any]
    by: str
    tried: List[str]

    @property
    def ties(self) -> bool:
        """Every line of the `Check` sheet ties, the sheet says so too, also after every trial, and no cell has an error."""
        return (not self.errors and self.verdict == "ties" and len(self.check) > 0 and bool((self.check["result"] == "ties").all())
                and all(verdict == "ties" for verdict in self.tried))


def excel_is_installed() -> bool:
    """Whether Excel can be asked to work a file out: only on Windows, through PowerShell."""
    if sys.platform != "win32" or shutil.which("powershell.exe") is None:
        return False
    import winreg

    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "Excel.Application"))
        return True
    except OSError:
        return False


def recalculate(path: Union[str, Path], change: Optional[Mapping[str, Any]] = None, read: Sequence[str] = (),
                with_excel: Optional[bool] = None, trials: Sequence[Mapping[str, Any]] = ()) -> Recalculated:
    """Work a workbook out again.

    Parameters
    ----------
    path
        The workbook.
    change
        Inputs to change first, by cell or by the name a cell has: `{"Policies!H7": 250_000, "Lapse_multiple": 1.1}`. A date is a
        `pandas.Timestamp`. The file itself is left as it is.
    read
        Cells, ranges or names to give back, such as `"Totals!C7:C66"`: a number or text for one cell, an array for a range.
    with_excel
        Whether Excel does the work. By default it does if it is installed.
    trials
        More inputs to change, one set after another, such as the policy that a workbook is to show:
        `[{"Chosen_policy": "p2"}, {"Chosen_policy": "p3"}]`. Each is on top of the last, and nothing of them is saved. All of them are one session
        of Excel, so many take little longer than one.
    """
    path, by_excel = Path(path).resolve(), excel_is_installed() if with_excel is None else with_excel
    named = _named_cells(path, path.stat().st_mtime)
    change, *others = [{named.get(cell, cell): _in_cell(value) for cell, value in cells.items()} for cells in (change or {}, *trials)]
    wanted = [f"Check!A7:E{6 + CHECK_LINES}", "Check!E4", *(named.get(cells, cells) for cells in read)]
    errors, blocks, tried = (_with_excel if by_excel else _with_formulas)(path, change, wanted, others)
    lines = [row for row in blocks[0].tolist() if row[0] not in (None, "")]
    found = {name: block[0, 0] if block.size == 1 else block for name, block in zip(read, blocks[2:])}
    return Recalculated(path, pd.DataFrame(lines, columns=_CHECK_COLUMNS), str(blocks[1][0, 0]), errors, found, "Excel" if by_excel else "formulas",
                        tried)


def _in_cell(value: Any) -> Any:
    """What Excel keeps in a cell for a value: for a date, the days since the end of 1899."""
    return float((value - pd.Timestamp("1899-12-30")).days) if isinstance(value, pd.Timestamp) else value


def is_open_elsewhere(path: Path) -> bool:
    """Whether another program has the file open: Windows then does not let it be renamed, even to its own name."""
    try:
        if path.exists():
            os.rename(path, path)
        return False
    except PermissionError:
        return True


@lru_cache(maxsize=8)
def _named_cells(path: Path, written: float) -> Dict[str, str]:
    """The cells each name of a workbook stands for, as it was `written`."""
    with zipfile.ZipFile(path) as file:
        text = file.read("xl/workbook.xml").decode("utf-8")
    return {name: unescape(cells) for name, cells in re.findall(r'<definedName name="([^"]+)"[^>]*>([^<]+)</definedName>', text)}


def _sheet_and_cells(reference: str) -> Tuple[str, str]:
    """`'My sheet'!A1:B2` or `My sheet!A1:B2` in its two parts."""
    sheet, cells = reference.rsplit("!", 1)
    return sheet.strip("'"), cells.replace("$", "")


def _shape(cells: str) -> Tuple[int, int, int, int]:
    """First row and column, rows and columns of a range, counted from 0."""
    first, last = (cells.split(":") * 2)[:2]
    (r0, c0), (r1, c1) = xl_cell_to_rowcol(first), xl_cell_to_rowcol(last)
    return r0, c0, r1 - r0 + 1, c1 - c0 + 1


def _with_excel(path: Path, change: Mapping[str, Any], read: Sequence[str],
                trials: Sequence[Mapping[str, Any]] = ()) -> Tuple[List[str], List[np.ndarray], List[str]]:
    def place(reference: str) -> Dict[str, Any]:
        sheet, cells = _sheet_and_cells(reference)
        return {"sheet": sheet, "cells": cells}

    def changes(cells: Mapping[str, Any]) -> List[Dict[str, Any]]:
        return [{**place(cell), "value": value} for cell, value in cells.items()]
    if not change and is_open_elsewhere(path):                              # Excel would wait, out of sight, for an answer to "save as?"
        raise PermissionError(f"{path} is open in another program. Close it there first.")
    job = {"path": str(path), "save": not change, "read": [place(r) for r in read],
           "change": changes(change), "trials": [{"change": changes(trial)} for trial in trials]}
    with tempfile.TemporaryDirectory() as folder:
        orders = Path(folder) / "job.json"
        orders.write_text(json.dumps(job), encoding="utf-8")
        done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _EXCEL_SCRIPT], capture_output=True, text=True,
                              env={**os.environ, "AMW_WORKBOOK_JOB": str(orders)})
    if done.returncode != 0 or not done.stdout.strip():
        raise RuntimeError(f"Excel could not work out {path.name}: {done.stderr.strip()[:500]}")
    found = json.loads(done.stdout)
    blocks = []
    for reference, one in zip(read, found["read"]):
        _, _, rows, columns = _shape(_sheet_and_cells(reference)[1])
        blocks.append(np.array(one["values"], dtype=object).reshape(rows, columns))
    return list(found["errors"]), blocks, list(found["tried"])


@lru_cache(maxsize=1)
def _loaded(path: Path, written: float) -> Any:
    """The `formulas` library's model of a workbook as it was `written`. Loading takes longer than working it out, so the last one is kept."""
    import formulas

    return formulas.ExcelModel().loads(str(path)).finish()


def _with_formulas(path: Path, change: Mapping[str, Any], read: Sequence[str],
                   trials: Sequence[Mapping[str, Any]] = ()) -> Tuple[List[str], List[np.ndarray], List[str]]:
    def key(sheet: str, cells: str) -> str:
        return f"'[{path.name}]{sheet.upper()}'!{cells}"
    solution = _loaded(path, path.stat().st_mtime).calculate(inputs={key(*_sheet_and_cells(cell)): value for cell, value in change.items()})
    tried = []
    for k in range(len(trials)):
        so_far = {cell: value for cells in (change, *trials[: k + 1]) for cell, value in cells.items()}
        tried.append(str(_with_formulas(path, so_far, ["Check!E4"])[1][0][0, 0]))
    values: Dict[Tuple[str, str], Any] = {}
    errors: Dict[str, str] = {}
    for name, cell in solution.items():
        place = re.fullmatch(r"'\[.*\](.*)'!([A-Z]+[0-9]+)", str(name))
        if place and hasattr(cell, "value"):
            value = np.asarray(cell.value, dtype=object).ravel()[0]
            values[place[1], place[2]] = value
            if type(value).__name__ == "XlError":
                errors.setdefault(place[1], f"{place[1]}!{place[2]}")
    blocks = []
    for reference in read:
        sheet, cells = _sheet_and_cells(reference)
        top, left, rows, columns = _shape(cells)
        blocks.append(np.array([[_plain(values.get((sheet.upper(), xl_rowcol_to_cell(top + i, left + j)))) for j in range(columns)]
                                for i in range(rows)], dtype=object))
    return list(errors.values()), blocks, tried


def _plain(value: Any) -> Any:
    """A cell's value, `None` when it is empty."""
    return None if value is None or type(value).__name__ == "XlEmpty" or (isinstance(value, float) and np.isnan(value)) else value


__all__ = ["Recalculated", "excel_is_installed", "is_open_elsewhere", "recalculate"]
