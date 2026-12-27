"""
amw.core.table_files
====================
**Reads a policy or asset file, and refuses a cell that cannot be right.**

Inputs : a `.csv`, `.parquet` or `.xlsx` file, and what the cells of each column can be: a `Number` (`limits`), a date, or one of some
         words.
Calc   : no figures. A blank passes, and the column's default stands for it. Anything else that does not fit is an error that names the
         column and the row, because a projection would run on it and give an answer: with "4.5%" as no coupon, 4.5 as one of 450%, the
         date 43282 as the year 1970, or a policy with the status "disabled" as one that is not on claim.
Outputs: the table, with its numbers as numbers and its dates as dates.

Upstream  : the files; `amw.core.model_point` and `amw.assets.schema`, which say what each column can be.
Downstream: the same two: every policy and asset file goes through `coerce_model_points` or `coerce_assets`.
Back-trace: `docs/data-dictionary.md` (what a cell can be).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd

from .limits import Number

#: The ways to write yes and no.
YES_NO = {"true": True, "1": True, "yes": True, "y": True, "false": False, "0": False, "no": False, "n": False}

#: A date as year-month-day, and as spreadsheets write it in the United States.
_YEAR_FIRST, _MONTH_FIRST = r"\d{4}-?\d{2}-?\d{2}([T ].*)?", r"\d{1,2}/\d{1,2}/\d{4}( .*)?"

#: How a file is read, by the end of its name. Of a workbook, the first sheet.
_READERS = {".csv": pd.read_csv, ".parquet": pd.read_parquet, ".pq": pd.read_parquet, ".xlsx": pd.read_excel}


def read_table(path: Union[str, Path]) -> pd.DataFrame:
    """A file's table as it stands: `.csv`, `.parquet` or `.xlsx` (the first sheet, with the column names in its first row)."""
    path = Path(path)
    if path.suffix.lower() not in _READERS:
        raise ValueError(f"{path.name} is not a .csv, .parquet or .xlsx file.")
    if not path.is_file():
        raise FileNotFoundError(f"There is no file {path}.")
    return _READERS[path.suffix.lower()](path)


def is_blank(cells: pd.Series) -> pd.Series:
    """True where a cell is missing or empty."""
    if pd.api.types.is_numeric_dtype(cells) or pd.api.types.is_datetime64_any_dtype(cells):
        return cells.isna()
    return cells.isna() | cells.astype(str).str.strip().isin(("", "nan", "None", "NaT"))


def as_words(cells: pd.Series) -> pd.Series:
    """The cells as text in lower case. A whole number has no decimals: a column of numbers with a blank in it has 6 as 6.0."""
    return cells.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)


def refuse_rows(table: pd.DataFrame, column: str, wrong: np.ndarray, words: str, id_column: str) -> None:
    """An error when any row is marked in `wrong`: what the column must be, and the first of the rows."""
    if np.any(wrong):
        first, count = table.iloc[int(np.argmax(wrong))], int(np.sum(wrong))
        cell = "a blank" if pd.isna(first[column]) else f"'{first[column]}'" if isinstance(first[column], str) else first[column]
        others = f"; {count:,} rows are wrong in all" if count > 1 else ""
        raise ValueError(f"`{column}` must be {words}. Row {first[id_column]} has {cell}{others}.")


def read_numbers(table: pd.DataFrame, columns: Mapping[str, Number], id_column: str, needed: Sequence[str] = ()) -> pd.DataFrame:
    """`table` with those of `columns` that it has as numbers. A word, or a number outside the column's limits, is refused, and so is a
    blank in a column that is `needed`."""
    found = {}
    for name in [c for c in columns if c in table]:
        cells, limits = table[name], columns[name]
        in_words = not pd.api.types.is_numeric_dtype(cells)
        if in_words:
            found[name] = pd.to_numeric(cells, errors="coerce")
        values = found.get(name, cells).to_numpy(dtype=float, na_value=np.nan)
        wrong = (values < limits.least) | (values > limits.most)
        if limits.whole:
            wrong |= np.isfinite(values) & (np.floor(values) != values)
        if in_words or name in needed:
            wrong |= np.isnan(values) & (name in needed or ~is_blank(cells).to_numpy())
        refuse_rows(table, name, wrong, limits.words, id_column)
    return table.assign(**found)


def read_dates(table: pd.DataFrame, columns: Iterable[str], id_column: str) -> pd.DataFrame:
    """`table` with those of `columns` that it has as dates: 2017-07-01, 20170701, or 7/1/2017 with the month first. A cell that is none of
    these is refused, a spreadsheet's serial number among them."""
    found = {}
    for name in [c for c in columns if c in table and not pd.api.types.is_datetime64_any_dtype(table[c])]:
        given = ~is_blank(table[name])
        text = table[name].where(given).astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        year_first = pd.to_datetime(text.where(text.str.fullmatch(_YEAR_FIRST).fillna(False)), format="ISO8601", errors="coerce")
        month_first = pd.to_datetime(text.where(text.str.fullmatch(_MONTH_FIRST).fillna(False)).str.split(" ").str[0], format="%m/%d/%Y",
                                     errors="coerce")
        found[name] = year_first.fillna(month_first)
        refuse_rows(table, name, (given & found[name].isna()).to_numpy(), "a date such as 2017-07-01, or 7/1/2017 with the month first",
                    id_column)
    return table.assign(**found)


def check_words(table: pd.DataFrame, columns: Mapping[str, Sequence[str]], id_column: str, needed: Sequence[str] = ()) -> None:
    """Refuse a cell that is not one of its column's words, in capitals or not, and a blank in a column that is `needed`."""
    for name in [c for c in columns if c in table]:
        known = as_words(table[name]).isin(columns[name])
        if name not in needed:
            known |= is_blank(table[name])
        refuse_rows(table, name, ~known.to_numpy(), f"one of {', '.join(columns[name])}", id_column)


def read_flag(table: pd.DataFrame, column: str, id_column: str, blank: bool) -> pd.Series:
    """A yes or no column as booleans, `blank` where it is blank."""
    text = as_words(table[column].astype(object).where(~is_blank(table[column]), blank))
    refuse_rows(table, column, ~text.isin(YES_NO).to_numpy(), "true or false", id_column)
    return text.map(YES_NO).astype(bool)


__all__ = ["YES_NO", "as_words", "check_words", "is_blank", "read_dates", "read_flag", "read_numbers", "read_table", "refuse_rows"]
