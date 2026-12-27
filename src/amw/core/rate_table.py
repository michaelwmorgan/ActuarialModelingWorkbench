"""
amw.core.rate_table
===================
**`RateTable`: a table of rates or factors, looked up by one or more named axes.**

Inputs : a long table (one row per combination of labels, such as age and gender) or an
         array with its axis labels. Axes can be numbers (ages, policy years) or text
         (genders, underwriting classes).
Calc   : `lookup` reads the table for a whole batch of policies and months at once. A number
         past the last label takes the last row (the ultimate rate: a lapse table of 20
         policy years gives year 20's rate from then on). Any other label the table lacks is
         an error that names it, because a rate of zero in its place would look like a
         result. A table of multipliers is the exception: it gives its `fill` (1.0), so a
         policy it says nothing about keeps its rate.
Outputs: arrays of rates. `MultiplicativeRateTable` multiplies several tables together.

Upstream  : `amw.assumptions.tables` (the CSV files of an assumption set) and
            `amw.assumptions.soa` (published mortality tables).
Downstream: every rate the projection reads (FORMULA-MAP Step 1), `claim_tables`. `mortality`
            has the tables this one cannot hold (select and ultimate, generational).
Back-trace: `docs/data-dictionary.md` (assumption inputs).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .discount import MONTHS_PER_YEAR


def annual_to_monthly_rate(annual) -> np.ndarray:
    """The monthly rate of leaving (death, lapse, claim, default) that gives an annual one: 1 - (1 - q)^(1/12)."""
    return 1.0 - (1.0 - np.asarray(annual, dtype=float)) ** (1.0 / MONTHS_PER_YEAR)


def label_positions(labels: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The position of each of `values` along an axis with `labels`, and where it is not on
    the axis at all."""
    values = np.asarray(values)
    if (labels.dtype.kind in "iuf" and values.dtype.kind in "iuf" and len(labels) > 1
            and np.all(np.diff(labels) == 1) and float(labels[0]).is_integer()):
        # Whole numbers in a row (ages, years): the position is the distance from the first.
        rounded = np.rint(values)
        with np.errstate(invalid="ignore"):
            off = (rounded != values) | (rounded < labels[0]) | (rounded > labels[-1])
        return np.where(off, 0, rounded - labels[0]).astype(np.int64), off
    position = pd.Index(labels).get_indexer(values.ravel()).reshape(values.shape)
    return np.clip(position, 0, None), position < 0


class RateTable:
    """Rates or factors by named axes.

    Parameters
    ----------
    name
        What to call the table in an error message, such as its file name.
    values
        The rates: an array with one dimension per axis, in the order of `axes`. NaN marks a
        combination the table does not have.
    axes
        `axis name -> its labels`, each label once.
    fill
        For a table of multipliers, what a label or combination it lacks gives (1.0: no
        change). `None`, for a table of rates: it is an error, but for a number past the
        last label, which takes the last row.
    """

    def __init__(self, name: str, values: np.ndarray, axes: Mapping[str, Sequence], fill: Optional[float] = None) -> None:
        self.name = name
        self.values = np.asarray(values, dtype=float)
        self.axes: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in axes.items()}
        self.fill = None if fill is None else float(fill)
        expected = tuple(len(v) for v in self.axes.values())
        if self.values.shape != expected:
            raise ValueError(f"RateTable '{name}': values shape {self.values.shape} does not match "
                             f"axis lengths {expected} for axes {list(self.axes)}.")
        for axis, labels in self.axes.items():
            if not pd.Index(labels).is_unique:
                raise ValueError(f"RateTable '{name}': axis '{axis}' has duplicate labels.")
        if self.fill is not None:
            self.values = np.where(np.isnan(self.values), self.fill, self.values)
        self._has_gaps = bool(np.isnan(self.values).any())

    @property
    def axis_names(self):
        return list(self.axes)

    def lookup(self, **coords) -> np.ndarray:
        """The rate at each combination of `axis name=labels`. Every axis must be given; a
        single label mixes freely with arrays (`lookup(age=ages, gender="Female")`)."""
        _check_axes(self.name, self.axis_names, coords)
        positions, absent = [], []
        for axis, labels in self.axes.items():
            position, off = label_positions(labels, coords[axis])
            if self.fill is None and off.any():
                position, off = self._ultimate(labels, np.asarray(coords[axis]), position, off)
                if off.any():
                    self._refuse(axis, np.asarray(coords[axis])[off])
            positions.append(position)
            absent.append(off)
        out = np.asarray(self.values[tuple(positions)])
        if self.fill is not None:
            for off in absent:
                if off.any():
                    out = np.where(off, self.fill, out)
        elif self._has_gaps and np.isnan(out).any():
            where = np.argwhere(np.isnan(np.atleast_1d(out)))[0]
            cell = {axis: np.broadcast_to(np.asarray(coords[axis]), np.atleast_1d(out).shape)[tuple(where)] for axis in self.axes}
            raise ValueError(f"Table '{self.name}' has no rate for " + ", ".join(f"{axis} {label}" for axis, label in cell.items()) + ".")
        return out

    @staticmethod
    def _ultimate(labels: np.ndarray, values: np.ndarray, position: np.ndarray, off: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Numbers past the last label at the position of the last."""
        if labels.dtype.kind not in "iuf" or values.dtype.kind not in "iuf":
            return position, off
        past = off & (values > labels.max())
        return np.where(past, int(np.argmax(labels)), position), off & ~past

    def _refuse(self, axis: str, missing: np.ndarray) -> None:
        """Say which labels the table lacks and what it has."""
        labels = self.axes[axis]
        wanted = ", ".join(repr(v) for v in pd.unique(pd.Series(np.ravel(missing)))[:5].tolist())
        has = (f"{labels.min():g} to {labels.max():g}" + ("" if np.all(np.diff(np.sort(labels)) == 1) else f" ({len(labels)} labels)")
               if labels.dtype.kind in "iuf" else ", ".join(repr(v) for v in labels[:8].tolist()))
        raise ValueError(f"Table '{self.name}' has no {axis} {wanted}: it has {has}. Add the rows to the table, or change `{axis}` "
                         "on the model points.")

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, value_col: str, axis_cols: Sequence[str], name: Optional[str] = None,
                       fill: Optional[float] = None) -> "RateTable":
        """A table from a long format file: one row per combination, `axis_cols` holding the
        labels and `value_col` the rate. `fill` is as for `RateTable`."""
        repeated = df.duplicated(list(axis_cols))
        if repeated.any():
            raise ValueError(f"Table '{name or value_col}' has {int(repeated.sum())} repeated rows, the first for "
                             f"{df.loc[repeated, list(axis_cols)].iloc[0].to_dict()}.")
        axes = {c: np.array(sorted(df[c].unique())) for c in axis_cols}
        values = np.full(tuple(len(labels) for labels in axes.values()), np.nan)
        values[tuple(pd.Index(axes[c]).get_indexer(df[c].values) for c in axis_cols)] = df[value_col].to_numpy(dtype=float)
        return cls(name or value_col, values, axes, fill=fill)

    def __repr__(self) -> str:
        return f"RateTable(name={self.name!r}, " + ", ".join(f"{k}={len(v)}" for k, v in self.axes.items()) + ")"


class MultiplicativeRateTable:
    """Several `RateTable`s multiplied together and looked up as one.

    The tables may be by different axes (a base table by age and a factor by gender, say):
    a lookup gives all the axes at once and each table reads its own.
    """

    def __init__(self, name: str, components: Sequence[RateTable]) -> None:
        if not components:
            raise ValueError("MultiplicativeRateTable requires at least one component table.")
        self.name = name
        self.components = tuple(components)
        self.axes: Dict[str, np.ndarray] = {}
        for table in self.components:
            for axis, labels in table.axes.items():
                held = self.axes.get(axis)
                self.axes[axis] = labels if held is None else pd.Index(held).union(pd.Index(labels), sort=False).to_numpy()

    @property
    def axis_names(self):
        return list(self.axes)

    def lookup(self, **coords) -> np.ndarray:
        """The product of the tables at each combination of labels (`RateTable.lookup`)."""
        _check_axes(self.name, self.axis_names, coords)
        out: np.ndarray = np.ones(())
        for table in self.components:
            out = out * table.lookup(**{axis: coords[axis] for axis in table.axis_names})
        return np.asarray(out, dtype=float)

    def __repr__(self) -> str:
        return f"MultiplicativeRateTable(name={self.name!r}, components=[{', '.join(table.name for table in self.components)}])"


def _check_axes(name: str, axes: Sequence[str], coords: Mapping[str, object]) -> None:
    """A lookup must give every axis of the table and no other."""
    missing = [a for a in axes if a not in coords]
    if missing:
        raise KeyError(f"Table '{name}': missing axes {missing} in lookup.")
    extra = [a for a in coords if a not in axes]
    if extra:
        raise KeyError(f"Table '{name}': unknown axes {extra} in lookup.")
