"""
amw.core.mortality
==================
**Mortality tables that a plain table of rates cannot hold.**

Inputs : rates and improvement scales as published, by age, sex, smoker status and years since issue.
Calc   : - *select and ultimate* (`SelectUltimateTable`): by issue age and policy year in the select period after underwriting
           (25 years in the 2017 CSO and the 2015 VBT), then by attained age;
         - *improvement* (`ImprovementScale`): an annual rate by age (Scale G2, Scale AA), or by age and calendar year (MP-2021);
         - *generational* (`GenerationalTable`): a base table carried to each calendar year::

               q(x, Y) = q_base(x) x (1 - MI(x, base+1)) x ... x (1 - MI(x, Y))

         - *by year of issue* (`IssueYearTable`): the valuation table in force when a policy was issued (the 2001 CSO before
           2020, the 2017 CSO from then on).
Outputs: annual rates by policy and month, looked up in the same way as a `RateTable`. A class that the table does not have is an
         error: a mortality rate of zero is never a safe default.

Upstream  : `amw.assumptions.soa`, which reads the published tables from the Society of Actuaries' files.
Downstream: `amw.assumptions.providers`, for the mortality of a basis.
Back-trace: `docs/formula-map.md` Steps 1b and 1d.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .rate_table import _check_axes, label_positions


def _class_positions(name: str, classes: Mapping[str, np.ndarray], coords: Mapping[str, object],
                     shape: Tuple[int, ...]) -> Tuple[np.ndarray, ...]:
    """Positions of each class label (gender, smoker status), found once a policy and spread
    over the months; an unknown label raises."""
    out = []
    for axis, labels in classes.items():
        values = np.asarray(coords[axis])
        pos, off = label_positions(labels, values)
        if off.any():
            bad = sorted({str(v) for v in values[off].ravel()})
            raise ValueError(
                f"Table '{name}' has no {axis} {bad}; it has {[str(v) for v in labels]}. "
                f"Set the model points' `{axis}` column to one of those."
            )
        out.append(np.broadcast_to(pos, shape))
    return tuple(out)


class SelectUltimateTable:
    """A select-and-ultimate mortality table.

    In policy year `k` of the select period the rate is `select[issue_age, k]`;
    after it (or for an issue age the select block does not cover) the rate is the
    ultimate rate at attained age `issue_age + k - 1`. A select cell the table
    leaves blank also falls back to the ultimate rate. Past the last ultimate age
    the rate is `fill`; an age the table does not go down to is an error.

    Parameters
    ----------
    select
        Select rates, shape `(*classes, issue ages, select years)`.
    select_issue_ages
        The issue ages of the select block's rows.
    ultimate
        Ultimate rates, shape `(*classes, attained ages)`.
    ultimate_ages
        The attained ages of the ultimate rates.
    classes
        Optional class axes (e.g. `{"gender": ["Female", "Male"]}`), outermost first.
    age_basis
        `"ANB"` (age nearest birthday) or `"ALB"` (age last birthday), as the table
        is published. The engine reads issue age as given; this is for reference.
    """

    def __init__(self, name: str, select: np.ndarray, select_issue_ages: Sequence[float],
                 ultimate: np.ndarray, ultimate_ages: Sequence[float],
                 classes: Optional[Mapping[str, Sequence]] = None, fill: float = 0.0,
                 age_basis: Optional[str] = None) -> None:
        self.name = name
        self.select = np.asarray(select, dtype=float)
        self.select_issue_ages = np.asarray(select_issue_ages)
        self.ultimate = np.asarray(ultimate, dtype=float)
        self.ultimate_ages = np.asarray(ultimate_ages)
        self.classes: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in (classes or {}).items()}
        self.fill = float(fill)
        self.age_basis = age_basis
        self.select_period = int(self.select.shape[-1])
        n_class = tuple(len(v) for v in self.classes.values())
        if self.select.shape != n_class + (len(self.select_issue_ages), self.select_period):
            raise ValueError(f"SelectUltimateTable '{name}': select shape {self.select.shape} does not match its axes.")
        if self.ultimate.shape != n_class + (len(self.ultimate_ages),):
            raise ValueError(f"SelectUltimateTable '{name}': ultimate shape {self.ultimate.shape} does not match its axes.")
        self.axes: Dict[str, np.ndarray] = {
            **self.classes,
            "issue_age": self.select_issue_ages,
            "policy_year": np.arange(1, self.select_period + 1),
        }

    @property
    def axis_names(self):
        return list(self.axes)

    @property
    def last_age(self) -> int:
        """The highest attained age with a rate."""
        return int(np.max(self.ultimate_ages))

    def lookup(self, **coords) -> np.ndarray:
        """Annual rates at `issue_age` and `policy_year` (and the class axes)."""
        # FORMULA-MAP: Step 1b — select q[x, k] for k <= S, then ultimate q[x + k - 1].
        _check_axes(self.name, self.axis_names, coords)
        issue_age = np.asarray(coords["issue_age"], dtype=float)
        policy_year = np.asarray(coords["policy_year"], dtype=float)
        shape = np.broadcast_shapes(issue_age.shape, policy_year.shape,
                                    *[np.shape(coords[a]) for a in self.classes])
        cls = _class_positions(self.name, self.classes, coords, shape)
        attained = np.broadcast_to(issue_age + policy_year - 1.0, shape)
        u_pos, u_off = label_positions(self.ultimate_ages, attained)
        rate = self.ultimate[cls + (u_pos,)]
        rate = np.where(u_off, np.where(attained > self.last_age, self.fill, np.nan), rate)

        i_pos, i_off = label_positions(self.select_issue_ages, np.broadcast_to(issue_age, shape))
        year = np.broadcast_to(policy_year, shape)
        in_select = ~i_off & (year >= 1) & (year <= self.select_period)
        if in_select.any():
            k = np.clip(year.astype(np.int64) - 1, 0, self.select_period - 1)
            select = self.select[cls + (i_pos, k)]
            use = in_select & ~np.isnan(select)
            rate = np.where(use, select, rate)
        if np.isnan(rate).any():
            ages = np.unique(attained[np.isnan(rate)])
            raise ValueError(f"SelectUltimateTable '{self.name}' has no rate for some policies' class at attained "
                             f"ages {ages[:5].tolist()}: a class's table may start at a later age than another's. The CSO tables "
                             "for smokers and nonsmokers leave out children, whose `smoker_status` is composite.")
        return rate

    def __repr__(self) -> str:
        return (f"SelectUltimateTable(name={self.name!r}, issue_ages={len(self.select_issue_ages)}, "
                f"select_years={self.select_period}, ultimate_ages={len(self.ultimate_ages)})")


class ImprovementScale:
    """Annual rates of mortality improvement `MI`.

    By age only (`rates` of shape `(*classes, ages)`, e.g. Scale G2) or by age and
    calendar year (`(*classes, ages, years)`, e.g. Scale MP-2021). Ages outside
    the scale take the nearest age's rates; years past the scale's last year take
    its last year's rates (the ultimate rates), and years before its first year
    take its first year's.
    """

    def __init__(self, name: str, rates: np.ndarray, ages: Sequence[float],
                 years: Optional[Sequence[int]] = None,
                 classes: Optional[Mapping[str, Sequence]] = None) -> None:
        self.name = name
        self.rates = np.asarray(rates, dtype=float)
        self.ages = np.asarray(ages)
        self.years = None if years is None else np.asarray(years, dtype=int)
        self.classes: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in (classes or {}).items()}
        expected = tuple(len(v) for v in self.classes.values()) + (len(self.ages),)
        if self.years is not None:
            expected += (len(self.years),)
        if self.rates.shape != expected:
            raise ValueError(f"ImprovementScale '{name}': rates shape {self.rates.shape} does not match its axes.")
        self._log_cumulative: Dict[int, Tuple[int, np.ndarray]] = {}

    def _cumulative(self, base_year: int) -> Tuple[int, np.ndarray]:
        """`(first year, L)` with `L[..., age, Y - first] = sum of log(1 - MI(age, y))` over
        `y = base_year + 1 .. Y` (negative of the sum over `Y + 1 .. base_year` before it)."""
        if base_year not in self._log_cumulative:
            lo, hi = base_year - 150, base_year + 250
            years = np.arange(lo, hi + 1)
            idx = np.clip(years - self.years[0], 0, len(self.years) - 1)
            log_keep = np.log1p(-self.rates[..., idx])                       # (..., ages, years)
            total = np.cumsum(log_keep, axis=-1)
            total = total - total[..., [base_year - lo]]
            self._log_cumulative[base_year] = (lo, total)
        return self._log_cumulative[base_year]

    def factor(self, attained_age, calendar_year, base_year: int, **classes) -> np.ndarray:
        """`(1 - MI(x, base+1)) x ... x (1 - MI(x, Y))`: the multiple of the base-year
        rate at age `x` in calendar year `Y` (its reciprocal for `Y` before the base)."""
        age = np.asarray(attained_age, dtype=float)
        year = np.asarray(calendar_year, dtype=float)
        shape = np.broadcast_shapes(age.shape, year.shape, *[np.shape(classes[a]) for a in self.classes])
        cls = _class_positions(self.name, self.classes, classes, shape)
        a_pos = np.clip(np.rint(np.broadcast_to(age, shape) - self.ages[0]).astype(np.int64), 0, len(self.ages) - 1)
        steps = np.broadcast_to(year, shape) - float(base_year)
        if self.years is None:
            return np.exp(steps * np.log1p(-self.rates[cls + (a_pos,)]))
        lo, total = self._cumulative(int(base_year))
        y_pos = np.clip(np.rint(np.broadcast_to(year, shape)).astype(np.int64) - lo, 0, total.shape[-1] - 1)
        return np.exp(total[cls + (a_pos, y_pos)])

    def __repr__(self) -> str:
        by = "age" if self.years is None else "age and year"
        return f"ImprovementScale(name={self.name!r}, by {by}, ages={len(self.ages)})"


class GenerationalTable:
    """A base mortality table projected to each calendar year with an improvement scale.

    `q(x, Y) = q_base(x) x scale.factor(x, Y, base_year)`, looked up by
    `attained_age`, `calendar_year` and the base table's class axes. With
    `round_per_thousand=3` each rate is rounded to three decimals per 1,000
    deaths, computed from the base-year rate every year, as VM-M Section 1.J
    prescribes for the 2012 IAR table (male 30: 0.741 -> 0.734 -> 0.726).
    """

    def __init__(self, name: str, base, scale: ImprovementScale, base_year: int,
                 round_per_thousand: Optional[int] = None) -> None:
        self.name = name
        self.base = base
        self.scale = scale
        self.base_year = int(base_year)
        self.round_per_thousand = round_per_thousand
        self.axes: Dict[str, np.ndarray] = {**base.axes, "calendar_year": np.array([self.base_year])}
        missing = [a for a in scale.classes if a not in base.axes]
        if missing:
            raise ValueError(f"GenerationalTable '{name}': the scale is split by {missing}, the base table is not.")

    @property
    def axis_names(self):
        return list(self.axes)

    @property
    def last_age(self) -> int:
        return int(np.max(np.asarray(self.base.axes["attained_age"], dtype=float)))

    def lookup(self, **coords) -> np.ndarray:
        # FORMULA-MAP: Step 1b — generational q(x, Y) = q_base(x) x prod(1 - MI(x, y)), y = base+1..Y.
        _check_axes(self.name, self.axis_names, coords)
        base_coords = {a: coords[a] for a in self.base.axis_names}
        rate = self.base.lookup(**base_coords)
        factor = self.scale.factor(coords["attained_age"], coords["calendar_year"], self.base_year,
                                   **{a: coords[a] for a in self.scale.classes})
        rate = rate * factor
        if self.round_per_thousand is not None:
            scale = 1000.0 * 10.0 ** int(self.round_per_thousand)
            rate = np.floor(rate * scale + 0.5) / scale
        return np.minimum(rate, 1.0)

    def __repr__(self) -> str:
        return f"GenerationalTable(name={self.name!r}, base_year={self.base_year}, scale={self.scale.name!r})"


class IssueYearTable:
    """A mortality table chosen by each policy's year of issue.

    `bands` lists `(first_issue_year, last_issue_year, table)`, either year `None`
    for open-ended; a policy takes the table whose band holds its issue year (the
    `issue_year` coordinate). The bands must not overlap, and a policy issued in
    a year no band covers raises an error. The table's other axes are the union
    of the band tables' axes.
    """

    def __init__(self, name: str, bands: Sequence[Tuple[Optional[int], Optional[int], object]]) -> None:
        self.name = name
        self.bands = [(None if a is None else int(a), None if b is None else int(b), t) for a, b, t in bands]
        if not self.bands:
            raise ValueError(f"IssueYearTable '{name}': give at least one band.")
        spans = sorted((-np.inf if a is None else a, np.inf if b is None else b) for a, b, _ in self.bands)
        if any(lo > hi for lo, hi in spans) or any(spans[k + 1][0] <= spans[k][1] for k in range(len(spans) - 1)):
            raise ValueError(f"IssueYearTable '{name}': the issue-year bands must not overlap.")
        self.axes: Dict[str, np.ndarray] = {}
        for _, _, table in self.bands:
            for axis, labels in table.axes.items():
                self.axes.setdefault(axis, labels)
        self.axes["issue_year"] = np.array([b[0] if b[0] is not None else b[1] for b in self.bands])

    @property
    def axis_names(self):
        return list(self.axes)

    @property
    def last_age(self) -> Optional[int]:
        """The highest attained age any band's table has a rate for."""
        ages = [getattr(t, "last_age", None) for _, _, t in self.bands]
        ages = [a for a in ages if a is not None]
        return int(max(ages)) if ages else None

    def lookup(self, **coords) -> np.ndarray:
        """Annual rates: each policy's rates from the table for its issue year
        (each band's table is read only at the policies it covers)."""
        # FORMULA-MAP: Step 1d — the valuation table is the one for the policy's year of issue.
        _check_axes(self.name, self.axis_names, coords)
        coords = {axis: np.asarray(value) for axis, value in coords.items()}
        shape = np.broadcast_shapes(*[value.shape for value in coords.values()])
        year = np.broadcast_to(coords.pop("issue_year").astype(float), shape)
        out = np.full(shape, np.nan)
        covered = np.zeros(shape, dtype=bool)
        for first, last, table in self.bands:
            inside = (year >= (-np.inf if first is None else first)) & (year <= (np.inf if last is None else last))
            if not inside.any():
                continue
            out[inside] = table.lookup(**{a: np.broadcast_to(coords[a], shape)[inside] for a in table.axis_names})
            covered |= inside
        if not covered.all():
            bad = sorted({int(y) for y in year[~covered].ravel()})
            raise ValueError(f"Table '{self.name}' has no table for issue years {bad}.")
        return out

    def __repr__(self) -> str:
        spans = ", ".join(f"{a or '...'}-{b or '...'}: {getattr(t, 'name', t)}" for a, b, t in self.bands)
        return f"IssueYearTable({self.name!r}, {spans})"


__all__ = ["SelectUltimateTable", "ImprovementScale", "GenerationalTable", "IssueYearTable"]
