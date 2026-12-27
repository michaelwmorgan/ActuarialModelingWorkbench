"""
amw.core.claim_tables
=====================
**How a long-term care claim runs off: who is still on claim, and who recovers.**

Inputs : either a continuance table (the share of claims still open at each claim duration)
         with the share of terminations that are recoveries, or two tables of monthly rates,
         claim recovery and claim mortality.
Calc   : from the two rates, with `r[d]` and `m[d]` the chances that a life on claim recovers
         or dies in claim month `d`::

             continuance[0]    = 1
             continuance[d+1]  = continuance[d] x (1 - r[d] - m[d])
             recovery share[d] = r[d] / (r[d] + m[d])

         The two rates add: each is the chance of leaving claim that way in the month, with
         the other cause also at work.
Outputs: `ClaimTables`, the form the projection reads.

Upstream  : `amw.assumptions` (a set's `claim_recovery` and `claim_mortality` tables, or its
            `continuance` and `recovery` tables); `ConstantRateProvider`.
Downstream: `amw.projection.claim_curves`, which reads each policy's own curves from them;
            `amw.assumptions.providers` reads claim costs at the same labels (`policy_labels`).
Back-trace: `docs/formula-map.md` Step 3a.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .rate_table import RateTable

#: Months since the claim began: the axis every claim table has.
CLAIM_DURATION = "claim_duration_months"
#: Attained age when the claim began, in bands labelled by their lowest age: an optional axis.
DISABLED_AGE = "disabled_age"


@dataclass(frozen=True)
class ClaimTables:
    """How claims run off, each table by `claim_duration_months` and any of disabled age,
    sex, elimination period and benefit period.

    `continuance` is the share of claims still open at each claim duration (1 at duration
    0), and `recovery_share` the share of the claims ending in each month that end in
    recovery, which puts the life back among the active lives (`None`: nobody recovers)."""

    continuance: RateTable
    recovery_share: Optional[RateTable] = None


def band_containing(bands: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Position of the band each value falls in, `bands` being their lowest values in
    order; a value below the first band is put in it."""
    return np.clip(np.searchsorted(np.asarray(bands, dtype=float), np.asarray(values, dtype=float), side="right") - 1, 0, None)


def policy_labels(axis: str, model_points: pd.DataFrame, table: RateTable) -> np.ndarray:
    """The label each policy is read at on one axis of a claim table: its own value for a
    text column, the nearest label for a number (a lifetime benefit period the longest)."""
    labels = np.asarray(table.axes[axis])
    if axis not in model_points.columns:
        if axis != "benefit_period_months" and axis != "elimination_period_months":
            raise KeyError(f"Claim table '{table.name}' is by '{axis}', which is not a model-point column.")
        values = pd.Series(np.nan, index=model_points.index)
    else:
        values = model_points[axis]
    if not np.issubdtype(labels.dtype, np.number):
        return values.to_numpy()
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    blank = labels.max() if axis == "benefit_period_months" else 0.0
    return _nearest_label(np.where(np.isfinite(numbers), numbers, blank), labels)


def _nearest_label(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The label nearest each value (the lower one of a tie)."""
    ordered = np.sort(np.asarray(labels, dtype=float))
    above = np.clip(np.searchsorted(ordered, values), 0, len(ordered) - 1)
    below = np.clip(above - 1, 0, None)
    return np.where(np.abs(values - ordered[below]) <= np.abs(values - ordered[above]), ordered[below], ordered[above])


def claim_tables_from_rates(recovery: RateTable, mortality: RateTable) -> ClaimTables:
    """The continuance and recovery share that monthly claim recovery and claim mortality
    rates imply.

    Both tables need a rate for every claim duration from 0 to the same last month; a claim
    still open after it ends there. Their other axes need not be the same (recovery by
    duration and sex, say, and mortality by disabled age as well), but an axis they share
    must have the same labels, disabled-age bands apart.
    """
    n = _months_covered(recovery)
    if n != _months_covered(mortality):
        raise ValueError(f"Claim recovery table '{recovery.name}' runs {n} claim months and claim mortality table "
                         f"'{mortality.name}' {_months_covered(mortality)}: they must cover the same ones.")
    axes: Dict[str, np.ndarray] = {}
    for table in (recovery, mortality):
        for name, labels in table.axes.items():
            if name == CLAIM_DURATION:
                continue
            if name == DISABLED_AGE and name in axes:
                axes[name] = np.union1d(axes[name], labels)
            elif name in axes and set(axes[name].tolist()) != set(np.asarray(labels).tolist()):
                raise ValueError(f"Claim recovery and claim mortality have different labels on '{name}': "
                                 f"{list(axes[name])} and {list(labels)}.")
            else:
                axes.setdefault(name, np.asarray(labels))
    shape = tuple(len(labels) for labels in axes.values())
    r, m = (np.broadcast_to(_on_axes(table, axes, n), shape + (n,)) for table in (recovery, mortality))
    if (r < 0.0).any() or (m < 0.0).any() or (r + m > 1.0 + 1e-12).any():
        raise ValueError(f"Claim recovery '{recovery.name}' and claim mortality '{mortality.name}' must be monthly rates "
                         "between 0 and 1 that add to no more than 1.")
    # FORMULA-MAP: Step 3a — continuance[d+1] = continuance[d] x (1 - r[d] - m[d]); recovery share[d] = r[d] / (r[d] + m[d]).
    continuance = np.ones(shape + (n + 1,))
    continuance[..., 1:] = np.cumprod(1.0 - r - m, axis=-1)
    share = np.zeros(shape + (n + 1,))
    share[..., :n] = np.divide(r, r + m, out=np.zeros_like(r), where=r + m > 0.0)
    all_axes = {**axes, CLAIM_DURATION: np.arange(n + 1)}
    return ClaimTables(RateTable("continuance from claim recovery and mortality", continuance, all_axes),
                       RateTable("recovery share from claim recovery and mortality", share, all_axes))


def restressed(continuance: np.ndarray, recovery_share: np.ndarray, recovery: float, mortality: float) -> Tuple[np.ndarray, np.ndarray]:
    """The same curves with every monthly claim recovery rate times `recovery` and every
    claim mortality rate times `mortality`; claim duration is the last axis.

    The rates behind a curve are its terminations in each month, `1 - c[d+1] / c[d]`, split
    by the recovery share. A month's two rates never add to more than 1."""
    c, share = np.asarray(continuance, dtype=float), np.asarray(recovery_share, dtype=float)
    ends = 1.0 - np.divide(c[..., 1:], c[..., :-1], out=np.zeros_like(c[..., 1:]), where=c[..., :-1] > 0.0)
    multiple = recovery * share + mortality * (1.0 - share)
    # FORMULA-MAP: Step 3a — stressed rates: r' = f_r x r, m' = f_m x m, and the continuance and share they imply.
    out = c.copy()
    out[..., 1:] = c[..., :1] * np.cumprod(1.0 - np.minimum(ends * multiple[..., :-1], 1.0), axis=-1)
    return out, np.divide(recovery * share, multiple, out=np.zeros_like(share), where=multiple > 0.0)


def _months_covered(table: RateTable) -> int:
    """The number of claim months a rate table covers, which must be 0, 1, 2, ... in order."""
    if CLAIM_DURATION not in table.axes:
        raise ValueError(f"Claim table '{table.name}' needs a '{CLAIM_DURATION}' column (it has {list(table.axes)}).")
    months = np.asarray(table.axes[CLAIM_DURATION], dtype=float)
    if not np.array_equal(months, np.arange(len(months))):
        raise ValueError(f"Claim table '{table.name}' needs a rate for every claim month from 0: it has {months[:5].tolist()} ...")
    return len(months)


def _on_axes(table: RateTable, axes: Dict[str, np.ndarray], n: int) -> np.ndarray:
    """`table` on the grid of `axes` with claim duration last; an axis it lacks has length 1."""
    names, coords = list(axes), {}
    for position, name in enumerate(names):
        if name in table.axes:
            labels = axes[name]
            if name == DISABLED_AGE:
                labels = table.axes[name][band_containing(table.axes[name], labels)]
            coords[name] = np.asarray(labels).reshape((-1,) + (1,) * (len(names) - position))
    return table.lookup(**coords, **{CLAIM_DURATION: np.arange(n).reshape((1,) * len(names) + (-1,))})


__all__ = ["CLAIM_DURATION", "DISABLED_AGE", "ClaimTables", "band_containing", "claim_tables_from_rates", "policy_labels", "restressed"]
