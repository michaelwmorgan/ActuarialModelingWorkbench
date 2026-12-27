"""
amw.projection.claim_curves
===========================
**Step 3a — the curves each policy's claims run off along.**

Inputs : the basis's `ClaimTables` (continuance and recovery share), its stress overlays,
         and each policy's sex, elimination and benefit period and attained age.
Calc   : reads each policy's cell of the tables, by disabled-age band and claim duration.
         An elimination or benefit period the table lacks takes the nearest one it has, and a
         lifetime benefit period the longest. Stresses on the claim recovery and claim
         mortality rates rebuild the curves; one on `continuance` scales the payments.
Outputs: `ClaimCurves`, and `ClaimWindowAdjustment` for claims made again after a recovery.

Upstream  : `amw.core.claim_tables`, through the basis's rate provider.
Downstream: `engine.claims` (benefits, open claims), `engine.recovery` (lives recovering) and
            `reserves` (the claim reserve and the value of claims still to come).
Back-trace: `docs/formula-map.md` Step 3a.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from amw.core import CLAIM_DURATION, DISABLED_AGE, AssumptionType, ClaimTables, RateTable, band_containing, policy_labels, restressed


@dataclass
class ClaimCurves:
    """The continuance and recovery curves of a batch of policies.

    `continuance[c, b, d]` is the share of claims still open at claim duration `d`, for a
    policy in cell `c` (its sex, elimination period and so on) whose claim began in
    disabled-age band `b`; `recovery_share[c, b, d]` the share of the claims ending in month
    `d` that recover. `cell[p]` is policy `p`'s cell and `band[p, s]` the band of a claim it
    incurs in month `s`; `band_edges` holds the lowest age of each band."""

    continuance: np.ndarray
    recovery_share: np.ndarray
    cell: np.ndarray
    band: np.ndarray
    band_edges: np.ndarray
    _position: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._position = self.cell[:, None] * self.continuance.shape[1] + self.band

    @classmethod
    def single(cls, continuance: np.ndarray, policies: int, months: int, recovery_share: Optional[np.ndarray] = None) -> "ClaimCurves":
        """One curve by claim duration for every policy and month."""
        curve = np.asarray(continuance, dtype=float)[None, None, :]
        share = np.zeros_like(curve) if recovery_share is None else np.asarray(recovery_share, dtype=float)[None, None, :]
        return cls(continuance=curve, recovery_share=share, cell=np.zeros(policies, dtype=np.intp),
                   band=np.zeros((policies, months), dtype=np.intp), band_edges=np.zeros(1))

    @property
    def durations(self) -> int:
        """Claim durations the curves cover; a claim past them has ended."""
        return self.continuance.shape[-1]

    def still_open(self, duration: int, cohorts: int, rows: Optional[np.ndarray] = None):
        """The share of claims incurred in months `0 .. cohorts-1` still open at claim
        `duration`: one value for every policy (or those in `rows`) and month, or a single
        number when they all share one curve."""
        if duration >= self.durations:
            return 0.0
        at_duration = self.continuance[..., duration]
        if at_duration.size == 1:
            return float(at_duration[0, 0])
        position = self._position if rows is None else self._position[rows]
        return at_duration.ravel()[position[:, :cohorts]]

    def of_disabled_age(self, disabled_age: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Each policy's continuance and recovery share, `(policies x durations)`, for a
        claim that began at `disabled_age`: one already open at the valuation date."""
        band = band_containing(self.band_edges, disabled_age)
        return self.continuance[self.cell, band], self.recovery_share[self.cell, band]


@dataclass
class ClaimWindowAdjustment:
    """Claims made again after a recovery, whose payment window differs from the
    policy's first-claim window (Step 4b).

    The benefit, disabled-life reserve and future-incurred calculations run every
    claim, re-claims included, over the first-claim window `EP <= d < EP + BP`.
    This record holds the difference for one group of re-claims, at the few claim
    durations where the two windows differ. At duration `d = durations[k]`, the
    group's claims incurred in month `s` add `new_claims[s] x continuance(d) x paying[k]`
    of a monthly benefit and `new_claims[s] x continuance(d) x covered[k]` lives on
    claim. A weight of `-1` removes a month the first-claim window pays but the
    re-claim does not, `+1` adds one (an elimination period that is not served
    again), and a part month weights a benefit pool that runs out partway through
    a month.
    """

    new_claims: np.ndarray     # (policies x months) the group's claims incurred each month
    durations: np.ndarray      # (K,) claim durations where the windows differ
    paying: np.ndarray         # (policies x K) payment weight less the first-claim window's
    covered: np.ndarray        # (policies x K) on-claim weight less the first-claim window's

    def cohorts(self, curves: ClaimCurves, n_months: int,
                weight: np.ndarray) -> Iterator[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """Each duration `d` with a nonzero `weight` (`paying` or `covered`) for some
        policy: yields `(d, rows, w, claims)`, where `rows` are those policies, `w` their
        weights and `claims[r, s] = new_claims[rows[r], s] x continuance(d)` for the claims
        incurred in months `s < n_months - d`, still inside the projection at duration `d`."""
        for k, d in enumerate(np.asarray(self.durations, dtype=int)):
            rows = np.flatnonzero(weight[:, k])
            if d >= n_months or not rows.size:
                continue
            cohorts = n_months - int(d)
            yield int(d), rows, weight[rows, k], self.new_claims[rows, :cohorts] * curves.still_open(int(d), cohorts, rows)


def build_claim_curves(tables: ClaimTables, model_points: pd.DataFrame, attained_age: np.ndarray, durations: int,
                       overlays: Dict[AssumptionType, float]) -> ClaimCurves:
    """Each policy's claim curves from `tables`, for claim durations `0 .. durations-1` (as
    far as the continuance table goes), with the basis's stress `overlays` on them."""
    # FORMULA-MAP: Step 3a — each policy's curve = continuance[disabled-age band, sex, EP, BP, d]; EP and BP take the nearest label.
    n = int(min(durations, len(tables.continuance.axes[CLAIM_DURATION])))
    share_table = tables.recovery_share
    both: List[RateTable] = [tables.continuance] + ([share_table] if share_table is not None else [])
    labels = {(i, name): policy_labels(name, model_points, table) for i, table in enumerate(both)
              for name in table.axis_names if name not in (CLAIM_DURATION, DISABLED_AGE)}
    cell, first = _cells(list(labels.values()), len(model_points))
    edges = np.unique(np.concatenate([table.axes.get(DISABLED_AGE, np.zeros(1)) for table in both]).astype(float))

    def read(i: int, table: RateTable) -> np.ndarray:
        """The table by cell, disabled-age band and claim duration."""
        coords = {name: labels[i, name][first][:, None, None] for name in table.axis_names if (i, name) in labels}
        if DISABLED_AGE in table.axes:
            own = np.asarray(table.axes[DISABLED_AGE])
            coords[DISABLED_AGE] = own[band_containing(own, edges)][None, :, None]
        values = table.lookup(**coords, **{CLAIM_DURATION: np.arange(n)[None, None, :]})
        return np.array(np.broadcast_to(values, (len(first), len(edges), n)), dtype=float)

    continuance = read(0, tables.continuance)
    share = np.clip(read(1, share_table), 0.0, 1.0) if share_table is not None else np.zeros_like(continuance)
    recovery, mortality = (float(overlays.get(a, 1.0)) for a in (AssumptionType.CLAIM_RECOVERY, AssumptionType.CLAIM_MORTALITY))
    if recovery != 1.0 or mortality != 1.0:
        continuance, share = restressed(continuance, share, recovery, mortality)
    share = np.clip(share * float(overlays.get(AssumptionType.RECOVERY, 1.0)), 0.0, 1.0)
    return ClaimCurves(continuance=continuance * float(overlays.get(AssumptionType.CONTINUANCE, 1.0)), recovery_share=share,
                       cell=cell, band=band_containing(edges, attained_age), band_edges=edges)


def _cells(columns: List[np.ndarray], policies: int) -> Tuple[np.ndarray, np.ndarray]:
    """Group policies that share every label in `columns`: each policy's group, and the
    first policy of each group."""
    code = np.zeros(policies, dtype=np.int64)
    for column in columns:
        _, own = np.unique(pd.Series(column).astype(str).to_numpy(), return_inverse=True)
        code = code * (int(own.max(initial=0)) + 1) + own
        _, code = np.unique(code, return_inverse=True)
    _, first, cell = np.unique(code, return_index=True, return_inverse=True)
    return cell.astype(np.intp), first


__all__ = ["ClaimCurves", "ClaimWindowAdjustment", "build_claim_curves"]
