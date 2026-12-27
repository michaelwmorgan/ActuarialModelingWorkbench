"""
amw.projection.engine.recovery
==============================
**Step 4 — lives who recover from a claim and become active again.**

Inputs : the active-life decrements (Step 1), the benefit design and claim curves (Step 3),
         and the terms of the benefit pool on a claim made again after a recovery.
Calc   : a recovered life pays premium, can lapse or die, and can claim again, so active
         lives and claims have to be worked out together. A month-by-month walk carries
         forward, from each month's new claims, the lives who will recover from them in each
         later month. Lives who recovered after benefits began are kept apart, because their
         next claim has less of the benefit pool left (Step 4b). Without recoveries the
         one-way calculation of Steps 2 and 3 is enough.
Outputs: active lives, claims incurred, benefits and lives on claim, `(policies x months)`.

Upstream  : `active` (decrements), `claims` (benefit design, open claims, the benefit sum),
            `amw.projection.claim_curves`.
Downstream: `morbidity_streams` calls `_roll_forward_states`; `amw.projection.explain` walks one policy the same way, claim by claim.
Back-trace: `docs/formula-map.md` Steps 4-4c.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from amw.core import AssumptionType, Basis
from amw.projection.claim_curves import ClaimCurves, ClaimWindowAdjustment

from .active import _active_at_start, _roll_forward_active_lives
from .base import Product, _ActiveLifeArrays, _BenefitDesign, _ClaimArrays, _DecrementArrays
from .claims import _project_claim_cashflows


#: Groups of active lives in the recovery walk (Step 4b). A life who recovers
#: after benefits began claims again under the benefit-pool terms, so the walk
#: keeps those lives apart from lives who have never claimed:
#:   `_FIRST`   never claimed, or recovered before benefits began: full benefit period
#:   `_REDUCED` recovered after benefits began: pool reduced by the months already paid
#:   `_FULL`    recovered, with the full benefit period back (restored, or every claim separate)
_FIRST, _REDUCED, _FULL = 0, 1, 2


def _recovery_density(curves: ClaimCurves, n_d: int) -> np.ndarray:
    """The share of a claim that recovers in each claim month `d`, per claim incurred, by
    cell and disabled-age band: `S[d] x (1 - S[d+1] / S[d]) x recovery share[d]`, where
    `S[d] = cont[d] / cont[0]` is the share still on claim at duration `d`.

    Shape `(cells x bands x durations)`, for the first `n_d` durations. A stress on
    `continuance` scales payments, not lives, so it cancels in these ratios. A claim still
    open at the last duration tracked ends there."""
    cont = curves.continuance[:, :, :n_d]
    later = np.zeros_like(cont)
    later[..., :-1] = cont[..., 1:]
    ends = np.clip(1.0 - np.divide(later, cont, out=np.zeros_like(cont), where=cont > 0.0), 0.0, 1.0)
    ends[..., -1] = 1.0
    still_open = np.divide(cont, cont[..., :1], out=np.zeros_like(cont), where=cont[..., :1] > 0.0)
    return still_open * ends * curves.recovery_share[:, :, :n_d]


def _first_claim_band_weights(
    model_points: pd.DataFrame, decrements: _DecrementArrays, curves: ClaimCurves
) -> np.ndarray:
    """How each policy's first claims spread over the disabled-age bands,
    `(policies x bands)`: the claims a one-way roll-forward (no recovery) incurs
    in each band over the policy's projection. Weights each band's months used
    when averaging them."""
    P, n_bands = len(model_points), len(curves.band_edges)
    if n_bands == 1:
        return np.ones((P, 1))
    i = decrements.incidence
    survive = np.clip(1.0 - decrements.mortality - decrements.lapse - i, 0.0, 1.0)
    in_force = np.cumprod(np.hstack([np.ones((P, 1)), survive[:, :-1]]), axis=1)
    if decrements.maturity is not None:
        in_force = in_force * (1.0 - decrements.maturity)
    claims = _active_at_start(model_points)[:, None] * in_force * i
    if decrements.months_projected is not None:
        months = np.arange(claims.shape[1])[None, :]
        claims = np.where(months < decrements.months_projected[:, None], claims, 0.0)
    band = curves.band[:, : claims.shape[1]]
    return np.stack([(claims * (band == b)).sum(axis=1) for b in range(n_bands)], axis=1)


@dataclass
class _RecoveryRoutes:
    """Where the lives recovering from each group's claims go (Step 4b), for one
    batch of policies.

    `routes` lists `(from_group, to_group, density, n)`: `density[p, band, d]` is
    the share of a claim incurred by `from_group`, in disabled-age band `band`,
    that recovers between durations `d` and `d + 1` and joins `to_group`, for
    durations `0 .. n-1`. `open_to[g]` holds the recoveries of claims open at the
    valuation date that join group `g`, by projection month. `group_of[g]` is the
    group that group `g`'s lives sit in for each policy: a group that pays exactly
    like another (same payment window and incidence) merges into it. Lives in
    `_REDUCED` on the policies `restore_rows` move to `restore_to` after
    `restore_months` claim-free months.

    A re-claim in `_REDUCED` pays from duration `reclaim_elimination` up to
    `reclaim_window_end = reclaim_elimination + BP - months_used`, where
    `months_used` is the policy's average months paid before recovering (the end
    can fall partway through a month).
    """

    groups: Tuple[int, ...]
    routes: List[Tuple[int, int, np.ndarray, int]]
    open_to: Dict[int, np.ndarray]
    group_of: Dict[int, np.ndarray]
    restore_rows: np.ndarray
    restore_months: np.ndarray
    restore_to: np.ndarray
    reclaim_incidence: float
    reclaim_elimination: np.ndarray
    reclaim_window_end: np.ndarray
    months_used: np.ndarray

    def window_adjustments(
        self, new_claims: Dict[int, np.ndarray], design: _BenefitDesign, n_d: int
    ) -> Tuple[ClaimWindowAdjustment, ...]:
        """The re-claim groups' payment windows less the first-claim window, at the
        durations where they differ (Step 4c)."""
        d = np.arange(n_d, dtype=float)[None, :]
        ep = design.elimination.astype(float)[:, None]
        window_end = ep + np.asarray(design.benefit_period, dtype=float)[:, None]
        first_covered = (d < window_end).astype(float)
        first_paying = first_covered * (d >= ep)
        reclaim_ep = self.reclaim_elimination[:, None]
        out = []
        for g in self.groups:
            if g == _FIRST:
                continue
            if g == _REDUCED:
                covered = np.clip(self.reclaim_window_end[:, None] - d, 0.0, 1.0)
            else:
                bp = np.asarray(design.benefit_period, dtype=float)[:, None]
                covered = (d < reclaim_ep + bp).astype(float)
            paying = covered * (d >= reclaim_ep)
            own = (self.group_of[g] == g)[:, None]
            paying = np.where(own, paying - first_paying, 0.0)
            covered = np.where(own, covered - first_covered, 0.0)
            cols = np.flatnonzero(np.any(paying != 0.0, axis=0) | np.any(covered != 0.0, axis=0))
            if cols.size:
                out.append(ClaimWindowAdjustment(new_claims=new_claims[g], durations=cols,
                                                 paying=paying[:, cols], covered=covered[:, cols]))
        return tuple(out)


def _recovery_routes(
    model_points: pd.DataFrame,
    decrements: _DecrementArrays,
    design: _BenefitDesign,
    n_d: int,
    reclaim_incidence: float,
) -> _RecoveryRoutes:
    """Step 4b: the benefit pool after a recovery.

    A claim recovering between durations `d` and `d + 1` returns its life to
    active. Where it goes depends on how far the claim got:

      * before benefits began (`d < EP`): back to the group it came from, as if
        the claim never happened;
      * after benefits began, with pool left: to `_REDUCED`, the benefit period now
        reduced by the months already paid (`d - EP + 1` for a first claim);
      * in the month the pool runs out: the policy ends, its benefits paid in full.

    A policy whose `benefit_restoration_months` is 0 treats every claim as
    separate: its recovered lives get the full benefit period back at once
    (`_FULL`), even after a claim that used the whole pool. With restoration after
    `R` months, lives in `_REDUCED` move to `_FULL` once off claim for `R` months.

    A re-claim serves the elimination period again unless
    `elimination_once_per_lifetime` is set, and lives who recovered after
    benefits began claim at the basis's `RECLAIM` overlay times the incidence
    rate (default 1). Each policy's `_REDUCED` pool uses its average months used:
    the months its first claims are expected to have paid when they recover,
    weighted over disabled-age bands by where its first claims fall (or, for a
    policy on claim at the valuation date, the months its open claim will have
    paid). A re-claim recovering in `_REDUCED` stays there at that average.
    """
    # FORMULA-MAP: Step 4b — recovered lives join FIRST (before benefits), REDUCED (pool − months used) or FULL (restored).
    curves = design.claim_curves
    P = len(model_points)
    N = decrements.incidence.shape[1]
    ep = design.elimination.astype(float)
    bp = np.asarray(design.benefit_period, dtype=float)
    once = design.elimination_once if design.elimination_once is not None else np.zeros(P, dtype=bool)
    restoration = (design.restoration_months if design.restoration_months is not None
                   else np.full(P, np.inf))
    f = float(reclaim_incidence)
    reclaim_ep = np.where(once, 0.0, ep)
    separate = restoration == 0.0
    # A group that pays exactly like another merges into it.
    full_to = np.where((reclaim_ep == ep) & (f == 1.0), _FIRST, _FULL)
    reduced_to = np.where(~np.isfinite(bp) | separate, full_to, _REDUCED)
    group_of = {_FIRST: np.full(P, _FIRST), _REDUCED: reduced_to, _FULL: full_to}

    rho = _recovery_density(curves, n_d)[curves.cell]                  # (policies x bands x durations)
    d = np.arange(n_d, dtype=float)[None, :]
    epc, bpc, rec_ep, sep = ep[:, None], bp[:, None], reclaim_ep[:, None], separate[:, None]

    # First claims pay while EP <= d < EP + BP; a recovery at d has used d - EP + 1 months.
    first_covered = d < epc + bpc
    first_before = d < epc
    first_after = first_covered & ~first_before & (sep | (d - epc + 1.0 < bpc))

    # Each policy's average months used, weighted over the bands its first claims fall
    # in. It counts the recoveries early enough to claim again within the policy's
    # projection of `L` months: a first claim recovering at duration `d` is active
    # from month `d + 1` at the earliest, so durations below `L - 1`. (That also
    # leaves out the claims the walk ends at its last duration when the horizon
    # cuts it short of the curve.) A policy that reaches its maturity age within
    # the projection counts only to the maturity month, when every claim ends.
    projected = (np.full((P, 1), float(N)) if decrements.months_projected is None
                 else np.asarray(decrements.months_projected, dtype=float)[:, None])
    if decrements.maturity is not None:
        projected = np.minimum(projected, (1.0 - decrements.maturity).sum(axis=1)[:, None])
    counted = first_after & (d < projected - 1.0)
    after_density = rho * counted[:, None, :]
    band_weight = _first_claim_band_weights(model_points, decrements, curves)
    used = np.maximum(d - epc + 1.0, 0.0)
    num = (band_weight * (after_density * used[:, None, :]).sum(axis=-1)).sum(axis=-1)
    den = (band_weight * after_density.sum(axis=-1)).sum(axis=-1)
    months_used = np.divide(num, den, out=np.zeros(P), where=den > 0.0)

    # Claims open at the valuation date, at claim duration D = d0 + t.
    open_to: Dict[int, np.ndarray] = {}
    open_claims = design.open_claims
    if open_claims is not None:
        D = open_claims.duration[:, None] + np.arange(N, dtype=float)[None, :]
        open_before = D < epc
        open_after = open_claims.recoveries * (~open_before & (sep | (D - epc + 1.0 < bpc)))
        o_den = open_after.sum(axis=1)
        o_num = (open_after * (D - epc + 1.0)).sum(axis=1)
        on_claim = open_claims.lives > 0.0
        months_used = np.where(on_claim, np.divide(o_num, o_den, out=np.zeros(P), where=o_den > 0.0), months_used)
        open_to[_FIRST] = open_claims.recoveries * open_before
        for g in (_REDUCED, _FULL, _FIRST):
            joins = (reduced_to == g)[:, None]
            if joins.any():
                open_to[g] = open_to.get(g, 0.0) + open_after * joins

    # Re-claims in REDUCED pay while reclaim_ep <= d < reclaim_ep + BP - months used.
    reclaim_end = reclaim_ep + (bp - months_used)
    end = reclaim_end[:, None]
    reduced_stays = np.where(d < rec_ep, np.clip(end - d, 0.0, 1.0), np.clip(end - 1.0 - d, 0.0, 1.0))
    # Re-claims in FULL pay while reclaim_ep <= d < reclaim_ep + BP.
    full_covered = d < rec_ep + bpc
    full_before = d < rec_ep
    full_stays = full_covered & (full_before | sep)
    full_reduces = full_covered & ~full_before & ~sep & (d - rec_ep + 1.0 < bpc)

    leaving = {
        _FIRST: [(first_covered & first_before, group_of[_FIRST]), (first_after, reduced_to)],
        _REDUCED: [(reduced_stays, reduced_to)],
        _FULL: [(full_stays, full_to), (full_reduces, reduced_to)],
    }
    routes: List[Tuple[int, int, np.ndarray, int]] = []
    groups = {_FIRST}
    for src, moves in leaving.items():
        own = group_of[src] == src
        if not own.any():
            continue
        for dst in (_FIRST, _REDUCED, _FULL):
            weight = sum(np.where(own[:, None] & (to == dst)[:, None], mask, 0.0) for mask, to in moves)
            cols = np.flatnonzero(np.any(weight != 0.0, axis=0))
            if not cols.size:
                continue
            n = int(cols[-1]) + 1
            routes.append((src, dst, rho[..., :n] * weight[:, None, :n], n))
            groups.update((src, dst))
    groups.update(g for g in open_to if np.any(open_to[g]))

    restore_rows = np.flatnonzero((reduced_to == _REDUCED) & np.isfinite(restoration) & (restoration >= 1.0))
    if restore_rows.size:
        groups.update(full_to[restore_rows].tolist())
    return _RecoveryRoutes(
        groups=tuple(sorted(groups)),
        routes=routes,
        open_to=open_to,
        group_of=group_of,
        restore_rows=restore_rows,
        restore_months=restoration[restore_rows].astype(int),
        restore_to=full_to[restore_rows],
        reclaim_incidence=f,
        reclaim_elimination=reclaim_ep,
        reclaim_window_end=reclaim_end,
        months_used=months_used,
    )


def _recovery_horizon(design: _BenefitDesign, horizon_months: int) -> int:
    """Claim durations the recovery walk tracks: as far as the continuance curve
    and the projection go, and no further than the largest benefit window in the
    batch (no claim is open past it). Lifetime benefit periods keep the full
    curve."""
    n_d = int(min(horizon_months, design.claim_curves.durations))
    window_end = design.elimination + design.benefit_period
    max_we = float(np.max(window_end)) if len(window_end) else 0.0
    if np.isfinite(max_we):
        n_d = int(min(n_d, int(np.ceil(max_we)) + 1))
    return max(n_d, 1)


def _roll_forward_with_recovery(
    model_points: pd.DataFrame,
    decrements: _DecrementArrays,
    design: _BenefitDesign,
    product: Product,
    horizon_months: int,
    need_claim_streams: bool = True,
    reclaim_incidence: float = 1.0,
) -> Tuple[_ActiveLifeArrays, _ClaimArrays]:
    """Walk the active lives forward with recoveries from claim.

    Claims feed back into the active lives only through recoveries, and every claim's
    recoveries are known the month it is incurred: a claim incurred in month `s` in
    disabled-age band `b` returns `density[b, d]` of a life between durations `d` and `d + 1`
    (Step 4b). So the walk carries forward each month's future recoveries rather than the
    open claims themselves::

        new claims[s]     = active[s] x i[s]                     (re-claims x the RECLAIM stress)
        recovered[s + d] += new claims[s] x density[band(s), d]  for every later d
        active[s + 1]     = active[s] x (1 - q - w - i) + recovered[s]

    From the month a policy reaches its maturity age every active life it has leaves as a
    maturity (Step 2), and its claims end (Step 3), so nobody recovers from then on.

    Benefits and lives on claim then come from the same sum over earlier months' claims as
    without recovery (`_project_claim_cashflows`), so a claim pays exactly as long as its
    continuance curve says. Lives who recovered after benefits began are kept in their own
    groups; the claims they make are corrected for their payment window at the few
    durations where it differs (Step 4c). Claims open at the valuation date run on their own
    curve (Step 3c) and their recoveries rejoin the active lives. `need_claim_streams=False`
    leaves out the benefits and lives on claim when only the active lives are wanted.
    """
    # FORMULA-MAP: Step 4 — recovery walk: active[s+1] = active[s] x (1-q-w-i) + sum over earlier claims of new claims x recovery density.
    P, N = len(model_points), horizon_months
    curves = design.claim_curves
    n_d = _recovery_horizon(design, N)
    routes = _recovery_routes(model_points, decrements, design, n_d, reclaim_incidence)

    q, w, i = decrements.mortality, decrements.lapse, decrements.incidence
    f = routes.reclaim_incidence
    survive = np.clip(1.0 - q - w - i, 0.0, 1.0)
    survive_again = survive if f == 1.0 else np.clip(1.0 - q - w - f * i, 0.0, 1.0)
    groups = routes.groups
    rate = {g: i if g == _FIRST or f == 1.0 else f * i for g in groups}
    keep = {g: survive if g == _FIRST else survive_again for g in groups}

    # recovered[g][:, t]: lives joining group g at the end of month t.
    recovered = {g: np.zeros((P, N + n_d)) for g in groups}
    for g, arr in routes.open_to.items():
        recovered[g][:, :N] += arr
    lives = {g: np.zeros(P) for g in groups}
    lives[_FIRST] = _active_at_start(model_points).astype(float)
    new_claims = {g: np.zeros((P, N)) for g in groups}
    active = np.zeros((P, N))

    rows = np.arange(P)
    clock_rows, clock_months = routes.restore_rows, routes.restore_months
    clock = np.zeros((clock_rows.size, int(clock_months.max(initial=0))))
    clock_index = np.arange(clock_rows.size)
    maturity = decrements.maturity
    matured = None if maturity is None else np.zeros((P, N))
    for t in range(N):
        if maturity is not None:
            stays = 1.0 - maturity[:, t]
            for g in groups:
                matured[:, t] += lives[g] * maturity[:, t]
                lives[g] = lives[g] * stays
            if clock_rows.size:
                clock *= stays[clock_rows][:, None]
        active[:, t] = sum(lives[g] for g in groups)
        claims_t = {}
        for g in groups:
            claims_t[g] = lives[g] * rate[g][:, t]
            new_claims[g][:, t] = claims_t[g]
        for src, dst, density, n in routes.routes:
            recovered[dst][:, t:t + n] += claims_t[src][:, None] * density[rows, curves.band[:, t], :]
        if maturity is not None:
            # Claims end at the maturity age too, so nobody recovers from then on.
            for g in groups:
                recovered[g][:, t] *= stays
        for g in groups:
            lives[g] = lives[g] * keep[g][:, t] + recovered[g][:, t]
        if clock_rows.size:
            # Restoration: lives in REDUCED off claim for their policy's months move on.
            clock *= keep[_REDUCED][clock_rows, t][:, None]
            restored = clock[clock_index, clock_months - 1].copy()
            clock[clock_index, clock_months - 1] = 0.0
            clock = np.roll(clock, 1, axis=1)
            clock[:, 0] = recovered[_REDUCED][clock_rows, t]
            lives[_REDUCED][clock_rows] -= restored
            for g in np.unique(routes.restore_to):
                to_g = routes.restore_to == g
                lives[int(g)][clock_rows[to_g]] += restored[to_g]

    active_lives = _ActiveLifeArrays(
        active=active,
        new_claims=sum(new_claims[g] for g in groups),
        dead=np.cumsum(active * q, axis=1) - active * q,           # to the start of each month
        lapsed=np.cumsum(active * w, axis=1) - active * w,
        matured=None if matured is None else np.cumsum(matured, axis=1),
    )
    adjustments = routes.window_adjustments(new_claims, design, n_d)
    if need_claim_streams:
        return active_lives, _project_claim_cashflows(active_lives, design, product, adjustments)
    nothing = np.zeros((P, N))
    return active_lives, _ClaimArrays(benefit=nothing, on_claim=nothing, window_adjustments=adjustments)


def _roll_forward_states(
    model_points: pd.DataFrame,
    decrements: _DecrementArrays,
    design: _BenefitDesign,
    basis: Basis,
    product: Product,
    horizon_months: int,
    need_claim_streams: bool = True,
) -> Tuple[_ActiveLifeArrays, _ClaimArrays]:
    """Active lives and claims on `basis`: the recovery walk when the basis has recoveries,
    else the one-way calculation (Steps 2 and 3)."""
    if product.pays_while_on_claim and design.claim_curves.recovery_share.any():
        reclaim = float(basis.overlays.get(AssumptionType.RECLAIM, 1.0))
        if reclaim < 0.0:
            raise ValueError(f"The RECLAIM overlay must be 0 or more (got {reclaim}).")
        return _roll_forward_with_recovery(model_points, decrements, design, product, horizon_months,
                                           need_claim_streams=need_claim_streams, reclaim_incidence=reclaim)
    active_lives = _roll_forward_active_lives(model_points, decrements, horizon_months)
    return active_lives, _project_claim_cashflows(active_lives, design, product)
