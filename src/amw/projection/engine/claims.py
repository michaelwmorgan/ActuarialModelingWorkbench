"""
amw.projection.engine.claims
============================
**Step 3 — benefits on long-term care and critical illness claims.**

Inputs : claims incurred each month (Step 2, or the recovery walk of Step 4); policies on
         claim at the valuation date (`status` of `claim`, `claim_duration_months`); each
         policy's claim curves (Step 3a) and benefit design (monthly benefit, elimination
         and benefit period, inflation, benefit pool).
Calc   : a claim incurred in month `s` pays in month `t` its monthly benefit times the share
         of claims still open at claim duration `t - s`, inside its payment window. Each
         month's benefit adds that up over every earlier month's claims. Claims already open
         at the valuation date carry on from their claim duration along the same curve (Step
         3c). A lump sum product pays once, when the claim is incurred (Step 3b). Every claim
         ends when its policy reaches the maturity age, as the active lives do (Step 2).
Outputs: benefit payments and lives on claim, `(policies x months)`.

Upstream  : `active` (claims incurred), `amw.projection.claim_curves`.
Downstream: `recovery` uses the benefit design and calls the benefit sum; `morbidity_streams`
            passes the results to `cashflows`; the reserves value the same design.
Back-trace: `docs/formula-map.md` Steps 3-3c.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    AssumptionType,
    Basis,
    State,
)
from amw.projection.claim_curves import ClaimWindowAdjustment, build_claim_curves

from .active import _col, _completed_policy_year_grid, _maturity_grid, _on_claim_at_start
from .base import Product, _ActiveLifeArrays, _BenefitDesign, _ClaimArrays, _OpenClaimArrays


def _build_benefit_design(model_points: pd.DataFrame, basis: Basis, grid: Dict[str, np.ndarray]) -> _BenefitDesign:
    """What each policy's claims pay and how they run off, on the projection grid."""
    completed_years = _completed_policy_year_grid(grid)
    P, N = completed_years.shape
    factor = (1.0 + _col(model_points, "inflation_rider", 0.0))[:, None] ** completed_years
    # FORMULA-MAP: Step 3 — claims end at the maturity age: no claim pays from the month the policy reaches it.
    maturity = _maturity_grid(model_points, basis, grid, N)
    if maturity is not None:
        # Every payment, here and in the reserves, is the monthly benefit times this factor at
        # the payment month, so a factor of 0 from the maturity age on ends every claim then.
        factor = factor * (1.0 - maturity)
    on_claim = _on_claim_at_start(model_points)
    open_duration = np.where(on_claim, _col(model_points, "claim_duration_months", 0.0), 0.0).astype(int)
    # Claims open at the valuation date read the curves from their claim duration on.
    curves = build_claim_curves(basis.provider.claim_tables(), model_points,
                                np.broadcast_to(np.asarray(grid["attained_age"]), (P, N)),
                                N + int(open_duration.max(initial=0)), basis.overlays)
    once, restoration = _benefit_pool_terms(model_points)
    design = _BenefitDesign(
        elimination=_col(model_points, "elimination_period_months", 0.0).astype(int),
        benefit_period=_col(model_points, "benefit_period_months", np.inf),
        benefit_monthly=_col(model_points, "benefit_monthly", 0.0),
        benefit_lump_sum=_col(model_points, "benefit_lump_sum", 0.0),
        inflation_factor=factor,
        claim_curves=curves,
        elimination_once=once,
        restoration_months=restoration,
        maturity=maturity,
    )
    if on_claim.any():
        design.open_claims = _open_claim_arrays(model_points, basis, grid, design, open_duration)
    return design


def _benefit_pool_terms(model_points: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """The benefit-pool terms that apply when a life claims again after recovering.

    `elimination_once_per_lifetime` (default 0): 1 when the elimination period is
    served once per lifetime, so a re-claim pays from its first month.
    `benefit_restoration_months` (default blank): the whole months a recovered
    life must stay off claim before the full benefit period is restored. Blank
    means never: the pool stays reduced by the months already paid. 0 means every
    claim has its own full benefit period. Returns the two as arrays, with
    "never" as infinity."""
    once = _col(model_points, "elimination_once_per_lifetime", 0.0) > 0.0
    restoration = _col(model_points, "benefit_restoration_months", np.inf)
    bad = (restoration < 0.0) | (np.isfinite(restoration) & (restoration != np.floor(restoration)))
    if bad.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()
        raise ValueError(
            "benefit_restoration_months must be blank or a whole number of months, 0 or more: "
            f"{list(ids[bad][:5])}."
        )
    return once, restoration


def _check_open_claims(model_points: pd.DataFrame, product: Product, grid: Dict[str, np.ndarray]) -> None:
    """Model points on claim at the valuation date must be possible: the product
    has a claim state, and the claim began after the policy was issued."""
    on_claim = _on_claim_at_start(model_points)
    if not on_claim.any():
        return
    ids = model_points["model_point_id"].astype(str).to_numpy()
    if State.CLAIM not in product.states or not product.pays_while_on_claim:
        raise ValueError(
            f"Product {product.name!r} pays no continuing benefit, so a policy cannot be on claim at the "
            f"valuation date: {list(ids[on_claim][:5])}. Leave out policies whose claim has been paid."
        )
    duration = _col(model_points, "claim_duration_months", 0.0)
    months_in_force = np.asarray(grid["policy_duration_months"], dtype=float)[:, 0]
    bad = on_claim & ((duration < 0) | (duration > months_in_force))
    if bad.any():
        raise ValueError(
            "claim_duration_months must be between 0 and the policy's months since issue for model points "
            f"on claim: {list(ids[bad][:5])}."
        )


def _open_claim_arrays(
    model_points: pd.DataFrame,
    basis: Basis,
    grid: Dict[str, np.ndarray],
    design: _BenefitDesign,
    open_duration: np.ndarray,
) -> _OpenClaimArrays:
    """Step 3c: claims already open at the valuation date.

    A model point on claim holds `count` lives who became disabled
    `claim_duration_months` (`d0`) ago. They carry on along the continuance curve
    for their disabled age from duration `d0`, so the share still on claim in
    projection month `t` is `cont[d0 + t] / cont[d0]`. The elimination and benefit
    periods count from disablement, as for any claim: a claim past its benefit
    period pays nothing more. A stress on `continuance` scales the remaining payments
    and lives on claim, as for every claim, but not the lives who recover.
    """
    # FORMULA-MAP: Step 3c — open claims: on claim[t] = lives x cont[d0+t] / cont[d0]; paid while EP <= d0+t < EP+BP.
    P, N = design.inflation_factor.shape
    lives = np.where(_on_claim_at_start(model_points), _col(model_points, "count", 1.0), 0.0)
    months_in_force = np.asarray(grid["policy_duration_months"], dtype=float)[:, 0]
    disabled_age = _col(model_points, "issue_age", 0.0) + np.floor(
        np.maximum(months_in_force - open_duration, 0.0) / MONTHS_PER_YEAR)
    continuance, recovery_share = design.claim_curves.of_disabled_age(disabled_age)    # (policies x claim durations)
    d = open_duration[:, None] + np.arange(N + 1)[None, :]                             # claim duration, months 0..N

    def at_duration(curve: np.ndarray) -> np.ndarray:
        within = np.minimum(d, curve.shape[1] - 1)
        return np.where(d < curve.shape[1], np.take_along_axis(curve, within, axis=1), 0.0)

    share_open = at_duration(continuance)
    still_open = np.divide(share_open, share_open[:, :1], out=np.zeros_like(share_open), where=share_open[:, :1] > 0.0)
    still_open *= lives[:, None]                                                       # lives still on claim
    covered = d[:, :N] < (design.elimination + design.benefit_period)[:, None]
    paying = covered & (d[:, :N] >= design.elimination[:, None])
    on_claim = float(basis.overlays.get(AssumptionType.CONTINUANCE, 1.0)) * still_open[:, :N] * covered
    benefit = on_claim * paying * design.benefit_monthly[:, None] * design.inflation_factor
    recoveries = (still_open[:, :N] - still_open[:, 1:]) * covered * at_duration(recovery_share)[:, :N]
    if design.maturity is not None:
        # The claim ends when the policy reaches its maturity age: nobody is on claim, or
        # recovers from it, from then on (the payments end through the inflation factor).
        on_claim = on_claim * (1.0 - design.maturity)
        recoveries = recoveries * (1.0 - design.maturity)
    return _OpenClaimArrays(lives=lives, duration=open_duration, on_claim=on_claim, benefit=benefit,
                            recoveries=recoveries)


def _project_claim_cashflows(
    active_lives: _ActiveLifeArrays,
    design: _BenefitDesign,
    product: Product,
    adjustments: Sequence[ClaimWindowAdjustment] = (),
) -> _ClaimArrays:
    """Benefit payments, and lives on claim at the start of each month: each month's new
    claims carried forward along the continuance curve, added up over every earlier month.
    A claim that begins in a month is paid in it when there is no elimination period, but its
    life is still among the active ones at the start, and on claim from the next month.

    Every claim runs over its policy's first-claim window. `adjustments` (from the
    recovery walk) then correct the claims made again after a recovery at the few
    durations where their window differs (Step 4b). Nothing is paid, and nobody is
    on claim, from the month the policy reaches its maturity age."""
    # FORMULA-MAP: Step 3 — benefit[t] = sum over s of inc[s] x cont[t-s] x benefit x inflation x window (+ Step 3b lump sum).
    P, N = active_lives.active.shape
    benefit = np.zeros((P, N))
    on_claim = np.zeros((P, N))

    if product.pays_while_on_claim:
        curves = design.claim_curves
        window_end = design.elimination + design.benefit_period
        monthly_benefit = design.benefit_monthly[:, None] * design.inflation_factor
        for d in range(min(N, curves.durations)):
            covered = d < window_end
            if not covered.any():
                break                                      # every claim is past its benefit period
            open_now = active_lives.new_claims[:, : N - d] * curves.still_open(d, N - d) * covered[:, None]
            if d > 0:
                on_claim[:, d:] += open_now
            paying = covered & (d >= design.elimination)
            if paying.any():
                benefit[:, d:] += open_now * paying[:, None] * monthly_benefit[:, d:]

        for adjustment in adjustments:
            # FORMULA-MAP: Step 4c — re-claims: add (re-claim window - first-claim window) at the durations that differ.
            for d, rows, weight, claims in adjustment.cohorts(curves, N, adjustment.covered):
                if d > 0:
                    on_claim[rows, d:] += claims * weight[:, None]
            for d, rows, weight, claims in adjustment.cohorts(curves, N, adjustment.paying):
                benefit[rows, d:] += claims * weight[:, None] * monthly_benefit[rows, d:]

        if design.open_claims is not None:
            benefit += design.open_claims.benefit
            on_claim += design.open_claims.on_claim
        if design.maturity is not None:
            on_claim *= 1.0 - design.maturity              # the payments already stop, through the inflation factor

    if product.pays_when_claim_begins:
        benefit += active_lives.new_claims * design.benefit_lump_sum[:, None] * design.inflation_factor

    return _ClaimArrays(benefit=benefit, on_claim=on_claim, window_adjustments=tuple(adjustments))
