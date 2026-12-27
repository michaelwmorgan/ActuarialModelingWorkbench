"""
amw.projection.engine.reserving
===============================
**Step 6 — the reserves a long-term care or critical illness run holds.**

Inputs : the run's streams (Steps 1-5), the basis its reserves are valued on (the locked
         `reserve_basis`, or the run's own) and each policy's reserve method.
Calc   : projects the policies on the reserve basis and hands those streams to
         `amw.projection.reserves`, which values each active life and each open claim. When
         the reserve basis is not the run's, those values are held for the run's own lives
         (`HeldLives`). A policy already in force at the valuation date is also projected
         from issue on the reserve basis, because a net-premium reserve's valuation premium
         is fixed at issue.
Outputs: the active-life reserve (ALR), the disabled-life (claim) reserve (DLR), their
         total, its increase and the interest on it; and, on a basis with `tax_reserves`,
         each policy's tax reserve (Step T1).

Upstream  : `morbidity` (the run's streams) and `morbidity_streams` (the reserve basis's).
Downstream: `morbidity` puts the columns in the result; `amw.projection.explain` shows the
            same values for one policy.
Back-trace: `docs/formula-map.md` Step 6.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from amw.core import (
    Basis,
    CashFlow,
    MONTHS_PER_YEAR,
    ReserveItem,
    State,
    TaxItem,
    ValuationMethod,
    duration_grid,
)
from amw.projection.reserves import HeldLives, ReserveInputs, compute_reserves, get_reserve_method

from .active import _col, _maturity_ages
from .base import Product
from .morbidity_streams import MorbidityStreams, _morbidity_streams
from .tax_items import _contract_tax_reserve


def _reserve_columns(
    model_points: pd.DataFrame,
    basis: Basis,
    product: Product,
    grid: Dict[str, np.ndarray],
    horizon_months: int,
    methods: Sequence[ValuationMethod],
    run: MorbidityStreams,
) -> Dict[str, np.ndarray]:
    """The reserve balances and items of a run, `(policies x months)`, and its tax reserve
    when the basis asks for one."""
    # FORMULA-MAP: Step 6 — DLR + ALR (per method) = total; investment_income and reserve_increase.
    reserves = compute_reserves(_reserve_valuation_inputs(model_points, basis, product, grid, horizon_months, methods, run), methods)
    columns = {
        ReserveItem.ALR.value: reserves.alr,
        ReserveItem.DLR.value: reserves.dlr,
        ReserveItem.TOTAL.value: reserves.total,
        CashFlow.RESERVE_INCREASE.value: reserves.reserve_increase,
        CashFlow.INVESTMENT_INCOME.value: reserves.investment_income,
    }
    if basis.tax_reserves is not None:
        # FORMULA-MAP: Step T1 — long-term care and critical illness: 92.81% of the active-life reserve + the claim share of the claim reserve.
        columns[TaxItem.TAX_RESERVE.value] = (_contract_tax_reserve(basis.tax_reserves, reserves.alr)
                                              + basis.tax_reserves.claim_reserve_share * reserves.dlr)
    return columns


def _reserve_valuation_inputs(
    model_points: pd.DataFrame,
    basis: Basis,
    product: Product,
    grid: Dict[str, np.ndarray],
    horizon_months: int,
    methods: Sequence[ValuationMethod],
    run: MorbidityStreams,
) -> ReserveInputs:
    """Everything `compute_reserves` needs for this batch of policies.

    The valuation streams run from projection month 0 (the valuation date): the run's own
    when its reserves are valued on its own basis, else the reserve basis's, to be held for
    the run's lives. When a policy is already in force there and its reserve method fixes
    the valuation premium at issue, the reserve basis is also projected **from issue**, and
    the net premiums are solved from that projection (`ReserveInputs.issue`).
    """
    reserve_basis = basis.reserve_basis or basis
    own = reserve_basis is basis
    inputs = _valuation_inputs(model_points, reserve_basis, product, grid, horizon_months, run if own else None)
    if not own:
        inputs.held = _held_lives(run)
    fixed_at_issue = np.array([get_reserve_method(m).premium_fixed_at_issue for m in methods], dtype=bool)
    if (inputs.in_force_at_start() & fixed_at_issue).any():
        # FORMULA-MAP: Step 6b — in-force net premiums: each policy valued from issue to the end of its coverage.
        span = _months_valued_from_issue(model_points, reserve_basis, grid, horizon_months)
        issue_points, issue_horizon = _issue_model_points(model_points), int(span.max())
        inputs.issue = _valuation_inputs(issue_points, reserve_basis, product, duration_grid(issue_points, issue_horizon),
                                         issue_horizon, months_projected=span).valued_to(span)
    return inputs


def _valuation_inputs(
    model_points: pd.DataFrame,
    reserve_basis: Basis,
    product: Product,
    grid: Dict[str, np.ndarray],
    horizon_months: int,
    streams: Optional[MorbidityStreams] = None,
    months_projected: Optional[np.ndarray] = None,
) -> ReserveInputs:
    """The reserve basis's valuation streams for these policies on `grid`: `streams` when
    they are already projected, else projected here.

    A basis with `claim_cost_reserve` holds a **tabular claim-cost** reserve on a product
    that pays while a claim lasts, a hybrid: the ALR values future claims from an input
    claim-cost table charged to the active lives, while the DLR is still first-principles from
    incidence and continuance, so claims incurred during the projection carry a real claim
    reserve. Nothing is counted twice: the ALR covers claims incurred from each valuation month
    on, the DLR those before it. A lump sum (critical illness) is always valued from incidence.
    """
    claim_cost = reserve_basis.claim_cost_reserve and product.pays_while_on_claim
    if streams is None:
        # The claim-cost reserve takes only active lives and new claims from here, so the
        # benefits and lives on claim can be left out.
        streams = _morbidity_streams(model_points, reserve_basis, product, grid, horizon_months, months_projected,
                                     need_claim_streams=not claim_cost)
    lives, design, claims, flows = streams.active_lives, streams.design, streams.claims, streams.cashflows
    continuance_benefit = product.pays_while_on_claim
    # Claims already open at the valuation date (Step 3c) are all in the DLR.
    open_claims = design.open_claims if continuance_benefit else None
    return ReserveInputs(
        benefit=claims.benefit,
        unit_annuity=lives.active * flows.premium_due,
        gross_premium=flows.premium,
        expense=flows.commission + flows.maintenance_expense + flows.claim_expense,
        discount=reserve_basis.discount,
        active=lives.active,
        continuance_benefit=continuance_benefit,
        inc=lives.new_claims,
        claim_curves=design.claim_curves if continuance_benefit else None,
        elimination=design.elimination,
        benefit_period=design.benefit_period,
        benefit_monthly=design.benefit_monthly,
        infl_factor=design.inflation_factor,
        active_outgo_override=_claim_cost_outgo(model_points, reserve_basis, grid, streams) if claim_cost else None,
        open_claim_benefit=None if open_claims is None else open_claims.benefit,
        open_claim_lives=None if open_claims is None else open_claims.on_claim,
        window_adjustments=claims.window_adjustments if continuance_benefit else (),
        months_since_issue=grid["policy_duration_months"],
    )


def _claim_cost_outgo(model_points: pd.DataFrame, reserve_basis: Basis, grid: Dict[str, np.ndarray],
                      streams: MorbidityStreams) -> np.ndarray:
    """The active lives' expected claim cost each month from the claim-cost table, which is
    already monthly: `active x claim cost x monthly benefit x inflation`."""
    # FORMULA-MAP: Step 6c — tabular claim cost outgo = A x claim cost x monthly benefit x inflation.
    claim_cost = reserve_basis.provider.claim_cost_grid(model_points, grid)
    design = streams.design
    return streams.active_lives.active * claim_cost * design.benefit_monthly[:, None] * design.inflation_factor


def _held_lives(run: MorbidityStreams) -> HeldLives:
    """The run's own active lives and open claims, which its reserves are held for."""
    design, open_claims = run.design, run.design.open_claims
    return HeldLives(
        active=run.active_lives.active,
        new_claims=run.active_lives.new_claims,
        claim_curves=design.claim_curves,
        window_adjustments=run.claims.window_adjustments,
        open_claims=None if open_claims is None else open_claims.on_claim,
        in_force=None if design.maturity is None else 1.0 - design.maturity,
    )


def _months_valued_from_issue(model_points: pd.DataFrame, reserve_basis: Basis, grid: Dict[str, np.ndarray],
                              horizon_months: int) -> np.ndarray:
    """Months from each policy's issue date to the end of its coverage: its maturity age, or,
    without one, the end of the projection. At least one, for a policy past its maturity
    age when it was issued."""
    in_force = np.maximum(np.asarray(grid["policy_duration_months"], dtype=float)[:, 0], 0.0)
    coverage = MONTHS_PER_YEAR * (_maturity_ages(model_points, reserve_basis) - _col(model_points, "issue_age", 0.0)) + 1.0
    return np.maximum(np.fmin(horizon_months + in_force, coverage), 1.0)


def _issue_model_points(model_points: pd.DataFrame) -> pd.DataFrame:
    """The same policies as they stood on their issue date.

    Same issue age, benefits and premium; duration zero; active and not on claim;
    and, where both dates are given, valued at the issue date — so policy years and
    attained ages run from issue exactly as they did for the policy. (The monthly
    benefit on a model point is already the issue-date benefit: benefit inflation
    compounds from issue.)
    """
    out = model_points.copy()
    out["duration_months"] = 0
    if {"issue_date", "valuation_date"}.issubset(out.columns):
        issue = pd.to_datetime(out["issue_date"], errors="coerce")
        valuation = pd.to_datetime(out["valuation_date"], errors="coerce")
        out["valuation_date"] = valuation.where(issue.isna() | valuation.isna(), issue)
    if "status" in out.columns:
        out["status"] = State.ACTIVE.value
    if "claim_duration_months" in out.columns:
        out["claim_duration_months"] = 0
    return out
