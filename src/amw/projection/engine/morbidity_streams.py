"""
amw.projection.engine.morbidity_streams
=======================================
**Steps 1-5 for long-term care and critical illness, one batch of policies on one basis.**

Inputs : model points, a `Basis`, the product and the timing grid (Step 0).
Calc   : runs the steps in order: decrements (Step 1), active lives (Step 2), claims and
         recoveries (Steps 3-4), then premium and expenses (Step 5). It also says how many
         months to project so that every policy's coverage has ended (`_months_to_run_off`).
Outputs: `MorbidityStreams`: active lives, benefit design, claims and cash flows, by
         policy and month.

Upstream  : `active`, `claims` and `cashflows` (the steps themselves).
Downstream: `morbidity` (the run's own streams), `reserving` (Step 6 values these streams
            on the reserve basis) and `amw.projection.explain`.
Back-trace: `docs/formula-map.md` Steps 1-5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, Basis, months_in_force

from .active import _build_decrement_arrays, _col, _maturity_ages
from .base import Product, _ActiveLifeArrays, _BenefitDesign, _CashflowArrays, _ClaimArrays
from .cashflows import _project_premium_and_expenses
from .claims import _build_benefit_design
from .recovery import _roll_forward_states


@dataclass
class MorbidityStreams:
    """What one basis projects for a batch of policies, each `(policies x months)`."""

    active_lives: _ActiveLifeArrays
    design: _BenefitDesign
    claims: _ClaimArrays
    cashflows: _CashflowArrays


def _months_to_maturity(model_points: pd.DataFrame, basis: Basis) -> np.ndarray:
    """Months from the valuation date to each policy's maturity age, when its coverage ends;
    NaN when the basis gives it none."""
    years = _maturity_ages(model_points, basis) - _col(model_points, "issue_age", 0.0)
    return MONTHS_PER_YEAR * years - months_in_force(model_points)


def _months_to_run_off(model_points: pd.DataFrame, bases: Sequence[Basis], horizon_months: int) -> int:
    """Months to project so that the last policy's coverage has ended on every one of `bases`.

    A long-term care or critical illness reserve is the value of every premium and claim
    still to come, so it must not depend on how many months a run reports: the engine
    projects to the last maturity age in the batch, and one month past the horizon for the
    reserve at the end of its last month. When some policy has no maturity age (a basis
    with no mortality table by age), coverage is taken to end with the horizon.
    """
    # FORMULA-MAP: Step 0 — months projected = max(horizon, months to the last maturity age) + 1.
    to_maturity = np.concatenate([_months_to_maturity(model_points, basis) for basis in bases])
    if np.isnan(to_maturity).any():
        return int(horizon_months)
    return int(max(horizon_months, to_maturity.max())) + 1


def _morbidity_streams(
    model_points: pd.DataFrame,
    basis: Basis,
    product: Product,
    grid: Dict[str, np.ndarray],
    horizon_months: int,
    months_projected: Optional[np.ndarray] = None,
    need_claim_streams: bool = True,
) -> MorbidityStreams:
    """Steps 1-5 on `basis` for these policies, over `horizon_months` months.

    The run's own cash flows and the valuation streams of its reserve basis both come from
    here, so an assumption such as recovery enters both in the same way. `months_projected`
    gives each policy's own projection length when it ends before the grid does (the
    from-issue projection of Step 6b). `need_claim_streams=False` leaves out benefits and
    lives on claim when only active lives and new claims are wanted.
    """
    decrements = _build_decrement_arrays(model_points, basis, product, horizon_months, grid)
    decrements.months_projected = months_projected
    design = _build_benefit_design(model_points, basis, grid)
    active_lives, claims = _roll_forward_states(model_points, decrements, design, basis, product, horizon_months,
                                                need_claim_streams=need_claim_streams)
    cashflows = _project_premium_and_expenses(model_points, active_lives.active, claims.benefit, claims.on_claim, grid, basis.policy_expense)
    return MorbidityStreams(active_lives=active_lives, design=design, claims=claims, cashflows=cashflows)
