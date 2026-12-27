"""
amw.projection.engine.morbidity
===============================
**Long-term care and critical illness: Steps 0-6 for one batch of policies.**

Inputs : model points, the run's `Basis` (its `reserve_basis` included) and the reserve
         method of each policy.
Calc   : the timing grid (Step 0), the run's cash flows (Steps 1-5, `morbidity_streams`),
         then the reserves it holds (Step 6, `reserving`). Every policy is projected until
         its coverage ends, whatever the horizon, so a short run holds the same reserves as
         a long one.
Outputs: the result columns, `(policies x months)` for the months the run reports.

Upstream  : `runner`, which hands over one batch at a time.
Downstream: `frame` (Step 9) assembles the columns. `life` and `payout` do the same job for
            the life, annuity and pension risk transfer products.
Back-trace: `docs/formula-map.md` Steps 0-6.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from amw.core import Basis, CashFlow, Occupancy, ValuationMethod, duration_grid
from amw.projection.reserves import get_reserve_method

from .active import _col
from .base import Product
from .claims import _check_open_claims
from .morbidity_streams import _months_to_run_off, _morbidity_streams
from .reserving import _reserve_columns


def _benefit_window_groups(model_points: pd.DataFrame, product: Product) -> List[np.ndarray]:
    """Row positions of the policies with a finite benefit period and of those with
    a lifetime one, or a single group when the batch holds only one kind (or the
    product pays no continuing benefit)."""
    rows = np.arange(len(model_points))
    if not product.pays_while_on_claim:
        return [rows]
    finite = np.isfinite(_col(model_points, "benefit_period_months", np.inf))
    if finite.all() or not finite.any():
        return [rows]
    return [rows[finite], rows[~finite]]


def _project_group(model_points: pd.DataFrame, basis: Basis, product: Product, N: int,
                   methods: Sequence[ValuationMethod], holds_reserve: bool) -> Dict[str, np.ndarray]:
    """Steps 0-6 for policies whose claims run about as long as each other's."""
    reserve_basis = basis.reserve_basis or basis
    months = _months_to_run_off(model_points, [basis, reserve_basis], N)
    # FORMULA-MAP: Step 0 — timing grid (attained age / policy year per month), built once and used by every step on both bases.
    grid = duration_grid(model_points, months)
    _check_open_claims(model_points, product, grid)
    run = _morbidity_streams(model_points, basis, product, grid, months)
    lives, flows = run.active_lives, run.cashflows
    columns = {
        CashFlow.PREMIUM.value: flows.premium,
        CashFlow.BENEFIT.value: run.claims.benefit,
        CashFlow.COMMISSION.value: flows.commission,
        CashFlow.MAINT_EXPENSE.value: flows.maintenance_expense,
        CashFlow.CLAIM_EXPENSE.value: flows.claim_expense,
        CashFlow.NET_CASH_FLOW.value: flows.net_cash_flow,
        Occupancy.ACTIVE.value: lives.active,
        Occupancy.CLAIM.value: run.claims.on_claim,
        Occupancy.LAPSED.value: lives.lapsed,
        Occupancy.DEAD.value: lives.dead,
        Occupancy.MATURED.value: np.zeros_like(lives.active) if lives.matured is None else lives.matured,
    }
    if holds_reserve:
        columns.update(_reserve_columns(model_points, basis, product, grid, months, methods, run))
    return {name: values[:, :N] for name, values in columns.items()}


def _project_morbidity_batch(model_points: pd.DataFrame, basis: Basis, product: Product, N: int,
                             methods: Sequence[ValuationMethod]) -> Dict[str, np.ndarray]:
    """Project a batch of long-term care or critical illness policies: lives, claims, cash
    flows and reserves.

    Claims on policies with a finite benefit period stop paying within a few years, while
    lifetime claims run the length of the continuance curve. The claim calculations step
    through claim durations up to the longest window in the batch, so the two kinds are
    projected apart. Each policy's results do not depend on which others share its batch,
    so this only saves time; whether there are reserve columns is decided for the whole
    batch."""
    holds_reserve = any(get_reserve_method(m).holds_reserve for m in methods)
    groups = _benefit_window_groups(model_points, product)
    parts = [_project_group(model_points.iloc[rows].reset_index(drop=True), basis, product, N, [methods[r] for r in rows], holds_reserve)
             for rows in groups]
    if len(parts) == 1:
        return parts[0]
    columns = {name: np.empty((len(model_points), N)) for name in parts[0]}
    for rows, part in zip(groups, parts):
        for name, values in part.items():
            columns[name][rows] = values
    return columns
