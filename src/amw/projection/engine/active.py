"""
amw.projection.engine.active
============================
**Steps 1-2 — decrement rates and active lives.**

Inputs : the basis's monthly mortality, lapse and incidence rates and its stresses; each
         policy's `count`, `status` and maturity age.
Calc   : builds the monthly rates `q`, `w` and `i` (Step 1), then walks the active lives
         forward: next month's are this month's less deaths, lapses and new claims (Step 2).
         Lives still active at the maturity age leave as maturities.
Outputs: active lives `A`, claims incurred `inc`, and deaths, lapses and maturities to date,
         `(policies x months)`.

Upstream  : `amw.assumptions` (through the basis's rate provider); the timing grid (Step 0).
Downstream: `claims` and `recovery` (LTC and CI), `life` (exit benefits), `cashflows`.
Back-trace: `docs/formula-map.md` Steps 1-2. The symbols are in `docs/methods.md`.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    AssumptionType,
    Basis,
    LapseStress,
    State,
)

from .base import Product, _ActiveLifeArrays, _DecrementArrays
from .terms import StandardProjectionLapse

#: A mass lapse lasts this many months.
MASS_LAPSE_MONTHS = 12


# ---------------------------------------------------------------------------
# Small helpers (per-policy attributes off the model-point table, with defaults)
# ---------------------------------------------------------------------------

def _col(model_points: pd.DataFrame, name: str, default) -> np.ndarray:
    """Model-point column `name` as numbers, using `default` where absent/blank."""
    if name in model_points.columns:
        s = model_points[name].to_numpy(dtype=float)
        return np.where(np.isnan(s), float(default), s)
    return np.full(len(model_points), float(default))


def _on_claim_at_start(model_points: pd.DataFrame) -> np.ndarray:
    """Whether each model point is on claim at the valuation date (`status` of
    `claim`); a table without a `status` column is all active."""
    if "status" not in model_points.columns:
        return np.zeros(len(model_points), dtype=bool)
    return model_points["status"].astype(str).str.strip().str.lower().to_numpy() == State.CLAIM.value


def _active_at_start(model_points: pd.DataFrame) -> np.ndarray:
    """Active lives at the valuation date: `count`, except for model points on
    claim, which start in the claim state instead (Step 3c)."""
    return np.where(_on_claim_at_start(model_points), 0.0, _col(model_points, "count", 1.0))


def _completed_policy_year_grid(grid: Dict[str, np.ndarray]) -> np.ndarray:
    """Completed policy years by model point and projection month (from the shared grid)."""
    return np.ascontiguousarray(grid["completed_policy_years"])


def _maturity_ages(model_points: pd.DataFrame, basis: Basis) -> np.ndarray:
    """Each policy's maturity age: its `maturity_age` column, or else one year past
    the last attained age on the basis's mortality table (121 for the shipped
    tables, which end at 120). NaN when neither is known (a basis without a
    mortality table by attained age), meaning the policy never matures."""
    provider = basis.provider
    default = np.nan
    if hasattr(provider, "last_table_age"):
        age = provider.last_table_age(AssumptionType.MORTALITY)
        if age is not None:
            default = float(age + 1)
    return _col(model_points, "maturity_age", default)


def _maturity_grid(model_points: pd.DataFrame, basis: Basis, grid: Dict[str, np.ndarray],
                   horizon_months: int) -> Optional[np.ndarray]:
    """1.0 from the month each policy's attained age reaches its maturity age, else
    0.0, by policy and month; `None` when no policy reaches it within the horizon."""
    ages = _maturity_ages(model_points, basis)
    attained = np.broadcast_to(np.asarray(grid["attained_age"], dtype=float),
                               (len(model_points), horizon_months))
    with np.errstate(invalid="ignore"):
        mature = attained >= ages[:, None]
    if not mature.any():
        return None
    return mature.astype(float)


def _extra_improvement(basis: Basis, months: np.ndarray) -> np.ndarray:
    """The basis's longevity stress on the mortality rates of each projection month:
    `(1 - mortality_improvement)^(t/12)`."""
    # FORMULA-MAP: Step 1 — longevity stress: q[t] x (1 - extra improvement a year)^(t/12).
    return (1.0 - basis.mortality_improvement) ** (np.asarray(months, dtype=float) / MONTHS_PER_YEAR)


def _stressed_annual_rates(annual: np.ndarray, stress: LapseStress) -> np.ndarray:
    """Annual lapse or withdrawal rates, by policy and month, with the basis's stress."""
    out, start = np.array(annual, dtype=float), stress.from_month
    # FORMULA-MAP: Step 1g — stressed annual rate = min(base annual rate x multiple, 100%) from the stress's first month on.
    out[:, start:] = np.minimum(out[:, start:] * stress.multiple, 1.0)
    return out


def _mass_lapse_window(stress: Optional[LapseStress]) -> slice:
    """The months of a mass lapse; none without one."""
    if stress is None or stress.mass_multiple is None:
        return slice(0, 0)
    return slice(stress.from_month, stress.from_month + MASS_LAPSE_MONTHS)


def _with_mass_lapse(monthly: np.ndarray, annual: np.ndarray, stress: LapseStress, model_points: pd.DataFrame) -> np.ndarray:
    """The monthly lapse rates with the 12 months of a mass lapse in place of the policies'
    own; `annual` are their annual base rates."""
    if stress.mass_multiple is None:
        return monthly
    out, window = np.array(monthly, dtype=float), _mass_lapse_window(stress)
    floor = _col(model_points, "mass_lapse_floor", 0.0)[:, None]
    # FORMULA-MAP: Step 1g — mass lapse: a year's rate = max(3 x base annual rate, floor), up to 100%, for 12 months.
    rate = np.minimum(np.maximum(stress.mass_multiple * annual[:, window], floor), 1.0)
    out[:, window] = 1.0 - (1.0 - rate) ** (1.0 / MONTHS_PER_YEAR)
    return out


def _build_decrement_arrays(
    model_points: pd.DataFrame,
    basis: Basis,
    product: Product,
    horizon_months: int,
    grid: Dict[str, np.ndarray],
) -> _DecrementArrays:
    """The three monthly decrement grids (`q`, `w`, `i`), one rate per policy per month."""
    # FORMULA-MAP: Step 1 — decrement grids q, w, i (annual→monthly + modifiers + overlays).
    P, N = len(model_points), horizon_months
    prov = basis.provider
    decrements = list(product.active_decrements())

    q = np.zeros((P, N))  # mortality
    w = np.zeros((P, N))  # lapse
    i = np.zeros((P, N))  # incidence
    target = {AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i}
    for a in decrements:
        if a in target:
            target[a][:] = prov.rate_grid(a, model_points, grid)

    # A stress is an overlay on the basis: {"incidence": 1.10} multiplies every monthly
    # incidence rate by 1.10.
    for a, mult in basis.overlays.items():
        if a in target and mult != 1.0:
            target[a] *= mult
    # VM-22's lapse formula stresses its own base rates (Step 1f).
    formula = isinstance(getattr(product.policy_terms, "dynamic_lapse", None), StandardProjectionLapse)
    if basis.lapse_stress is not None and AssumptionType.LAPSE in decrements and not formula:
        annual = 1.0 - (1.0 - w) ** MONTHS_PER_YEAR
        stressed = 1.0 - (1.0 - _stressed_annual_rates(annual, basis.lapse_stress)) ** (1.0 / MONTHS_PER_YEAR)
        w = target[AssumptionType.LAPSE] = _with_mass_lapse(stressed, annual, basis.lapse_stress, model_points)
    if basis.mortality_improvement:
        q *= _extra_improvement(basis, np.arange(N))

    # A month's decrements never take more lives than there are: deaths first, then claims, then lapses.
    np.minimum(q, 1.0, out=q)
    np.minimum(i, 1.0 - q, out=i)
    np.minimum(w, 1.0 - q - i, out=w)
    # FORMULA-MAP: Step 2 — maturity: active lives leave once attained age reaches the maturity age.
    maturity = _maturity_grid(model_points, basis, grid, N)
    return _DecrementArrays(mortality=q, lapse=w, incidence=i, maturity=maturity)


def _roll_forward_active_lives(
    model_points: pd.DataFrame,
    decrements: _DecrementArrays,
    horizon_months: int,
) -> _ActiveLifeArrays:
    """Walk the active in-force forward: who stays active, who claims, who leaves.

    Each month, `A * i` lives go on claim and `A * (1 - q - w - i)` survive to
    the next month. On the policy anniversary at which the attained age reaches
    the maturity age, the lives still active leave as maturities (no benefit is
    paid). Also accumulates deaths, lapses and maturities to date. Model points on
    claim at the valuation date start with no active lives."""
    # FORMULA-MAP: Step 2 — active roll-forward: inc[t]=A·i; A[t+1]=A·(1−q−w−i).
    P, N = len(model_points), horizon_months
    active = np.zeros((P, N))
    inc = np.zeros((P, N))
    maturity = decrements.maturity
    matured = None if maturity is None else np.zeros((P, N))
    a_t = _active_at_start(model_points)
    for t in range(N):
        if maturity is not None:
            matured[:, t] = a_t * maturity[:, t]
            a_t = a_t * (1.0 - maturity[:, t])
        active[:, t] = a_t
        inc[:, t] = a_t * decrements.incidence[:, t]
        survive = np.clip(
            1.0 - decrements.mortality[:, t] - decrements.lapse[:, t] - decrements.incidence[:, t],
            0.0,
            1.0,
        )
        a_t = a_t * survive

    # Cumulative deaths/lapses: the count at month t includes only months strictly
    # before t (this month's decrements have not happened yet at month start).
    dead = np.cumsum(active * decrements.mortality, axis=1) - active * decrements.mortality
    lapsed = np.cumsum(active * decrements.lapse, axis=1) - active * decrements.lapse
    # Maturities at the start of month t have already happened at month t.
    if matured is not None:
        matured = np.cumsum(matured, axis=1)
    return _ActiveLifeArrays(active=active, new_claims=inc, dead=dead, lapsed=lapsed, matured=matured)
