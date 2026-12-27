"""
amw.projection.engine.payout
============================
**The projection of pensions: products with `PayoutAnnuityTerms` (pension risk transfer).**

Inputs : a batch of certificates, the basis, and the months to report.
Calc   : the P steps in place of Steps 1-6:

           - Steps P1-P3: the census, when each pension starts and at what amount (`payout_census`);
           - Steps P4-P6 and P9: lives in each state, payments and lump sums, and expenses (`payout_streams`);
           - Steps P7-P8: the reserve the basis holds. CRVM's is the present value of future guaranteed benefits at each certificate's locked
             rate (`payout_reserves`); a gross premium valuation is that of the run's own payments and expenses. A certificate bought
             under VM-22 is refused unless the basis says the formula reserve still applies to it (Step 1d);
           - Steps T1 and R2, when the basis asks for them: the tax reserve, and what risk-based capital is charged on.

         It runs to the end of the last life whatever the horizon, so a short projection holds the same reserves as a long one.
Outputs: the columns of the result, `(certificates x months)`.

Upstream  : `payout_census`, `payout_streams`, `payout_reserves`, `tax_items`, `rbc_items`.
Downstream: `runner`, which puts the columns in the result.
Back-trace: `docs/formula-map.md` Steps P1-P9.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR,
    Basis,
    CashFlow,
    Occupancy,
    ReserveItem,
    TaxItem,
    ValuationMethod,
    months_in_force,
)
from amw.projection.reserves import _monthly_forward_rates, pv_curve_2d

from .active import _col
from .base import Product
from .life import _under_vm22
from .payout_census import _certificates, _Certificates, _for_rows
from .payout_reserves import _statutory_reserve, _valuation_interest
from .payout_streams import _last_age, _payout_streams, _PayoutStreams
from .rbc_items import _rbc_columns
from .tax_items import _contract_tax_reserve


#: Certificates worked on at a time: their arrays run to the end of the last life, so memory is the limit.
BLOCK = 2_500


def _over_horizon(values: np.ndarray, N: int, to_date: bool = False) -> np.ndarray:
    """A `(months, certificates)` array as `(certificates, N)`: cut at the horizon, or,
    past the last life, zero (the last value, for a count `to_date`)."""
    kept = values[:N].T
    short = N - kept.shape[1]
    return kept if short <= 0 else np.pad(kept, ((0, 0), (0, short)), mode="edge" if to_date else "constant")


def _single_premium(model_points: pd.DataFrame, cert: _Certificates) -> np.ndarray:
    """`(months, certificates)`: the premium of a certificate bought on the valuation
    date, in month 0."""
    premium = np.zeros((cert.months, len(cert.count)))
    premium[0] = np.where(months_in_force(model_points) <= 0, cert.count * _col(model_points, "single_premium", 0.0), 0.0)
    return premium


def _check_vm22_payout(model_points: pd.DataFrame, reserve_basis: Basis, methods: List[ValuationMethod]) -> None:
    """Refuse the formula reserve on a certificate bought under VM-22 (Step 1d)."""
    under = _under_vm22(model_points, reserve_basis, methods, ValuationMethod.CRVM)
    if under.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[under]
        raise ValueError(
            f"{int(under.sum()):,} certificates bought from {reserve_basis.vm22_from_issue_year} on ({list(ids[:5])}) are "
            "valued under VM-22, whose stochastic reserve needs the regulatory interest rate scenarios and is not built. "
            "The formula reserve still applies if the company has the annuity PBR exemption (set the basis's "
            "annuity_pbr_exempt) or the group passes VM-22's stochastic exclusion test (vm22_exclusion_test_passed). "
            "Pension risk transfer business needs the ratio or the demonstration test: an actuary's certification is "
            "not enough (VM-22 Section 7.B)."
        )


def _payout_reserve_columns(model_points: pd.DataFrame, basis: Basis, product: Product, methods: List[ValuationMethod],
                            cert: _Certificates, run: _PayoutStreams, premium: np.ndarray, N: int) -> Dict[str, np.ndarray]:
    """Held reserves and the reserve cash-flow items. The lump sums paid at the start
    of a month are shown apart, as benefits due (`disabled_life_reserve`)."""
    allowed = (ValuationMethod.NONE, ValuationMethod.CRVM, ValuationMethod.GROSS_PREMIUM)
    refused = sorted({m.value for m in methods} - {m.value for m in allowed})
    if refused:
        raise ValueError(f"{refused} is not a reserve method for payout annuities: use {[m.value for m in allowed]}.")
    chosen = set(methods) - {ValuationMethod.NONE}
    if not chosen:
        return {}
    reserve_basis = basis.reserve_basis or basis
    shape = (cert.months, len(cert.count))
    held, due, left, monthly = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros((N, shape[1]))
    if ValuationMethod.CRVM in chosen:
        rows = np.array([m is ValuationMethod.CRVM for m in methods])
        points, some = model_points.loc[rows].reset_index(drop=True), _for_rows(cert, rows)
        interest = _valuation_interest(points, reserve_basis, product.payout_terms, some)
        value = _statutory_reserve(points, reserve_basis, some, _for_rows(run, rows), interest)
        held[:, rows], due[:, rows] = value, run.lump_sum[:, rows]
        left[:, rows] = value - run.annuity_payment[:, rows]
        monthly[:, rows] = (1.0 + interest) ** (1.0 / MONTHS_PER_YEAR) - 1.0
        bought_now = rows & (premium[0] > 0)                            # nothing is held before the premium is paid
        held[0, bought_now], due[0, bought_now] = 0.0, 0.0
    if ValuationMethod.GROSS_PREMIUM in chosen:
        if reserve_basis is not basis:
            raise ValueError("A payout annuity's gross premium reserve is the value of the run's own payments and expenses, so it cannot be held "
                             "on another basis. Leave out the basis's reserve_basis, or hold the formula reserve (CRVM), which can.")
        rows = np.array([m is ValuationMethod.GROSS_PREMIUM for m in methods])
        cash = run.outgo - premium
        # FORMULA-MAP: Step P7 — gross premium valuation = present value of payments and expenses, less premium.
        value = pv_curve_2d(basis.discount, cash.T).T
        held[:, rows], due[:, rows] = (value - run.lump_sum)[:, rows], run.lump_sum[:, rows]
        left[:, rows] = (value - cash)[:, rows]
        monthly[:, rows] = _monthly_forward_rates(basis.discount, N)[:, None]
    total = held + due
    columns = {
        ReserveItem.ALR.value: _over_horizon(held, N),
        ReserveItem.DLR.value: _over_horizon(due, N),
        ReserveItem.TOTAL.value: _over_horizon(total, N),
        CashFlow.RESERVE_INCREASE.value: _over_horizon(np.diff(total, axis=0, append=0.0 * total[:1]), N),
        # FORMULA-MAP: Step P7 — interest for the month = (reserve - what is paid at its start) x monthly rate.
        CashFlow.INVESTMENT_INCOME.value: _over_horizon(left, N) * monthly.T,
    }
    if basis.tax_reserves is not None:
        # FORMULA-MAP: Step T1 — a payout annuity has no surrender value: 92.81% of the reserve + the lump sums due, in full.
        columns[TaxItem.TAX_RESERVE.value] = _over_horizon(_contract_tax_reserve(basis.tax_reserves, held) + due, N)
    if basis.rbc_exposures:
        columns.update(_rbc_columns(model_points, product, _over_horizon(held, N)))
    return columns


def _payout_columns(cert: _Certificates, run: _PayoutStreams, premium: np.ndarray, N: int) -> Dict[str, np.ndarray]:
    """Lives, payments and expenses, `(certificates x months)`."""
    lives = run.lives
    waiting = (lives.waiting_both + lives.waiting_single + lives.waiting_spouse)[:-1]
    # A beneficiary's own pension is a survivor's.
    member = (lives.both + lives.member)[:-1] * (cert.status != "beneficiary")
    cashed = np.cumsum(lives.cashed_both + lives.cashed_single, axis=0)
    return {
        CashFlow.PREMIUM.value: _over_horizon(premium, N),
        CashFlow.BENEFIT.value: np.zeros((premium.shape[1], N)),
        CashFlow.ANNUITY_PAYMENT.value: _over_horizon(run.annuity_payment, N),
        CashFlow.LUMP_SUM.value: _over_horizon(run.lump_sum, N),
        CashFlow.MAINT_EXPENSE.value: _over_horizon(run.maintenance_expense, N),
        CashFlow.NET_CASH_FLOW.value: _over_horizon(premium - run.outgo, N),
        Occupancy.ACTIVE.value: _over_horizon(run.in_force, N),
        Occupancy.DEFERRED.value: _over_horizon(waiting, N),
        Occupancy.IN_PAYMENT.value: _over_horizon(member, N),
        Occupancy.SURVIVOR.value: _over_horizon(run.in_force - waiting - member, N),
        Occupancy.LAPSED.value: _over_horizon(cashed, N, to_date=True),
        Occupancy.DEAD.value: _over_horizon(lives.dead, N, to_date=True),
    }


def _months_to_last_life(model_points: pd.DataFrame, basis: Basis, product: Product) -> int:
    """Months until the last certificate can have no more payments: the youngest life past
    the mortality table's last age, and every certain period over."""
    blocks = (model_points.iloc[i:i + BLOCK].reset_index(drop=True) for i in range(0, len(model_points), BLOCK))
    return max((_certificates(block, product.payout_terms, basis, _last_age(basis)).months for block in blocks), default=1)


def _project_payout_batch(model_points: pd.DataFrame, basis: Basis, product: Product, N: int,
                          methods: List[ValuationMethod]) -> Dict[str, np.ndarray]:
    """Project a batch of payout annuity certificates: lives, payments, expenses and
    reserves, `(certificates x months)`."""
    if len(model_points) > BLOCK:
        blocks = [slice(i, i + BLOCK) for i in range(0, len(model_points), BLOCK)]
        parts = [_project_payout_batch(model_points.iloc[block].reset_index(drop=True), basis, product, N, methods[block])
                 for block in blocks]
        return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    reserve_basis = basis.reserve_basis or basis
    methods = [ValuationMethod(m) for m in methods]
    _check_vm22_payout(model_points, reserve_basis, methods)
    cert = _certificates(model_points, product.payout_terms, basis, max(_last_age(basis), _last_age(reserve_basis)))
    run = _payout_streams(model_points, basis, cert)
    premium = _single_premium(model_points, cert)
    return {**_payout_columns(cert, run, premium, N),
            **_payout_reserve_columns(model_points, basis, product, methods, cert, run, premium, N)}
