"""
amw.projection.engine.payout_reserves
=====================================
**Steps P7-P8 — the statutory reserve of a payout annuity.**

Inputs : the census and the projected lives (Steps P1-P5); the statutory basis's
         mortality; each certificate's valuation interest rate.
Calc   : Step P8, the rate: the row's own `valuation_interest_rate`, or the NAIC's
         VM-V rate for the date, age, reference period and contract size it was
         bought at. It never changes. Step P7, the present value of the payments still
         to come to one certificate in each state, worked back a month at a time from
         the end of life, times the certificates in that state.
Outputs: the reserve at the start of each month, before that month's payment.

**The method.** The commissioners' annuity method (CARVM) does not apply to a group
annuity bought under a retirement plan (Model #820 Section 5a.A). Section 5.C(2) asks
for a reserve consistent with CRVM, which for a contract bought with a single premium
is the present value of its future guaranteed benefits.

**A pension that has not begun** can start at several ages, each with its own amount.
The reserve takes the greatest present value: in every month a member could retire,
the greater of the pension starting then and waiting. No published rule says which
age to use; the basis's `deferred_retirement_age` can name the normal or the expected
retirement age instead. Lump sum options are not valued here.

Upstream  : `payout_census`, `payout_streams`; `amw.assumptions.income_annuity` (the VM-V rates), through the basis.
Downstream: `payout`, which holds the reserve and works out the tax reserve from it (Step T1).
Back-trace: `docs/formula-map.md` Steps P7-P8.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Tuple

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, Basis

from .active import _col
from .payout_census import _ages_at, _Certificates, _dates, _months_between, _refuse
from .payout_streams import _life_rates, _LifeRates, _PayoutStreams
from .terms import PayoutAnnuityTerms


def _valuation_interest(model_points: pd.DataFrame, reserve_basis: Basis, terms: PayoutAnnuityTerms,
                        cert: _Certificates) -> np.ndarray:
    """Each certificate's annual valuation interest rate (Step P8)."""
    given = _col(model_points, "valuation_interest_rate", np.nan)
    blank = np.isnan(given)
    if not blank.any():
        return given
    issued, bought = _dates(model_points, "issue_date"), _dates(model_points, "premium_date")
    bought = bought.where(bought.notna(), issued)
    age, joint_age = _ages_at(model_points, terms, cert.gender, bought,
                              MONTHS_PER_YEAR * _col(model_points, "issue_age", 0.0))
    initial_age = np.where(cert.survivor_share > 0, np.minimum(age, joint_age), age) // MONTHS_PER_YEAR
    # The first payment: on its date if known; else at the normal retirement age, or at once if already in payment.
    normal = np.maximum(MONTHS_PER_YEAR * _col(model_points, "normal_retirement_age", 65.0) - age, 0)
    first = _months_between(bought, _dates(model_points, "benefit_start_date"),
                            np.where(cert.status == "deferred", normal, 0))
    # FORMULA-MAP: Step P8 — reference period = to the last certain payment, or to the first payment if deferred
    # (every one then depends on the member living to retire).
    reference = np.where(first > 0, first, np.maximum(first + cert.certain_months - 1, 0))
    rate = given
    if hasattr(reserve_basis.provider, "income_annuity_valuation_rate"):
        rate = np.where(blank, reserve_basis.provider.income_annuity_valuation_rate(
            bought, initial_age, reference / MONTHS_PER_YEAR, _col(model_points, "contract_premium", 0.0),
            cert.status != "certain_only"), given)
    _refuse(model_points, np.isnan(rate),
            "enter a `valuation_interest_rate`. The published rates (VM-V) start with purchases in 2018 and end with the "
            "last quarter in inputs/tables/naic, by `premium_date` or `issue_date`.")
    return rate


@dataclass
class _PaymentValues:
    """The value of a pension of 1 a month at each month, before its payment, by who
    is alive: `(months + 1, certificates)`, per 1 of the pension then."""

    both: np.ndarray         # the member and the joint annuitant
    member: np.ndarray       # the member alone
    survivor: np.ndarray     # the joint annuitant alone
    certain: np.ndarray      # nobody: the rest of the certain period
    spouse: np.ndarray       # a widowed spouse's own pension


def _values_in_payment(cert: _Certificates, rates: _LifeRates, step: np.ndarray,
                       certain_end: np.ndarray) -> _PaymentValues:
    """Work the value of a pension in payment back from the end of life. `step[t]`
    brings month `t + 1` back to `t`: a month's interest, less the pension's increase."""
    months = cert.months
    value = _PaymentValues(*(np.zeros((months + 1, len(cert.count))) for _ in fields(_PaymentValues)))
    for t in reversed(range(months)):
        qx, qy, qz, j = rates.member[t], rates.joint[t], rates.survivor[t], step[t]
        both, member, survivor, certain, spouse = (getattr(value, f.name)[t + 1] for f in fields(value))
        still_certain = t < certain_end
        # FORMULA-MAP: Step P7 — a2 = 1 + j[(1-qx)(1-qy)a2' + (1-qx)qy a1' + qx(1-qy)as' + qx qy ac'], others alike.
        value.both[t] = 1.0 + j * ((1.0 - qx) * ((1.0 - qy) * both + qy * member)
                                   + qx * ((1.0 - qy) * survivor + qy * certain))
        value.member[t] = 1.0 + j * ((1.0 - qx) * member + qx * certain)
        value.survivor[t] = np.where(still_certain, 1.0, cert.survivor_share) + j * ((1.0 - qz) * survivor + qz * certain)
        value.certain[t] = np.where(still_certain, 1.0 + j * certain, 0.0)
        value.spouse[t] = 1.0 + j * (1.0 - qz) * spouse
    return value


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.zeros(np.broadcast(top, bottom).shape), where=bottom > 0)


def _values_at_retirement(cert: _Certificates, rates: _LifeRates, step: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The value of a pension of 1 a month that starts in each month a deferred member
    could retire, `(months to the last one, certificates)`: with the joint annuitant
    living then, and without.

    The certain period counts from whichever month that is, so its payments are valued
    as an annuity-certain and what follows it by the chance each life reaches its end."""
    life = _values_in_payment(cert, rates, step, np.zeros(len(cert.count)))
    n_start, columns = len(cert.early_factor), np.arange(len(cert.count))
    start = np.arange(n_start)[:, None]
    end = np.minimum(start + cert.certain_months, cert.months)

    def to_date(factors: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ones((1, factors.shape[1])), np.cumprod(factors, axis=0)])

    def before(amounts: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((1, amounts.shape[1])), np.cumsum(amounts, axis=0)])

    discount = to_date(step)
    member, joint, survivor = (to_date(1.0 - q) for q in (rates.member, rates.joint, rates.survivor))
    annuity = before(discount[:-1])
    widowed = before(_ratio(member[:-1] * rates.member * joint[1:], survivor[1:]))

    # FORMULA-MAP: Step P7 — with n certain months: value = annuity certain + v^n x sum of P(state after n) x its value.
    certain = _ratio(annuity[end, columns] - annuity[:n_start], discount[:n_start])
    after = _ratio(discount[end, columns], discount[:n_start])
    p_member, p_joint = _ratio(member[end, columns], member[:n_start]), _ratio(joint[end, columns], joint[:n_start])
    p_survivor = _ratio(survivor[end, columns] * (widowed[end, columns] - widowed[:n_start]),
                        member[:n_start] * joint[:n_start])
    alone = p_member * life.member[end, columns]
    both = (p_member * (p_joint * life.both[end, columns] + (1.0 - p_joint) * life.member[end, columns])
            + p_survivor * life.survivor[end, columns])
    return certain + after * both, certain + after * alone


@dataclass
class _WaitingValues:
    """The value, in dollars, of one certificate not yet in payment at each month up
    to the last retirement month: `(months, certificates)`."""

    both: np.ndarray
    single: np.ndarray
    spouse: np.ndarray       # a widowed spouse whose pension has not begun


def _retirement_window(cert: _Certificates, choice: str) -> Tuple[np.ndarray, np.ndarray]:
    """The first and last months the reserve lets a deferred pension start in."""
    if choice == "expected":
        return cert.first_month, cert.first_month
    return (cert.earliest if choice == "greatest" else cert.latest), cert.latest


def _values_waiting(cert: _Certificates, rates: _LifeRates, step: np.ndarray, v: np.ndarray, spouse_value: np.ndarray,
                    choice: str) -> _WaitingValues:
    """Work the value of a deferred pension back from the last month it can start in.
    Each month the member could retire, it is the greater of the pension starting then
    and waiting another month, when a spouse is paid if the member dies."""
    at_both, at_single = _values_at_retirement(cert, rates, step)
    first, last = _retirement_window(cert, choice)
    n_start, n = cert.early_factor.shape
    value = _WaitingValues(*(np.zeros((n_start + 1, n)) for _ in fields(_WaitingValues)))
    for t in reversed(range(n_start)):
        qx, qy, qz = rates.waiting[t], rates.joint[t], rates.survivor[t]
        both, single, spouse = value.both[t + 1], value.single[t + 1], value.spouse[t + 1]
        pension = cert.benefit * cert.early_factor[t]
        value.spouse[t] = np.where(t >= cert.earliest, cert.preretirement_share * pension * spouse_value[t],
                                   v * (1.0 - qz) * spouse)
        # FORMULA-MAP: Step P7 — deferred: V = max(starting now, v[(1-qx)(1-qy)V2' + (1-qx)qy V1' + qx(1-qy)DB']).
        wait_both = v * ((1.0 - qx) * ((1.0 - qy) * both + qy * single) + qx * (1.0 - qy) * spouse)
        wait_single = v * (1.0 - qx) * single
        for out, now, wait in ((value.both, pension * at_both[t], wait_both),
                               (value.single, pension * at_single[t], wait_single)):
            out[t] = np.select([t > last, t == last, t >= first], [0.0, now, np.maximum(now, wait)], wait)
    return value


def _statutory_reserve(model_points: pd.DataFrame, reserve_basis: Basis, cert: _Certificates, streams: _PayoutStreams,
                       interest: np.ndarray) -> np.ndarray:
    """`(months, certificates)`: the present value of the payments still to come to the
    certificates in force at the start of each month (Step P7)."""
    rates = _life_rates(model_points, reserve_basis, cert)
    v = (1.0 + interest) ** (-1.0 / MONTHS_PER_YEAR)
    step = v * cert.increase[1:] / cert.increase[:-1]
    paid, lives, m = _values_in_payment(cert, rates, step, cert.certain_end), streams.lives, cert.months
    # FORMULA-MAP: Step P7 — reserve = sum over states of certificates x pension x value of 1 a month.
    reserve = lives.spouse_pension[:m] * paid.spouse[:m] + streams.pension * (
        lives.both[:m] * paid.both[:m] + lives.member[:m] * paid.member[:m]
        + lives.survivor[:m] * paid.survivor[:m] + lives.certain[:m] * paid.certain[:m])
    if not cert.in_payment.all():
        waiting = _values_waiting(cert, rates, step, v, paid.spouse, reserve_basis.deferred_retirement_age)
        k = len(cert.early_factor)
        reserve[:k] += (lives.waiting_both[:k] * waiting.both[:k] + lives.waiting_single[:k] * waiting.single[:k]
                        + lives.waiting_spouse[:k] * waiting.spouse[:k])
    return reserve
