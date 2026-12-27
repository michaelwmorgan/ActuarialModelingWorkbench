"""
amw.projection.engine.payout_streams
====================================
**Steps P4-P6 and P9 — a payout annuity's lives and payments.**

Inputs : the census (`_Certificates`, Steps P1-P3) and a basis's mortality.
Calc   : Step P4, the certificates in each state month by month, before and after
         retirement; Step P5, the pensions paid to members, survivors and, in a
         certain period, beneficiaries, with the survivor's pension when a member
         dies before retiring; Step P6, lump sums taken at retirement; Step P9, the
         administration expenses.
Outputs: `_PayoutStreams`, `(months, certificates)` arrays to the end of every life,
         however short the projection.

**States.** Before retirement: the member and spouse both living (`waiting_both`), the
member alone (`waiting_single`), or a widowed spouse whose pension has not begun
(`waiting_spouse`). In payment: member and joint annuitant both living (`both`), the
member alone (`member`), the joint annuitant alone (`survivor`), or nobody left but
certain payments still due (`certain`). A spouse widowed before the member retired is
paid their own pension (`spouse`). A record that is itself a survivor's starts in
`member`: theirs is the only life left.

Upstream  : `payout_census`; `active` (improvement and shocks to mortality), `cashflows` (expenses of a policy).
Downstream: `payout` (cash flows), `payout_reserves` (the lives and rates of the reserve).
Back-trace: `docs/formula-map.md` Steps P4-P6 and P9.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, AssumptionType, Basis
from amw.projection.reserves import pv_curve_2d

from .active import _extra_improvement
from .cashflows import _policy_expense_monthly
from .payout_census import _Certificates, _increases_to_date, _plan_basis

#: The last age of a mortality table, for a basis that does not say.
DEFAULT_LAST_AGE = 120
#: The terms, in years, the IRS segment rates stand for: the middle of the first five
#: years and of the next fifteen, and thirty years for the rest.
SEGMENT_TERMS = (2.5, 12.5, 30.0)


def _last_age(basis: Basis) -> int:
    """The last age the basis's mortality table has a rate for."""
    age = basis.provider.last_table_age() if hasattr(basis.provider, "last_table_age") else None
    return DEFAULT_LAST_AGE if age is None else int(age)


@dataclass
class _LifeRates:
    """Monthly rates of death, `(months, certificates)`."""

    waiting: np.ndarray      # the member's before payments begin (Pri-2012: employee rates)
    member: np.ndarray       # the member's in payment (retiree rates; a beneficiary's, survivor rates)
    joint: np.ndarray        # the joint annuitant's while the member lives (retiree rates)
    survivor: np.ndarray     # the joint annuitant's after the member's death (contingent survivor rates)


def _life_rates(model_points: pd.DataFrame, basis: Basis, cert: _Certificates) -> _LifeRates:
    """Each life's rates on `basis` at the age reached and the calendar year of each
    month, with the basis's mortality stresses. A joint life is looked up by its own
    gender and the member's collar."""
    months, last_age = cert.months, _last_age(basis)
    stress = float(basis.overlays.get(AssumptionType.MORTALITY, 1.0)) * _extra_improvement(basis, np.arange(months))

    def rates(kind: np.ndarray, gender: np.ndarray, age: np.ndarray, rows: np.ndarray) -> np.ndarray:
        out = np.ones((months, len(rows)))
        if rows.any():
            ages = (age[rows] + np.arange(months)[:, None]) // MONTHS_PER_YEAR
            lives = model_points.loc[rows].assign(annuitant_type=kind[rows], gender=gender[rows], collar=cert.collar[rows])
            grid = {"attained_age": ages.T, "calendar_year": cert.calendar_year[:, rows].T}
            # FORMULA-MAP: Step P4 — monthly q at the age reached, x the stresses; 1 past the table's last age.
            q = basis.provider.rate_grid(AssumptionType.MORTALITY, lives, grid).T * stress[:, None]
            out[:, rows] = np.where(ages > last_age, 1.0, np.minimum(q, 1.0))
        return out

    joint = cert.with_joint > 0
    paid_as = np.where(cert.status == "beneficiary", "survivor", "retiree")
    return _LifeRates(
        waiting=rates(np.where(cert.status == "deferred", "employee", paid_as), cert.gender, cert.age, ~cert.in_payment),
        member=rates(paid_as, cert.gender, cert.age, cert.status != "certain_only"),
        joint=rates(np.full(len(joint), "retiree"), cert.joint_gender, cert.joint_age, joint),
        survivor=rates(np.full(len(joint), "survivor"), cert.joint_gender, cert.joint_age, joint),
    )


@dataclass
class _PayoutLives:
    """Certificates in each state at the start of each month, after that month's
    retirements, `(months + 1, certificates)` (Step P4)."""

    waiting_both: np.ndarray
    waiting_single: np.ndarray
    waiting_spouse: np.ndarray
    both: np.ndarray
    member: np.ndarray
    survivor: np.ndarray
    certain: np.ndarray
    spouse: np.ndarray            # widowed before the member retired, now paid
    spouse_pension: np.ndarray    # the pensions of `spouse`, in dollars a month
    cashed_both: np.ndarray       # members who take a lump sum this month, with a living joint annuitant
    cashed_single: np.ndarray     # and without
    dead: np.ndarray              # certificates that ended in a death, to date


def _project_payout_lives(cert: _Certificates, rates: _LifeRates) -> _PayoutLives:
    """Walk every certificate forward from the valuation date (Step P4). Retirements
    happen at the start of a month, before its payment; deaths, during it."""
    months, n = cert.months, len(cert.count)
    s = _PayoutLives(*(np.zeros((months + 1, n)) for _ in fields(_PayoutLives)))
    joint_form = cert.survivor_share > 0
    certain_end, last_factor = cert.certain_end, len(cert.early_factor) - 1
    due = cert.benefit * cert.preretirement_share                     # the spouse's pension before the early factor

    with_joint, no_life = cert.count * cert.with_joint, cert.status == "certain_only"
    s.certain[0] = cert.count * no_life
    alone = cert.count - with_joint - s.certain[0]
    s.both[0], s.member[0] = with_joint * cert.in_payment, alone * cert.in_payment
    s.waiting_both[0], s.waiting_single[0] = with_joint * ~cert.in_payment, alone * ~cert.in_payment
    for t in range(months):
        # -- the start of the month: retirements, and spouses' pensions that wait for the earliest age ------------
        retiring = ~cert.in_payment & (cert.first_month == t)
        if retiring.any():
            leaving_both, leaving_single = s.waiting_both[t] * retiring, s.waiting_single[t] * retiring
            s.waiting_both[t] -= leaving_both
            s.waiting_single[t] -= leaving_single
            s.cashed_both[t], s.cashed_single[t] = leaving_both * cert.lump_sum_share, leaving_single * cert.lump_sum_share
            new_both, new_single = leaving_both - s.cashed_both[t], leaving_single - s.cashed_single[t]
            s.both[t] += np.where(joint_form, new_both, 0.0)          # after retirement a spouse counts only in a joint form
            s.member[t] += new_single + np.where(joint_form, 0.0, new_both)
        opening = ~cert.in_payment & (cert.earliest == t)
        if opening.any():
            s.spouse[t] += s.waiting_spouse[t] * opening
            s.spouse_pension[t] += s.waiting_spouse[t] * opening * due * cert.early_factor[min(t, last_factor)]
            s.waiting_spouse[t] *= ~opening

        # -- deaths during the month: waiting --------------------------------------------------------------------
        # FORMULA-MAP: Step P4 — waiting: D2' = D2(1-qx)(1-qy); D1' = D1(1-qx) + D2(1-qx)qy; widowed = D2 qx(1-qy).
        qx, qy, qz = rates.waiting[t], rates.joint[t], rates.survivor[t]
        widowed = s.waiting_both[t] * qx * (1.0 - qy)
        s.waiting_both[t + 1] = s.waiting_both[t] * (1.0 - qx) * (1.0 - qy)
        s.waiting_single[t + 1] = s.waiting_single[t] * (1.0 - qx) + s.waiting_both[t] * (1.0 - qx) * qy
        paid_now = t + 1 >= cert.earliest
        s.waiting_spouse[t + 1] = s.waiting_spouse[t] * (1.0 - qz) + np.where(paid_now, 0.0, widowed)
        s.spouse[t + 1] = s.spouse[t] * (1.0 - qz) + np.where(paid_now, widowed, 0.0)
        # FORMULA-MAP: Step P5 — pension to a spouse widowed before retirement = share x the pension payable then.
        s.spouse_pension[t + 1] = (s.spouse_pension[t] * (1.0 - qz) * cert.increase[t + 1] / cert.increase[t]
                                   + np.where(paid_now, widowed * due * cert.early_factor[min(t + 1, last_factor)], 0.0))
        ended = (s.waiting_single[t] * qx + s.waiting_both[t] * qx * qy + (s.waiting_spouse[t] + s.spouse[t]) * qz)

        # -- and in payment --------------------------------------------------------------------------------------
        # FORMULA-MAP: Step P4 — paid: R2' = R2(1-qx)(1-qy); R1' = R1(1-qx) + R2(1-qx)qy; S' = S(1-qz) + R2 qx(1-qy).
        qx = rates.member[t]
        s.both[t + 1] = s.both[t] * (1.0 - qx) * (1.0 - qy)
        s.member[t + 1] = s.member[t] * (1.0 - qx) + s.both[t] * (1.0 - qx) * qy
        s.survivor[t + 1] = s.survivor[t] * (1.0 - qz) + s.both[t] * qx * (1.0 - qy)
        nobody = s.certain[t] + s.member[t] * qx + s.both[t] * qx * qy + s.survivor[t] * qz
        still_certain = t + 1 < certain_end
        s.certain[t + 1] = np.where(still_certain, nobody, 0.0)
        s.dead[t + 1] = s.dead[t] + ended + np.where(still_certain, 0.0, nobody)
    return s


@dataclass
class _PayoutStreams:
    """One basis's projection of a batch of certificates, `(months, certificates)`."""

    lives: _PayoutLives
    pension: np.ndarray               # the pension in each month on one certificate
    annuity_payment: np.ndarray
    lump_sum: np.ndarray
    maintenance_expense: np.ndarray
    in_force: np.ndarray              # certificates in any state

    @property
    def outgo(self) -> np.ndarray:
        return self.annuity_payment + self.lump_sum + self.maintenance_expense


def _annuity_payments(cert: _Certificates, lives: _PayoutLives, pension: np.ndarray) -> np.ndarray:
    """Everything paid each month: the full pension while the member lives or the
    certain period runs, the survivor's share after, and the pensions of spouses
    widowed before retirement (Step P5)."""
    m = cert.months
    certain = np.arange(m)[:, None] < cert.certain_end
    survivor_share = np.where(certain, 1.0, cert.survivor_share)
    # FORMULA-MAP: Step P5 — payment[t] = pension[t] x (R2 + R1 + S(1 if certain, else share) + C) + spouses' pensions.
    return (pension * (lives.both[:m] + lives.member[:m] + lives.survivor[:m] * survivor_share + lives.certain[:m])
            + lives.spouse_pension[:m])


def _lump_sums(model_points: pd.DataFrame, basis: Basis, cert: _Certificates, lives: _PayoutLives,
               pension: np.ndarray) -> np.ndarray:
    """Lump sums paid to the members who take one when they retire: the smallest
    amount a US plan may pay, the present value of the pension given up on the IRS's
    unisex mortality and its three segment rates (Step P6). The segment rates move
    with the basis's market rates from the valuation date to the retirement date,
    when it carries them."""
    out = np.zeros((cert.months, len(cert.count)))
    rows = np.flatnonzero(~cert.in_payment & (cert.lump_sum_share > 0) & (cert.first_month < cert.months))
    if not len(rows):
        return out
    plan = _plan_basis(model_points, basis, cert.lump_sum_share > 0,
                       "a `lump_sum_share` needs an assumption set with a plan_basis.")
    start = cert.first_month[rows]
    monthly = np.repeat(1.0 - (1.0 - plan.mortality) ** (1.0 / MONTHS_PER_YEAR), MONTHS_PER_YEAR)
    alive = np.concatenate([[1.0], np.cumprod(1.0 - monthly)])        # to each age in months, from birth
    after = np.arange(len(alive))[:, None]                            # months after retirement

    def survives(age: np.ndarray) -> np.ndarray:
        now = np.clip(age[rows] + start, 0, len(alive) - 2)
        return alive[np.minimum(now + after, len(alive) - 1)] / np.maximum(alive[now], 1e-300)

    member, joint = survives(cert.age), survives(cert.joint_age)
    segment = np.searchsorted([5 * MONTHS_PER_YEAR, 20 * MONTHS_PER_YEAR], after[:, 0], side="right")
    segment_rates = np.tile(np.asarray(plan.segment_rates)[:, None], (1, len(rows)))
    if basis.market is not None:
        terms = np.asarray(SEGMENT_TERMS)[:, None]
        segment_rates = segment_rates + basis.market.rate(terms, start) - basis.market.rate(terms, np.zeros_like(start))
    discount = (1.0 + segment_rates[segment]) ** (-after / MONTHS_PER_YEAR)
    # The IRS's table can run past the last age of the run's own, so the increases are taken as far as it goes.
    increase, column = _increases_to_date(model_points.iloc[rows], int(start.max()) + len(alive)), np.arange(len(rows))
    growth = increase[start + after, column] / increase[start, column]
    certain, share = after < cert.certain_months[rows], cert.survivor_share[rows]
    # FORMULA-MAP: Step P6 — lump sum = sum of pension x P(paid) x (1 + segment rate)^(-months/12) from retirement.
    alone = (np.where(certain, 1.0, member) * growth * discount).sum(axis=0)
    with_joint = (np.where(certain, 1.0, member + share * (1.0 - member) * joint) * growth * discount).sum(axis=0)
    paid = pension[start, rows] * (lives.cashed_single[start, rows] * alone + lives.cashed_both[start, rows] * with_joint)
    out[start, rows] = paid
    return out


def _payout_expenses(model_points: pd.DataFrame, basis: Basis, cert: _Certificates, in_force: np.ndarray,
                     benefits: np.ndarray) -> np.ndarray:
    """Administration expenses: the basis's `policy_expense`, an amount a certificate a year with
    inflation and a share a year of the present value of the payments still to come (Step P9)."""
    given = basis.policy_expense
    if given is None:
        return np.zeros_like(in_force)
    each = _policy_expense_monthly(given, model_points, cert.months).T
    value = pv_curve_2d(basis.discount, benefits.T).T
    # FORMULA-MAP: Step P9 — expense[t] = in force x expense a certificate (Step 5) + share of future benefits / 12 x PV of the payments to come.
    return in_force * each + given.share_of_future_benefits / MONTHS_PER_YEAR * value


def _payout_streams(model_points: pd.DataFrame, basis: Basis, cert: _Certificates) -> _PayoutStreams:
    """Steps P4-P6 and P9 on `basis`."""
    lives = _project_payout_lives(cert, _life_rates(model_points, basis, cert))
    pension = cert.pension()
    payments = _annuity_payments(cert, lives, pension)
    lump_sum = _lump_sums(model_points, basis, cert, lives, pension)
    in_force = sum(getattr(lives, name)[:-1] for name in ("waiting_both", "waiting_single", "waiting_spouse", "both",
                                                         "member", "survivor", "certain", "spouse"))
    expense = _payout_expenses(model_points, basis, cert, in_force, payments + lump_sum)
    return _PayoutStreams(lives=lives, pension=pension, annuity_payment=payments, lump_sum=lump_sum,
                          maintenance_expense=expense, in_force=in_force)
