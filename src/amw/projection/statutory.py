"""
amw.projection.statutory
========================
**Statutory reserves and minimum cash values for life insurance and annuities, a year at a time from issue (NAIC Model #820).**

Inputs : the reserve basis's annual mortality and each policy's valuation interest rate; its face, premiums and cash values, or an
         annuity's guaranteed benefits.
Calc   : for many policies at once, at each policy anniversary, per 1 of face (life) or of account value (annuities):

           - *net level premium* and *preliminary term* reserves;
           - *CRVM* (Section 5): modified net premiums, the first-year expense allowance capped by the 19-pay whole life net premium
             at the next age;
           - *CARVM* (Section 5a): the greatest present value of the guaranteed benefits, over every policy year a policyholder could
             surrender in and every blend with the free partial withdrawals, death benefits on the valuation mortality (AG 33);
           - *deficiency reserves* (Section 8; Model #830 Section 5B): the reserve worked out again with the gross premium in place
             of the net premium in every year it is less, over the reserve itself;
           - *minimum cash values* (Model #808 Section 5c): the adjusted premium method;
           - the interest rate of a deferred annuity's *minimum nonforfeiture amount* (Model #805 Section 4B).

         Lapses are not used: a statutory reserve assumes none. Death claims can be valued as paid when they happen rather than at the
         end of the policy year (`immediate_claims_factor`, `i / delta`), as VM-20 Section 3.C.4 asks of the net premium reserve.
Outputs: values at each anniversary, and `held_between_anniversaries`, which gives the reserve of each month: mean, mid-terminal or
         interpolated.

Upstream  : `amw.assumptions.valuation_interest` (the rates), through the basis.
Downstream: `engine.life` (Step 6 of whole life and annuities), `engine.policy_values` (cash values), `vm20`.
Back-trace: `docs/formula-map.md` Steps 6d, 6e, 6g, 6h and 6j.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from amw.core import MONTHS_PER_YEAR, ValuationMethod

#: The life methods valued here, with the years of preliminary term each uses.
PRELIMINARY_TERM_YEARS = {
    ValuationMethod.NET_LEVEL_PREMIUM: 0,
    ValuationMethod.ONE_YEAR_PRELIM_TERM: 1,
    ValuationMethod.TWO_YEAR_PRELIM_TERM: 2,
}
#: The years of premium on the whole life plan that caps the CRVM expense allowance (Section 5A(1)).
CRVM_CAP_PREMIUM_YEARS = 19
#: The year the Valuation Manual became operative: life policies issued from then on take their
#: nonforfeiture interest rate from VM-02 rather than Model #808.
VALUATION_MANUAL_OPERATIVE_YEAR = 2017
#: The nonforfeiture interest rate is 125% of the valuation rate (Model #808 Section 5c-I; VM-02 Section 3),
#: never below 4% before the Valuation Manual (Model #808 Section 5c-I(1)).
NONFORFEITURE_RATE_MULTIPLE = 1.25
PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR = 0.04
_QUARTER_PERCENT = 0.0025
#: Model #808 Section 5c-A: the first-year expense allowance in the adjusted premiums is 1% of the face
#: plus 125% of the nonforfeiture net level premium, that premium counted at no more than 4% of the face.
NONFORFEITURE_FACE_ALLOWANCE = 0.01
NONFORFEITURE_PREMIUM_ALLOWANCE = 1.25
NONFORFEITURE_PREMIUM_CAP = 0.04
#: Model #805 (deferred annuities): the yearly contract charge in the minimum nonforfeiture amount
#: (Section 4A), and its interest rate (Section 4B): the 5-year Treasury yield to the nearer 1/20 of 1%,
#: less 1.25%, at most 3% and at least 0.15% (1% before the December 2020 amendment).
NONFORFEITURE_ANNUAL_CHARGE = 50.0
ANNUITY_NONFORFEITURE_REDUCTION = 0.0125
ANNUITY_NONFORFEITURE_CAP = 0.03
LOWEST_ANNUITY_NONFORFEITURE_RATE = 0.0015
LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021 = 0.01
#: The first year of issue with the lower of the two, and what the yield is rounded to.
LOWER_ANNUITY_NONFORFEITURE_FLOOR_FROM = 2021
ANNUITY_NONFORFEITURE_ROUNDING = 0.0005


def annuity_nonforfeiture_rate(treasury_5_year: np.ndarray, year: np.ndarray) -> np.ndarray:
    """The interest rate a deferred annuity's minimum nonforfeiture amount
    accumulates at (Model #805 Section 4B), for a contract issued (or its rate
    set again) in calendar `year` with the 5-year Treasury yield
    `treasury_5_year`: the yield rounded to the nearer 1/20 of 1%, less 1.25%, not
    over 3% and not under 0.15% (1% before 2021)."""
    # FORMULA-MAP: Step 6j — nonforfeiture rate = min(3%, max(floor, round(5-year Treasury, .05%) - 1.25%)).
    rounded = np.round(np.asarray(treasury_5_year, dtype=float) / ANNUITY_NONFORFEITURE_ROUNDING) * ANNUITY_NONFORFEITURE_ROUNDING
    lowest = np.where(np.asarray(year) >= LOWER_ANNUITY_NONFORFEITURE_FLOOR_FROM, LOWEST_ANNUITY_NONFORFEITURE_RATE,
                      LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021)
    return np.minimum(np.maximum(rounded - ANNUITY_NONFORFEITURE_REDUCTION, lowest), ANNUITY_NONFORFEITURE_CAP)


def nonforfeiture_interest_rate(valuation_rate: float, issue_year: int,
                                accumulation_test_rate: Optional[float] = None) -> float:
    """The nonforfeiture interest rate of a life policy issued in `issue_year`:
    125% of its calendar year valuation rate, rounded to the nearer 1/4 of 1% with
    an exact halfway rounding up.

    Issued before the Valuation Manual (2017): never below 4% (Model #808 Section
    5c-I(1), which names no rule for a halfway; this rounds it up, as VM-02 does
    and as New York's published rates show). From 2017: 125% of the rate for the
    net premium reserve, never below `accumulation_test_rate`, the Section 7702
    accumulation test minimum rate for the year, when given (VM-02 Section 3).
    That floor is at most 4%, so it cannot bind on a valuation rate of 3.25% or
    more."""
    # FORMULA-MAP: Step 6g — nonforfeiture rate = 125% x valuation rate, nearer 1/4% (halfway up), floored.
    steps = NONFORFEITURE_RATE_MULTIPLE * float(valuation_rate) / _QUARTER_PERCENT
    rate = round((np.floor(steps + 0.5 + 1e-9)) * _QUARTER_PERCENT, 6)
    if int(issue_year) < VALUATION_MANUAL_OPERATIVE_YEAR:
        return max(rate, PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR)
    if accumulation_test_rate is not None:
        return max(rate, float(accumulation_test_rate))
    return rate


def immediate_claims_factor(interest: np.ndarray) -> np.ndarray:
    """`i / delta`: the value at the end of the policy year of 1 paid at the moment
    of death, deaths spread evenly through the year (VM-20 Section 3.C.4's
    continuous deaths and immediate payment of claims). 1 at no interest."""
    i = np.asarray(interest, dtype=float)
    delta = np.log1p(i)
    return np.divide(i, delta, out=np.ones_like(i), where=np.abs(delta) > 1e-12)


@dataclass
class CurtateLifeReserves:
    """Per 1 of face, by policy (rows) and anniversary or policy year (columns).

    `terminal[:, t]` is the terminal reserve at the end of policy year `t` (the
    `t`-th anniversary; 0 at issue), `net_premium[:, k]` the valuation premium for
    policy year `k + 1`, paid at its start."""

    terminal: np.ndarray       # (policies x years + 1)
    net_premium: np.ndarray    # (policies x years)
    insurance: np.ndarray      # (policies x years + 1) present value of the benefits from each anniversary
    annuity: np.ndarray        # (policies x years + 1) present value of 1 a year for the premium years left


def insurance_and_annuity(
    q: np.ndarray,
    v: np.ndarray,
    years_to_maturity: np.ndarray,
    premium_years: np.ndarray,
    maturity_benefit: np.ndarray,
    death_factor: Optional[np.ndarray] = None,
) -> tuple:
    """Present values at each anniversary `t = 0..n` of 1 paid at the end of the
    year of death plus `maturity_benefit` at maturity (`A`), and of 1 at the
    start of each premium year left (`a`, an annuity due).

    `q[:, k]` is the annual mortality rate in policy year `k + 1`; `v` the annual
    discount factor; `years_to_maturity` the years from issue to the maturity age;
    `death_factor` (`c`, 1 by default) the immediate payment of claims factor.
    Backwards from maturity: `A[t] = v (c q[t] + (1 - q[t]) A[t + 1])`,
    `a[t] = 1 + v (1 - q[t]) a[t + 1]` while premiums are due."""
    P, n = q.shape
    v = np.asarray(v, dtype=float).reshape(P)
    c = np.ones(P) if death_factor is None else np.asarray(death_factor, dtype=float).reshape(P)
    mature = np.asarray(years_to_maturity).reshape(P)
    pay = np.minimum(np.asarray(premium_years, dtype=float).reshape(P), mature)
    benefit = np.broadcast_to(np.asarray(maturity_benefit, dtype=float), (P,))
    A = np.zeros((P, n + 1))
    a = np.zeros((P, n + 1))
    A[:, n] = benefit
    for t in range(n - 1, -1, -1):
        p = 1.0 - q[:, t]
        A[:, t] = np.where(t >= mature, benefit, v * (c * q[:, t] + p * A[:, t + 1]))
        a[:, t] = np.where(t < pay, 1.0 + v * p * a[:, t + 1], 0.0)
    return A, a


def _present_value_of_premiums(net_premium: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """`PVP[t] = pi[t] + v (1 - q[t]) PVP[t + 1]`, the value at each anniversary
    of the net premiums still to come."""
    P, n = q.shape
    pvp = np.zeros((P, n + 1))
    for t in range(n - 1, -1, -1):
        pvp[:, t] = net_premium[:, t] + v * (1.0 - q[:, t]) * pvp[:, t + 1]
    return pvp


def curtate_life_reserves(
    method: ValuationMethod,
    q: np.ndarray,
    interest: np.ndarray,
    years_to_maturity: np.ndarray,
    premium_years: np.ndarray,
    maturity_benefit: np.ndarray,
    q_next_issue_age: Optional[np.ndarray] = None,
    death_factor: Optional[np.ndarray] = None,
) -> CurtateLifeReserves:
    """Terminal reserves and net premiums per 1 of face for one life method.

    Net premium `beta` per year of premium, with `A`, `a` from
    `insurance_and_annuity` and `c = v q[0]` the first year's one-year term cost:

      - net level premium: `beta = A[0] / a[0]` every premium year;
      - `k`-year preliminary term: the one-year term cost `v q[j]` in years
        `j < k`, then `beta = A[k] / a[k]`;
      - CRVM: expense allowance `E = max(min(A[1] / a[1], beta19) - c, 0)`,
        where `A[1] / a[1]` is the full preliminary term renewal premium and
        `beta19` the 19-pay whole life net premium at the issue age plus one
        (`q_next_issue_age`: mortality for a policy issued a year older, select
        from that age); `beta = (A[0] + E) / a[0]`, less `E` in the first year.

    `tV = A[t] - PVP[t]`, never below 0 (Model #820: "the excess, if any"). A
    policy with fewer premium years than the preliminary term (single premium,
    say) is valued on the net level premium. With `death_factor` (`c`, the
    immediate payment of claims factor) every death benefit, the one-year term
    costs `c v q` included, is valued `c` times higher."""
    method = ValuationMethod(method)
    P, n = q.shape
    i = np.asarray(interest, dtype=float).reshape(P)
    v = 1.0 / (1.0 + i)
    c = np.ones(P) if death_factor is None else np.asarray(death_factor, dtype=float).reshape(P)
    mature = np.asarray(years_to_maturity).reshape(P)
    pay = np.minimum(np.asarray(premium_years, dtype=float).reshape(P), mature)
    A, a = insurance_and_annuity(q, v, mature, pay, maturity_benefit, c)
    years = np.arange(n)[None, :]
    paying = years < pay[:, None]

    level = np.divide(A[:, 0], a[:, 0], out=np.zeros(P), where=a[:, 0] > 0)
    net = np.where(paying, level[:, None], 0.0)
    if method in PRELIMINARY_TERM_YEARS and PRELIMINARY_TERM_YEARS[method] > 0:
        # FORMULA-MAP: Step 6d — preliminary term: one-year term cost v q[j] for j < k, then A[k] / a[k].
        k = PRELIMINARY_TERM_YEARS[method]
        renewal = np.divide(A[:, k], a[:, k], out=np.zeros(P), where=a[:, k] > 0)
        term_cost = (c * v)[:, None] * q
        modified = np.where(years < k, term_cost, renewal[:, None])
        net = np.where((pay > k)[:, None] & paying, modified, net)
    elif method is ValuationMethod.CRVM:
        # FORMULA-MAP: Step 6d — CRVM: E = max(min(A[1]/a[1], beta19) - v q[0], 0); beta = (A[0] + E) / a[0].
        renewal = np.divide(A[:, 1], a[:, 1], out=np.zeros(P), where=a[:, 1] > 0)
        cap = np.full(P, np.inf)
        if q_next_issue_age is not None:
            A19, a19 = insurance_and_annuity(q_next_issue_age, v, mature - 1,
                                             np.full(P, CRVM_CAP_PREMIUM_YEARS), maturity_benefit, c)
            cap = np.divide(A19[:, 0], a19[:, 0], out=np.full(P, np.inf), where=a19[:, 0] > 0)
        allowance = np.maximum(np.minimum(renewal, cap) - c * v * q[:, 0], 0.0)
        modified = (A[:, 0] + allowance) / np.where(a[:, 0] > 0, a[:, 0], 1.0)
        crvm = np.where(paying, modified[:, None], 0.0)
        crvm[:, 0] -= allowance
        net = np.where((pay > 1)[:, None], crvm, net)
    elif method not in PRELIMINARY_TERM_YEARS:
        raise ValueError(f"{method.value} is not a life insurance reserve method.")

    pvp = _present_value_of_premiums(net, q, v)
    terminal = np.maximum(A - pvp, 0.0)
    after = np.arange(n + 1)[None, :] > mature[:, None]
    terminal[after] = 0.0
    return CurtateLifeReserves(terminal=terminal, net_premium=net, insurance=A, annuity=a)


def gross_premium_reserves(
    reserves: CurtateLifeReserves,
    q: np.ndarray,
    interest: np.ndarray,
    gross_premium: np.ndarray,
    years_to_maturity: np.ndarray,
) -> CurtateLifeReserves:
    """Quantity A of the deficiency reserve: the same reserve recalculated with the
    gross premium `G` (per 1 of face a year) in place of the net premium in each
    year it is less, `pi'[t] = min(pi[t], G)` (Model #820 Section 8; Model #830
    Section 5B), on the same mortality, interest and benefits. The deficiency
    reserve is the excess, if any, of this reserve over the reserve itself."""
    # FORMULA-MAP: Step 6h — quantity A: tV' = A[t] - PV of min(pi, G); deficiency = max(V' - V, 0).
    P, n = q.shape
    v = 1.0 / (1.0 + np.asarray(interest, dtype=float).reshape(P))
    gross = np.asarray(gross_premium, dtype=float).reshape(P)
    net = np.minimum(reserves.net_premium, gross[:, None])
    terminal = np.maximum(reserves.insurance - _present_value_of_premiums(net, q, v), 0.0)
    terminal[np.arange(n + 1)[None, :] > np.asarray(years_to_maturity).reshape(P)[:, None]] = 0.0
    return CurtateLifeReserves(terminal=terminal, net_premium=net, insurance=reserves.insurance,
                               annuity=reserves.annuity)


@dataclass
class MinimumCashValues:
    """Model #808 minimum cash values per 1 of face, by policy.

    `cash_value[:, t]` at anniversary `t` (0 at issue); the nonforfeiture net level
    premium, the first-year expense allowance and the adjusted premium."""

    cash_value: np.ndarray            # (policies x years + 1)
    net_level_premium: np.ndarray     # (P,)
    expense_allowance: np.ndarray     # (P,)
    adjusted_premium: np.ndarray      # (P,)


def minimum_cash_values(
    q: np.ndarray,
    interest: np.ndarray,
    years_to_maturity: np.ndarray,
    premium_years: np.ndarray,
    maturity_benefit: np.ndarray,
) -> MinimumCashValues:
    """The minimum cash values of a level-face life policy with level premiums, by
    the adjusted premium method of the Standard Nonforfeiture Law for Life
    Insurance (Model #808 Sections 3 and 5c), per 1 of face, on the nonforfeiture
    mortality `q` and interest rate, deaths paid at the end of the policy year
    (Section 7):

        nonforfeiture net level premium   P = A[0] / a[0]
        first-year expense allowance      E = 0.01 + 1.25 min(P, 0.04)
        adjusted premium                  P' = (A[0] + E) / a[0]
        cash value at anniversary t       CV[t] = max(A[t] - P' a[t], 0)

    Once premiums have been paid up, `a[t] = 0` and the cash value is the present
    value of the benefits left (Section 3D)."""
    # FORMULA-MAP: Step 6g — P = A0/a0; E = .01 + 1.25 min(P, .04); P' = (A0 + E)/a0; CV[t] = A[t] - P' a[t].
    P, n = q.shape
    v = 1.0 / (1.0 + np.asarray(interest, dtype=float).reshape(P))
    mature = np.asarray(years_to_maturity).reshape(P)
    pay = np.minimum(np.asarray(premium_years, dtype=float).reshape(P), mature)
    A, a = insurance_and_annuity(q, v, mature, pay, maturity_benefit)
    paying = a[:, 0] > 0
    level = np.divide(A[:, 0], a[:, 0], out=np.zeros(P), where=paying)
    allowance = np.where(paying, NONFORFEITURE_FACE_ALLOWANCE
                         + NONFORFEITURE_PREMIUM_ALLOWANCE * np.minimum(level, NONFORFEITURE_PREMIUM_CAP), 0.0)
    adjusted = np.divide(A[:, 0] + allowance, a[:, 0], out=np.zeros(P), where=paying)
    cash = np.maximum(A - adjusted[:, None] * a, 0.0)
    cash[np.arange(n + 1)[None, :] > mature[:, None]] = 0.0
    return MinimumCashValues(cash_value=cash, net_level_premium=level, expense_allowance=allowance,
                             adjusted_premium=adjusted)


def carvm_reserve(
    q: np.ndarray,
    interest: np.ndarray,
    start_year: int,
    account_value: np.ndarray,
    guaranteed_rate: np.ndarray,
    surrender_charge: np.ndarray,
    years_to_maturity: np.ndarray,
    death_benefit: str = "account_value",
    face: Optional[np.ndarray] = None,
    nonforfeiture: Optional[np.ndarray] = None,
    nonforfeiture_rate: Optional[np.ndarray] = None,
    market_value_adjustment: Optional[np.ndarray] = None,
    free_withdrawal: float = 0.0,
) -> np.ndarray:
    """CARVM at anniversary `start_year` of a deferred annuity, in dollars, by policy.

    From the account value then (`account_value`, `(P,)`), the guaranteed values
    are projected a year at a time: `AV[s + 1] = AV[s] (1 + g[s])` at the
    guaranteed rate. A surrender pays `X[s] = (1 - SC[s])(1 + MVA[s])` of it, but
    the policyholder may take the free share `f` (`free_withdrawal`) each year
    without a charge or adjustment, so when `X` is less than 1 only the rest bears
    them: `CSV[s] = max(AV[s] (X[s] + f max(1 - X[s], 0)), NF[s], 0)`, with the
    Model #805 minimum `NF[s + 1] = (NF[s] - 50)(1 + r)`. The reserve is the
    greatest present value of the benefits over every year the policyholder could
    surrender in, and every blend with free withdrawals (AG 33, Text 2.A), which a
    backward walk from maturity finds, with `K` the value of keeping the contract:

        R[maturity] = AV[maturity]
        K[s] = v (q[s] DB[s + 1] + (1 - q[s]) R[s + 1])
        R[s] = max(CSV[s], K[s], f AV[s] + (1 - f) K[s])

    with `DB` the death benefit (the account value, or the greater of it and the
    face). The last term takes the free share and keeps the rest; it counts only
    when `K` is less than the account value. The arrays `q`, `guaranteed_rate`,
    `surrender_charge` and `market_value_adjustment` are by policy year from
    issue, (policies x years); `nonforfeiture_rate` is one rate a policy or by policy year.
    No further premiums are valued."""
    # FORMULA-MAP: Step 6e — CARVM: K[s] = v (q DB[s+1] + p R[s+1]); R[s] = max(CSV[s], K[s], f AV[s] + (1-f) K[s]).
    P, n = q.shape
    v = 1.0 / (1.0 + np.asarray(interest, dtype=float).reshape(P))
    mature = np.asarray(years_to_maturity).reshape(P)
    face = np.zeros(P) if face is None else np.asarray(face, dtype=float).reshape(P)
    use_nf = nonforfeiture is not None
    nf_rate = np.zeros((P, 1)) if nonforfeiture_rate is None else np.asarray(nonforfeiture_rate, dtype=float).reshape(P, -1)
    nf_rate = np.broadcast_to(nf_rate, (P, n))
    free = float(free_withdrawal)
    mva = np.zeros((P, n)) if market_value_adjustment is None else market_value_adjustment
    j = int(start_year)
    if j >= n:
        return np.asarray(account_value, dtype=float).copy()

    # Guaranteed values forward from the start anniversary.
    span = n - j + 1
    av = np.zeros((P, span))
    nf = np.zeros((P, span))
    av[:, 0] = account_value
    nf[:, 0] = nonforfeiture if use_nf else 0.0
    for s in range(1, span):
        av[:, s] = av[:, s - 1] * (1.0 + guaranteed_rate[:, j + s - 1])
        nf[:, s] = (nf[:, s - 1] - NONFORFEITURE_ANNUAL_CHARGE) * (1.0 + nf_rate[:, j + s - 1])

    def cash(s: int) -> np.ndarray:
        year = j + s
        sc = surrender_charge[:, min(year, n - 1)] if year < n else 0.0
        adj = mva[:, min(year, n - 1)] if year < n else 0.0
        paid = (1.0 - sc) * (1.0 + adj)
        value = av[:, s] * (paid + free * np.maximum(1.0 - paid, 0.0))
        if use_nf:
            value = np.maximum(value, nf[:, s])
        return np.maximum(value, 0.0)

    reserve = av[:, span - 1].copy()
    for s in range(span - 2, -1, -1):
        year = j + s
        if death_benefit == "account_value":
            db_next = av[:, s + 1]
        elif death_benefit == "greater_of":
            db_next = np.maximum(face, av[:, s + 1])
        elif death_benefit == "face_amount":
            db_next = face
        else:
            db_next = np.zeros(P)
        keep = v * (q[:, year] * db_next + (1.0 - q[:, year]) * reserve)
        keep = np.maximum(keep, free * av[:, s] + (1.0 - free) * keep)
        reserve = np.where(year >= mature, av[:, s], np.maximum(cash(s), keep))
    return reserve


def _due_month_step(premium_mode, shape) -> np.ndarray:
    """Months between premium due dates, `12 / mode`, broadcast to `shape`."""
    mode = np.asarray(1.0 if premium_mode is None else premium_mode, dtype=float)
    if mode.ndim == 1:
        mode = mode[:, None]
    return np.broadcast_to(MONTHS_PER_YEAR / mode, shape)


def held_between_anniversaries(
    timing: str,
    terminal: np.ndarray,
    net_premium: np.ndarray,
    completed_years: np.ndarray,
    months_since_anniversary: np.ndarray,
    premium_mode=None,
    end_of_year: Optional[np.ndarray] = None,
) -> np.ndarray:
    """The reserve held each month from the anniversary values (`terminal`,
    (policies x years + 1)) and the year's net premium (`net_premium`, (policies x years)), with
    `c` completed policy years and `f` the share of the policy year gone, valued
    at the start of the month before that month's premium:

      - `mean`: `(cV + pi + c+1V) / 2`, all year (the premiums of the year not
        yet due are the deferred premium asset, `deferred_premium`);
      - `mid_terminal`: `(cV + c+1V) / 2` plus the unearned net premium;
      - `interpolated`: `(1 - f) cV + f c+1V` (the terminal reserve
        interpolated to the month) plus the unearned net premium.

    The unearned net premium is the part of the modal net premium last paid
    (`pi / mode`, with `premium_mode` payments a year; 1, annual, by default)
    for the rest of its modal period; none in a month a premium falls due,
    which is valued before it is paid.

    `end_of_year` (policies x years + 1) gives `c+1V` as the policy year before it ends
    on it, when that differs from the value the next year starts on: an annuity's
    next guarantee is not promised before it starts (Step 6e)."""
    # FORMULA-MAP: Step 6d — mean (cV + pi + c+1V)/2; mid-terminal (cV + c+1V)/2 + UPR; interpolated (1-f) cV + f c+1V + UPR.
    P, n1 = terminal.shape
    c = np.clip(np.asarray(completed_years, dtype=np.int64), 0, n1 - 1)
    beyond = np.asarray(completed_years) >= n1 - 1
    rows = np.arange(P)[:, None]
    start = terminal[rows, c]
    end = (terminal if end_of_year is None else end_of_year)[rows, np.minimum(c + 1, n1 - 1)]
    premium = np.where(beyond, 0.0, net_premium[rows, np.minimum(c, n1 - 2)])
    months = np.broadcast_to(np.asarray(months_since_anniversary, dtype=float), start.shape)
    step = _due_month_step(premium_mode, start.shape)
    into_period = np.mod(months, step)
    unearned = premium * (step / MONTHS_PER_YEAR) * np.where(into_period > 0, (step - into_period) / step, 0.0)
    if timing == "mean":
        held = 0.5 * (start + premium + end)
    elif timing == "mid_terminal":
        held = 0.5 * (start + end) + unearned
    elif timing == "interpolated":
        f = months / MONTHS_PER_YEAR
        held = (1.0 - f) * start + f * end + unearned
    else:
        raise ValueError(f"Unknown reserve timing {timing!r}.")
    return np.where(beyond, 0.0, held)


def deferred_premium(
    net_premium: np.ndarray,
    completed_years: np.ndarray,
    months_since_anniversary: np.ndarray,
    premium_mode=None,
) -> np.ndarray:
    """The deferred premium asset beside a mean reserve, per 1 of face: the net
    premiums of the current policy year not yet paid at the start of the month,
    `(pi / mode) x` the premium due dates from this month to the anniversary. The
    mean reserve counts the whole year's net premium as received; this is the
    part still to come (annual premiums: all of it in the month the premium falls
    due, before it is paid, and none after)."""
    # FORMULA-MAP: Step 6d — deferred premium asset = (pi / mode) x due dates left in the policy year.
    P, n = net_premium.shape
    c = np.asarray(completed_years, dtype=np.int64)
    rows = np.arange(P)[:, None]
    premium = np.where(c < n, net_premium[rows, np.clip(c, 0, n - 1)], 0.0)
    months = np.broadcast_to(np.asarray(months_since_anniversary, dtype=float), premium.shape)
    step = _due_month_step(premium_mode, premium.shape)
    due_left = MONTHS_PER_YEAR / step - np.ceil(months / step - 1e-9)
    return premium * (step / MONTHS_PER_YEAR) * np.maximum(due_left, 0.0)


__all__ = [
    "LOWEST_ANNUITY_NONFORFEITURE_RATE",
    "annuity_nonforfeiture_rate",
    "CurtateLifeReserves",
    "MinimumCashValues",
    "carvm_reserve",
    "curtate_life_reserves",
    "deferred_premium",
    "gross_premium_reserves",
    "held_between_anniversaries",
    "immediate_claims_factor",
    "insurance_and_annuity",
    "minimum_cash_values",
    "nonforfeiture_interest_rate",
]
