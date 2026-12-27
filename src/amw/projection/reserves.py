"""
amw.projection.reserves
=======================
**Steps 6-8 — the reserves held on long-term care and critical illness policies.**

Inputs : `ReserveInputs`: one valuation basis's monthly streams (active lives, claims
         incurred, benefits, premiums), its claim curves and its discount curve; and, when a
         run holds the reserve, that run's own lives (`HeldLives`).
Calc   : two balances make up the reserve, `total_reserve = ALR + DLR`:

           - **ALR**, the *active-life* (contract) reserve: the present value of benefits on
             claims **not yet incurred**, less the present value of future valuation premiums;
           - **DLR**, the *disabled-life* (claim) reserve: the present value of the remaining
             payments on claims **already incurred**.

Outputs: `ReserveResult`: both balances by policy and month, the total's increase over each
         month and the valuation interest on it.

What is held for each life, and for how many
--------------------------------------------
A best-estimate run usually holds statutory reserves. The statutory basis says what is held
for each active life and for each open claim; the run says how many of each there are::

    ALR[t] = (ALR per active life on the valuation basis) x the run's active lives
    DLR[t] = sum over the run's open claims of the valuation basis's value of each

So the reserve falls as the run's own policies lapse, die, claim and recover. Both start
from the same lives at the valuation date. The ALR per active life includes the cover of
lives now on claim who will recover, in the proportion the valuation basis has them.

Net premiums are fixed at issue
-------------------------------
A net-premium reserve's valuation premium is solved **at issue** and held for the life of
the policy; the reserve at any later date is prospective with that premium. For new
business the projection starts at issue. A policy already **in force** at the valuation
date is solved from its streams projected **from issue** (`ReserveInputs.issue`), so it
opens with the reserve it has built up since. The preliminary term also runs from issue: a
policy past its first policy year is already on the renewal premium.

Methods
-------
Each `ValuationMethod` maps to a small object in `RESERVE_METHOD_REGISTRY`. The net-level
and preliminary-term methods are **one** method with a different *preliminary term of K
months*: `K = 0` is the net level premium, `K = 12` one-year full preliminary term (FPT)
and `K = 24` two-year preliminary term. New methods can be registered without touching the
engine, and each policy may have its own (issue vintages on different methods in one run).

Upstream  : `engine.reserving` builds the inputs; `claim_curves` the curves claims run off
            along; `amw.core.DiscountCurve` every discount factor.
Downstream: `engine.reserving` puts the balances in the result, `amw.projection.explain`
            shows them for one policy, and `amw.audit` recreates them in Excel.
Back-trace: `docs/formula-map.md` Steps 6-8; to add a reserve method see `docs/methods.md`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Union

import numpy as np

from amw.core import DiscountCurve, ValuationMethod

from .claim_curves import ClaimCurves, ClaimWindowAdjustment

MethodLike = Union[ValuationMethod, str]


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------

@dataclass
class HeldLives:
    """The lives a run holds its reserves for, when the reserves are valued on another
    basis (a statutory reserve in a best-estimate run).

    `active` and `new_claims` are the run's active lives and claims incurred each month,
    `(policies x months)`; `claim_curves` the curves its claims run off along;
    `window_adjustments` its re-claims after a recovery; `open_claims` its lives still on
    the claims open at the valuation date; and `in_force` 0 from the month a policy reaches
    the run's maturity age, when every claim ends, else 1 (`None`: no policy reaches it)."""

    active: np.ndarray
    new_claims: np.ndarray
    claim_curves: Optional[ClaimCurves] = None
    window_adjustments: Sequence[ClaimWindowAdjustment] = ()
    open_claims: Optional[np.ndarray] = None
    in_force: Optional[np.ndarray] = None


@dataclass
class ReserveInputs:
    """The monthly streams the reserve calculations need, already weighted by `count`.

    Every array is `(policies x months)` on the projection grid, with the same survival
    weighting as the engine's cash flows, so the reserves come out as held amounts.

    Parameters
    ----------
    benefit
        Total benefit outgo per month (the engine's `benefit` stream).
    unit_annuity
        The premium annuity of $1 of **annual** premium: active lives times the share of a
        year's premium due in the month. The denominator of the net-premium solve.
    gross_premium
        The premium actually paid, which a gross premium valuation counts.
    expense
        Maintenance and claim expense, which a gross premium valuation counts.
    discount
        The valuation `DiscountCurve`.
    active
        Active lives by month.
    continuance_benefit
        Whether the product pays a benefit for as long as a claim lasts (long-term care).
        `False` for a lump sum (critical illness): there are no open claims, so no DLR.
    inc, claim_curves, elimination, benefit_period, benefit_monthly, infl_factor
        What the claims are worth: claims incurred per month, the curves they run off along,
        each policy's elimination and benefit period in months and monthly benefit, and the
        factor on the benefit at each payment month (inflation, and 0 from the month the
        policy reaches its maturity age, when every claim ends).
    active_outgo_override
        The **tabular claim-cost** outgo of the active lives (`active x claim cost x
        benefit`). When set, the net-premium ALR values future claims from it instead of from
        incidence and continuance; the DLR does not change.
    open_claim_benefit, open_claim_lives
        Payments on claims already open at the valuation date, and the lives still on them
        (Step 3c). They are incurred before every projection month, so the DLR holds their
        present value throughout. `None` when no policy is on claim at the start.
    window_adjustments
        Claims made again after a recovery whose payment window differs from the
        first-claim window (Step 4b). `inc` already holds those claims; the values here add
        the difference at the durations where the windows differ.
    months_since_issue
        Each policy's months since issue at every projection month. `None`: every policy is
        issued at projection month 0. Places the preliminary term and marks which policies
        are already in force.
    issue
        The same policies' streams projected **from issue** (month 0 = issue date, same row
        order). Needed when a policy in force is valued on a net-premium method.
    months_valued
        Months valued for each policy from projection month 0 (`valued_to`). `None`: the
        whole grid.
    held
        The lives the reserve is held for, when they are a run's on another basis. `None`:
        the lives of these streams.
    """

    benefit: np.ndarray
    unit_annuity: np.ndarray
    gross_premium: np.ndarray
    expense: np.ndarray
    discount: DiscountCurve
    active: np.ndarray

    continuance_benefit: bool = True
    inc: Optional[np.ndarray] = None
    claim_curves: Optional[ClaimCurves] = None
    elimination: Optional[np.ndarray] = None
    benefit_period: Optional[np.ndarray] = None
    benefit_monthly: Optional[np.ndarray] = None
    infl_factor: Optional[np.ndarray] = None
    active_outgo_override: Optional[np.ndarray] = None
    open_claim_benefit: Optional[np.ndarray] = None
    open_claim_lives: Optional[np.ndarray] = None
    window_adjustments: Sequence[ClaimWindowAdjustment] = ()
    months_since_issue: Optional[np.ndarray] = None
    issue: Optional["ReserveInputs"] = None
    months_valued: Optional[np.ndarray] = None
    held: Optional[HeldLives] = None

    @property
    def shape(self) -> tuple:
        return self.benefit.shape

    def valued_to(self, months: np.ndarray) -> "ReserveInputs":
        """These inputs with policy `p` valued over its first `months[p]` months only.

        Every stream from that month on is set to zero, the inflation factor at the
        payment month included, so no premium, claim or payment after it is valued. The
        from-issue streams use this so that an in-force policy's net premium covers its own
        issue-to-maturity span, whatever the other policies in its batch.
        """
        months = np.asarray(months, dtype=float)
        keep = np.arange(self.shape[1])[None, :] < months[:, None]

        def cut(stream: Optional[np.ndarray]) -> Optional[np.ndarray]:
            return None if stream is None else np.where(keep, stream, 0.0)

        return replace(
            self,
            benefit=cut(self.benefit),
            unit_annuity=cut(self.unit_annuity),
            gross_premium=cut(self.gross_premium),
            expense=cut(self.expense),
            active=cut(self.active),
            inc=cut(self.inc),
            infl_factor=cut(self.infl_factor),
            active_outgo_override=cut(self.active_outgo_override),
            open_claim_benefit=cut(self.open_claim_benefit),
            open_claim_lives=cut(self.open_claim_lives),
            months_valued=months,
        )

    def policy_months(self) -> np.ndarray:
        """Months since issue at each projection month, `(policies x months)`."""
        if self.months_since_issue is not None:
            return np.asarray(self.months_since_issue, dtype=float)
        P, N = self.shape
        return np.broadcast_to(np.arange(N, dtype=float), (P, N))

    def in_force_at_start(self) -> np.ndarray:
        """`True` for policies issued before projection month 0."""
        return self.policy_months()[:, 0] > 0


@dataclass
class ReserveResult:
    """The reserve and the cash-flow items it generates, `(policies x months)`.

    `alr`, `dlr` and `total` are start-of-month balances; `reserve_increase` is the change
    in the total over the month (an increase is a cost); `investment_income` is the valuation
    interest on the balance held into the month. `alr_per_active` is the active-life reserve
    per active life on the valuation basis, and `active_life_outgo_pv` and
    `valuation_premium_pv` the two present values it is the difference of.
    """

    alr: np.ndarray
    dlr: np.ndarray
    total: np.ndarray
    reserve_increase: np.ndarray
    investment_income: np.ndarray
    alr_per_active: np.ndarray
    active_life_outgo_pv: np.ndarray
    valuation_premium_pv: np.ndarray


# ---------------------------------------------------------------------------
# Present values, all policies at once
# ---------------------------------------------------------------------------

def _discount_factors(discount: DiscountCurve, n: int) -> np.ndarray:
    """`v(0..n-1)` from the valuation date (`v(0) == 1`)."""
    return discount.discount_factor(np.arange(n))


def _valued_at(v0: np.ndarray, pv0: np.ndarray) -> np.ndarray:
    """Amounts discounted to the valuation date, restated at each month's start."""
    return pv0 / np.where(v0 == 0.0, np.nan, v0)[None, :]


def pv_curve_2d(discount: DiscountCurve, cashflows: np.ndarray) -> np.ndarray:
    """The present value at each month `t` of the cash flows from month `t` on, one row
    per policy."""
    # FORMULA-MAP: Step 7 — PV at t = sum over u >= t of cf[u] v(u) / v(t).
    cf = np.asarray(cashflows, dtype=float)
    v0 = _discount_factors(discount, cf.shape[1])
    return _valued_at(v0, np.cumsum((cf * v0)[:, ::-1], axis=1)[:, ::-1])


def _monthly_forward_rates(discount: DiscountCurve, n: int) -> np.ndarray:
    """The interest rate of each month on the curve, `v(t) / v(t+1) - 1`."""
    v = discount.discount_factor(np.arange(n + 1))
    return v[:-1] / np.where(v[1:] == 0.0, np.nan, v[1:]) - 1.0


# ---------------------------------------------------------------------------
# The value of claims
# ---------------------------------------------------------------------------

def _first_window(inp: ReserveInputs, d: int) -> Optional[np.ndarray]:
    """1 for each policy whose first claim pays at claim duration `d` (`EP <= d < EP + BP`),
    else 0; `None` when none does."""
    paying = (d >= inp.elimination) & (d < inp.elimination + inp.benefit_period)
    return paying.astype(float) if paying.any() else None


def _longest_payment(inp: ReserveInputs) -> int:
    """The last claim duration at which any policy in the batch can be paid."""
    window_end = np.asarray(inp.elimination, dtype=float) + np.asarray(inp.benefit_period, dtype=float)
    longest = float(window_end.max(initial=0.0))
    last = inp.claim_curves.durations if not np.isfinite(longest) else min(inp.claim_curves.durations, int(np.ceil(longest)))
    return min(last, inp.shape[1]) - 1


def disabled_life_reserve(inp: ReserveInputs, held: Optional[HeldLives] = None) -> np.ndarray:
    """The claim reserve at every month: each claim open then, times what the valuation
    basis holds for it.

    A claim incurred in month `s` and still open at claim duration `d` (month `t = s + d`)
    is held at the present value of its remaining payments, run off along the valuation's
    continuance curve from there::

        value[s, d] = sum over e >= d of  cont[e] / cont[d] x ben(s + e) x v(s + e) / v(s + d)      for EP <= e < EP + BP
        DLR[t]      = sum over s < t of   open[s, t - s] x value[s, t - s]

    `open[s, d]` counts the claims incurred in month `s` still open at duration `d`: the
    valuation's own, `inc[s] x cont[d]`, or, with `held`, those of the run holding the
    reserve, on its own claims and continuance curve.

    The code works back from the longest claim duration, adding each duration's payments to
    `remaining` (the discounted payments still to come, per claim incurred), so one pass
    over the durations values every month. Claims made again after a recovery are corrected
    for their payment window in the same way (Step 4b).

    Claims already open at the valuation date were incurred before every projection month:
    each month's DLR also holds the present value of their payments from that month on, for
    the lives still on them.
    """
    if not inp.continuance_benefit or inp.inc is None:
        return np.zeros_like(inp.benefit)

    # FORMULA-MAP: Step 6a — DLR[t] = sum over claims incurred before t of (claims open) x (PV of each one's remaining payments).
    P, N = inp.shape
    v0 = _discount_factors(inp.discount, N)
    payment = inp.benefit_monthly[:, None] * inp.infl_factor * v0[None, :]      # one monthly payment, discounted to the valuation date
    reserve_v0 = np.zeros((P, N))

    def hold(claims: np.ndarray, weight_at, longest: int, rows: Optional[np.ndarray] = None) -> None:
        """Add the reserve on `claims`, whose payment at duration `d` carries the weight `weight_at(d)`."""
        at = slice(None) if rows is None else rows
        paid = payment[at]
        remaining = np.zeros_like(claims)
        for d in range(longest, 0, -1):                       # a claim incurred in month t is not yet open at its start
            cohorts = N - d                                   # claims incurred in months 0 .. N-d-1 reach duration d
            valued = inp.claim_curves.still_open(d, cohorts, rows)
            weight = weight_at(d)
            if weight is not None:
                remaining[:, :cohorts] += valued * weight[:, None] * paid[:, d:]
            still_open = claims[:, :cohorts]                  # per claim incurred: cont[d] / cont[d]
            if held is not None:
                run = held.claim_curves.still_open(d, cohorts, rows)
                still_open = still_open * np.divide(run, valued, out=np.zeros(np.broadcast_shapes(np.shape(run), np.shape(valued))),
                                                    where=np.asarray(valued) > 0.0)
            reserve_v0[at, d:] += still_open * remaining[:, :cohorts]

    lives = inp if held is None else held
    hold(inp.inc if held is None else held.new_claims, lambda d: _first_window(inp, d), _longest_payment(inp))
    for adjustment in lives.window_adjustments:
        rows = np.flatnonzero(adjustment.paying.any(axis=1))
        if rows.size:
            weights = {int(d): adjustment.paying[rows, k] for k, d in enumerate(adjustment.durations)}
            hold(adjustment.new_claims[rows], weights.get, min(max(weights), N - 1), rows)

    reserve = _valued_at(v0, reserve_v0)
    if inp.open_claim_benefit is not None:
        # FORMULA-MAP: Step 6a — open claims: DLR[t] += lives still on them x PV at t of each one's payments at months u >= t.
        value = pv_curve_2d(inp.discount, inp.open_claim_benefit)
        if held is not None:
            value = value * np.divide(held.open_claims, inp.open_claim_lives, out=np.zeros((P, N)), where=inp.open_claim_lives > 0.0)
        reserve = reserve + value
    if held is not None and held.in_force is not None:
        reserve = reserve * held.in_force
    return reserve


def future_incurred_benefit_pv(inp: ReserveInputs) -> np.ndarray:
    """The present value at each month `t` of the benefits on claims incurred in month `t`
    or later: what the active lives' claims will cost.

    A claim incurred in month `s` counts at every valuation month up to `s`; the DLR holds it
    after that.
    """
    if not inp.continuance_benefit or inp.inc is None:
        return pv_curve_2d(inp.discount, inp.benefit)

    P, N = inp.shape
    v0 = _discount_factors(inp.discount, N)
    payment = inp.benefit_monthly[:, None] * inp.infl_factor * v0[None, :]
    cost_v0 = np.zeros((P, N))                                # every payment on a month's new claims, discounted to the valuation date
    for d in range(_longest_payment(inp) + 1):
        weight = _first_window(inp, d)
        if weight is not None:
            cost_v0[:, : N - d] += inp.inc[:, : N - d] * inp.claim_curves.still_open(d, N - d) * weight[:, None] * payment[:, d:]
    for adjustment in inp.window_adjustments:
        for d, rows, weight, claims in adjustment.cohorts(inp.claim_curves, N, adjustment.paying):
            cost_v0[rows, : N - d] += claims * weight[:, None] * payment[rows, d:]
    return _valued_at(v0, np.cumsum(cost_v0[:, ::-1], axis=1)[:, ::-1])


# ---------------------------------------------------------------------------
# Contract-reserve methods
# ---------------------------------------------------------------------------

class ReserveMethod(ABC):
    """What every contract-reserve (ALR) method must supply.

    A method provides the active-life valuation outgo APV and the **valuation
    premium** stream whose PV is subtracted from it. Each method computes over
    the full (policies x months) inputs; per-policy method selection in
    `compute_reserves` then picks each policy's row from its method's output.
    """

    method: ValuationMethod
    holds_reserve: bool = True
    #: `True` when the valuation premium is fixed at issue (the net-premium
    #: family), so an in-force policy needs its streams projected from issue.
    premium_fixed_at_issue: bool = False

    def active_life_outgo_pv(self, inp: ReserveInputs) -> np.ndarray:
        """PV of outgo attributable to lives active at each valuation month.

        By default, the PV of all valuation outgo less the reserve on the valuation's
        own open claims. The net-premium methods value the claims still to be incurred
        directly instead.
        """
        return pv_curve_2d(inp.discount, self.outgo(inp)) - disabled_life_reserve(inp)

    @abstractmethod
    def premium_stream(self, inp: ReserveInputs, active_life_outgo_pv: np.ndarray) -> np.ndarray:
        """Valuation premium outgo per policy per month.

        `active_life_outgo_pv` is the already-computed active-life APV, so a
        contract-reserve method can solve its net premium against the future-
        incurred benefit cost without touching disabled-life reserve mechanics.
        """

    @abstractmethod
    def outgo(self, inp: ReserveInputs) -> np.ndarray:
        """Valuation benefit (± expense) outgo per policy per month."""


class PreliminaryTermReserve(ReserveMethod):
    """Net-premium reserve with a **preliminary term of `term_months` (K)**.

    The valuation premium is level at `alpha` for the first `K` months and level
    at `beta` thereafter, with both pinned so the prospective reserve is 0 at issue
    *and* at the end of the preliminary term (month `K`):

        beta  = PV_K[benefits] / PV_K[annuity]                 (renewal net premium)
        alpha = (PV_0[benefits] - beta * PV_0[annuity >= K]) / PV_0[annuity < K]

    `K = 0` recovers the net-level premium (`alpha == beta == PV_0[ben]/PV_0[ann]`);
    `K = 12` is one-year full preliminary term (FPT); `K = 24` is two-year PT.
    The construction makes the terminal reserve at month `K` exactly zero, which
    is the defining property of full preliminary term.

    Month 0 and month `K` above are measured **from issue**. A policy in force at
    the valuation date has `alpha` / `beta` solved from its streams projected from
    issue (`ReserveInputs.issue`), and pays `alpha` only while it is still inside
    its first `K` policy months.
    """

    premium_fixed_at_issue = True

    def __init__(self, method: ValuationMethod, term_months: int) -> None:
        self.method = method
        self.term_months = int(term_months)

    def active_life_outgo_pv(self, inp: ReserveInputs) -> np.ndarray:
        # Tabular claim-cost reserve: the active-life benefit APV is the prospective
        # PV of the input claim-cost stream (charged to active lives). Otherwise it is
        # the first-principles future-incurred claim-cohort APV.
        if inp.active_outgo_override is not None:
            return pv_curve_2d(inp.discount, inp.active_outgo_override)
        return future_incurred_benefit_pv(inp)

    def net_premium_rates(self, inp: ReserveInputs, active_life_outgo_pv: np.ndarray):
        """Solve the net premium at projection month 0 of `inp`, taken as issue.

        Returns `(alpha, beta, K)`: the annual net premium per $1 of premium
        annuity during the first `K` policy months (`alpha`) and after them
        (`beta`), one value per policy, and `K` per policy. Net-level premium has
        `alpha == beta`. `K` is cut back to the last month valued when a
        policy is valued over fewer months than its preliminary term.
        """
        # FORMULA-MAP: Step 6b — preliminary-term net premium: solve alpha (first K months) / beta.
        P, N = inp.benefit.shape
        disc = inp.discount
        # Net premiums fund benefits on active lives only. The APV below is built
        # directly from future-incurred claim cohorts, separate from the DLR.
        pv_b = active_life_outgo_pv
        pv_a = pv_curve_2d(disc, inp.unit_annuity)            # (policies x months) PV_t[annuity]
        v0 = _discount_factors(disc, N)

        valued = np.full(P, N) if inp.months_valued is None else np.minimum(inp.months_valued, N)
        K = np.maximum(np.minimum(self.term_months, valued - 1), 0).astype(int)
        rows = np.arange(P)
        pv0_b = pv_b[:, 0]
        pv0_a = pv_a[:, 0]

        def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
            return np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)

        level = _safe_ratio(pv0_b, pv0_a)                     # net-level premium (K = 0)
        beta = _safe_ratio(pv_b[rows, K], pv_a[rows, K])
        pv0_ann_ge_k = pv_a[rows, K] * v0[K]                  # PV_0[annuity at months >= K]
        pv0_ann_lt_k = pv0_a - pv0_ann_ge_k                   # PV_0[annuity at months <  K]
        alpha = _safe_ratio(pv0_b - beta * pv0_ann_ge_k, pv0_ann_lt_k)
        # where no first-year premium funds alpha (e.g. single premium), fall back to level
        alpha = np.where(pv0_ann_lt_k > 0.0, alpha, beta)
        alpha = np.where(K == 0, level, alpha)
        beta = np.where(K == 0, level, beta)
        return alpha, beta, K

    def premium_stream(self, inp: ReserveInputs, active_life_outgo_pv: np.ndarray) -> np.ndarray:
        alpha, beta, K = self.net_premium_rates(inp, active_life_outgo_pv)
        k = K.astype(float)

        # In-force policies: their net premium was fixed when they were issued, so
        # solve it from their streams projected from issue, not from today.
        in_force = inp.in_force_at_start()
        if in_force.any():
            if inp.issue is None:
                raise ValueError(
                    "Some policies are already in force at projection month 0, so their net "
                    "premium must be solved at issue: pass their reserve streams projected from "
                    "issue as `ReserveInputs.issue` (the projection engine does this itself)."
                )
            issue_pv = self.active_life_outgo_pv(inp.issue)
            a_iss, b_iss, k_iss = self.net_premium_rates(inp.issue, issue_pv)
            alpha = np.where(in_force, a_iss, alpha)
            beta = np.where(in_force, b_iss, beta)
            k = np.where(in_force, k_iss.astype(float), k)

        # The preliminary term runs from issue: alpha applies in policy months < K.
        rate = np.where(inp.policy_months() < k[:, None], alpha[:, None], beta[:, None])
        return rate * inp.unit_annuity

    def outgo(self, inp: ReserveInputs) -> np.ndarray:
        return inp.benefit


class GrossPremiumReserve(ReserveMethod):
    """Best-estimate **gross-premium valuation**: PV of future benefits *and*
    expenses less PV of future **actual gross** premiums (no net-premium solve).

    The active reserve can be negative early (premiums exceed benefits) — the
    expected behaviour for a GPV — and it is the realistic-basis reserve the
    cash-flow run holds for adequacy testing.
    """

    method = ValuationMethod.GROSS_PREMIUM

    def premium_stream(self, inp: ReserveInputs, active_life_outgo_pv: np.ndarray) -> np.ndarray:
        return inp.gross_premium

    def outgo(self, inp: ReserveInputs) -> np.ndarray:
        return inp.benefit + inp.expense


class NoReserve(ReserveMethod):
    """No contract reserve held (pure cash-flow run): every reserve balance is 0."""

    method = ValuationMethod.NONE
    holds_reserve = False

    def active_life_outgo_pv(self, inp: ReserveInputs) -> np.ndarray:
        return np.zeros_like(inp.benefit)

    def premium_stream(self, inp: ReserveInputs, active_life_outgo_pv: np.ndarray) -> np.ndarray:
        return np.zeros_like(inp.benefit)

    def outgo(self, inp: ReserveInputs) -> np.ndarray:
        return np.zeros_like(inp.benefit)


# ---------------------------------------------------------------------------
# Method registry (extensible; per-policy resolvable)
# ---------------------------------------------------------------------------

RESERVE_METHOD_REGISTRY: Dict[ValuationMethod, ReserveMethod] = {
    ValuationMethod.NONE: NoReserve(),
    ValuationMethod.NET_LEVEL_PREMIUM: PreliminaryTermReserve(ValuationMethod.NET_LEVEL_PREMIUM, 0),
    ValuationMethod.ONE_YEAR_PRELIM_TERM: PreliminaryTermReserve(ValuationMethod.ONE_YEAR_PRELIM_TERM, 12),
    ValuationMethod.TWO_YEAR_PRELIM_TERM: PreliminaryTermReserve(ValuationMethod.TWO_YEAR_PRELIM_TERM, 24),
    ValuationMethod.GROSS_PREMIUM: GrossPremiumReserve(),
}


def register_reserve_method(method: ValuationMethod, reserve_method: ReserveMethod) -> None:
    """Register (or replace) how a valuation method's reserve is calculated."""
    RESERVE_METHOD_REGISTRY[ValuationMethod(method)] = reserve_method


def get_reserve_method(method: MethodLike) -> ReserveMethod:
    """The registered calculation of a valuation method's reserve."""
    method = ValuationMethod(method)
    if method not in RESERVE_METHOD_REGISTRY:
        raise KeyError(f"No reserve method registered for {method!r}.")
    return RESERVE_METHOD_REGISTRY[method]


# ---------------------------------------------------------------------------
# Putting it together: total / ALR / DLR / cash-flow items
# ---------------------------------------------------------------------------


def compute_reserves(
    inp: ReserveInputs,
    methods: Union[MethodLike, Sequence[MethodLike]],
) -> ReserveResult:
    """Held ALR/DLR/total balances and the reserve cash-flow items.

    `methods` is one valuation method applied to every model point, **or** a
    per-policy sequence (length `P`) so different vintages value on different
    methods in the same run. The DLR is the reserve on claims already incurred; the ALR
    is the PV of outgo on claims still to be incurred less the PV of future valuation
    premiums, per active life, times the active lives (`inp.held`'s, when given).
    """
    P, N = inp.benefit.shape

    # Resolve a reserve method per model point (a single method applies to all rows).
    if isinstance(methods, (str, ValuationMethod)):
        per_policy = [get_reserve_method(methods)] * P
    else:
        seq = list(methods)
        if len(seq) != P:
            raise ValueError(f"methods sequence has length {len(seq)}, expected {P} (one per model point).")
        per_policy = [get_reserve_method(m) for m in seq]

    # The claim reserve does not depend on the method.
    dlr = disabled_life_reserve(inp, inp.held)

    # Build active-life APV and valuation premium row by row from each method's
    # full output (cheap: only a handful of distinct methods ever appear, and each
    # is computed once for all policies).
    premium = np.zeros((P, N))
    active_life_outgo_pv = np.zeros((P, N))
    holds = np.zeros(P, dtype=bool)
    computed: Dict[int, tuple] = {}
    for p, reserve_method in enumerate(per_policy):
        key = id(reserve_method)
        if key not in computed:
            outgo_pv = reserve_method.active_life_outgo_pv(inp)
            computed[key] = (outgo_pv, reserve_method.premium_stream(inp, outgo_pv), reserve_method.holds_reserve)
        outgo_pv, premium_stream, holds[p] = computed[key]
        active_life_outgo_pv[p] = outgo_pv[p]
        premium[p] = premium_stream[p]

    valuation_premium_pv = pv_curve_2d(inp.discount, premium)
    alr_total = active_life_outgo_pv - valuation_premium_pv
    # Outgo and premiums worth the same (the preliminary term) leave no reserve, not a rounding difference.
    alr_total[~holds[:, None] | (np.abs(alr_total) <= 1e-12 * np.abs(active_life_outgo_pv))] = 0.0
    active_life_outgo_pv[~holds] = 0.0
    valuation_premium_pv[~holds] = 0.0
    dlr[~holds] = 0.0

    active = inp.active
    # FORMULA-MAP: Step 6 — ALR[t] = ALR per active life on the valuation basis x the active lives it is held for.
    alr_per_active = np.divide(alr_total, active, out=np.zeros_like(alr_total), where=active > 0.0)
    alr = alr_total
    if inp.held is not None:
        # In a month the valuation has no active life (a policy on claim at the valuation
        # date, before anyone recovers), run and valuation hold the same lives.
        alr = alr_total * np.divide(inp.held.active, active, out=np.ones_like(alr_total), where=active > 0.0)
    total = alr + dlr

    # FORMULA-MAP: Step 8 — investment income[t] = V[t] x month's rate; reserve increase[t] = V[t+1] - V[t], nothing held after the last month.
    return ReserveResult(
        alr=alr,
        dlr=dlr,
        total=total,
        reserve_increase=np.diff(total, axis=1, append=0.0),
        investment_income=total * _monthly_forward_rates(inp.discount, N)[None, :],
        alr_per_active=alr_per_active,
        active_life_outgo_pv=active_life_outgo_pv,
        valuation_premium_pv=valuation_premium_pv,
    )


__all__ = [
    "HeldLives",
    "ReserveInputs",
    "ReserveResult",
    "ReserveMethod",
    "PreliminaryTermReserve",
    "GrossPremiumReserve",
    "NoReserve",
    "RESERVE_METHOD_REGISTRY",
    "register_reserve_method",
    "get_reserve_method",
    "compute_reserves",
    "disabled_life_reserve",
    "future_incurred_benefit_pv",
    "pv_curve_2d",
]
