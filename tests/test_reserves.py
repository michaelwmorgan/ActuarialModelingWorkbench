"""
What these tests prove: the reserve balances the engine holds are right — ALR
(net-level / preliminary-term family), DLR (claim reserve), and best-estimate
gross-premium valuation, all carried through the projection timeline.

The headline test (`test_reserves_reconcile_to_independent_brute_force`) ties
the engine's reserve columns to a *deliberately independent* reference — a
brute-force calculation that discounts every claim cohort's every payment
separately for every valuation month, written nothing like the production
shortcuts — and requires agreement to the penny. The defining properties of
full preliminary term (terminal reserve exactly zero at the end of the
preliminary term) and the month-to-month reserve roll-forward identity are
checked separately, so the net-premium solve is pinned without re-deriving it.
The illustrative claim costs are what the statutory claim tables come to, for each
elimination and benefit period; a lump sum does not use them.
A reserve method added the way `docs/methods.md` describes (subclass
`ReserveMethod`, then `register_reserve_method`) is the one `compute_reserves`
uses.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.core import (
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    ReserveItem,
    ValuationMethod,
)
from amw.assumptions import BaseTableLibrary, build_basis
from amw.projection import ProjectionEngine, compute_reserves, get_product
from amw.projection.claim_curves import ClaimCurves, build_claim_curves
from amw.projection.reserves import (
    RESERVE_METHOD_REGISTRY,
    ReserveInputs,
    ReserveMethod,
    disabled_life_reserve,
    future_incurred_benefit_pv,
    get_reserve_method,
    pv_curve_2d,
    register_reserve_method,
)

PENNY = 1e-6


@pytest.fixture(scope="module")
def lib():
    return BaseTableLibrary()


# ---------------------------------------------------------------------------
# Independent reference (NOT the engine / production reserve code path)
# ---------------------------------------------------------------------------

def ref_streams(mp, q, w, i, cont, n):
    """Reconstruct cohort-resolved payments and premium/annuity streams from scratch."""
    count = float(mp.get("count", 1.0))
    ep = int(mp["elimination_period_months"])
    bp = mp.get("benefit_period_months", np.inf)
    bp = np.inf if (bp is None or (isinstance(bp, float) and np.isnan(bp))) else bp
    ben = float(mp["benefit_monthly"])
    ann = float(mp.get("annual_premium", 0.0))
    pp = mp.get("premium_paying_years", np.inf)
    pp = np.inf if pp is None else float(pp)
    infl = float(mp.get("inflation_rider", 0.0))
    dur0 = int(mp.get("duration_months", 0))

    active, inc, a = [], [], count
    for _ in range(n):
        active.append(a)
        inc.append(a * i)
        a *= (1.0 - q - w - i)

    pay = np.zeros((n, n))                         # pay[s, u]: cohort incurred s, paid at u
    for s in range(n):
        for d in range(n - s):
            u = s + d
            surv = cont[d] if d < len(cont) else 0.0
            if ep <= d < ep + bp:
                inflf = (1.0 + infl) ** ((dur0 + u) // 12)
                pay[s, u] = inc[s] * surv * ben * inflf
    benefit = pay.sum(axis=0)
    payable = [((dur0 + t) // 12) < pp for t in range(n)]
    premium = np.array([active[t] * (ann / 12.0) * payable[t] for t in range(n)])
    ua = np.array([active[t] * payable[t] / 12.0 for t in range(n)])
    return dict(active=np.array(active), inc=np.array(inc), pay=pay,
                benefit=benefit, premium=premium, ua=ua)


def ref_total(streams, rate, n, method, K, dlr=None, expense=None):
    """Prospective total reserve via explicit discounted sums.

    Net premiums are solved against the *active-life* benefit cost `PV[benefit] - DLR`
    (cost of incidence), matching how the production reserve code defines it.
    """
    v = np.array([(1.0 + rate) ** (-t / 12.0) for t in range(n)])
    benefit, ua, premium = streams["benefit"], streams["ua"], streams["premium"]

    if method == "gpv":
        exp = np.zeros(n) if expense is None else np.asarray(expense)
        outgo = benefit + exp
        prem = premium
    else:
        dlr = np.zeros(n) if dlr is None else np.asarray(dlr)

        def PV(arr, frm):
            return sum(arr[u] * v[u] for u in range(frm, n)) / v[frm]

        def PV_active(frm):                              # PV_frm[future-incidence benefits]
            return PV(benefit, frm) - dlr[frm]

        if K <= 0:
            pi = PV_active(0) / PV(ua, 0)
            prem = pi * ua
        else:
            beta = PV_active(K) / PV(ua, K)
            pv0_b = PV_active(0)
            pv0_ua_geK = sum(ua[u] * v[u] for u in range(K, n))
            pv0_ua_ltK = sum(ua[u] * v[u] for u in range(0, K))
            alpha = (pv0_b - beta * pv0_ua_geK) / pv0_ua_ltK
            prem = np.array([(alpha if t < K else beta) * ua[t] for t in range(n)])
        outgo = benefit
    total = np.array([sum((outgo[u] - prem[u]) * v[u] for u in range(t, n)) / v[t]
                      for t in range(n)])
    return total, np.asarray(prem)


def ref_dlr(streams, rate, n):
    """Claim reserve via explicit double loop over already-incurred open cohorts."""
    v = np.array([(1.0 + rate) ** (-t / 12.0) for t in range(n)])
    pay = streams["pay"]
    dlr = np.zeros(n)
    for t in range(n):
        acc = 0.0
        for s in range(t):                          # s < t  (already incurred)
            for u in range(t, n):                   # u >= t (still paying)
                acc += pay[s, u] * v[u]
        dlr[t] = acc / v[t]
    return dlr


def make_basis(q, w, i, cont, method, rate):
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i},
        continuance=cont,
    )
    return Basis(name="t", kind=BasisKind.STATUTORY, provider=prov,
                 valuation_method=method, discount=DiscountCurve(annual_rate=rate))


# ---------------------------------------------------------------------------
# The penny-exact reconciliation — the reserves' headline trust test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method,K", [
    (ValuationMethod.NET_LEVEL_PREMIUM, 0),
    (ValuationMethod.ONE_YEAR_PRELIM_TERM, 12),
    (ValuationMethod.TWO_YEAR_PRELIM_TERM, 24),
])
def test_reserves_reconcile_to_independent_brute_force(method, K):
    q, w, i = 0.0015, 0.0025, 0.004
    cont = 0.96 ** np.arange(50)
    rate = 0.035
    mp = {
        "model_point_id": "r", "product": "ltc", "issue_age": 65, "gender": "Male",
        "count": 1000.0, "annual_premium": 1800.0, "benefit_monthly": 4000.0,
        "benefit_period_months": 36, "elimination_period_months": 3,
    }
    n = 72
    res = ProjectionEngine(horizon_months=n).project(pd.DataFrame([mp]), make_basis(q, w, i, cont, method, rate))
    f = res.frame.sort_values("month").reset_index(drop=True)

    streams = ref_streams(mp, q, w, i, cont, n)
    dlr_ref = ref_dlr(streams, rate, n)
    total_ref, _ = ref_total(streams, rate, n, "net", K, dlr=dlr_ref)
    alr_ref = total_ref - dlr_ref

    assert np.allclose(f[ReserveItem.TOTAL.value], total_ref, atol=PENNY)
    assert np.allclose(f[ReserveItem.DLR.value], dlr_ref, atol=PENNY)
    assert np.allclose(f[ReserveItem.ALR.value], alr_ref, atol=PENNY)
    # ALR + DLR == total exactly
    assert np.allclose(f[ReserveItem.ALR.value] + f[ReserveItem.DLR.value],
                       f[ReserveItem.TOTAL.value], atol=PENNY)


def test_gross_premium_valuation_reconciles():
    q, w, i = 0.001, 0.002, 0.003
    cont = 0.95 ** np.arange(40)
    rate = 0.05
    mp = {
        "model_point_id": "g", "product": "ltc", "issue_age": 60,
        "count": 500.0, "annual_premium": 3000.0, "benefit_monthly": 5000.0,
        "benefit_period_months": 24, "elimination_period_months": 6,
    }
    n = 60
    res = ProjectionEngine(horizon_months=n).project(
        pd.DataFrame([mp]), make_basis(q, w, i, cont, ValuationMethod.GROSS_PREMIUM, rate))
    f = res.frame.sort_values("month").reset_index(drop=True)

    streams = ref_streams(mp, q, w, i, cont, n)
    total_ref, _ = ref_total(streams, rate, n, "gpv", 0, expense=np.zeros(n))
    assert np.allclose(f[ReserveItem.TOTAL.value], total_ref, atol=PENNY)
    # GPV active reserve is negative at issue (premiums exceed early benefits)
    assert f[ReserveItem.TOTAL.value].iloc[0] < 0.0


# ---------------------------------------------------------------------------
# Defining properties of the net-premium / preliminary-term family
# ---------------------------------------------------------------------------

def test_net_premium_reserve_is_zero_at_issue():
    q, w, i = 0.001, 0.002, 0.003
    cont = 0.95 ** np.arange(40)
    mp = {"model_point_id": "z", "product": "ltc", "issue_age": 60, "count": 100.0,
          "annual_premium": 1200.0, "benefit_monthly": 3000.0,
          "benefit_period_months": 24, "elimination_period_months": 3}
    res = ProjectionEngine(horizon_months=60).project(
        pd.DataFrame([mp]), make_basis(q, w, i, cont, ValuationMethod.NET_LEVEL_PREMIUM, 0.035))
    f = res.frame.sort_values("month").reset_index(drop=True)
    assert f[ReserveItem.TOTAL.value].iloc[0] == pytest.approx(0.0, abs=1e-4)


def test_full_preliminary_term_zeroes_terminal_reserve_at_one_year(lib):
    """The defining FPT property on a realistic (rising-incidence) basis: the
    active-life reserve at the end of the preliminary term (month 12) is exactly
    zero, while net-level holds a positive reserve there — and FPT trails net-level
    through the early durations (it defers reserve accumulation), then converges."""
    stat = build_basis("statutory", library=lib)
    nlp_b = replace(stat, valuation_method=ValuationMethod.NET_LEVEL_PREMIUM)
    fpt_b = replace(stat, valuation_method=ValuationMethod.ONE_YEAR_PRELIM_TERM)
    mp = {"model_point_id": "fpt", "product": "ltc", "issue_age": 55, "gender": "Female",
          "count": 100.0, "annual_premium": 2400.0, "benefit_monthly": 4500.0,
          "benefit_period_months": 36, "elimination_period_months": 3}
    n = 480
    a_nlp = ProjectionEngine(horizon_months=n).project(pd.DataFrame([mp]), nlp_b) \
        .frame.sort_values("month").reset_index(drop=True)[ReserveItem.ALR.value].to_numpy()
    a_fpt = ProjectionEngine(horizon_months=n).project(pd.DataFrame([mp]), fpt_b) \
        .frame.sort_values("month").reset_index(drop=True)[ReserveItem.ALR.value].to_numpy()

    assert a_fpt[0] == pytest.approx(0.0, abs=1e-3)         # zero at issue (prospective)
    assert a_fpt[12] == pytest.approx(0.0, abs=1e-2)        # terminal reserve at end of prelim term
    assert a_nlp[12] > 1_000.0                              # net-level holds a real reserve at year 1
    assert a_fpt[6] < a_nlp[6]                              # FPT defers reserve build-up in year 1
    assert a_fpt[60] < a_nlp[60]                            # still trailing a few years in
    assert (a_nlp[240] - a_fpt[240]) < (a_nlp[24] - a_fpt[24])  # gap narrows as the prelim term runs off


def test_reserve_recursion_identity():
    """(V[t] + NP[t] - B[t]) * (1 + m) == V[t+1] for the net-premium reserve."""
    q, w, i = 0.002, 0.003, 0.005
    cont = 0.94 ** np.arange(40)
    rate = 0.04
    mp = {"model_point_id": "rec", "product": "ltc", "issue_age": 62, "count": 250.0,
          "annual_premium": 1500.0, "benefit_monthly": 3500.0,
          "benefit_period_months": 30, "elimination_period_months": 2}
    n = 80
    basis = make_basis(q, w, i, cont, ValuationMethod.NET_LEVEL_PREMIUM, rate)
    res = ProjectionEngine(horizon_months=n).project(pd.DataFrame([mp]), basis)
    f = res.frame.sort_values("month").reset_index(drop=True)

    streams = ref_streams(mp, q, w, i, cont, n)
    _, npr = ref_total(streams, rate, n, "net", 0)            # valuation net premium pattern
    V = f[ReserveItem.TOTAL.value].to_numpy()
    B = streams["benefit"]
    m = (1.0 + rate) ** (1.0 / 12.0) - 1.0
    lhs = (V[:-1] + npr[:-1] - B[:-1]) * (1.0 + m)
    assert np.allclose(lhs, V[1:], atol=1e-4)
    # investment income on the held balance is m * V
    assert np.allclose(f[ "investment_income"].to_numpy(), m * V, atol=1e-4)
    # reserve increase is the change in held balance (V[t+1]-V[t], V[N]=0)
    ri = f["reserve_increase"].to_numpy()
    assert np.allclose(ri[:-1], V[1:] - V[:-1], atol=1e-4)
    assert ri[-1] == pytest.approx(-V[-1], abs=1e-4)


def test_alr_is_per_active_balance_times_active_lives():
    """ALR is explicitly reconstructed as per-active reserve x active lives.

    This remains meaningful after the premium-paying period, when the $1 annual
    valuation premium annuity can be zero while active lives remain in force.
    """
    q, w, i = 0.001, 0.002, 0.004
    cont = 0.95 ** np.arange(50)
    rate = 0.035
    mp = {
        "model_point_id": "paidup", "product": "ltc", "issue_age": 60, "count": 100.0,
        "annual_premium": 2000.0, "premium_paying_years": 1,
        "benefit_monthly": 4000.0, "benefit_period_months": 36,
        "elimination_period_months": 3,
    }
    n = 60
    streams = ref_streams(mp, q, w, i, cont, n)
    active = streams["active"][None, :]
    ua = streams["ua"][None, :]
    inp = ReserveInputs(
        benefit=streams["benefit"][None, :],
        unit_annuity=ua,
        gross_premium=streams["premium"][None, :],
        expense=np.zeros((1, n)),
        discount=DiscountCurve(annual_rate=rate),
        active=active,
        inc=streams["inc"][None, :],
        claim_curves=ClaimCurves.single(cont, 1, n),
        elimination=np.array([mp["elimination_period_months"]]),
        benefit_period=np.array([mp["benefit_period_months"]]),
        benefit_monthly=np.array([mp["benefit_monthly"]]),
        infl_factor=np.ones((1, n)),
    )
    rr = compute_reserves(inp, ValuationMethod.NET_LEVEL_PREMIUM)

    assert np.allclose(rr.alr, rr.alr_per_active * active, atol=1e-8)
    assert np.all(np.isfinite(rr.alr_per_active))
    assert active[0, 13] > 0.0
    assert ua[0, 13] == pytest.approx(0.0)
    assert rr.alr_per_active[0, 13] > 0.0


def test_alr_is_direct_future_incurred_pv_less_valuation_premium():
    q, w, i = 0.001, 0.002, 0.004
    cont = 0.95 ** np.arange(50)
    rate = 0.035
    mp = {
        "model_point_id": "split", "product": "ltc", "issue_age": 60, "count": 100.0,
        "annual_premium": 2000.0, "benefit_monthly": 4000.0,
        "benefit_period_months": 36, "elimination_period_months": 3,
    }
    n = 60
    streams = ref_streams(mp, q, w, i, cont, n)
    active = streams["active"][None, :]
    inp = ReserveInputs(
        benefit=streams["benefit"][None, :],
        unit_annuity=streams["ua"][None, :],
        gross_premium=streams["premium"][None, :],
        expense=np.zeros((1, n)),
        discount=DiscountCurve(annual_rate=rate),
        active=active,
        inc=streams["inc"][None, :],
        claim_curves=ClaimCurves.single(cont, 1, n),
        elimination=np.array([mp["elimination_period_months"]]),
        benefit_period=np.array([mp["benefit_period_months"]]),
        benefit_monthly=np.array([mp["benefit_monthly"]]),
        infl_factor=np.ones((1, n)),
    )

    dlr = disabled_life_reserve(inp)
    future_incurred_apv = future_incurred_benefit_pv(inp)
    total_benefit_apv = pv_curve_2d(inp.discount, inp.benefit)
    rr = compute_reserves(inp, ValuationMethod.NET_LEVEL_PREMIUM)

    assert np.allclose(future_incurred_apv + dlr, total_benefit_apv, atol=1e-8)
    assert np.allclose(rr.active_life_outgo_pv, future_incurred_apv, atol=1e-8)
    assert np.allclose(rr.alr, rr.active_life_outgo_pv - rr.valuation_premium_pv, atol=1e-8)
    assert np.allclose(rr.alr, rr.alr_per_active * active, atol=1e-8)
    assert np.allclose(rr.total, rr.alr + rr.dlr, atol=1e-8)


# ---------------------------------------------------------------------------
# Per-policy method selection (multiple methods across vintages, one run)
# ---------------------------------------------------------------------------

def test_per_policy_valuation_method_override(lib):
    """Two vintages, two methods, one run: a per-policy `valuation_method` column
    overrides the basis default row-by-row (the multi-method / multi-vintage ask)."""
    base = {"product": "ltc", "issue_age": 55, "gender": "Female", "count": 100.0,
            "annual_premium": 2400.0, "benefit_monthly": 4500.0,
            "benefit_period_months": 36, "elimination_period_months": 3}
    mps = pd.DataFrame([
        {**base, "model_point_id": "nlp", "valuation_method": ValuationMethod.NET_LEVEL_PREMIUM.value},
        {**base, "model_point_id": "fpt", "valuation_method": ValuationMethod.ONE_YEAR_PRELIM_TERM.value},
    ])
    # basis default is one-year FPT; the per-policy column overrides the first row to net-level
    basis = build_basis("statutory", library=lib)
    res = ProjectionEngine(horizon_months=480).project(mps, basis)

    a = res.frame[res.frame.model_point_id == "nlp"].sort_values("month")[ReserveItem.ALR.value].to_numpy()
    b = res.frame[res.frame.model_point_id == "fpt"].sort_values("month")[ReserveItem.ALR.value].to_numpy()
    assert b[12] == pytest.approx(0.0, abs=1e-2)            # FPT row zeroes at end of prelim term
    assert a[12] > 1_000.0                                  # net-level row does not
    assert a[6] > b[6]                                      # net-level holds more in year 1
    assert not np.allclose(a, b)                            # genuinely different methods


# ---------------------------------------------------------------------------
# A basis with no reserve method has no reserve columns
# ---------------------------------------------------------------------------

def test_none_method_adds_no_reserve_columns():
    q, w, i = 0.001, 0.002, 0.003
    cont = 0.95 ** np.arange(20)
    mp = {"model_point_id": "n", "product": "ltc", "issue_age": 60, "count": 100.0,
          "benefit_monthly": 3000.0, "elimination_period_months": 0}
    res = ProjectionEngine(horizon_months=24).project(
        pd.DataFrame([mp]), make_basis(q, w, i, cont, ValuationMethod.NONE, 0.0))
    for c in (ReserveItem.ALR.value, ReserveItem.DLR.value, ReserveItem.TOTAL.value):
        assert c not in res.frame.columns


def test_compute_reserves_none_is_all_zero():
    P, N = 2, 12
    inp = ReserveInputs(
        benefit=np.ones((P, N)), unit_annuity=np.ones((P, N)),
        gross_premium=np.ones((P, N)), expense=np.zeros((P, N)),
        discount=DiscountCurve(annual_rate=0.03), active=np.ones((P, N)), continuance_benefit=False,
    )
    rr = compute_reserves(inp, ValuationMethod.NONE)
    assert np.allclose(rr.total, 0.0)
    assert np.allclose(rr.alr, 0.0)
    assert np.allclose(rr.dlr, 0.0)


def test_a_registered_reserve_method_is_the_one_compute_reserves_uses(monkeypatch):
    """The EXTENDING recipe: subclass `ReserveMethod`, register it, and
    `compute_reserves` uses it with no other wiring."""

    class BenefitOnlyReserve(ReserveMethod):
        """Holds the PV of future benefit outgo, with no valuation premium."""

        method = ValuationMethod.GROSS_PREMIUM

        def outgo(self, inp):
            return inp.benefit

        def premium_stream(self, inp, active_life_outgo_pv):
            return np.zeros_like(inp.benefit)

    # snapshot the registry entry so it is restored after the test
    monkeypatch.setitem(RESERVE_METHOD_REGISTRY, ValuationMethod.GROSS_PREMIUM,
                        RESERVE_METHOD_REGISTRY[ValuationMethod.GROSS_PREMIUM])
    custom = BenefitOnlyReserve()
    register_reserve_method(ValuationMethod.GROSS_PREMIUM, custom)
    assert get_reserve_method("gross_premium_valuation") is custom

    P, N = 2, 12
    inp = ReserveInputs(
        benefit=np.ones((P, N)), unit_annuity=np.ones((P, N)),
        gross_premium=np.ones((P, N)), expense=np.zeros((P, N)),
        discount=DiscountCurve(annual_rate=0.03), active=np.ones((P, N)), continuance_benefit=False,
    )
    rr = compute_reserves(inp, ValuationMethod.GROSS_PREMIUM)
    assert rr.total == pytest.approx(pv_curve_2d(inp.discount, inp.benefit))


# ---------------------------------------------------------------------------
# CI (lump sum): no open claims -> zero DLR
# ---------------------------------------------------------------------------

def test_claim_cost_reserve_is_hybrid_with_future_dlr(lib):
    """The tabular claim-cost statutory reserve is a **hybrid**: a claim-cost ALR plus
    a first-principles DLR on claims incurred during the projection. So at future
    valuation dates it carries a genuine (non-zero) disabled-life reserve that matches
    the first-principles DLR exactly, while the ALR (and hence the total) differ."""
    mps = pd.DataFrame([{
        "model_point_id": "p", "product": "ltc", "issue_age": 65, "gender": "Male",
        "count": 1000.0, "annual_premium": 2400.0, "benefit_monthly": 4000.0,
        "benefit_period_months": 36, "elimination_period_months": 3,
    }])
    # Both run statutory; one forces first-principles, the other the (default) claim cost.
    cont = build_basis("statutory", library=lib, claim_cost_reserve=False)
    cc = build_basis("statutory", library=lib, claim_cost_reserve=True)
    assert cc.claim_cost_reserve and not cont.claim_cost_reserve

    eng = ProjectionEngine(horizon_months=240)
    f_cont = eng.project(mps, cont).frame.sort_values("month").reset_index(drop=True)
    f_cc = eng.project(mps, cc).frame.sort_values("month").reset_index(drop=True)

    # A real DLR builds on claims incurred after model start (zero at t0, positive later).
    dlr_cc = f_cc[ReserveItem.DLR.value].to_numpy()
    assert dlr_cc[0] == pytest.approx(0.0, abs=PENNY)
    assert dlr_cc.max() > 0.0
    # The hybrid keeps the first-principles DLR exactly.
    assert np.allclose(dlr_cc, f_cont[ReserveItem.DLR.value].to_numpy(), atol=PENNY)
    # total == ALR + DLR.
    assert np.allclose(f_cc[ReserveItem.TOTAL.value].to_numpy(),
                       (f_cc[ReserveItem.ALR.value] + f_cc[ReserveItem.DLR.value]).to_numpy(), atol=PENNY)
    # The projected cash flows are independent of the reserve method.
    assert np.allclose(f_cc["net_cash_flow"].to_numpy(),
                       f_cont["net_cash_flow"].to_numpy(), atol=1e-4)
    # It is a genuinely different reserve basis (the claim-cost ALR differs).
    assert not np.allclose(f_cc[ReserveItem.TOTAL.value].to_numpy(),
                           f_cont[ReserveItem.TOTAL.value].to_numpy(), atol=1.0)


def test_statutory_defaults_to_claim_cost_best_estimate_first_principles(lib):
    """build_basis defaults: statutory holds the claim-cost reserve; best-estimate
    (main cash flows and any GPV reserve) stays first-principles."""
    stat = build_basis("statutory", library=lib)
    be = build_basis("best_estimate", library=lib)                       # locked statutory reserve
    be_gpv = build_basis("best_estimate", library=lib, locked_statutory_reserves=False)

    assert stat.claim_cost_reserve is True                              # statutory -> claim cost
    assert be.claim_cost_reserve is False                               # the best estimate itself: from incidence
    assert be.reserve_basis is not None and be.reserve_basis.claim_cost_reserve is True
    assert be_gpv.claim_cost_reserve is False                           # GPV -> first principles
    # Best-estimate never holds a claim-cost reserve, even if asked.
    forced = build_basis("best_estimate", library=lib, claim_cost_reserve=True)
    assert forced.claim_cost_reserve is False


@pytest.mark.parametrize("gender,elimination,benefit", [("Male", 3, 36), ("Female", 6, 60), ("Female", 3, np.nan), ("Male", 1, 24)])
def test_claim_costs_are_what_the_statutory_claim_tables_come_to(lib, gender, elimination, benefit):
    """The illustrative table of claim costs is the month's new claims times the months of benefit each is paid, on the
    statutory incidence and claim tables, for the policy's own elimination and benefit period."""
    ages = np.array([45.0, 63.0, 78.0, 95.0])
    points = pd.DataFrame([{"gender": gender, "elimination_period_months": elimination, "benefit_period_months": benefit}])
    provider = build_basis("statutory", library=lib).provider
    cost = provider.claim_cost_grid(points, {"attained_age": ages[None, :]})[0]

    new_claims = 1.0 - (1.0 - lib.table("statutory", "incidence").lookup(attained_age=ages, gender=gender)) ** (1.0 / 12.0)
    curves = build_claim_curves(provider.claim_tables(), points, ages[None, :], 600, {})
    still_open = curves.continuance[curves.cell[0], curves.band[0]]                                      # (ages x claim months)
    paid = still_open[:, elimination:elimination + (int(benefit) if np.isfinite(benefit) else 600)].sum(axis=1)
    assert np.allclose(cost, new_claims * paid, rtol=1e-12)


def test_a_claim_cost_takes_the_nearest_benefit_design(lib):
    """An elimination or benefit period the table does not have takes the nearest one, and no limit the longest."""
    provider = build_basis("statutory", library=lib).provider

    def cost(elimination, benefit):
        points = pd.DataFrame([{"gender": "Male", "elimination_period_months": elimination, "benefit_period_months": benefit}])
        return float(provider.claim_cost_grid(points, {"attained_age": np.array([[70.0]])})[0, 0])
    assert cost(4, 40) == cost(3, 36) < cost(3, 48) < cost(1, 48)
    assert cost(3, np.nan) == cost(3, 9999) > cost(3, 120)


@pytest.mark.parametrize("elimination,benefit", [(3, 36), (6, 60), (3, np.nan)])
def test_a_claim_cost_reserve_is_near_the_one_built_up_from_the_same_tables(lib, elimination, benefit):
    """Claim costs neither discount a claim's payments nor let the benefit grow while they last, which about cancel at 3%
    growth: the reserve is within 4% of the one built up from incidence and the claim tables."""
    points = pd.DataFrame([{**_INFORCE_MP, "duration_months": 120, "elimination_period_months": elimination, "benefit_period_months": benefit,
                            "inflation_rider": 0.03}])
    bases = [build_basis("statutory", library=lib, claim_cost_reserve=c) for c in (True, False)]
    table, built_up = (_alr_per_active(ProjectionEngine(horizon_months=12).project(points, basis).frame)[0] for basis in bases)
    assert table == pytest.approx(built_up, rel=0.04)


def test_critical_illness_is_valued_from_incidence_on_the_default_statutory_basis(lib):
    """Claim costs are per $1 of monthly benefit, so a lump sum has no use for them: its reserve is built up from incidence
    whether or not the set has a table of them."""
    points = pd.DataFrame([{"model_point_id": "ci", "product": "ci", "issue_age": 45, "gender": "Male", "count": 1.0,
                            "benefit_lump_sum": 50_000.0, "annual_premium": 400.0}])
    bases = [build_basis("statutory", library=lib, claim_cost_reserve=c) for c in (None, False)]
    held, built_up = (ProjectionEngine(horizon_months=240).project(points, basis).frame[ReserveItem.ALR.value].to_numpy() for basis in bases)
    assert np.array_equal(held, built_up) and held[120] > 1_000.0


def test_lump_sum_product_has_zero_dlr():
    q, w, i = 0.0, 0.0, 0.01
    basis = Basis(
        name="ci", kind=BasisKind.STATUTORY,
        provider=ConstantRateProvider(
            rates={AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i},
            continuance=np.ones(5)),
        valuation_method=ValuationMethod.NET_LEVEL_PREMIUM, discount=DiscountCurve(annual_rate=0.03),
    )
    mp = {"model_point_id": "ci", "product": "ci", "issue_age": 50, "count": 1000.0,
          "benefit_lump_sum": 50000.0, "annual_premium": 200.0}
    res = ProjectionEngine(horizon_months=24).project(pd.DataFrame([mp]), basis, product=get_product("ci"))
    f = res.frame.sort_values("month").reset_index(drop=True)
    assert np.allclose(f[ReserveItem.DLR.value], 0.0, atol=PENNY)
    assert np.allclose(f[ReserveItem.ALR.value], f[ReserveItem.TOTAL.value], atol=PENNY)


# ---------------------------------------------------------------------------
# In-force policies: the net premium is fixed at issue, not at the valuation date
# ---------------------------------------------------------------------------

def _no_recovery(basis):
    """Switch claim -> active recovery off. With recovery on, a projection *from
    issue* also carries lives that claimed before the valuation date and later
    recover into the active pool; an in-force policy (active today) carries none,
    so the two are only comparable life for life without recovery."""
    return replace(basis, overlays={**basis.overlays, AssumptionType.RECOVERY: 0.0})


_INFORCE_MP = {"model_point_id": "inf", "product": "ltc", "issue_age": 55, "gender": "Female",
               "count": 100.0, "annual_premium": 2400.0, "benefit_monthly": 4500.0,
               "benefit_period_months": 36, "elimination_period_months": 3}


def _alr_per_active(frame):
    f = frame.sort_values("month").reset_index(drop=True)
    return (f[ReserveItem.ALR.value] / f["inforce_active"]).to_numpy()


@pytest.mark.parametrize("method,months_in_force", [
    (ValuationMethod.NET_LEVEL_PREMIUM, 120),
    (ValuationMethod.ONE_YEAR_PRELIM_TERM, 120),
    (ValuationMethod.ONE_YEAR_PRELIM_TERM, 6),       # valued part-way through the preliminary term
    (ValuationMethod.TWO_YEAR_PRELIM_TERM, 18),
])
def test_in_force_reserve_equals_the_policy_valued_from_issue(lib, method, months_in_force):
    """The defining property: a policy valued in force at duration D holds, per
    active life, exactly the reserve it would hold had it been projected from
    issue and read D months later — same net premium, same preliminary term.
    Rates rise with attained age here, so a premium re-solved at the valuation
    date would differ (and the in-force reserve would open at zero)."""
    basis = _no_recovery(replace(build_basis("statutory", library=lib), valuation_method=method))
    D, n = months_in_force, 240
    from_issue = ProjectionEngine(horizon_months=D + n).project(pd.DataFrame([_INFORCE_MP]), basis).frame
    in_force = ProjectionEngine(horizon_months=n).project(
        pd.DataFrame([{**_INFORCE_MP, "duration_months": D}]), basis).frame

    expected = _alr_per_active(from_issue)[D:D + n]
    got = _alr_per_active(in_force)
    assert np.allclose(got, expected, rtol=1e-9, atol=1e-6)
    if months_in_force >= 24:
        assert got[0] > 5_000.0                       # a real reserve on the valuation date, not zero

    # The same in a batch with a policy in force much longer: its longer span from
    # issue does not stretch this policy's.
    longer = {**_INFORCE_MP, "model_point_id": "longer", "duration_months": D + 150}
    batch = ProjectionEngine(horizon_months=n).project(
        pd.DataFrame([{**_INFORCE_MP, "duration_months": D}, longer]), basis).frame
    assert np.allclose(_alr_per_active(batch[batch.model_point_id == "inf"]), expected, rtol=1e-9, atol=1e-6)


def test_in_force_valuation_by_dates_matches_duration_months(lib):
    """Giving issue and valuation dates (ten years apart) values the policy the same
    way as `duration_months = 120`: the from-issue projection starts at the issue date."""
    basis = _no_recovery(build_basis("statutory", library=lib))
    by_months = ProjectionEngine(horizon_months=120).project(
        pd.DataFrame([{**_INFORCE_MP, "duration_months": 120}]), basis).frame
    by_dates = ProjectionEngine(horizon_months=120).project(
        pd.DataFrame([{**_INFORCE_MP, "issue_date": "2014-01-01", "valuation_date": "2024-01-01"}]),
        basis).frame
    assert np.allclose(_alr_per_active(by_dates), _alr_per_active(by_months), rtol=1e-9)
    assert _alr_per_active(by_dates)[0] > 1_000.0             # built up since issue, not zero


def test_new_business_is_unaffected_by_in_force_neighbours(lib):
    """Projecting new business alongside in-force policies leaves the new-business
    reserves exactly as they are when projected alone."""
    basis = build_basis("statutory", library=lib)
    new = {**_INFORCE_MP, "model_point_id": "new"}
    old = {**_INFORCE_MP, "model_point_id": "old", "duration_months": 84}
    together = ProjectionEngine(horizon_months=120).project(pd.DataFrame([new, old]), basis).frame
    alone = ProjectionEngine(horizon_months=120).project(pd.DataFrame([new]), basis).frame
    t = together[together.model_point_id == "new"].sort_values("month")
    a = alone.sort_values("month")
    assert np.allclose(t[ReserveItem.TOTAL.value].to_numpy(), a[ReserveItem.TOTAL.value].to_numpy(), atol=PENNY)
    assert t[ReserveItem.TOTAL.value].iloc[0] == pytest.approx(0.0, abs=1e-3)   # new: zero at issue
    o = together[together.model_point_id == "old"].sort_values("month")
    assert o[ReserveItem.ALR.value].iloc[0] > 0.0                                # in force: not zero


_BLOCK = [  # in force for different lengths, finite and lifetime benefit periods, plus new business
    {**_INFORCE_MP, "model_point_id": "a", "duration_months": 200},
    {**_INFORCE_MP, "model_point_id": "b", "duration_months": 6, "issue_age": 62, "gender": "Male"},
    {**_INFORCE_MP, "model_point_id": "c", "duration_months": 150, "issue_age": 45,
     "benefit_period_months": np.nan},
    {**_INFORCE_MP, "model_point_id": "d", "duration_months": 30, "benefit_period_months": 60},
    {**_INFORCE_MP, "model_point_id": "e"},
]
_RESERVES = [ReserveItem.ALR.value, ReserveItem.DLR.value, ReserveItem.TOTAL.value]


@pytest.mark.parametrize("claim_cost,recovery", [(True, True), (False, True), (False, False)],
                         ids=["claim-cost", "first-principles", "no-recovery"])
def test_in_force_reserves_do_not_depend_on_the_batch(lib, claim_cost, recovery):
    """Each in-force policy's net premium is solved over its own span, issue to the
    end of the projection, whichever policies share its batch: the block projected
    in one batch and one policy at a time holds the same reserves. With recovery on
    this includes the recovery walk's average months used, which weights the
    disabled-age bands by the claims within that span."""
    basis = build_basis("statutory", library=lib, claim_cost_reserve=claim_cost)
    basis = basis if recovery else _no_recovery(basis)
    block = pd.DataFrame(_BLOCK)
    together = ProjectionEngine(horizon_months=60).project(block, basis).frame
    alone = ProjectionEngine(horizon_months=60, chunk_size=1).project(block, basis).frame
    for column in _RESERVES:
        np.testing.assert_allclose(together[column], alone[column], rtol=1e-12, atol=1e-6)
    opening = together[(together.month == 0) & (together.model_point_id == "a")]
    assert opening[ReserveItem.ALR.value].iloc[0] > 1_000.0      # built up over the years in force


def test_short_spans_cap_the_preliminary_term_and_months_used(lib):
    """A horizon so short that a policy's span from issue is shorter than its
    preliminary term or its benefit window: the preliminary term and the recovery
    walk's average months used stop at the end of the policy's own span, as they
    would projected alone. (Spans of 7 to 11 months cut the one-year preliminary
    term; a span of 36 months, inside the 39-month benefit window, cuts the months
    used, which reach the re-claims' payments from about month 32.)"""
    basis = replace(build_basis("statutory", library=lib, claim_cost_reserve=False),
                    valuation_method=ValuationMethod.ONE_YEAR_PRELIM_TERM)
    block = pd.DataFrame([{**_INFORCE_MP, "model_point_id": str(k), "duration_months": dm}
                          for k, dm in enumerate([2, 5, 30, 1, 100])])
    together = ProjectionEngine(horizon_months=6).project(block, basis).frame
    alone = ProjectionEngine(horizon_months=6, chunk_size=1).project(block, basis).frame
    for column in _RESERVES:
        np.testing.assert_allclose(together[column], alone[column], rtol=1e-12, atol=1e-9)


def test_issue_projection_only_runs_when_a_net_premium_needs_it(lib):
    """The from-issue projection is built only for in-force policies on a
    net-premium method; gross-premium valuation is purely prospective."""
    from amw.core import duration_grid
    from amw.projection.engine.morbidity_streams import _months_to_run_off, _morbidity_streams
    from amw.projection.engine.reserving import _reserve_valuation_inputs

    stat = build_basis("statutory", library=lib)
    product = get_product("ltc")

    def inputs(mp, method):
        mps = pd.DataFrame([mp])
        months = _months_to_run_off(mps, [stat], 24)
        grid = duration_grid(mps, months)
        return _reserve_valuation_inputs(mps, stat, product, grid, months, [method], _morbidity_streams(mps, stat, product, grid, months))

    inforce = {**_INFORCE_MP, "duration_months": 60}
    assert inputs(_INFORCE_MP, ValuationMethod.NET_LEVEL_PREMIUM).issue is None
    assert inputs(inforce, ValuationMethod.GROSS_PREMIUM).issue is None
    issue = inputs(inforce, ValuationMethod.NET_LEVEL_PREMIUM).issue
    whole_life = 12 * (121 - _INFORCE_MP["issue_age"]) + 1    # issue to the maturity age
    assert issue is not None and issue.shape[1] == whole_life
    assert issue.months_valued.tolist() == [whole_life]


def test_compute_reserves_refuses_in_force_net_premium_without_issue_streams():
    q, w, i = 0.001, 0.002, 0.003
    n = 12
    active = 100.0 * (1 - q - w - i) ** np.arange(n)
    inp = ReserveInputs(
        benefit=np.full((1, n), 10.0), unit_annuity=(active / 12.0)[None, :],
        gross_premium=np.zeros((1, n)), expense=np.zeros((1, n)),
        discount=DiscountCurve(annual_rate=0.03), active=active[None, :], continuance_benefit=False,
        months_since_issue=(36 + np.arange(n))[None, :],
    )
    with pytest.raises(ValueError, match="solved at issue"):
        compute_reserves(inp, ValuationMethod.NET_LEVEL_PREMIUM)
    # gross-premium valuation needs no issue streams
    compute_reserves(inp, ValuationMethod.GROSS_PREMIUM)
