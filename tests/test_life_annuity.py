"""
What these tests prove: the life and annuity products' benefits, account values
and curtate statutory reserves tie back to their definitions.

  - Exit benefits: a death or lapse in month `t` is paid in row `t + 1`, at that
    month's values; maturities are paid in the month they happen.
  - The account value rolls forward: next month's balance is this month's plus
    premium and interest, less partial withdrawals and the account value paid
    out on deaths, surrenders and maturities.
  - The cash surrender value is the account value less the surrender charge,
    never below the Model #805 minimum nonforfeiture amount.
  - The curtate reserves satisfy the year-by-year recursion
    `(tV + pi)(1 + i) = q DB + p t+1V` for net level premium, preliminary term
    and CRVM; CRVM equals full preliminary term until the 19-pay cap binds, and
    then holds more.
  - CARVM equals the greatest present value over every year a policyholder could
    surrender in, found by brute force.
  - The mean, mid-terminal and interpolated reserves hold the anniversary values
    as their formulas say, and the reserve cash-flow items tie to the balances.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.core import AssumptionType, Basis, ConstantRateProvider, DiscountCurve, RateTable, State, ValuationMethod
from amw.projection import Product, ProjectionEngine
from amw.projection.engine.terms import PolicyValueTerms
from amw.projection.statutory import (
    carvm_reserve,
    curtate_life_reserves,
    deferred_premium,
    held_between_anniversaries,
    immediate_claims_factor,
    insurance_and_annuity,
)

ISSUE_AGES = list(range(0, 121))
YEARS = list(range(1, 122))
CASH_VALUES = RateTable("cv", np.tile(np.minimum(0.02 * np.arange(1, 122), 1.0), (121, 1)),
                        {"issue_age": ISSUE_AGES, "policy_year": YEARS})


class _WholeLife(Product):
    name = "test_whole_life"
    states = (State.ACTIVE, State.LAPSED, State.DEAD)
    benefit_kind = "none"
    policy_terms = PolicyValueTerms(death_benefit="face_amount", surrender_value="cash_value_table",
                                    maturity_benefit="face_amount", cash_values=CASH_VALUES)

    def active_decrements(self):
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE)


class _DeferredAnnuity(Product):
    name = "test_deferred_annuity"
    states = (State.ACTIVE, State.LAPSED, State.DEAD)
    benefit_kind = "none"
    policy_terms = PolicyValueTerms(death_benefit="account_value", surrender_value="account_value",
                                    maturity_benefit="account_value", surrender_charges=(0.07, 0.06, 0.05, 0.04, 0.03),
                                    free_withdrawal=0.10, nonforfeiture_minimum=True)

    def active_decrements(self):
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE)


class _NoChargeAnnuity(_DeferredAnnuity):
    name = "test_no_charge_annuity"
    policy_terms = PolicyValueTerms(death_benefit="account_value", surrender_value="account_value",
                                    maturity_benefit="account_value")


def _flat_basis(q=0.001, w=0.004, rate=0.04, method=ValuationMethod.NONE) -> Basis:
    """Monthly decrement rates `q` and `w` for every policy and month."""
    return Basis(name="flat", kind="statutory",
                 provider=ConstantRateProvider({AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w}),
                 valuation_method=method, discount=DiscountCurve(annual_rate=rate))


def _annuity_points(**overrides) -> pd.DataFrame:
    base = {"model_point_id": ["a"], "product": ["test_deferred_annuity"], "issue_age": [65], "gender": ["Female"],
            "valuation_date": pd.to_datetime(["2026-12-31"]), "duration_months": [0], "count": [3.0],
            "single_premium": [100_000.0], "credited_rate": [0.05], "minimum_credited_rate": [0.01],
            "guarantee_period_years": [5], "maturity_age": [100], "valuation_interest_rate": [0.0475]}
    base.update(overrides)
    return pd.DataFrame(base)


# ---------------------------------------------------------------------------
# Exit benefits and account values (Steps 2b, 2c)
# ---------------------------------------------------------------------------

def test_exit_benefits_are_paid_at_the_end_of_the_month():
    mps = pd.DataFrame({"model_point_id": ["w"], "product": ["test_whole_life"], "issue_age": [45], "count": [2.0],
                        "face_amount": [1000.0], "annual_premium": [24.0], "maturity_age": [47]})
    f = ProjectionEngine(horizon_months=36).project(mps, _flat_basis(), product=_WholeLife()).frame
    A = f["inforce_active"].to_numpy()
    q, w = 0.001, 0.004
    assert f["death_benefit"].iloc[0] == 0.0
    np.testing.assert_allclose(f["death_benefit"].to_numpy()[1:24], A[:23] * q * 1000.0)
    # Cash value per 1 of face: 0.02 a year, straight line from 0 at issue.
    csv = 1000.0 * 0.02 * np.arange(1, 25) / 12
    np.testing.assert_allclose(f["surrender_benefit"].to_numpy()[1:24], A[:23] * w * csv[:23])
    # Maturity at age 47, the start of month 24: the face to every life still in force, then none left.
    survivors = A[23] * (1 - q - w)
    assert f["maturity_benefit"].iloc[24] == pytest.approx(survivors * 1000.0)
    assert f["inforce_active"].iloc[24] == 0.0 and f["maturity_benefit"].drop(index=24).sum() == 0.0
    np.testing.assert_allclose(f["premium"].to_numpy()[:24], A[:24] * 2.0)
    net = f["premium"] - f["death_benefit"] - f["surrender_benefit"] - f["maturity_benefit"] - f["maint_expense"]
    np.testing.assert_allclose(f["net_cash_flow"], net)


def test_account_value_rolls_forward():
    mps = _annuity_points(product=["test_no_charge_annuity"], annual_premium=[1200.0])
    basis = build_basis("best_estimate", assumption_set="annuity")
    basis.valuation_method = ValuationMethod.NONE
    basis.reserve_basis = None
    f = ProjectionEngine(horizon_months=480).project(mps, basis, product=_NoChargeAnnuity()).frame
    assert f["premium"].iloc[0] == pytest.approx(3 * (100_000.0 + 100.0))
    assert f["partial_withdrawal"].iloc[:420].gt(0).all()
    av = f["account_value"].to_numpy()
    released = (f["death_benefit"] + f["surrender_benefit"] + f["maturity_benefit"]).to_numpy()
    rolled = av[:-1] + (f["premium"] + f["interest_credited"] - f["partial_withdrawal"]).to_numpy()[:-1] - released[1:]
    np.testing.assert_allclose(av[1:], rolled, rtol=1e-12, atol=1e-6)
    # Maturity at 100 (month 420) pays the account value of every life left; none remain.
    assert f["maturity_benefit"].iloc[420] > 0 and f["account_value"].iloc[420:].eq(0).all()


def test_cash_value_has_the_charge_and_the_nonforfeiture_floor():
    mps = _annuity_points()
    f = ProjectionEngine(horizon_months=72).project(mps, _flat_basis(q=0.0, w=0.0), product=_DeferredAnnuity()).frame
    av, csv = f["account_value"].to_numpy(), f["cash_surrender_value"].to_numpy()
    np.testing.assert_allclose(csv[1:12], av[1:12] * 0.93)
    np.testing.assert_allclose(csv[12:24], av[12:24] * 0.94)
    np.testing.assert_allclose(csv[60:], av[60:])
    # A 20% charge would take the value below 87.5% of the premium less $50, accumulated at 1%.
    class _Steep(_DeferredAnnuity):
        policy_terms = PolicyValueTerms(death_benefit="account_value", surrender_value="account_value",
                                        maturity_benefit="account_value", surrender_charges=(0.20,),
                                        nonforfeiture_minimum=True)
    steep = ProjectionEngine(horizon_months=13).project(mps, _flat_basis(q=0.0, w=0.0), product=_Steep()).frame
    nf = 3 * ((0.875 * 100_000.0 - 50.0) * 1.01 ** (np.arange(1, 13) / 12))
    np.testing.assert_allclose(steep["cash_surrender_value"].to_numpy()[1:12], nf[:11])
    np.testing.assert_allclose(steep["cash_surrender_value"].iloc[12], steep["account_value"].iloc[12])


def test_in_force_policies_need_an_account_value():
    mps = _annuity_points(duration_months=[24])
    with pytest.raises(ValueError, match="account_value"):
        ProjectionEngine(horizon_months=12).project(mps, _flat_basis(), product=_DeferredAnnuity())


# ---------------------------------------------------------------------------
# Curtate life reserves (Step 6d)
# ---------------------------------------------------------------------------

def _recursion_error(res, q, i, years):
    """(tV + pi)(1 + i) - (q x 1 + p x t+1V) over the policy years, endowment of 1 at maturity."""
    t = np.arange(years)
    lhs = (res.terminal[:, t] + res.net_premium[:, t]) * (1 + i)
    rhs = q[:, t] + (1 - q[:, t]) * res.terminal[:, t + 1]
    return lhs - rhs


@pytest.mark.parametrize("method", [ValuationMethod.NET_LEVEL_PREMIUM, ValuationMethod.ONE_YEAR_PRELIM_TERM,
                                    ValuationMethod.TWO_YEAR_PRELIM_TERM, ValuationMethod.CRVM])
def test_curtate_reserves_satisfy_the_recursion(method):
    q = np.array([[0.01, 0.02, 0.04, 0.08, 0.16, 0.32]])
    i = 0.05
    res = curtate_life_reserves(method, q, np.array([i]), np.array([6]), np.array([6]), 1.0,
                                q_next_issue_age=np.array([[0.02, 0.04, 0.08, 0.16, 0.32, 1.0]]))
    np.testing.assert_allclose(_recursion_error(res, q, i, 6), 0.0, atol=1e-12)
    assert res.terminal[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert res.terminal[0, 6] == pytest.approx(1.0)       # the endowment at maturity


def test_net_level_premium_by_hand():
    q = np.array([[0.1, 0.2, 0.3]])
    v = 1 / 1.06
    A0 = v * 0.1 + v**2 * 0.9 * 0.2 + v**3 * 0.9 * 0.8 * 0.3 + v**3 * 0.9 * 0.8 * 0.7
    a0 = 1 + v * 0.9 + v**2 * 0.9 * 0.8
    res = curtate_life_reserves(ValuationMethod.NET_LEVEL_PREMIUM, q, np.array([0.06]), np.array([3]),
                                np.array([3]), 1.0)
    assert res.net_premium[0, 0] == pytest.approx(A0 / a0)
    A, a = insurance_and_annuity(q, np.array([v]), np.array([3]), np.array([3]), 1.0)
    assert A[0, 0] == pytest.approx(A0) and a[0, 0] == pytest.approx(a0)


def test_crvm_is_full_preliminary_term_until_the_19_pay_cap_binds():
    q = np.tile(np.linspace(0.002, 0.3, 60), (1, 1))
    q[0, -1] = 1.0
    q_next = np.concatenate([q[:, 1:], [[1.0]]], axis=1)
    args = (q, np.array([0.04]), np.array([60]))
    whole_life = (np.array([60]), 1.0)
    fpt = curtate_life_reserves(ValuationMethod.ONE_YEAR_PRELIM_TERM, *args, *whole_life, q_next)
    crvm = curtate_life_reserves(ValuationMethod.CRVM, *args, *whole_life, q_next)
    np.testing.assert_allclose(crvm.terminal, fpt.terminal, atol=1e-12)
    # 10-pay life: the full preliminary term renewal premium exceeds the 19-pay premium at the next age.
    ten_pay = (np.array([10]), 1.0)
    fpt10 = curtate_life_reserves(ValuationMethod.ONE_YEAR_PRELIM_TERM, *args, *ten_pay, q_next)
    crvm10 = curtate_life_reserves(ValuationMethod.CRVM, *args, *ten_pay, q_next)
    v = 1 / 1.04
    A19, a19 = insurance_and_annuity(q_next, np.array([v]), np.array([59]), np.array([19]), 1.0)
    allowance = A19[0, 0] / a19[0, 0] - v * q[0, 0]
    beta = (crvm10.insurance[0, 0] + allowance) / crvm10.annuity[0, 0]
    assert crvm10.net_premium[0, 1] == pytest.approx(beta)
    assert crvm10.net_premium[0, 0] == pytest.approx(beta - allowance)
    assert (crvm10.terminal[0, 1:10] > fpt10.terminal[0, 1:10]).all()
    np.testing.assert_allclose(_recursion_error(crvm10, q, 0.04, 60), 0.0, atol=1e-12)


def test_reserve_timing_between_anniversaries():
    terminal = np.array([[0.0, 10.0, 25.0]])
    premium = np.array([[12.0, 12.0]])
    completed = np.array([[0, 0, 1, 1, 2]])
    since = np.array([[0, 6, 0, 3, 0]])
    mean = held_between_anniversaries("mean", terminal, premium, completed, since)
    mid = held_between_anniversaries("mid_terminal", terminal, premium, completed, since)
    interp = held_between_anniversaries("interpolated", terminal, premium, completed, since)
    np.testing.assert_allclose(mean, [[11.0, 11.0, 23.5, 23.5, 0.0]])
    # Annual premiums: valued before the anniversary's premium, then the unearned part of it.
    np.testing.assert_allclose(mid, [[5.0, 5.0 + 6.0, 17.5, 17.5 + 9.0, 0.0]])
    np.testing.assert_allclose(interp, [[0.0, 5.0 + 6.0, 10.0, 10.0 * 0.75 + 25.0 * 0.25 + 9.0, 0.0]])
    # Quarterly premiums (3.0 each): the unearned part of the last one paid.
    quarterly = held_between_anniversaries("interpolated", terminal, premium, completed, since, premium_mode=4)
    np.testing.assert_allclose(quarterly, [[0.0, 5.0, 10.0, 10.0 * 0.75 + 25.0 * 0.25, 0.0]])
    since_q = np.array([[1, 2, 4, 5, 0]])
    np.testing.assert_allclose(held_between_anniversaries("mid_terminal", terminal, premium, np.array([[0, 0, 0, 0, 2]]),
                                                          since_q, premium_mode=4),
                               [[5.0 + 2.0, 5.0 + 1.0, 5.0 + 2.0, 5.0 + 1.0, 0.0]])
    with pytest.raises(ValueError, match="timing"):
        held_between_anniversaries("monthly", terminal, premium, completed, since)


def test_deferred_premium_counts_the_net_premiums_still_due():
    premium = np.array([[12.0, 12.0]])
    completed = np.array([[0] * 12 + [1] + [2]])
    since = np.array([list(range(12)) + [0, 0]])
    np.testing.assert_allclose(deferred_premium(premium, completed, since, 1)[0], [12.0] + [0.0] * 11 + [12.0, 0.0])
    np.testing.assert_allclose(deferred_premium(premium, completed, since, 4)[0],
                               [12, 9, 9, 9, 6, 6, 6, 3, 3, 3, 0, 0, 12, 0])
    np.testing.assert_allclose(deferred_premium(premium, completed, since, 12)[0], list(range(12, 0, -1)) + [12, 0])


def test_whole_life_reserve_in_the_projection():
    basis = build_basis("statutory", assumption_set="life")
    assert basis.valuation_method is ValuationMethod.CRVM and basis.reserve_timing == "mean"
    mps = pd.DataFrame({"model_point_id": ["w"], "product": ["test_whole_life"], "issue_age": [45],
                        "gender": ["Male"], "smoker_status": ["nonsmoker"], "face_amount": [100_000.0],
                        "annual_premium": [1500.0], "duration_months": [30], "count": [2.0],
                        "valuation_interest_rate": [0.035], "valuation_date": pd.to_datetime(["2026-12-31"]),
                        "premium_mode": [1]})
    f = ProjectionEngine(horizon_months=60).project(mps, basis, product=_WholeLife()).frame
    from amw.projection.engine.life import _annual_mortality
    q = _annual_mortality(mps, basis, 76)
    q_next = _annual_mortality(mps, basis, 76, older_by=1)
    # Issued mid-2024: VM-20's net premium reserve, CRVM with deaths paid when they happen.
    res = curtate_life_reserves(ValuationMethod.CRVM, q, np.array([0.035]), np.array([76]), np.array([np.inf]),
                                1.0, q_next, death_factor=immediate_claims_factor(np.array([0.035])))
    # Month 0 is 2 years 6 months in: the mean of the third year's initial and terminal reserves, floored at
    # the cash value (2.5 years x 2% of face), which binds this early.
    per_unit = 0.5 * (res.terminal[0, 2] + res.net_premium[0, 2] + res.terminal[0, 3])
    cash = 0.05 * 100_000.0
    assert cash > per_unit * 100_000.0
    assert f["active_life_reserve"].iloc[0] == pytest.approx(cash * 2.0)
    assert (f["active_life_reserve"] >= f["cash_surrender_value"] - 1e-6).all()
    # Before VM-20 (or under the Life PBR Exemption) the same policy holds CRVM, with no floor.
    crvm = ProjectionEngine(horizon_months=60).project(
        mps, dataclasses.replace(basis, life_pbr_exempt=True), product=_WholeLife()).frame
    assert crvm["active_life_reserve"].iloc[0] == pytest.approx(per_unit * 100_000.0 * 2.0)
    # Annual premiums: the year's net premium was paid at the anniversary, none is deferred until the next.
    assert f["deferred_premium_asset"].iloc[0] == 0.0
    assert f["deferred_premium_asset"].iloc[6] == pytest.approx(
        res.net_premium[0, 3] * 100_000.0 * f["inforce_active"].iloc[6])
    # The claim reserve is the exit benefits due that month; the cash-flow items tie to the balance net of the
    # deferred premium asset.
    due = f["death_benefit"] + f["surrender_benefit"] + f["maturity_benefit"]
    np.testing.assert_allclose(f["disabled_life_reserve"], due)
    total = f["total_reserve"].to_numpy()
    np.testing.assert_allclose(total, f["active_life_reserve"] + due + f["deficiency_reserve"])
    net = total - f["deferred_premium_asset"].to_numpy()
    np.testing.assert_allclose(f["reserve_increase"].to_numpy()[:-1], np.diff(net))
    np.testing.assert_allclose(f["investment_income"], net * (1.035 ** (1 / 12) - 1))


# ---------------------------------------------------------------------------
# CARVM (Step 6e)
# ---------------------------------------------------------------------------

def _brute_force_carvm(q, i, av0, g, sc, n, nf0=None, nf_rate=0.0):
    """Greatest present value over surrender at each anniversary, or none (maturity)."""
    v = 1 / (1 + i)
    av = av0 * np.concatenate([[1.0], np.cumprod(1 + g)])
    nf = [nf0]
    for s in range(1, n + 1):
        nf.append((nf[-1] - 50.0) * (1 + nf_rate) if nf0 is not None else None)
    best = -np.inf
    for tau in range(n + 1):
        pv, alive = 0.0, 1.0
        for s in range(tau):
            pv += alive * q[s] * v ** (s + 1) * av[s + 1]
            alive *= 1 - q[s]
        if tau < n:
            value = av[tau] * (1 - sc[tau])
            if nf0 is not None:
                value = max(value, nf[tau])
        else:
            value = av[n]
        best = max(best, pv + alive * v ** tau * value)
    return best


@pytest.mark.parametrize("start", [0, 2, 6])
def test_carvm_is_the_greatest_present_value(start):
    n = 12
    q = np.linspace(0.01, 0.05, n)
    g = np.where(np.arange(n) < 5, 0.05, 0.01)
    sc = np.concatenate([[0.07, 0.06, 0.05, 0.04, 0.03], np.zeros(n - 5)])
    got = carvm_reserve(q[None, :], np.array([0.0475]), start, np.array([1000.0]), g[None, :], sc[None, :],
                        np.array([n]), nonforfeiture=np.array([900.0]), nonforfeiture_rate=np.array([0.01]))
    expected = _brute_force_carvm(q[start:], 0.0475, 1000.0, g[start:], sc[start:], n - start,
                                  nf0=900.0, nf_rate=0.01)
    assert got[0] == pytest.approx(expected, rel=1e-12)


def test_annuity_reserve_in_the_projection():
    basis = build_basis("statutory", assumption_set="annuity")
    assert basis.valuation_method is ValuationMethod.CARVM
    f = ProjectionEngine(horizon_months=120).project(_annuity_points(), basis, product=_DeferredAnnuity()).frame
    av, alr = f["account_value"].to_numpy(), f["active_life_reserve"].to_numpy()
    assert alr[0] == 0.0 and av[0] == 0.0                         # before the single premium arrives
    assert (alr[1:60] > f["cash_surrender_value"].to_numpy()[1:60]).all()
    # After the guarantee the minimum rate (1%) is below the valuation rate: surrender at once is best.
    np.testing.assert_allclose(alr[72:], av[72:], rtol=1e-12)
