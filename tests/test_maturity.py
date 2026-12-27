"""
What these tests prove: on the policy anniversary at which the attained age
reaches the maturity age (one year past the mortality table's last age unless a
policy's `maturity_age` says otherwise), the active lives leave as maturities
and every claim ends. Before then nothing changes; from then on nobody is active
or on claim, nothing is paid, both reserves are nil, and the lives count still
balances (active + claims incurred + deaths + lapses + maturities = the starting
count). A claim open at the valuation date ends there too; its disabled-life
reserve values only the payments before it. The cash flows and both reserves
stop at the same month: the disabled-life reserve plus the PV of claims still to
be incurred equals the PV of every projected benefit, with recovery and the
benefit-pool rules on. With recovery on nobody recovers from the maturity month,
the explain report's checks still pass, and a policy's average months used
counts recoveries only up to its maturity month. A basis with no mortality table
by attained age never matures anyone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.core import (
    PRODUCT_REGISTRY,
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    ValuationMethod,
    coerce_model_points,
    duration_grid,
)
from amw.projection import ProjectionEngine, explain_projection, explain_projection_report
from amw.projection.engine.active import _build_decrement_arrays
from amw.projection.engine.claims import _build_benefit_design
from amw.projection.engine.morbidity_streams import _morbidity_streams
from amw.projection.engine.recovery import _recovery_horizon, _recovery_routes
from amw.projection.engine.reserving import _valuation_inputs
from amw.projection.reserves import disabled_life_reserve, future_incurred_benefit_pv, pv_curve_2d

COUNT = 1000.0
PENNY = 1e-6
LTC = PRODUCT_REGISTRY.get("ltc")


def _policy(issue_age=100, **terms):
    return pd.DataFrame([{
        "model_point_id": "old", "product": "ltc", "issue_age": issue_age, "gender": "Female",
        "count": COUNT, "annual_premium": 3000.0, "benefit_monthly": 4000.0,
        "benefit_period_months": 36, "elimination_period_months": 3, **terms,
    }])


def _open_claim(maturity_age=105):
    """On claim at the valuation date at attained age 103: issued at 95, eight
    years in force, disabled four months ago; matures at 105, at month 24."""
    return _policy(issue_age=95, maturity_age=maturity_age, benefit_period_months=60, duration_months=96,
                   status="claim", claim_duration_months=4).assign(model_point_id="open")


def _no_recovery(kind="statutory"):
    return build_basis(kind).stressed("norec", {AssumptionType.RECOVERY: 0.0})


def test_the_maturity_age_is_one_year_past_the_mortality_table():
    """The shipped mortality tables end at age 120, so policies mature at 121."""
    for kind in ("statutory", "best_estimate"):
        assert build_basis(kind).provider.last_table_age() == 120


def test_active_lives_mature_and_the_lives_count_balances():
    """Issued at 100 (no dates, so attained age is 100 + completed years), the
    policy reaches 121 at month 252: active lives are there in month 251, none from
    month 252, and the lives count balances every month."""
    trace = explain_projection(_policy(), _no_recovery(), horizon_months=300)
    active = trace["inforce_active"].to_numpy()
    matured = trace["decrement_matured"].to_numpy()
    assert active[251] > 0.0 and np.all(active[252:] == 0.0)
    assert np.all(matured[:252] == 0.0) and matured[252] > 0.0
    assert trace["attained_age"].iloc[251] == 120 and trace["attained_age"].iloc[252] == 121

    claims_before = np.concatenate([[0.0], np.cumsum(trace["new_claims"].to_numpy())[:-1]])
    lives = (active + claims_before + trace["decrement_dead"].to_numpy()
             + trace["decrement_lapsed"].to_numpy() + matured)
    assert lives == pytest.approx(np.full(len(trace), COUNT), abs=PENNY)
    # The maturities are the lives surviving month 251.
    leaving = trace.loc[251, ["mortality_monthly_rate", "lapse_monthly_rate", "incidence_monthly_rate"]].sum()
    assert matured[252] == pytest.approx(active[251] * (1.0 - leaving), rel=1e-12)


def test_claims_end_at_the_maturity_age_with_the_active_lives():
    """A contractual maturity age of 105 ends the active lives at month 60 and
    every claim with them: from month 60 nobody is on claim, nothing is paid and
    both reserves are nil. In month 59 the disabled-life reserve is just that
    month's payments, the last on the claims already incurred."""
    frame = ProjectionEngine(horizon_months=120).project(_policy(maturity_age=105), _no_recovery()).frame
    at = frame.set_index("month")
    assert at.loc[59, "inforce_active"] > 0.0 and at.loc[59, "inforce_claim"] > 0.0
    assert at.loc[59, "benefit"] > 0.0
    after = at.loc[60:, ["inforce_active", "inforce_claim", "premium", "benefit", "claim_expense"]]
    assert (after == 0.0).all().all()
    assert at.loc[60:, ["active_life_reserve", "disabled_life_reserve"]].abs().max().max() < PENNY
    assert at.loc[59, "disabled_life_reserve"] == pytest.approx(at.loc[59, "benefit"], rel=1e-12)
    assert at.loc[60:, "decrement_matured"].nunique() == 1  # nobody matures twice


def test_a_claim_open_at_the_valuation_date_ends_at_the_maturity_age():
    """The open claim would pay through month 55 (claim durations 4 to 59). It pays
    through month 23 and nothing from month 24, when the policy turns 105, and its
    disabled-life reserve at month 0 is the PV of those 24 months of payments."""
    basis = _no_recovery()
    at = ProjectionEngine(horizon_months=60).project(_open_claim(), basis).frame.set_index("month")
    assert at.loc[23, "benefit"] > 0.0 and at.loc[23, "inforce_claim"] > 0.0
    assert (at.loc[24:, ["benefit", "inforce_claim"]] == 0.0).all().all()
    v = basis.discount.discount_factor(np.arange(24))
    pv = float(np.sum(at.loc[:23, "benefit"].to_numpy() * v))
    assert at.loc[0, "disabled_life_reserve"] == pytest.approx(pv, rel=1e-12)


@pytest.mark.parametrize("recovery", [1.0, 3.0])
def test_reserves_tie_to_the_projected_benefits_across_the_maturity_age(recovery):
    """With recovery and the benefit-pool rules on (benefit restored after six
    claim-free months), a policy maturing at month 60 and a claim open at the
    valuation date maturing at month 24: at every month the disabled-life reserve
    plus the PV of claims still to be incurred equals the PV of every projected
    benefit, through and past the maturity month. The benefit cash flows, the
    disabled-life reserve and the active-life reserve's future claims all stop
    paying at the maturity age."""
    points = coerce_model_points(pd.concat([
        _policy(maturity_age=105, status="active", duration_months=0, claim_duration_months=0),
        _open_claim(),
    ], ignore_index=True).assign(benefit_restoration_months=6))
    basis = build_basis("statutory", claim_cost_reserve=False).stressed(
        "rec", {AssumptionType.RECOVERY: recovery})
    n = 120
    grid = duration_grid(points, n)
    run = _morbidity_streams(points, basis, LTC, grid, n)
    claims = run.claims
    assert claims.window_adjustments, "the pool rules should change some re-claim windows"
    inp = _valuation_inputs(points, basis, LTC, grid, n, run)
    total = disabled_life_reserve(inp) + future_incurred_benefit_pv(inp)
    np.testing.assert_allclose(total, pv_curve_2d(basis.discount, claims.benefit), rtol=1e-10, atol=1e-6)
    assert claims.benefit[0, 59] > 0.0 and claims.benefit[1, 23] > 0.0
    assert not claims.benefit[0, 60:].any() and not claims.benefit[1, 24:].any()
    assert not claims.on_claim[0, 60:].any() and not claims.on_claim[1, 24:].any()


@pytest.mark.parametrize("kind", ["statutory", "best_estimate"])
def test_explain_checks_pass_through_maturity_with_recovery_on(kind):
    """With recovery on, claims end at the maturity age too, so nobody recovers
    from month 252 (those recovering in month 251 rejoin and mature at once). The
    explain report's roll-forward check, which replays the recoveries claim
    cohort by claim cohort, and every reserve check still pass across it."""
    report = explain_projection_report(_policy(), build_basis(kind), horizon_months=300)
    trace = report.trace
    assert trace["recovered_lives"].iloc[200:252].sum() > 0.0
    assert (trace["recovered_lives"].iloc[252:] == 0.0).all()
    assert (trace[["inforce_active", "inforce_claim", "benefit"]].iloc[252:] == 0.0).all().all()
    assert trace["decrement_matured"].iloc[252:].nunique() == 1  # no recovered lives mature later
    assert (report.checks["status"] == "pass").all(), report.checks
    assert trace["active_lives_check"].abs().max() < 1e-9


def _months_used(points, n, months_projected=None):
    """Each policy's average months used (Step 4b) over an `n`-month projection,
    with recovery scaled up so the pool rules show."""
    basis = build_basis("best_estimate").stressed("pool", {AssumptionType.RECOVERY: 3.0})
    grid = duration_grid(points, n)
    decrements = _build_decrement_arrays(points, basis, LTC, n, grid)
    decrements.months_projected = months_projected
    design = _build_benefit_design(points, basis, grid)
    return _recovery_routes(points, decrements, design, _recovery_horizon(design, n), 1.0).months_used


def test_months_used_counts_recoveries_only_up_to_the_maturity_month():
    """Recoveries after the maturity age cannot happen, so a policy's average
    months used comes out as for a projection that ends at its maturity month
    (24, 36 and 60 months here)."""
    issue_ages = np.array([70, 71, 72])
    points = coerce_model_points(pd.concat([
        _policy(issue_age=int(a), benefit_period_months=bp).assign(model_point_id=f"p{k}")
        for k, (a, bp) in enumerate(zip(issue_ages, [36, 60, 48]))
    ], ignore_index=True))
    maturity_months = np.array([24.0, 36.0, 60.0])
    maturing = _months_used(points.assign(maturity_age=issue_ages + maturity_months / 12), 300)
    never = points.assign(maturity_age=200)
    np.testing.assert_allclose(maturing, _months_used(never, 300, maturity_months), rtol=1e-13)
    assert not np.allclose(maturing, _months_used(never, 300), rtol=1e-6)  # without the maturity age it differs


def test_an_open_claims_months_used_counts_recoveries_only_up_to_the_maturity_month():
    """For a claim open at the valuation date, months used is the months the open
    claim will have paid when it recovers, averaged over its recoveries. Maturing
    at month 24, only the recoveries in months 0 to 23 count: a recovery in month
    `t` has paid `d0 + t - EP + 1` months (claim duration `d0 = 4`, EP 3)."""
    never = coerce_model_points(_open_claim(maturity_age=200))
    basis = build_basis("best_estimate").stressed("pool", {AssumptionType.RECOVERY: 3.0})
    recoveries = _build_benefit_design(never, basis, duration_grid(never, 300)).open_claims.recoveries[0, :24]
    paid = 4 + np.arange(24) - 3 + 1
    expected = float(np.sum(recoveries * paid) / np.sum(recoveries))
    maturing = _months_used(coerce_model_points(_open_claim()), 300)
    assert maturing[0] == pytest.approx(expected, rel=1e-13)
    assert _months_used(never, 300)[0] > expected + 1.0  # later recoveries have paid more


def test_a_policy_past_its_maturity_age_ends_at_the_valuation_date():
    """A policy already past its maturity age leaves at month 0: its active lives
    mature, and a claim it is on pays nothing and holds no reserve."""
    points = pd.concat([
        _policy(issue_age=80, maturity_age=75, status="active", duration_months=24, claim_duration_months=0),
        _policy(issue_age=80, maturity_age=75, status="claim", duration_months=24,
                claim_duration_months=2).assign(model_point_id="claim"),
    ], ignore_index=True)
    frame = ProjectionEngine(horizon_months=24).project(points, _no_recovery()).frame
    active, claim = (frame[frame["model_point_id"] == k] for k in ("old", "claim"))
    assert (active["inforce_active"] == 0.0).all() and (active["decrement_matured"] == COUNT).all()
    assert (claim["inforce_claim"] == 0.0).all() and (claim["decrement_matured"] == 0.0).all()
    assert frame[["premium", "benefit", "total_reserve"]].abs().max().max() == 0.0


def test_a_basis_without_an_attained_age_mortality_table_never_matures():
    """A constant-rate basis has no last table age, so lives stay active."""
    prov = ConstantRateProvider(rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.0,
                                       AssumptionType.INCIDENCE: 0.0}, continuance=np.ones(12))
    basis = Basis(name="const", kind=BasisKind.BEST_ESTIMATE, provider=prov,
                  valuation_method=ValuationMethod.NET_LEVEL_PREMIUM, discount=DiscountCurve(annual_rate=0.04))
    frame = ProjectionEngine(horizon_months=300).project(_policy(), basis).frame
    assert (frame["decrement_matured"] == 0.0).all()
    assert frame["inforce_active"].iloc[-1] > 0.0
