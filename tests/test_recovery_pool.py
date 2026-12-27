"""
What these tests prove: with claim → active recovery on, every claim runs off
along its own disabled-age band's continuance curve, and lives who recovered
after benefits began claim again under the benefit-pool terms.

* An exact, slow reference (`tests/recovery_reference.py`) tracks every open
  claim by duration and every recovered life by the benefit months it has used.
  When every claim has its own full benefit period, the engine's recovery walk
  matches it month for month (to rounding), with the elimination period served
  again or not and any re-claim incidence multiple; this is the check that each
  claim uses its own band's curve.
* With the pool reduced by the months already paid, the engine uses each
  policy's average months used. It stays within 0.1% of the exact PV of benefits
  and captures most of the exact pool effect, also with restoration.
* A recovery share close to zero gives the no-recovery benefits, each claim on its
  own curve of the continuance table.
* The reserves tie back: the disabled-life reserve plus the PV of
  future-incurred benefits equals the PV of all projected benefits at every
  month, with the re-claim payment windows corrected in all three.
* Projecting a chunk in benefit-window groups (finite and lifetime) gives the
  same results as one batch, in-force net premiums included. In the from-issue
  reserve projection, where a batch shares one grid as long as its longest span,
  each policy's average months used comes out as over its own span.
* The explain report reconciles a policy under the pool rules, and bad
  restoration months are refused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw import ProjectionEngine, build_basis
from amw.core import PRODUCT_REGISTRY, AssumptionType, coerce_model_points, duration_grid
from amw.projection.engine import morbidity
from amw.projection.engine.active import _build_decrement_arrays
from amw.projection.engine.claims import _build_benefit_design
from amw.projection.engine.morbidity_streams import _morbidity_streams
from amw.projection.engine.recovery import _recovery_horizon, _recovery_routes
from amw.projection.engine.reserving import _valuation_inputs
from amw.projection.reserves import disabled_life_reserve, future_incurred_benefit_pv, pv_curve_2d

from recovery_reference import exact_pool_reference

N = 360
LTC = PRODUCT_REGISTRY.get("ltc")
V = 1.04 ** (-np.arange(N) / 12.0)
POLICIES = [  # issue age, gender, benefit period, elimination period
    (55, "Female", 24, 0), (62, "Male", 36, 3), (68, "Female", 60, 6), (74, "Male", 36, 3),
    (79, "Female", 60, 3), (66, "Male", np.nan, 3), (58, "Female", 60, 1), (71, "Female", 24, 3),
]


def _mps(**terms):
    return coerce_model_points(pd.DataFrame([
        {"model_point_id": f"p{k}", "product": "ltc", "issue_age": age, "gender": g, "count": 1000.0,
         "annual_premium": 2400.0, "benefit_monthly": 4500.0, "benefit_period_months": bp,
         "elimination_period_months": ep, **terms}
        for k, (age, g, bp, ep) in enumerate(POLICIES)
    ]))


def _basis(recovery=3.0, reclaim=1.0):
    """Best estimate on the illustrative tables, which vary continuance by disabled
    age, sex, elimination and benefit period; recovery scaled up so the pool
    rules show."""
    return build_basis("best_estimate").stressed("pool", {AssumptionType.RECOVERY: recovery,
                                                          AssumptionType.RECLAIM: reclaim})


def _engine_and_reference(terms, reclaim=1.0):
    mps = _mps(**terms)
    basis = _basis(reclaim=reclaim)
    grid = duration_grid(mps, N)
    run = _morbidity_streams(mps, basis, LTC, grid, N)
    decrements = _build_decrement_arrays(mps, basis, LTC, N, grid)
    reference = exact_pool_reference(mps, decrements, run.design, N, reclaim)
    return (run.active_lives, run.claims), reference


@pytest.mark.parametrize("terms, reclaim", [
    ({"benefit_restoration_months": 0}, 1.0),
    ({"benefit_restoration_months": 0, "elimination_once_per_lifetime": 1}, 1.0),
    ({"benefit_restoration_months": 0}, 1.5),
    ({"benefit_restoration_months": 0, "elimination_once_per_lifetime": 1}, 0.0),
])
def test_walk_matches_the_exact_reference_when_every_claim_is_separate(terms, reclaim):
    """Every claim with its own full benefit period: the walk, which carries each
    claim's future recoveries along its own band's curve, gives the exact
    reference's active lives, claims and benefits month for month."""
    (lives, claims), (active, new_claims, benefit) = _engine_and_reference(terms, reclaim)
    np.testing.assert_allclose(lives.active, active, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(lives.new_claims, new_claims, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(claims.benefit, benefit, rtol=1e-11, atol=1e-6)


@pytest.mark.parametrize("terms, reclaim, total_tol", [
    ({}, 1.0, 5e-4),                                                              # default: pool reduced
    ({"elimination_once_per_lifetime": 1}, 1.0, 6e-4),
    ({"benefit_restoration_months": 6}, 1.0, 1e-4),
    ({"benefit_restoration_months": 6, "elimination_once_per_lifetime": 1}, 2.0, 1e-4),
    ({}, 2.0, 1e-3),
])
def test_reduced_pool_stays_close_to_exact_months_used(terms, reclaim, total_tol):
    """Pool reduced by the months already paid: the engine's average months used
    keeps the PV of benefits within a few hundredths of a percent of the exact
    reference (recovery at 3 times the best estimate), for every policy."""
    (_, claims), (_, _, benefit) = _engine_and_reference(terms, reclaim)
    pv_engine = (claims.benefit * V).sum(axis=1)
    pv_exact = (benefit * V).sum(axis=1)
    assert abs(pv_engine.sum() / pv_exact.sum() - 1.0) < total_tol
    assert np.max(np.abs(pv_engine / pv_exact - 1.0)) < 2.0 * total_tol + 1e-4


def test_reduced_pool_captures_most_of_the_exact_pool_effect():
    """The change from every claim separate to a reduced pool: the engine's
    average months used captures 85% to 100% of the exact reference's change, and
    both lower the benefits."""
    (_, sep), (_, _, sep_exact) = _engine_and_reference({"benefit_restoration_months": 0})
    (_, red), (_, _, red_exact) = _engine_and_reference({})
    engine_effect = ((red.benefit - sep.benefit) * V).sum()
    exact_effect = ((red_exact - sep_exact) * V).sum()
    assert exact_effect < 0.0 and engine_effect < 0.0
    assert 0.85 < engine_effect / exact_effect <= 1.0


def test_recovery_on_uses_every_claims_own_continuance_curve():
    """A recovery share close to zero gives the no-recovery benefits, to within the tiny
    share: with recovery on, each claim still runs off on the curve of its own
    disabled-age band."""
    mps = _mps()
    eng = ProjectionEngine(horizon_months=N)
    off = eng.project(mps, _basis(recovery=0.0)).frame
    tiny = eng.project(mps, _basis(recovery=1e-9)).frame
    np.testing.assert_allclose(tiny["benefit"], off["benefit"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tiny["inforce_claim"], off["inforce_claim"], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("terms, reclaim", [
    ({}, 1.0),
    ({"elimination_once_per_lifetime": 1}, 1.5),
    ({"benefit_restoration_months": 6, "elimination_once_per_lifetime": 1}, 2.0),
])
def test_reserves_tie_to_projected_benefits_with_pool_rules(terms, reclaim):
    """DLR (claims incurred before each month) plus the PV of future-incurred
    benefits (claims incurred from that month on) equals the PV of every projected
    benefit, at every month: the re-claim window corrections agree across the
    benefit, DLR and future-incurred calculations."""
    mps = _mps(**terms)
    basis = _basis(reclaim=reclaim)
    grid = duration_grid(mps, N)
    run = _morbidity_streams(mps, basis, LTC, grid, N)
    assert run.claims.window_adjustments, "the pool rules should change some re-claim windows"
    inp = _valuation_inputs(mps, basis, LTC, grid, N, run)
    total = disabled_life_reserve(inp) + future_incurred_benefit_pv(inp)
    np.testing.assert_allclose(total, pv_curve_2d(basis.discount, run.claims.benefit), rtol=1e-10, atol=1e-6)


@pytest.mark.parametrize("recovery", [0.0, 1.0])
def test_benefit_window_groups_leave_results_unchanged(recovery, monkeypatch):
    """A chunk is projected as a finite-benefit-period group and a lifetime group,
    then put back in order: the same frame as one batch (identical without
    recovery; to rounding with it), including in-force policies whose net premium
    is solved from issue."""
    mps = _mps()
    mps["duration_months"] = [0, 30, 0, 75, 12, 140, 0, 6]
    basis = build_basis("statutory", claim_cost_reserve=False).stressed(
        "s", {AssumptionType.RECOVERY: recovery})
    grouped = ProjectionEngine(horizon_months=N).project(mps, basis).frame
    monkeypatch.setattr(morbidity, "_benefit_window_groups", lambda model_points, product: [np.arange(len(model_points))])
    one_batch = ProjectionEngine(horizon_months=N).project(mps, basis).frame
    assert list(grouped["model_point_id"].unique()) == list(mps["model_point_id"])
    for col in grouped.columns:
        if recovery == 0.0 or not pd.api.types.is_numeric_dtype(grouped[col]):
            assert grouped[col].equals(one_batch[col]), col
        else:
            np.testing.assert_allclose(grouped[col], one_batch[col], rtol=1e-12, atol=1e-6, err_msg=col)


def test_months_used_counts_only_each_policys_own_span():
    """In the from-issue reserve projection a batch shares one grid as long as its
    longest span, and `months_projected` gives each policy's own. Each policy's
    average months used then comes out as it does projected over its own span:
    claims after the span do not weight the disabled-age bands, and recoveries
    after it are not averaged (spans of 20, 36 and 50 months end inside those
    policies' benefit windows)."""
    mps = _mps()
    basis = _basis()
    spans = np.array([20, 36, 50, 300, 90, 120, 45, 200], dtype=float)

    def months_used(points, n, months_projected=None):
        grid = duration_grid(points, n)
        decrements = _build_decrement_arrays(points, basis, LTC, n, grid)
        decrements.months_projected = months_projected
        design = _build_benefit_design(points, basis, grid)
        return _recovery_routes(points, decrements, design, _recovery_horizon(design, n), 1.0).months_used

    alone = [months_used(mps.iloc[[k]].reset_index(drop=True), int(n))[0] for k, n in enumerate(spans)]
    np.testing.assert_allclose(months_used(mps, 300, spans), alone, rtol=1e-13)
    assert not np.allclose(months_used(mps, 300), alone, rtol=1e-6)       # the whole grid differs


def test_explain_reconciles_a_policy_under_pool_rules():
    """The explain report recomputes new claims and recoveries cohort by cohort,
    with re-claims at the RECLAIM multiple and restoration, and every check
    passes against the engine's own results."""
    from amw.projection.explain import explain_projection_report

    point = _mps(benefit_restoration_months=6, elimination_once_per_lifetime=1).iloc[[1]]
    report = explain_projection_report(point, _basis(reclaim=1.5), horizon_months=240)
    trace = report.trace
    assert trace["recovered_active"].iloc[24:].gt(0.0).all()
    assert trace["active_lives_check"].abs().max() < 1e-9
    assert (report.checks["status"] == "pass").all(), report.checks


@pytest.mark.parametrize("months", [-1, 2.5])
def test_restoration_months_must_be_whole_and_not_negative(months):
    with pytest.raises(ValueError, match="benefit_restoration_months"):
        ProjectionEngine(horizon_months=24).project(_mps(benefit_restoration_months=months), _basis())


def test_reclaim_overlay_cannot_be_negative():
    with pytest.raises(ValueError, match="RECLAIM"):
        ProjectionEngine(horizon_months=24).project(_mps(), _basis(reclaim=-0.5))
