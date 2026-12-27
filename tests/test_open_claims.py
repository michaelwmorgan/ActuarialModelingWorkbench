"""
What these tests prove: a policy already on claim at the valuation date (`status` of
`claim`, `claim_duration_months` since disablement) carries on from where it is. Its
payments follow the continuance curve from that claim duration, inside the elimination and
benefit periods counted from disablement; the disabled-life reserve at month 0 is the
present value of those remaining payments, and it rolls forward month by month (interest
less the month's payments); it pays no premium and holds no active-life reserve while every
life is on claim, including when its net premium is solved at issue; it leaves the results
of active policies projected alongside it unchanged; the recovery walk and the one-way
calculation agree on it at a zero recovery share, and with full recovery every life leaving
the claim comes back to active and pays premium; the continuance curve used is the one for
the age at disablement; policies that have lapsed or died are left out with a warning; and
impossible inputs are refused.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.core import (
    VALUE_COLUMNS,
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    ValuationMethod,
)
from amw.projection import ProjectionEngine
from amw.projection.claim_curves import ClaimCurves

CONT = 0.97 ** np.arange(240)          # continuance curve by claim duration (months)
EP, BP, BENEFIT, COUNT = 3, 60, 4500.0, 100.0


def _policy(mp_id="a", status="active", claim_duration=0, duration=120, benefit_period=BP, issue_age=60):
    return pd.DataFrame([{
        "model_point_id": mp_id, "product": "ltc", "issue_age": issue_age, "gender": "Female",
        "count": COUNT, "annual_premium": 2400.0, "benefit_monthly": BENEFIT,
        "benefit_period_months": benefit_period, "elimination_period_months": EP,
        "duration_months": duration, "status": status, "claim_duration_months": claim_duration,
    }])


def _basis(recovery_share=None, method=ValuationMethod.NET_LEVEL_PREMIUM, q=0.001, w=0.004, i=0.006):
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i},
        continuance=CONT, recovery_share=recovery_share)
    return Basis(name="stat", kind=BasisKind.STATUTORY, provider=prov,
                 valuation_method=method, discount=DiscountCurve(annual_rate=0.04))


def _project(model_points, basis, horizon=120):
    frame = ProjectionEngine(horizon_months=horizon).project(model_points, basis).frame
    return frame.sort_values(["model_point_id", "month"]).reset_index(drop=True)


@pytest.mark.parametrize("claim_duration", [0, 1, 10, 62, 63, 80])
def test_open_claim_pays_along_the_curve_from_its_claim_duration(claim_duration):
    """Lives on claim in month t are `count x cont[d0 + t] / cont[d0]` while the claim
    is inside its benefit window; payments start once the elimination period is
    over (d0 = 1: first payment in month 2) and stop at elimination + benefit period
    (d0 = 63 or later: nothing left to pay)."""
    f = _project(_policy("c", "claim", claim_duration), _basis())
    d = claim_duration + np.arange(120)
    still_open = COUNT * CONT[d] / CONT[claim_duration]
    covered = d < EP + BP
    paying = covered & (d >= EP)
    np.testing.assert_allclose(f["inforce_claim"], still_open * covered, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f["benefit"], still_open * paying * BENEFIT, rtol=1e-12, atol=1e-9)
    assert (f["inforce_active"] == 0.0).all()
    assert (f["premium"] == 0.0).all()                       # premium waived from claim start


def test_dlr_at_month_0_is_the_pv_of_remaining_payments_and_rolls_forward():
    """Recovery off: DLR[0] = sum of v(u) x payment[u]; and every month
    DLR[t] v(t) - payment[t] v(t) = DLR[t+1] v(t+1). No ALR is held, although the
    policy is in force and its net level premium is solved at issue."""
    n = 120
    f = _project(_policy("c", "claim", 10), _basis(), n)
    v = 1.04 ** (-np.arange(n) / 12.0)
    paid = f["benefit"].to_numpy()
    dlr = f["disabled_life_reserve"].to_numpy()
    assert dlr[0] > 0.0
    assert dlr[0] == pytest.approx(float(np.sum(paid * v)), rel=1e-12)
    np.testing.assert_allclose(dlr[:-1] * v[:-1] - paid[:-1] * v[:-1], dlr[1:] * v[1:], rtol=1e-10, atol=1e-6)
    assert (f["active_life_reserve"] == 0.0).all()
    np.testing.assert_allclose(f["total_reserve"], dlr, rtol=0, atol=0)


@pytest.mark.parametrize("recovery_share", [None, 0.3 * np.exp(-np.arange(240) / 12.0)])
def test_policies_on_claim_leave_active_policies_unchanged(recovery_share):
    """An active policy projects the same whether or not a policy on claim is in
    the same batch, with recovery on or off."""
    basis = _basis(recovery_share)
    alone = _project(_policy("a"), basis)
    both = _project(pd.concat([_policy("a"), _policy("c", "claim", 10)], ignore_index=True), basis)
    with_claim = both[both["model_point_id"] == "a"].reset_index(drop=True)
    for col in VALUE_COLUMNS:
        if col in alone.columns:
            np.testing.assert_allclose(with_claim[col], alone[col], rtol=1e-12, atol=1e-9, err_msg=col)


def test_recovery_walk_at_zero_share_matches_the_one_way_calculation_for_open_claims():
    """Called directly with a zero share, the recovery walk gives the one-way
    results for a batch holding an active policy and two open claims."""
    from amw.core import PRODUCT_REGISTRY, coerce_model_points, duration_grid
    from amw.projection.engine.active import _build_decrement_arrays, _roll_forward_active_lives
    from amw.projection.engine.claims import _build_benefit_design, _project_claim_cashflows
    from amw.projection.engine.recovery import _roll_forward_with_recovery

    n = 120
    mps = coerce_model_points(pd.concat(
        [_policy("a"), _policy("c1", "claim", 1), _policy("c2", "claim", 40)], ignore_index=True))
    basis = _basis()
    product = PRODUCT_REGISTRY.get("ltc")
    grid = duration_grid(mps, n)
    decrements = _build_decrement_arrays(mps, basis, product, n, grid)
    design = _build_benefit_design(mps, basis, grid)
    walk_lives, walk_claims = _roll_forward_with_recovery(mps, decrements, design, product, n)
    lives = _roll_forward_active_lives(mps, decrements, n)
    claims = _project_claim_cashflows(lives, design, product)
    np.testing.assert_allclose(walk_lives.active, lives.active, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(walk_claims.on_claim, claims.on_claim, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(walk_claims.benefit, claims.benefit, rtol=1e-12, atol=1e-6)


def test_with_full_recovery_every_life_leaving_the_claim_returns_to_active():
    """No deaths, lapses or new claims, and every claim termination a recovery:
    active + on claim stays at `count`, and recovered lives pay premium."""
    basis = _basis(recovery_share=np.ones(240), method=ValuationMethod.NONE, q=0.0, w=0.0, i=0.0)
    f = _project(_policy("c", "claim", 10, benefit_period=600), basis)
    np.testing.assert_allclose(f["inforce_active"] + f["inforce_claim"], COUNT, rtol=0, atol=1e-9)
    assert f["inforce_active"].iloc[0] == 0.0
    assert f["inforce_active"].iloc[-1] > 0.9 * COUNT
    np.testing.assert_allclose(f["premium"], f["inforce_active"] * 2400.0 / 12.0, rtol=1e-12)


def test_an_open_claim_takes_the_curve_for_the_age_at_disablement():
    """`ClaimCurves.of_disabled_age`: one curve for everyone, and curves by policy cell
    and disabled-age band."""
    shared = ClaimCurves.single(np.array([1.0, 0.9, 0.8]), policies=2, months=12)
    np.testing.assert_array_equal(shared.of_disabled_age(np.array([50.0, 80.0]))[0], [[1.0, 0.9, 0.8], [1.0, 0.9, 0.8]])
    continuance = np.array([[[1.0, 0.9], [1.0, 0.5]], [[1.0, 0.8], [1.0, 0.4]]])   # cell x band x duration
    share = np.array([[[0.1, 0.0], [0.2, 0.0]], [[0.3, 0.0], [0.4, 0.0]]])
    banded = ClaimCurves(continuance=continuance, recovery_share=share, cell=np.array([0, 1]),
                         band=np.zeros((2, 12), dtype=int), band_edges=np.array([0.0, 70.0]))
    open_share, recovering = banded.of_disabled_age(np.array([69.0, 70.0]))
    np.testing.assert_array_equal(open_share, [[1.0, 0.9], [1.0, 0.4]])
    np.testing.assert_array_equal(recovering, [[0.1, 0.0], [0.4, 0.0]])


def _banded_set(root):
    """A small assumption set whose continuance varies by disabled age: claims
    starting at 70 or older terminate twice as fast."""
    ages, durs = np.arange(50, 111), np.arange(60)
    rows = [{"attained_age": int(a), "gender": g, "rate": 0.02} for a in ages for g in ("Male", "Female")]
    pd.DataFrame(rows).to_csv(root / "inc.csv", index=False)
    pd.DataFrame(rows).assign(rate=0.01).to_csv(root / "mort.csv", index=False)
    pd.DataFrame({"policy_year": np.arange(1, 61), "rate": 0.0}).to_csv(root / "lapse.csv", index=False)
    haz = 1.0 - CONT[1:60] / CONT[:59]
    curves = {}
    for band in (0, 60, 70, 80, 90):
        band_haz = np.clip(haz * 2.0, 0.0, 0.9) if band >= 70 else haz
        curves[band] = np.concatenate([[1.0], np.cumprod(1.0 - band_haz)])
    cont_rows = [{"disabled_age": band, "gender": g, "elimination_period_months": EP, "benefit_period_months": bp,
                  "claim_duration_months": int(d), "rate": float(curves[band][d])}
                 for band in curves for g in ("Male", "Female") for bp in (36, 60) for d in durs]
    pd.DataFrame(cont_rows).to_csv(root / "cont.csv", index=False)
    manifest = {"frequency": "annual", "interest": {"best_estimate": 0.05},
                "tables": {"best_estimate": {"incidence": "inc.csv", "mortality": "mort.csv",
                                             "lapse": "lapse.csv", "continuance": "cont.csv"}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return curves


def test_open_claim_runs_off_on_the_curve_for_its_disabled_age(tmp_path):
    """Issued at 60, 11 years in force (attained 71): a claim that began 24 months
    ago started at 69 and runs off on the under-70 curve; one that began this month
    started at 71 and runs off on the faster 70+ curve."""
    from amw.assumptions import BaseTableLibrary, build_basis

    curves = _banded_set(tmp_path)
    basis = build_basis("best_estimate", library=BaseTableLibrary(tmp_path), locked_statutory_reserves=False)
    mps = pd.concat([_policy("at69", "claim", 24, duration=132), _policy("at71", "claim", 0, duration=132)],
                    ignore_index=True)
    f = _project(mps, basis, 36)
    for mp_id, d0, band in (("at69", 24, 60), ("at71", 0, 70)):
        d = d0 + np.arange(36)
        expected = COUNT * curves[band][d] / curves[band][d0] * ((d >= EP) & (d < EP + BP)) * BENEFIT
        got = f.loc[f["model_point_id"] == mp_id, "benefit"].to_numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-9, err_msg=mp_id)


def test_illustrative_statutory_basis_holds_the_open_claim_in_the_dlr():
    """On the shipped statutory basis (claim-cost reserve, recovery off), DLR at
    month 0 is the PV of the remaining payments and the ALR is zero."""
    from amw.assumptions import build_basis

    stat = build_basis("statutory").stressed("no recovery", {AssumptionType.RECOVERY: 0.0})
    f = _project(_policy("c", "claim", 10), stat, 120)
    v = stat.discount.discount_factor(np.arange(120))
    assert f["disabled_life_reserve"].iloc[0] == pytest.approx(float(np.sum(f["benefit"] * v)), rel=1e-12)
    assert (f["active_life_reserve"] == 0.0).all()


@pytest.mark.parametrize("recovery_share", [None, 0.3 * np.exp(-np.arange(240) / 12.0)])
def test_explain_checks_pass_for_a_policy_on_claim(recovery_share):
    """The single-policy explain report reconciles a policy on claim, including
    the lives that recover from it when recovery is on."""
    from amw.projection.explain import explain_projection_report

    report = explain_projection_report(_policy("c", "claim", 10), _basis(recovery_share), horizon_months=120)
    assert (report.checks["status"] == "pass").all(), report.checks
    assert report.trace["active_lives_check"].abs().max() < 1e-9


def test_lapsed_and_dead_policies_are_left_out_with_a_warning():
    """A lapsed or dead policy has nothing left to project: it is left out, with a
    warning that counts them; a file with nothing else in it is refused."""
    mps = pd.concat([_policy("a"), _policy("l", "lapsed"), _policy("d1", "dead"), _policy("d2", "dead")],
                    ignore_index=True)
    with pytest.warns(UserWarning, match=r"Left out 3 model points .*\(2 dead, 1 lapsed\)"):
        f = _project(mps, _basis(), 12)
    assert set(f["model_point_id"]) == {"a"}
    with pytest.raises(ValueError, match="nothing to project"):
        _project(_policy("l", "lapsed"), _basis(), 12)


def test_impossible_open_claims_are_refused():
    """A claim that began before issue, and a claim on a product that pays a lump
    sum (no claim state), are input errors."""
    from amw.projection import get_product

    with pytest.raises(ValueError, match="claim_duration_months"):
        _project(_policy("c", "claim", 121, duration=120), _basis(), 12)
    ci = pd.DataFrame([{"model_point_id": "ci", "product": "ci", "issue_age": 50, "count": 10.0,
                        "benefit_lump_sum": 50000.0, "status": "claim", "claim_duration_months": 0}])
    with pytest.raises(ValueError, match="pays no continuing benefit"):
        ProjectionEngine(horizon_months=12).project(ci, _basis(), product=get_product("ci"))
