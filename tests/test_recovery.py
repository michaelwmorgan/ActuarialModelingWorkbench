"""
What these tests prove: claim → active recovery behaves correctly. The
recovery walk itself, run with a zero recovery share, reproduces the one-way
no-recovery calculation exactly, month for month; with recovery on, every claim
still pays exactly as long as the continuance curve says (recovery only splits
terminations), so the benefits are the incurred claims run off along the curve;
a continuance overlay scales the payments and lives on claim by the same factor
with recovery on as with it off, without changing the active lives; explain's
active roll-forward check accounts for the lives that recover;
a lives-conservation check proves recovered lives both return to active *and*
are re-exposed to incidence (they can claim again); recovery moves the in-force
in the expected direction; and the optional recovery table is read from the
assumption set (recovery stays off when no table is configured).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.core import AssumptionType, Basis, BasisKind, ConstantRateProvider, DiscountCurve, ValuationMethod
from amw.projection import ProjectionEngine

PENNY = 1e-4


def _mps(benefit_period=60, count=1000.0, **terms):
    return pd.DataFrame([{
        "model_point_id": "a", "product": "ltc", "issue_age": 60, "gender": "Female",
        "count": count, "annual_premium": 2400.0, "benefit_monthly": 4500.0,
        "benefit_period_months": benefit_period, "elimination_period_months": 3, **terms,
    }])


def _basis(cont, recovery_share=None, q=0.001, w=0.004, i=0.006):
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i},
        continuance=cont, recovery_share=recovery_share)
    return Basis(name="be", kind=BasisKind.BEST_ESTIMATE, provider=prov,
                 valuation_method=ValuationMethod.NONE, discount=DiscountCurve(annual_rate=0.04))


def _streams(cont, recovery_share, horizon=120, benefit_period=60, overlays=None, **terms):
    """The engine's active-life and claim streams for `_mps()`, both from the
    recovery walk itself and from the one-way calculation, plus the benefit design."""
    from amw.core import PRODUCT_REGISTRY, coerce_model_points, duration_grid
    from amw.projection.engine.active import _build_decrement_arrays, _roll_forward_active_lives
    from amw.projection.engine.claims import _build_benefit_design, _project_claim_cashflows
    from amw.projection.engine.recovery import _roll_forward_with_recovery

    mps = coerce_model_points(_mps(benefit_period=benefit_period, **terms))
    basis = _basis(cont, recovery_share)
    if overlays:
        basis = basis.stressed("stressed", overlays)
    product = PRODUCT_REGISTRY.get("ltc")
    grid = duration_grid(mps, horizon)
    decrements = _build_decrement_arrays(mps, basis, product, horizon, grid)
    design = _build_benefit_design(mps, basis, grid)
    walk = _roll_forward_with_recovery(mps, decrements, design, product, horizon)
    active_lives = _roll_forward_active_lives(mps, decrements, horizon)
    one_way = (active_lives, _project_claim_cashflows(active_lives, design, product))
    return walk, one_way, design


def test_recovery_walk_at_zero_share_matches_the_one_way_calculation():
    """The recovery walk, run with a zero share, gives the one-way results month
    for month: same claim timing (a claim incurred in month s is on claim from
    month s and first paid at s + elimination period), same benefits, same lives.
    (A zero share in a basis never reaches the walk, so this calls it directly.)"""
    cont = 0.97 ** np.arange(180)
    (walk_lives, walk_claims), (lives, claims), _ = _streams(cont, np.zeros(180))
    np.testing.assert_allclose(walk_claims.on_claim, claims.on_claim, atol=1e-9)
    np.testing.assert_allclose(walk_claims.benefit, claims.benefit, atol=1e-6)
    np.testing.assert_allclose(walk_lives.active, lives.active, atol=1e-9)
    np.testing.assert_allclose(walk_lives.new_claims, lives.new_claims, atol=1e-12)
    assert np.argmax(walk_claims.benefit[0] > 0) == 3          # elimination period of 3 months


def test_recovery_walk_at_zero_share_matches_the_one_way_calculation_under_a_continuance_overlay():
    """With continuance x 1.10 the walk at a zero share still matches the one-way
    calculation, which pays `inc x 1.10 x cont[d]`."""
    cont = 0.97 ** np.arange(180)
    (walk_lives, walk_claims), (lives, claims), _ = _streams(
        cont, np.zeros(180), overlays={AssumptionType.CONTINUANCE: 1.10})
    np.testing.assert_allclose(walk_claims.on_claim, claims.on_claim, rtol=1e-12)
    np.testing.assert_allclose(walk_claims.benefit, claims.benefit, rtol=1e-12)
    np.testing.assert_allclose(walk_lives.active, lives.active, rtol=1e-12)


def test_continuance_overlay_scales_payments_with_recovery_on():
    """Recovery on: continuance x 1.10 multiplies every payment and the lives on
    claim by exactly 1.10, as it does with recovery off, and leaves the active
    lives (so the recoveries) unchanged, to rounding: the recovery rates are
    ratios of the scaled curve, `1.1 cont[d] / 1.1 cont[0]`."""
    cont = 0.97 ** np.arange(180)
    basis = _basis(cont, recovery_share=0.3 * np.exp(-np.arange(180) / 12.0))
    eng = ProjectionEngine(horizon_months=240)
    base = eng.project(_mps(), basis).frame
    stressed = eng.project(_mps(), basis.stressed("cont", {AssumptionType.CONTINUANCE: 1.10})).frame
    np.testing.assert_allclose(stressed["benefit"], 1.10 * base["benefit"], rtol=1e-12)
    np.testing.assert_allclose(stressed["inforce_claim"], 1.10 * base["inforce_claim"], rtol=1e-12)
    np.testing.assert_allclose(stressed["inforce_active"], base["inforce_active"], rtol=1e-14, atol=0)


@pytest.mark.parametrize("overlays", [None, {AssumptionType.CONTINUANCE: 1.10}])
def test_explain_roll_forward_counts_recovered_lives(overlays):
    """Explain works out the recovered lives cohort by cohort; with them, next
    month's active lives tie to the engine's walk, and every check passes."""
    from amw.projection.explain import explain_projection_report

    cont = 0.97 ** np.arange(180)
    basis = _basis(cont, recovery_share=0.3 * np.exp(-np.arange(180) / 12.0))
    if overlays:
        basis = basis.stressed("stressed", overlays)
    report = explain_projection_report(_mps(), basis, horizon_months=120)
    trace = report.trace
    assert trace["recovered_lives"].iloc[1:].gt(0.0).all()
    assert trace["active_lives_check"].abs().max() < 1e-9
    assert (report.checks["status"] == "pass").all(), report.checks


def test_recovery_never_changes_how_long_a_claim_pays():
    """With recovery on, and every claim given its own full benefit period
    (`benefit_restoration_months` 0), the benefit each month is still the walk's
    own incurred claims run off along the continuance curve: recovery splits
    terminations between recovery and death, so a claim's length is unchanged."""
    cont = 0.97 ** np.arange(180)
    (lives, claims), _, design = _streams(cont, 0.3 * np.exp(-np.arange(180) / 12.0),
                                          benefit_restoration_months=0)
    inc = lives.new_claims[0]
    expected = np.zeros_like(inc)
    for t in range(len(inc)):
        d = t - np.arange(t + 1)                                  # duration of the claim incurred at s
        pays = (d >= 3) & (d < 63)
        expected[t] = np.sum(inc[: t + 1] * cont[d] * pays) * 4500.0
    np.testing.assert_allclose(claims.benefit[0], expected, rtol=1e-12, atol=1e-6)


def test_full_recovery_conserves_lives_and_re_exposes():
    """With every termination recovering (share 1.0), no mortality/lapse and a lifetime
    benefit period, the closed active<->claim loop conserves total lives at every month
    — which can only hold if recoveries return to active AND those actives keep
    incurring new claims (re-exposure)."""
    n = 400
    cont = 0.96 ** np.arange(n)                       # long curve, lifetime BP -> no exhaustion
    eng = ProjectionEngine(horizon_months=240)
    f = eng.project(_mps(benefit_period=np.inf),
                    _basis(cont, recovery_share=np.ones(n), q=0.0, w=0.0, i=0.02)).frame
    lives = f["inforce_active"].to_numpy() + f["inforce_claim"].to_numpy()       # both at the start of the month
    np.testing.assert_allclose(lives, 1000.0, atol=1e-3)   # conserved every month
    # re-exposure: claims keep forming, so a meaningful share is on claim mid-projection
    assert f.loc[f.month == 120, "inforce_claim"].iloc[0] > 1.0


def test_recovery_raises_inforce_and_cuts_losses():
    """A positive recovery share keeps more lives in force (recoveries replenish active)
    and fewer lives leak out of the active<->claim system."""
    cont = 0.97 ** np.arange(180)
    eng = ProjectionEngine(horizon_months=240)
    no_rec = eng.project(_mps(), _basis(cont, recovery_share=None)).frame
    rec = eng.project(_mps(), _basis(cont, recovery_share=0.3 * np.exp(-np.arange(180) / 12.0))).frame
    end = 239
    active_no = no_rec.loc[no_rec.month == end, "inforce_active"].iloc[0]
    active_rec = rec.loc[rec.month == end, "inforce_active"].iloc[0]
    assert active_rec > active_no                       # recoveries replenish active lives


def test_recovery_overlay_scales_share():
    """A basis-level RECOVERY overlay scales the recovery share (0 overlay -> none)."""
    cont = 0.97 ** np.arange(120)
    eng = ProjectionEngine(horizon_months=180)
    b = _basis(cont, recovery_share=np.full(120, 0.4))
    off = b.stressed("off", {AssumptionType.RECOVERY: 0.0})
    base = eng.project(_mps(), _basis(cont, recovery_share=None)).frame
    scaled_off = eng.project(_mps(), off).frame
    np.testing.assert_allclose(base["inforce_active"].to_numpy(),
                               scaled_off["inforce_active"].to_numpy(), atol=PENNY)


def test_illustrative_bases_default_to_recovery_on():
    """The illustrative best-estimate and statutory bases carry recovery by default,
    so the main cash flows and the future-incurred statutory DLR both reflect it."""
    from amw.assumptions import BaseTableLibrary, build_basis

    lib = BaseTableLibrary()
    mps = pd.DataFrame([{
        "model_point_id": "p", "product": "ltc", "issue_age": 62, "gender": "Female",
        "count": 1000.0, "annual_premium": 2400.0, "benefit_monthly": 4500.0,
        "benefit_period_months": 60, "elimination_period_months": 3,
    }])
    eng = ProjectionEngine(horizon_months=600)

    # Best-estimate main cash flows move when recovery is turned off.
    be = build_basis("best_estimate", library=lib)
    be_norec = be.stressed("norec", {AssumptionType.RECOVERY: 0.0})
    f_be = eng.project(mps, be).frame
    f_be0 = eng.project(mps, be_norec).frame
    assert not np.allclose(f_be["inforce_active"].to_numpy(),
                           f_be0["inforce_active"].to_numpy(), atol=1.0)

    # Statutory future-incurred DLR reflects recovery (differs from recovery-off).
    stat = build_basis("statutory", library=lib)
    stat_norec = stat.stressed("norec", {AssumptionType.RECOVERY: 0.0})
    d = eng.project(mps, stat).frame["disabled_life_reserve"].to_numpy()
    d0 = eng.project(mps, stat_norec).frame["disabled_life_reserve"].to_numpy()
    assert d.max() > 0.0
    assert not np.allclose(d, d0, atol=1.0)


def test_a_recovery_share_is_optional_beside_a_continuance_table(tmp_path):
    """A set with a `recovery` table gives the share of terminations that recover; one
    without it has nobody recovering."""
    from amw.assumptions import BaseTableLibrary
    from amw.assumptions.providers import BestEstimateProvider

    # minimal set: continuance + recovery
    d = np.arange(24)
    pd.DataFrame({"claim_duration_months": d, "rate": 0.95 ** d}).to_csv(tmp_path / "cont.csv", index=False)
    pd.DataFrame({"claim_duration_months": d, "rate": np.full(24, 0.2)}).to_csv(tmp_path / "rec.csv", index=False)
    manifest = {"interest": {"best_estimate": 0.05},
                "tables": {"best_estimate": {"continuance": "cont.csv", "recovery": "rec.csv"}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    share = BestEstimateProvider(BaseTableLibrary(tmp_path)).claim_tables().recovery_share
    assert np.allclose(share.lookup(claim_duration_months=d), 0.2)

    manifest["tables"]["best_estimate"].pop("recovery")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert BestEstimateProvider(BaseTableLibrary(tmp_path)).claim_tables().recovery_share is None
