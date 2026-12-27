"""
What these tests prove: a stress is a basis with multiples of its assumptions, which the engine applies to cash flows and lives, and which
leaves the statutory reserve on each life as it was.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.core import (
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    ValuationMethod,
)
from amw.assumptions import BaseTableLibrary, build_basis
from amw.projection import ProjectionEngine



def _const_basis(method=ValuationMethod.ONE_YEAR_PRELIM_TERM):
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.002, AssumptionType.INCIDENCE: 0.003},
        continuance=0.95 ** np.arange(40))
    return Basis(name="be", kind=BasisKind.BEST_ESTIMATE, provider=prov,
                 valuation_method=method, discount=DiscountCurve(annual_rate=0.04))


def _mps():
    return pd.DataFrame([
        {"model_point_id": "a", "product": "ltc", "issue_age": 60, "gender": "Female", "count": 500.0,
         "annual_premium": 2400.0, "benefit_monthly": 4500.0, "benefit_period_months": 36,
         "elimination_period_months": 3, "region": "East"},
        {"model_point_id": "b", "product": "ltc", "issue_age": 65, "gender": "Male", "count": 300.0,
         "annual_premium": 2800.0, "benefit_monthly": 5000.0, "benefit_period_months": 36,
         "elimination_period_months": 3, "region": "West"},
    ])


# ---------------------------------------------------------------------------
# Engine consumes basis.overlays
# ---------------------------------------------------------------------------

def test_overlay_scales_incidence_and_benefit():
    base = _const_basis()
    up = base.stressed("morb_up", {AssumptionType.INCIDENCE: 1.10})
    eng = ProjectionEngine(horizon_months=120)
    b0 = eng.project(_mps(), base).frame["benefit"].sum()
    b1 = eng.project(_mps(), up).frame["benefit"].sum()
    assert b1 > b0                                    # +10% incidence -> more claims -> more benefit
    # early-month incidence scales ~linearly before second-order in-force effects bite
    f0 = eng.project(_mps(), base).frame
    f1 = eng.project(_mps(), up).frame
    m0 = f0[f0.month == 1]["benefit"].sum()
    m1 = f1[f1.month == 1]["benefit"].sum()
    assert m1 == pytest.approx(1.10 * m0, rel=1e-6)


def test_a_best_estimate_stress_does_not_revalue_the_statutory_reserve():
    """With best estimate incidence half as high again, the statutory reserve on each active
    life is what it was, so the reserve at the valuation date does not move. The reserve held
    later does: there are fewer active lives to hold it for, and more open claims."""
    base = build_basis("best_estimate", library=BaseTableLibrary())
    stressed = base.stressed("morb_up", {AssumptionType.INCIDENCE: 1.50})
    points = _mps().assign(duration_months=60)
    f0, f1 = (ProjectionEngine(horizon_months=180).project(points, b).frame for b in (base, stressed))

    assert f1["benefit"].sum() > f0["benefit"].sum()
    first = f0["month"] == 0
    assert f0.loc[first, "total_reserve"].sum() > 0.0
    np.testing.assert_allclose(f1.loc[first, "total_reserve"], f0.loc[first, "total_reserve"], rtol=1e-12)
    per_life = [f["active_life_reserve"] / f["inforce_active"] for f in (f0, f1)]
    np.testing.assert_allclose(per_life[1], per_life[0], rtol=1e-10)
    assert (f1["inforce_active"] < f0["inforce_active"])[~first].all()
    assert (f1["disabled_life_reserve"] > f0["disabled_life_reserve"])[~first].all()


def test_continuance_overlay_lengthens_claims():
    base = _const_basis()
    up = base.stressed("cont_up", {AssumptionType.CONTINUANCE: 1.10})
    eng = ProjectionEngine(horizon_months=120)
    assert eng.project(_mps(), up).frame["benefit"].sum() > eng.project(_mps(), base).frame["benefit"].sum()


def test_a_stress_leaves_the_base_as_it_was():
    base = _const_basis()
    base.stressed("s", {AssumptionType.INCIDENCE: 1.5})
    assert base.overlays == {}                        # base untouched
