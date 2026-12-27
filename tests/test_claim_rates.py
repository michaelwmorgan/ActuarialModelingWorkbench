"""
What these tests prove: separate monthly claim recovery and claim mortality rates run a claim off as
they should (Step 3a). The curve two rates imply is worked by hand; a policy projected on them
matches a state model written here that carries every claim forward month by month; stressing one
rate is the same as scaling its table; and tables that do not belong together are refused.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, BestEstimateProvider, build_basis
from amw.core import (
    AssumptionType, Basis, BasisKind, ConstantRateProvider, DiscountCurve, RateTable, ValuationMethod, claim_tables_from_rates, restressed,
)
from amw.projection import LTCProduct, ProjectionEngine

MONTHS = "claim_duration_months"


def _by_month(name: str, rates) -> RateTable:
    return RateTable(name, np.asarray(rates, dtype=float), {MONTHS: np.arange(len(rates))})


def test_the_curve_two_rates_imply_by_hand():
    tables = claim_tables_from_rates(_by_month("recovery", [0.10, 0.05, 0.0]), _by_month("mortality", [0.02, 0.05, 0.10]))
    months = np.arange(4)
    np.testing.assert_allclose(tables.continuance.lookup(**{MONTHS: months}), [1.0, 0.88, 0.88 * 0.90, 0.88 * 0.90 * 0.90])
    # nobody recovers after the last rate
    np.testing.assert_allclose(tables.recovery_share.lookup(**{MONTHS: months}), [0.10 / 0.12, 0.5, 0.0, 0.0])


def test_rates_by_different_axes_go_together():
    """Recovery by sex and mortality by disabled age: every combination has its own curve."""
    recovery = RateTable("recovery", np.array([[0.10, 0.05], [0.20, 0.10]]), {"gender": ["Female", "Male"], MONTHS: [0, 1]})
    mortality = RateTable("mortality", np.array([[0.01, 0.02], [0.03, 0.04]]), {"disabled_age": [0, 80], MONTHS: [0, 1]})
    tables = claim_tables_from_rates(recovery, mortality)
    for gender, r in (("Female", (0.10, 0.05)), ("Male", (0.20, 0.10))):
        for age, m in ((0, (0.01, 0.02)), (80, (0.03, 0.04))):
            got = tables.continuance.lookup(gender=gender, disabled_age=age, **{MONTHS: np.arange(3)})
            np.testing.assert_allclose(got, [1.0, 1 - r[0] - m[0], (1 - r[0] - m[0]) * (1 - r[1] - m[1])])


@pytest.mark.parametrize("recovery, mortality, message", [
    ([0.1, 0.1], [0.1], "cover the same ones"),
    ([0.7], [0.5], "add to no more than 1"),
    ([-0.1], [0.5], "between 0 and 1"),
])
def test_rates_that_cannot_be_right_are_refused(recovery, mortality, message):
    with pytest.raises(ValueError, match=message):
        claim_tables_from_rates(_by_month("recovery", recovery), _by_month("mortality", mortality))


def test_a_set_gives_both_rates_or_a_continuance_table():
    library = BaseTableLibrary()
    assert set(library.assumptions("best_estimate")) >= {"claim_recovery", "claim_mortality"}

    class Mixed(BaseTableLibrary):
        def assumptions(self, basis):
            return [a for a in super().assumptions(basis) if a != "claim_mortality"]
    with pytest.raises(ValueError, match="needs both claim_recovery and claim_mortality"):
        BestEstimateProvider(Mixed()).claim_tables()


def test_a_stress_on_one_rate_is_its_table_scaled():
    rng = np.random.default_rng(7)
    r, m = rng.uniform(0.0, 0.08, 40), rng.uniform(0.0, 0.05, 40)
    base, scaled = (claim_tables_from_rates(_by_month("r", a * r), _by_month("m", b * m)) for a, b in ((1.0, 1.0), (1.3, 0.8)))
    continuance, share = restressed(base.continuance.values, base.recovery_share.values, recovery=1.3, mortality=0.8)
    np.testing.assert_allclose(continuance, scaled.continuance.values, rtol=1e-13)
    np.testing.assert_allclose(share[:-1], scaled.recovery_share.values[:-1], rtol=1e-12)
    # a month's rates never add to more than 1, however large the stress
    everyone, _ = restressed(base.continuance.values, base.recovery_share.values, recovery=1000.0, mortality=1000.0)
    assert (everyone[1:] == 0.0).all()


def _lives_month_by_month(q, w, i, r, m, ep, bp, months):
    """One policy's active lives and lives on claim at the start of each month, and the lives paid in it, every claim carried
    forward by its age in months. A life that recovers after `ep` months has less of the
    benefit period left; here `bp` is for life, so every claim pays alike."""
    active, claims = 1.0, np.zeros(len(r) + 1)
    out = []
    for _ in range(months):
        claims[0] = active * i                                                        # still active at the start of the month
        out.append((active, claims[1:].sum(), claims[ep:bp].sum()))
        rates_r, rates_m = np.append(r, 0.0), np.append(m, 0.0)
        recovered = (claims * rates_r).sum()
        claims = np.concatenate([[0.0], (claims * (1.0 - rates_r - rates_m))[:-1]])     # a claim ends after its last month
        active = active * (1.0 - q - w - i) + recovered
    return np.array(out).T


def test_a_policy_on_the_two_rates_matches_a_state_model():
    q, w, i, n = 0.004, 0.002, 0.010, 90
    d = np.arange(48)
    r, m = 0.09 * np.exp(-d / 9.0), 0.03 + 0.01 * np.exp(-d / 5.0)
    tables = claim_tables_from_rates(_by_month("r", r), _by_month("m", m))
    provider = ConstantRateProvider({AssumptionType.MORTALITY: q, AssumptionType.LAPSE: w, AssumptionType.INCIDENCE: i},
                                    continuance=tables.continuance.values, recovery_share=tables.recovery_share.values)
    basis = Basis("test", BasisKind.BEST_ESTIMATE, provider, ValuationMethod.GROSS_PREMIUM, DiscountCurve(annual_rate=0.04))
    point = pd.DataFrame([{"model_point_id": "a", "product": "ltc", "issue_age": 70, "gender": "Female", "count": 1.0, "annual_premium": 1200.0,
                           "benefit_monthly": 1000.0, "elimination_period_months": 3, "benefit_period_months": np.nan, "maturity_age": 95}])
    frame = ProjectionEngine(horizon_months=n).project(point, basis, product=LTCProduct()).frame
    active, on_claim, paid = _lives_month_by_month(q, w, i, r, m, 3, 10_000, n)
    np.testing.assert_allclose(frame["inforce_active"], active, rtol=1e-12)
    np.testing.assert_allclose(frame["inforce_claim"], on_claim, rtol=1e-12)
    np.testing.assert_allclose(frame["benefit"], 1000.0 * paid, rtol=1e-12)
    np.testing.assert_allclose(frame["premium"], 100.0 * active, rtol=1e-12)


def test_recovery_and_mortality_on_claim_can_be_stressed_apart():
    """More recoveries and fewer deaths on claim move the block in the directions they should."""
    points = pd.DataFrame([{"model_point_id": "a", "product": "ltc", "issue_age": 70, "gender": "Female", "count": 100.0, "annual_premium": 3000.0,
                            "benefit_monthly": 4500.0, "elimination_period_months": 3, "benefit_period_months": 60.0, "maturity_age": 90}])
    basis, engine = dataclasses.replace(build_basis("best_estimate"), policy_expense=None), ProjectionEngine()

    def totals(**multiples):
        stressed = basis.stressed("s", {AssumptionType(name): value for name, value in multiples.items()})
        return engine.project(points, stressed).frame[["benefit", "premium"]].sum()
    base, recover, live = totals(), totals(claim_recovery=1.25), totals(claim_mortality=0.75)
    assert recover["benefit"] < base["benefit"] < live["benefit"]
    assert recover["premium"] > base["premium"]                                                     # recovered lives pay premium again
    both = totals(claim_recovery=1.25, claim_mortality=0.75)
    assert recover["benefit"] < both["benefit"] < live["benefit"]
