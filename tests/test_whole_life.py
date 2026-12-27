"""
What these tests prove: whole life reserves, premiums and cash values tie to an identity or to a sum worked out separately: the valuation
table and interest rate of the year of issue (Step 1d), premiums paid more than once a year (Step 5b), death claims paid when they
happen and the deferred premium asset (Step 6d), Model #808 minimum cash values (Step 6g), deficiency reserves (Step 6h), and VM-20's
net premium reserve and deterministic exclusion test (Step 6i).

Back-trace: `docs/formula-map.md` Steps 1d, 5b, 6d and 6g-6i.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.assumptions import SoaTableLibrary, rate_by_issue_year
from amw.core import AssumptionType, IssueYearTable, RateTable, ValuationMethod, issue_years, policy_year_grid
from amw.projection import ProjectionEngine, WholeLifeProduct, get_product
from amw.projection.engine.life import _annual_mortality, _vm20_methods
from amw.projection.engine.terms import PolicyValueTerms
from amw.projection.statutory import (
    curtate_life_reserves,
    gross_premium_reserves,
    held_between_anniversaries,
    immediate_claims_factor,
    insurance_and_annuity,
    minimum_cash_values,
    nonforfeiture_interest_rate,
)
from amw.runner.alm import liability_series
from small_life_set import life_policies, write_small_life_set

SOA = SoaTableLibrary()
LIFE_SET = Path(__file__).resolve().parents[1] / "inputs" / "assumptions" / "life"
FACE = 100_000.0


def _whole_life(issue_dates, **columns) -> pd.DataFrame:
    """Male nonsmoker issue age 45 whole life policies valued at 2026-12-31."""
    issue = pd.to_datetime(pd.Series(issue_dates))
    points = pd.DataFrame({
        "model_point_id": [f"p{k}" for k in range(len(issue))], "product": "whole_life", "issue_age": 45,
        "gender": "Male", "smoker_status": "nonsmoker", "face_amount": FACE, "annual_premium": 2_000.0,
        "count": 1.0, "valuation_date": pd.Timestamp("2026-12-31"), "issue_date": issue,
        "duration_months": ((2026 - issue.dt.year) * 12 + (12 - issue.dt.month)).astype(int),
    })
    for name, value in columns.items():
        points[name] = value
    return points


def _cash_value_product(per_unit: float) -> WholeLifeProduct:
    product = WholeLifeProduct()
    table = RateTable("flat_cash_values", np.full((121, 121), per_unit),
                      {"issue_age": list(range(121)), "policy_year": list(range(1, 122))})
    product.policy_terms = PolicyValueTerms(death_benefit="face_amount", surrender_value="cash_value_table",
                                            maturity_benefit="face_amount", cash_values=table)
    return product


# ---------------------------------------------------------------------------
# Step 1d: the valuation standard by year of issue
# ---------------------------------------------------------------------------

def test_issue_years_come_from_the_issue_date_or_the_valuation_date():
    np.testing.assert_array_equal(issue_years(pd.DataFrame({"issue_date": pd.to_datetime(["2019-12-01", "2020-01-01"])})),
                                  [2019, 2020])
    since = pd.DataFrame({"valuation_date": pd.to_datetime(["2026-12-31"] * 3), "duration_months": [0, 11, 12]})
    np.testing.assert_array_equal(issue_years(since), [2026, 2026, 2025])
    assert issue_years(pd.DataFrame({"issue_age": [45]})) is None
    # Each policy goes by its own dates: one without an issue date leaves the others' as they are.
    mixed = pd.DataFrame({"issue_date": [pd.Timestamp("2012-05-01"), pd.NaT], "valuation_date": pd.Timestamp("2026-12-31"),
                          "duration_months": [0, 20]})
    np.testing.assert_array_equal(issue_years(mixed), [2012, 2025])
    assert issue_years(mixed.assign(valuation_date=pd.NaT)) is None


def test_a_policy_with_no_issue_date_leaves_the_others_on_their_own_standard():
    basis = build_basis("best_estimate", assumption_set="life")
    alone = _whole_life(["2012-05-01"], duration_months=0)
    beside = pd.concat([alone, alone.assign(model_point_id="undated", issue_date=pd.NaT, duration_months=20)], ignore_index=True)
    held = [ProjectionEngine(horizon_months=13).project(points, basis).frame.query("model_point_id == 'p0'")["total_reserve"].to_numpy()
            for points in (alone, beside)]
    np.testing.assert_array_equal(held[0], held[1])


def test_issue_year_table_reads_each_band_at_its_own_policies():
    old = RateTable("old", np.array([0.01, 0.02]), {"attained_age": [40, 41]})
    new = RateTable("new", np.array([0.005, 0.006]), {"attained_age": [40, 41]})
    table = IssueYearTable("by_year", [(None, 2019, old), (2020, None, new)])
    assert set(table.axis_names) == {"attained_age", "issue_year"}
    out = table.lookup(attained_age=np.array([[40, 41], [40, 41]]), issue_year=np.array([[2019], [2020]]))
    np.testing.assert_allclose(out, [[0.01, 0.02], [0.005, 0.006]])
    with pytest.raises(ValueError, match="overlap"):
        IssueYearTable("overlap", [(None, 2020, old), (2020, None, new)])
    with pytest.raises(ValueError, match="2019"):
        IssueYearTable("gap", [(None, 2018, old), (2020, None, new)]).lookup(attained_age=np.array([40]), issue_year=np.array([2019]))


def test_life_set_takes_the_cso_for_the_year_of_issue():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2016-06-01", "2021-06-01", "2019-12-01", "2020-01-01"],
                         gender=["Male", "Male", "Female", "Female"],
                         smoker_status=["nonsmoker", "nonsmoker", "composite", "composite"])
    grid = policy_year_grid(points, 30)
    annual = basis.provider.annual_rate_grid(AssumptionType.MORTALITY, points, grid)
    years = np.broadcast_to(grid["policy_year"], annual.shape)
    # 2001 CSO through 2019 issues; 2017 CSO from 2020 (composite where smoker status is not known).
    for row, table_id in enumerate((1137, 3291, 1139, 3288)):
        expected = SOA.select_ultimate([{"id": table_id}]).lookup(issue_age=45, policy_year=years[row])
        np.testing.assert_array_equal(annual[row], expected)
    with pytest.raises(ValueError, match="year of issue"):
        basis.provider.annual_rate_grid(AssumptionType.MORTALITY, points.drop(columns=["issue_date", "valuation_date"]),
                                        policy_year_grid(points.drop(columns=["issue_date", "valuation_date"]), 3))


def test_classes_on_different_ages_keep_their_own_rates():
    table = SOA.select_ultimate([{"id": 3291, "smoker_status": "nonsmoker"}, {"id": 3287, "smoker_status": "composite"}],
                                ["smoker_status"])
    composite = SOA.select_ultimate([{"id": 3287}])
    np.testing.assert_array_equal(table.lookup(issue_age=10, policy_year=np.arange(1, 30), smoker_status="composite"),
                                  composite.lookup(issue_age=10, policy_year=np.arange(1, 30)))
    # The smoker distinct tables start at 18: a nonsmoker aged 10 has no rate, rather than a rate of 0.
    with pytest.raises(ValueError, match="no rate"):
        table.lookup(issue_age=10, policy_year=np.arange(1, 3), smoker_status="nonsmoker")
    # So has one in the 2001 CSO, whose select cells are blank below age 16 and whose ultimate rates start at 25.
    older = SOA.select_ultimate([{"id": 1137}])
    with pytest.raises(ValueError, match="composite"):
        older.lookup(issue_age=8, policy_year=np.arange(1, 12))
    assert (older.lookup(issue_age=16, policy_year=np.arange(1, 12)) > 0.0).all()
    assert older.lookup(issue_age=16, policy_year=106) == 0.0             # past the last age, when coverage is over


def test_valuation_and_nonforfeiture_rates_by_year_of_issue():
    basis = build_basis("statutory", assumption_set="life")
    points = pd.DataFrame({"model_point_id": list("abcd"),
                           "issue_date": pd.to_datetime(["2010-03-01", "2022-03-01", "2022-03-01", "2026-01-01"])})
    guarantee = np.array([76, 76, 15, 8])
    np.testing.assert_allclose(basis.provider.interest_by_issue_year(points, guarantee), [0.04, 0.03, 0.0325, 0.0425])
    np.testing.assert_allclose(basis.provider.interest_by_issue_year(points, guarantee, "nonforfeiture_rate"),
                               [0.05, 0.0375, 0.04, 0.0525])
    table = pd.DataFrame({"first_issue_year": [2000], "last_issue_year": [2001], "max_guarantee_years": [np.inf],
                          "valuation_rate": [0.05]})
    out = rate_by_issue_year(table, np.array([1999, 2000]), np.array([30, 30]))
    assert np.isnan(out[0]) and out[1] == 0.05


def test_nonforfeiture_rate_is_125_percent_of_the_valuation_rate():
    table = pd.read_csv(LIFE_SET / "interest_by_issue_year.csv")
    # From 1982 on (the dynamic interest rate) every published rate follows from the valuation rate; 1979-81
    # are the earlier law's fixed 5.5%.
    for row in table[table["first_issue_year"] >= 1982].itertuples():
        assert nonforfeiture_interest_rate(row.valuation_rate, row.first_issue_year) == pytest.approx(
            row.nonforfeiture_rate), row
    assert nonforfeiture_interest_rate(0.03, 2010) == 0.04              # Model #808 Section 5c-I(1) floor
    assert nonforfeiture_interest_rate(0.03, 2021) == 0.0375
    assert nonforfeiture_interest_rate(0.045, 2021) == 0.0575            # 5.625%: an exact halfway rounds up
    assert nonforfeiture_interest_rate(0.02, 2021, accumulation_test_rate=0.04) == 0.04


def test_a_policy_past_the_reserve_table_needs_a_maturity_age(tmp_path):
    """The reserve's table ends at 70 and the run's at 74: a policy with no maturity age of its own would be held at nothing from 71 on."""
    basis = build_basis("best_estimate", library=write_small_life_set(tmp_path, statutory_last_age=70))
    points = life_policies({"issue_age": 66}, {"issue_age": 60})
    with pytest.raises(ValueError, match=r"1 policies \(\['p0'\]\) are still in force past the last age"):
        ProjectionEngine(horizon_months=30).project(points, basis)
    held = ProjectionEngine(horizon_months=30).project(points.assign(maturity_age=74), basis).frame.query("month == 0")
    assert (held["active_life_reserve"] > 0.0).all()


# ---------------------------------------------------------------------------
# Step 6d: immediate payment of claims, Step 6g: minimum cash values
# ---------------------------------------------------------------------------

def test_immediate_payment_of_claims_scales_every_death_benefit():
    i = np.array([0.04])
    c = immediate_claims_factor(i)
    assert c[0] == pytest.approx(0.04 / np.log(1.04))
    assert immediate_claims_factor(np.array([0.0]))[0] == 1.0
    q = np.array([np.linspace(0.01, 0.3, 20)])
    A, _ = insurance_and_annuity(q, 1 / (1 + i), np.array([20]), np.array([20]), 0.0)
    A_c, _ = insurance_and_annuity(q, 1 / (1 + i), np.array([20]), np.array([20]), 0.0, c)
    np.testing.assert_allclose(A_c, c[0] * A)
    # With no maturity benefit every reserve is linear in the death benefit: all scale by i / delta.
    for method in (ValuationMethod.NET_LEVEL_PREMIUM, ValuationMethod.ONE_YEAR_PRELIM_TERM, ValuationMethod.CRVM):
        plain = curtate_life_reserves(method, q, i, np.array([20]), np.array([np.inf]), 0.0, q)
        claims = curtate_life_reserves(method, q, i, np.array([20]), np.array([np.inf]), 0.0, q, death_factor=c)
        np.testing.assert_allclose(claims.terminal, c[0] * plain.terminal, rtol=1e-12, atol=1e-12)


def test_minimum_cash_values_by_the_adjusted_premium_method():
    q = np.array([np.linspace(0.004, 0.25, 40)])
    i = 0.045
    res = minimum_cash_values(q, np.array([i]), np.array([40]), np.array([np.inf]), 1.0)
    A, a = insurance_and_annuity(q, np.array([1 / (1 + i)]), np.array([40]), np.array([40]), 1.0)
    level = A[0, 0] / a[0, 0]
    assert res.net_level_premium[0] == pytest.approx(level)
    assert res.expense_allowance[0] == pytest.approx(0.01 + 1.25 * min(level, 0.04))
    # Section 5c: PV of the adjusted premiums = PV of the future benefits + the first-year expense allowance.
    assert res.adjusted_premium[0] * a[0, 0] == pytest.approx(A[0, 0] + res.expense_allowance[0])
    # The cash value rolls forward on the nonforfeiture basis: (CV[t] + P') (1 + i) = q[t] + p[t] CV[t + 1].
    cv, P = res.cash_value[0], res.adjusted_premium[0]
    rolled = [t for t in range(40) if cv[t] > 0]
    assert len(rolled) > 30
    for t in rolled:
        assert (cv[t] + P) * (1 + i) == pytest.approx(q[0, t] + (1 - q[0, t]) * cv[t + 1])
    assert cv[0] == 0.0 and cv[40] == pytest.approx(1.0)
    # Paid up after 10 years: from then on the cash value is the net single premium (Section 3D).
    paid = minimum_cash_values(q, np.array([i]), np.array([40]), np.array([10]), 1.0)
    np.testing.assert_allclose(paid.cash_value[0, 10:], A[0, 10:])


def test_whole_life_pays_the_minimum_cash_value_on_a_lapse():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2014-12-01"], premium_mode=1)            # 12 years in at the valuation date
    f = ProjectionEngine(horizon_months=13).project(points, basis, product=WholeLifeProduct()).frame
    q = _annual_mortality(points, basis, 76)
    cv = minimum_cash_values(q, np.array([0.045]), np.array([76]), np.array([np.inf]), 1.0).cash_value[0]
    per_policy = f["cash_surrender_value"] / f["inforce_active"]
    # At the anniversary, then a straight line to the next one (Model #808 Section 7).
    assert per_policy.iloc[0] == pytest.approx(cv[12] * FACE)
    assert per_policy.iloc[6] == pytest.approx((cv[12] + 0.5 * (cv[13] - cv[12])) * FACE)
    assert f["surrender_benefit"].iloc[1] > 0


# ---------------------------------------------------------------------------
# Step 6h: deficiency reserves
# ---------------------------------------------------------------------------

def test_deficiency_reserve_is_the_present_value_of_the_premium_shortfall():
    q = np.array([np.linspace(0.005, 0.1, 40)])
    i, years = np.array([0.035]), np.array([40])
    nlp = curtate_life_reserves(ValuationMethod.NET_LEVEL_PREMIUM, q, i, years, np.array([np.inf]), 1.0)
    pi = nlp.net_premium[0, 0]
    short = gross_premium_reserves(nlp, q, i, np.array([0.8 * pi]), years)
    # A level net premium above G every year: tV' - tV = (pi - G) x the annuity due at t.
    np.testing.assert_allclose((short.terminal - nlp.terminal)[0, :40], 0.2 * pi * nlp.annuity[0, :40])
    pv, alive = 0.0, 1.0
    for k in range(5, 40):
        pv += alive * (0.2 * pi) / 1.035 ** (k - 5)
        alive *= 1 - q[0, k]
    assert (short.terminal - nlp.terminal)[0, 5] == pytest.approx(pv)
    enough = gross_premium_reserves(nlp, q, i, np.array([1.2 * pi]), years)
    np.testing.assert_allclose(enough.terminal, nlp.terminal)


def test_projection_holds_the_deficiency_reserve_for_a_thin_premium():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2015-12-01"], annual_premium=900.0, premium_mode=1)     # CRVM on the 2001 CSO at 3.5%
    f = ProjectionEngine(horizon_months=24).project(points, basis, product=WholeLifeProduct()).frame
    q = _annual_mortality(points, basis, 76)
    q_next = _annual_mortality(points, basis, 76, older_by=1)
    c = immediate_claims_factor(np.array([0.035]))
    crvm = curtate_life_reserves(ValuationMethod.CRVM, q, np.array([0.035]), np.array([76]), np.array([np.inf]),
                                 1.0, q_next, death_factor=c)
    assert crvm.net_premium[0, 5] > 900.0 / FACE
    quantity_a = gross_premium_reserves(crvm, q, np.array([0.035]), np.array([900.0 / FACE]), np.array([76]))
    completed, since = np.array([[11, 11]]), np.array([[0, 6]])
    held = held_between_anniversaries("mean", crvm.terminal, crvm.net_premium, completed, since, 1)
    held_a = held_between_anniversaries("mean", quantity_a.terminal, quantity_a.net_premium, completed, since, 1)
    lives = f["inforce_active"].to_numpy()[[0, 6]]
    np.testing.assert_allclose(f["active_life_reserve"].to_numpy()[[0, 6]], held[0] * FACE * lives)
    np.testing.assert_allclose(f["deficiency_reserve"].to_numpy()[[0, 6]], (held_a - held)[0] * FACE * lives)
    # The deferred premium asset never counts more than the gross premium.
    assert f["deferred_premium_asset"].iloc[0] == pytest.approx(900.0 * lives[0])
    np.testing.assert_allclose(f["total_reserve"],
                               f["active_life_reserve"] + f["deficiency_reserve"] + f["disabled_life_reserve"])


# ---------------------------------------------------------------------------
# Step 6i: VM-20's net premium reserve and the deterministic exclusion test
# ---------------------------------------------------------------------------

def test_vm20_applies_from_its_first_issue_year():
    basis = build_basis("statutory", assumption_set="life")
    assert basis.vm20_from_issue_year == 2020 and not basis.life_pbr_exempt
    points = _whole_life(["2019-06-01", "2020-01-01", "2023-06-01"])
    crvm, npr = ValuationMethod.CRVM, ValuationMethod.VM20_NPR
    assert _vm20_methods(points, basis, [crvm] * 3) == [crvm, npr, npr]
    assert _vm20_methods(points, dataclasses.replace(basis, life_pbr_exempt=True), [crvm] * 3) == [crvm] * 3
    assert _vm20_methods(points.assign(valuation_method=[None, crvm.value, None]), basis, [crvm] * 3) == [crvm, crvm, npr]
    with pytest.raises(ValueError, match="VM-20 applies"):
        _vm20_methods(points.drop(columns=["issue_date", "valuation_date"]), basis, [crvm] * 3)


def test_net_premium_reserve_is_floored_at_the_cash_value():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2021-06-01"], premium_mode=12)
    f = ProjectionEngine(horizon_months=36).project(points, basis, product=_cash_value_product(1.0)).frame
    # A cash value of the whole face binds every month: the NPR is the cash value plus the deferred premium asset.
    np.testing.assert_allclose(f["active_life_reserve"], f["cash_surrender_value"] + f["deferred_premium_asset"])
    assert (f["deferred_premium_asset"].iloc[:6] > 0).all()
    assert (f["deficiency_reserve"] == 0).all()
    plain = ProjectionEngine(horizon_months=36).project(points, basis, product=WholeLifeProduct()).frame
    net = plain["active_life_reserve"] - plain["deferred_premium_asset"]
    assert (net >= plain["cash_surrender_value"] - 1e-6).all()


# ---------------------------------------------------------------------------
# Step 5b: modal premiums; paid-up policies; the ALM's reserve
# ---------------------------------------------------------------------------

def test_modal_premiums_fall_due_by_mode():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2025-12-01"] * 4, premium_mode=[1, 2, 4, 12])        # month 0 is an anniversary
    f = ProjectionEngine(horizon_months=24).project(points, basis, product=WholeLifeProduct()).frame
    per_policy = (f["premium"] / f["inforce_active"]).to_numpy().reshape(4, 24)
    for row, mode in enumerate((1, 2, 4, 12)):
        due = np.arange(24) % (12 // mode) == 0
        np.testing.assert_allclose(per_policy[row, due], 2_000.0 / mode)
        assert (per_policy[row, ~due] == 0).all()
        assert per_policy[row, :12].sum() == pytest.approx(2_000.0)
    with pytest.raises(ValueError, match="premium_mode"):
        ProjectionEngine(horizon_months=12).project(points.assign(premium_mode=3), basis, product=WholeLifeProduct())


def test_reduced_paid_up_policies_hold_the_net_single_premium():
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2014-12-01"], status=["paid_up"], annual_premium=0.0)    # 12 years paid
    f = ProjectionEngine(horizon_months=13).project(points, basis, product=WholeLifeProduct()).frame
    assert f["premium"].sum() == 0 and f["deferred_premium_asset"].sum() == 0 and f["deficiency_reserve"].sum() == 0
    q = _annual_mortality(points, basis, 76)
    v = np.array([1 / 1.035])
    A, _ = insurance_and_annuity(q, v, np.array([76]), np.array([12]), 1.0, immediate_claims_factor(np.array([0.035])))
    assert f["active_life_reserve"].iloc[0] == pytest.approx(0.5 * (A[0, 12] + A[0, 13]) * FACE)
    A_nf, _ = insurance_and_annuity(q, np.array([1 / 1.045]), np.array([76]), np.array([12]), 1.0)
    assert f["cash_surrender_value"].iloc[0] == pytest.approx(A_nf[0, 12] * FACE)


def test_the_alm_holds_the_reserve_net_of_the_deferred_premium_asset():
    basis = build_basis("statutory", assumption_set="life")
    result = ProjectionEngine(horizon_months=24).project(_whole_life(["2022-03-01"], premium_mode=12), basis,
                                                         product=WholeLifeProduct())
    series = liability_series(result)
    totals = result.total_by_month(["total_reserve", "deferred_premium_asset"])
    np.testing.assert_allclose(series["total_reserve"], totals["total_reserve"] - totals["deferred_premium_asset"])
    assert (totals["deferred_premium_asset"] > 0).any()


def test_whole_life_product_checks_its_cash_values():
    assert isinstance(get_product("whole_life"), WholeLifeProduct)
    basis = build_basis("statutory", assumption_set="life")
    points = _whole_life(["2015-06-01"])
    with pytest.warns(UserWarning, match="Model #808 minimum"):
        ProjectionEngine(horizon_months=12).project(points, basis, product=_cash_value_product(0.0))
    best = build_basis("best_estimate", assumption_set="life")
    with pytest.raises(ValueError, match="statutory"):
        ProjectionEngine(horizon_months=12).project(points, dataclasses.replace(best, reserve_basis=None),
                                                    product=WholeLifeProduct())
