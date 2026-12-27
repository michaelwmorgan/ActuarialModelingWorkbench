"""
What these tests prove: `explain_projection` lays out one policy's month-by-month working
beside the engine's result, and its checks, each worked out another way, are zero: active
lives, premium, net cash flow, both reserves, their increase and the interest on them, with
the reserve on the run's own basis or on another. An error put into the claim reserve shows
up in its check. The report splits the same trace into tables for a reader."""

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
from amw.projection import explain_projection, explain_projection_report


def _basis(method=ValuationMethod.ONE_YEAR_PRELIM_TERM):
    return Basis(
        name="debug",
        kind=BasisKind.STATUTORY,
        provider=ConstantRateProvider(
            rates={
                AssumptionType.MORTALITY: 0.001,
                AssumptionType.LAPSE: 0.002,
                AssumptionType.INCIDENCE: 0.003,
            },
            continuance=0.95 ** np.arange(40),
        ),
        valuation_method=method,
        discount=DiscountCurve(annual_rate=0.035),
    )


def _model_point():
    return {
        "model_point_id": "debug_cell",
        "product": "ltc",
        "issue_age": 60,
        "gender": "Female",
        "count": 100.0,
        "annual_premium": 2400.0,
        "benefit_monthly": 4500.0,
        "benefit_period_months": 36,
        "elimination_period_months": 3,
    }


def _largest(trace, column):
    return float(np.nanmax(np.abs(trace[column].to_numpy(dtype=float))))


def test_the_trace_shows_the_inputs_and_every_check_is_zero():
    trace = explain_projection(_model_point(), _basis(), horizon_months=24)
    inputs = {"policy_duration_months", "policy_year", "attained_age", "incidence_monthly_rate", "incidence_annual_rate", "new_claims",
              "recovered_lives", "valuation_active_lives", "pv_future_claims", "pv_future_valuation_premium",
              "valuation_premium_annual", "reserve_per_active_life", "statutory_profit_before_tax"}
    checks = {"active_lives_check", "premium_check", "net_cash_flow_check", "active_life_reserve_check", "disabled_life_reserve_check",
              "total_reserve_check", "reserve_increase_check", "investment_income_check"}
    assert inputs | checks <= set(trace.columns)
    for check in checks:
        assert _largest(trace, check) < 1e-6, check
    np.testing.assert_allclose(trace["statutory_profit_before_tax"],
                               trace["net_cash_flow"] + trace["investment_income"] - trace["reserve_increase"], rtol=1e-12)
    # the reserve on each active life is the value of claims less that of the valuation premium
    np.testing.assert_allclose(trace["reserve_per_active_life"] * trace["valuation_active_lives"],
                               trace["pv_future_claims"] - trace["pv_future_valuation_premium"], atol=1e-6)


def test_the_claim_reserve_check_is_worked_out_another_way(monkeypatch):
    """The check adds up a table of every month's claims by duration, so an error in the
    reserve the engine holds shows up in it."""
    from amw.projection import reserves

    original = reserves.disabled_life_reserve
    monkeypatch.setattr(reserves, "disabled_life_reserve", lambda inp, held=None: 1.01 * original(inp, held))
    trace = explain_projection(_model_point(), _basis(), horizon_months=24)
    np.testing.assert_allclose(trace["disabled_life_reserve_check"].iloc[1:], (trace["disabled_life_reserve"] * 0.01 / 1.01).iloc[1:],
                               rtol=1e-9)


def test_explain_projection_rejects_multiple_model_points():
    mps = pd.DataFrame([_model_point(), {**_model_point(), "model_point_id": "other"}])
    with pytest.raises(ValueError, match="exactly one model point"):
        explain_projection(mps, _basis(), horizon_months=12)


def test_a_policy_with_no_reserve_has_no_reserve_columns():
    trace = explain_projection(_model_point(), _basis(method=ValuationMethod.NONE), horizon_months=12)
    assert "total_reserve" not in trace and "statutory_profit_before_tax" not in trace
    assert _largest(trace, "net_cash_flow_check") < 1e-8

    report = explain_projection_report(_model_point(), _basis(method=ValuationMethod.NONE), horizon_months=12)
    assert report.reserve_view.empty
    assert "Claim reserve" not in set(report.checks["check"])


def test_reserves_on_another_basis_are_held_for_the_runs_own_lives():
    """The run has twice the claims of its reserve basis and they end sooner: each active life
    and each open claim holds what the reserve basis values it at."""
    run = Basis(
        name="be_projection",
        kind=BasisKind.BEST_ESTIMATE,
        provider=ConstantRateProvider(
            rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.002, AssumptionType.INCIDENCE: 0.006},
            continuance=0.90 ** np.arange(40),
        ),
        valuation_method=ValuationMethod.GROSS_PREMIUM,
        discount=DiscountCurve(annual_rate=0.05),
        reserve_basis=_basis(),
    )
    trace = explain_projection(_model_point(), run, horizon_months=24)
    assert set(trace["reserve_basis"]) == {"debug"}
    assert (trace["inforce_active"].iloc[1:] < trace["valuation_active_lives"].iloc[1:]).all()
    for check in ("active_life_reserve_check", "disabled_life_reserve_check", "total_reserve_check", "investment_income_check"):
        assert _largest(trace, check) < 1e-6, check


def test_the_report_splits_the_trace_into_tables(tmp_path):
    report = explain_projection_report(_model_point(), _basis(), horizon_months=24)
    assert set(report.tables()) == {"summary", "calculation_guide", "monthly_view", "reserve_view", "checks", "trace"}
    assert not any(frame.empty for frame in report.tables().values())
    assert set(report.checks["status"]) == {"pass"}
    path = report.to_excel(tmp_path / "policy.xlsx")
    assert list(pd.read_excel(path, sheet_name=None)) == list(report.tables())


def test_every_check_passes_for_an_in_force_policy_on_both_bases():
    """The claim-cost statutory reserve, a net premium fixed at issue, and (on the best
    estimate) reserves held on another basis."""
    from amw.assumptions import build_basis

    policy = {**_model_point(), "duration_months": 96}
    for kind in ("statutory", "best_estimate"):
        report = explain_projection_report(policy, build_basis(kind), horizon_months=60)
        assert (report.checks["status"] == "pass").all(), (kind, report.checks)
        assert report.trace["active_life_reserve"].iloc[0] > 0.0        # in force: a real opening reserve


def test_life_and_annuity_products_are_refused():
    from amw.assumptions import build_basis
    from amw.projection import get_product

    with pytest.raises(ValueError, match="long-term care and critical illness"):
        explain_projection({**_model_point(), "product": "whole_life"}, build_basis("statutory", assumption_set="life"),
                           product=get_product("whole_life"))
