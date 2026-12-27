"""
What these tests prove: a block's cash flows, reserves and assets by feature (Step C5) are the statements' own, split. The parts add up to
every line of the statements that comes from them, in every scenario and year, and to the projection's present values; and a policy file's
own columns can be used to split it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.core import BENEFIT_COLUMNS, coerce_model_points
from amw.reporting import present_values
from amw.runner import financial_statements
from amw.runner.by_feature import EVERY_SCENARIO, assets_by_feature, policies_by_feature, policy_features


@pytest.fixture(scope="module")
def policies(small_company_run):
    return policies_by_feature(small_company_run, workers=4)


@pytest.fixture(scope="module")
def assets(small_company_run):
    return assets_by_feature(small_company_run)


def test_what_policies_can_be_split_by():
    points = pd.DataFrame({
        "model_point_id": [f"p{i}" for i in range(6)], "issue_date": ["2020-01-01"] * 5 + ["2021-01-01"], "issue_age": [38, 41, 49, 50, 62, 69],
        "gender": ["Male", "Female"] * 3, "annual_premium": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "benefit_period_months": [36, 36, 60, 60, np.nan, np.nan],
        "product": ["ltc"] * 6, "state": ["TX", "TX", "NY", None, "OH", "OH"]})
    found = policy_features(points)
    assert list(found) == ["gender", "issue_age", "benefit_period_months", "state"]           # not ids, dates, amounts or what they all share
    assert found["issue_age"].tolist() == ["30-39", "40-49", "40-49", "50-59", "60-69", "60-69"]
    assert found["benefit_period_months"].tolist() == ["36", "36", "60", "60", "lifetime", "lifetime"]
    assert found["state"].tolist() == ["TX", "TX", "NY", "none", "OH", "OH"]


def test_policies_with_no_premiums_left_are_one_level():
    points = coerce_model_points(pd.DataFrame({
        "model_point_id": list("abcde"), "product": "whole_life", "issue_age": 40, "issue_date": "2014-06-15", "valuation_date": "2026-12-31",
        "premium_paying_years": [20, 20, np.nan, 10, np.nan], "status": ["active", "paid_up", "active", "active", "paid_up"]}))
    assert policy_features(points)["premium_paying_years"].tolist() == ["20", "paid up", "for life", "paid up", "paid up"]


def test_a_feature_with_too_many_combinations_is_left_out(monkeypatch):
    points = pd.DataFrame({"issue_age": [35] * 24, "gender": ["Male", "Female"] * 12, "state": list("ABCDEFGH") * 3,
                           "plan": ["x"] * 8 + ["y"] * 8 + ["z"] * 8})
    assert list(policy_features(points)) == ["gender", "state", "plan"]
    monkeypatch.setattr("amw.runner.by_feature.MOST_COMBINATIONS", 6)
    assert list(policy_features(points)) == ["gender", "plan"]                                # 8 for sex and state; 6 for sex and plan


def test_policies_by_feature_add_up_to_the_statements(small_company_run, policies):
    for name, block in small_company_run.company.blocks.items():
        statements = financial_statements(small_company_run, "us", name).frame
        rows = policies[policies["block"] == name]
        assert set(rows["scenario"]) == (set(small_company_run.company.scenarios) if block.rate_sensitive else {EVERY_SCENARIO})
        for scenario, lines in statements.groupby("scenario"):
            split = rows[rows["scenario"].isin([scenario, EVERY_SCENARIO])].groupby("month").sum(numeric_only=True).loc[lines["month"]]
            assert (split["total_reserve"] - split["deferred_premium_asset"]).to_numpy() == pytest.approx(lines["total_reserve"].to_numpy(), rel=1e-9)
            for column in ("premium", "commission", "maint_expense", *BENEFIT_COLUMNS):
                assert split[column].to_numpy() == pytest.approx(lines[column].to_numpy(), rel=1e-9, abs=1e-6), (name, scenario, column)


def test_present_values_by_feature_add_up(small_company_run, policies):
    block = small_company_run.company.blocks["whole life"]
    whole = present_values(block.engine.project(block.model_points, block.basis, product=block.product), block.basis.discount)
    split = policies[policies["block"] == "whole life"].sum(numeric_only=True)
    assert split["pv_premium"] == pytest.approx(whole["premium"], rel=1e-9)
    assert split["pv_benefits"] == pytest.approx(whole[list(set(BENEFIT_COLUMNS) & set(whole.index))].sum(), rel=1e-9)
    assert split["pv_net_cash_flow"] == pytest.approx(whole["net_cash_flow"], rel=1e-9)


def test_assets_by_feature_add_up_to_the_statements(small_company_run, assets):
    for name in small_company_run.blocks:
        for regime, balance, total in (("us", "book_value", "invested_assets"), ("bermuda", "market_value", "total_assets")):
            statements = financial_statements(small_company_run, regime, name).frame
            for scenario, lines in statements.groupby("scenario"):
                rows = assets[(assets["block"] == name) & (assets["scenario"] == scenario)]
                split = rows.groupby("month").sum(numeric_only=True).loc[lines["month"]]
                assert split[balance].to_numpy() == pytest.approx(lines[total].to_numpy(), rel=1e-9)
                by_class = rows.pivot_table(index="month", columns="asset_class", values=balance, aggfunc="sum").fillna(0.0).loc[lines["month"]]
                for asset_class in by_class:
                    assert by_class[asset_class].to_numpy() == pytest.approx(lines[asset_class].to_numpy(), rel=1e-9, abs=1e-6)
                for column in ("investment_income", "investment_expense", "default_loss"):
                    assert split[column].to_numpy() == pytest.approx(lines[column].to_numpy(), rel=1e-9, abs=1e-6)
    assert set(assets["holding"]) == {"held at the start", "bought since", "cash"}
