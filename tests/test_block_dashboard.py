"""
What these tests prove: the Projection and Assets pages show the statements' own cash flows, reserves and assets, whole or split. What is
shown for a block adds up to its statement lines; the levels of a feature, and what the filters keep and leave out, add up to the block; the
whole company is its blocks added up. Every chart is drawn from what is there and says so when nothing is, and every control of a page gets
an answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dash")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))

import block_data as bd  # noqa: E402
import company_data as cd  # noqa: E402
import theme  # noqa: E402
from pages import investments, projection  # noqa: E402

from amw.runner import COMPANY, financial_statements  # noqa: E402
from amw.runner.statements import ASSET_LINES  # noqa: E402

LEVEL, LAST = "level", "2029"


@pytest.fixture(autouse=True)
def folders(company_folders, monkeypatch):
    monkeypatch.setattr(cd, "COMPANIES", company_folders)


def _lines(result, block, scenario=LEVEL):
    x = financial_statements(result, "us", block).frame
    return x[x["scenario"] == scenario]


def test_levels_read_in_their_own_order():
    assert bd.in_order(["BBB", "AAA", "none", "A"]) == ["AAA", "A", "BBB", "none"]
    assert bd.in_order(["100", "60-69", "9", "lifetime"]) == ["9", "60-69", "100", "lifetime"]


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block", ["annuities", "pensions", "whole life", COMPANY])
def test_policies_add_up_to_the_statements(small_company_run, block):
    rows, lines = bd.by_date(bd.policies("both", block, LEVEL)).set_index("date"), _lines(small_company_run, block)
    lines = lines.set_index(lines["year"].astype(str))
    rows = rows.loc[lines.index]
    np.testing.assert_allclose(rows["reserve"], lines["total_reserve"], rtol=1e-9)
    np.testing.assert_allclose(rows["benefits"], lines[list(bd.BENEFITS)].sum(axis=1), rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(rows["premium"], lines["premium"], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(rows["net_cash_flow"], rows["premium"] - rows["benefits"] - rows["expenses"], atol=1e-6)
    np.testing.assert_allclose(rows["profit"], rows["net_cash_flow"] + rows["investment_income"] - rows["reserve_increase"], atol=1e-6)


def test_features_and_filters_split_a_block():
    found = bd.features("both", "policies", "whole life")
    assert found["gender"] == ["Female", "Male"] and "issue_age" in found
    assert bd.features("both", "policies", COMPANY) == {"block": ["annuities", "pensions", "whole life"]}
    whole = bd.policies("both", "whole life", LEVEL)
    kept, left = (bd.policies("both", "whole life", LEVEL, {"gender": [sex]}) for sex in found["gender"])
    assert len(kept) and len(left) and len(kept) + len(left) == len(whole)
    split = bd.split(whole, "gender", "reserve")
    np.testing.assert_allclose(split.sum(axis=1), bd.by_date(whole)["reserve"])
    np.testing.assert_allclose(split["Female"], bd.by_date(kept).set_index("date")["reserve"].reindex(split.index).fillna(0.0))
    table = bd.by_feature(whole, "gender").set_index("gender")
    every = bd.headline(whole)
    assert table["pv_premium"].sum() == pytest.approx(every["pv_premium"]) and table["lives"].sum() == pytest.approx(every["lives"])
    assert every["loss_ratio"] == pytest.approx(every["pv_benefits"] / every["pv_premium"])


def test_flows_start_with_the_first_year_and_balances_at_the_valuation_date():
    rows = bd.policies("both", "annuities", LEVEL)
    assert bd.split(rows, "gender", "benefits", years=3).index.tolist() == ["2027", "2028", LAST]
    assert bd.split(rows, "gender", "reserve", years=3).index.tolist() == ["2026", "2027", "2028", LAST]
    assert bd.by_scenario("both", "annuities", "benefits", years=1).index.tolist() == ["2027"]
    assert bd.by_scenario("both", "annuities", "book_value", table="assets").index.tolist() == cd.dates("both")


def test_lives_and_scenarios():
    x = bd.lives(bd.policies("both", "annuities", LEVEL))
    assert x["persistency"].iloc[0] == 1.0 and (x["persistency"].diff().dropna() <= 0).all() and (x["on_claim"].fillna(0.0) == 0).all()
    apart = bd.by_scenario("both", "annuities", "net_cash_flow")
    assert list(apart.columns) == ["level", "up 3%"] and (apart["level"] != apart["up 3%"]).any()                  # annuities answer to rates
    same = bd.by_scenario("both", "whole life", "net_cash_flow")
    pd.testing.assert_series_equal(same["level"], same["up 3%"], check_names=False)


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block", ["annuities", COMPANY])
def test_assets_add_up_to_the_statements(small_company_run, block):
    rows, lines = bd.by_date(bd.assets("both", block, LEVEL)), _lines(small_company_run, block)
    np.testing.assert_allclose(rows["book_value"], lines["invested_assets"], rtol=1e-9)
    np.testing.assert_allclose(rows["investment_income"].iloc[1:], lines["investment_income"].iloc[1:], rtol=1e-9)
    held = bd.holdings(bd.assets("both", block, LEVEL), "rating", LAST)
    assert held["book_value"].sum() == pytest.approx(lines["invested_assets"].iloc[-1]) and held["share"].sum() == pytest.approx(1.0)
    cash = held.set_index("rating").loc["Cash"]
    assert cash["par_outstanding"] == pytest.approx(cash["book_value"]) and cash["unrealized"] == pytest.approx(0.0)
    np.testing.assert_allclose(held["unrealized"], held["market_value"] - held["book_value"])
    beside = bd.against_reserve("both", block, LEVEL)
    np.testing.assert_allclose(beside["reserve"], lines["total_reserve"], rtol=1e-9)
    np.testing.assert_allclose(beside["cover"], lines["invested_assets"] / lines["total_reserve"], rtol=1e-9)


def test_assets_go_by_the_names_on_the_balance_sheet_and_only_what_is_held_is_shown():
    rows = bd.assets("both", COMPANY, LEVEL)
    opening, later = (bd.holdings(rows, "asset_class", date)["asset_class"].tolist() for date in ("2026", LAST))
    assert set(opening) < set(later) and {"Bonds", "Cash"} <= set(opening)                          # what cash is invested in later is not there yet
    assert set(later) <= {line.label for line in ASSET_LINES} | {"Cash"}
    levels = [level for found in bd.features("both", "assets", COMPANY).values() for level in found]
    assert not any("_" in level for level in levels)


def test_the_yield_of_a_year_is_its_income_on_the_opening_book_value():
    rows = bd.assets("both", "annuities", LEVEL)
    every, found = bd.by_date(rows).set_index("date"), bd.asset_headline(rows, "2027")
    assert found["yield"] == pytest.approx(every.at["2027", "investment_income"] / every.at["2026", "book_value"])
    opening = bd.asset_headline(rows, "2026")
    assert np.isnan(opening["yield"]) and np.isnan(opening["investment_income"]) and opening["book_value"] == every.at["2026", "book_value"]
    assert bd.asset_headline(rows, "1999") == {} and investments.headline_cards({}) == []


# ---------------------------------------------------------------------------
# Charts and callbacks
# ---------------------------------------------------------------------------

def test_every_chart_says_when_there_is_nothing():
    nothing = pd.DataFrame()
    for fig in (projection.cash_flow_figure(nothing), projection.reserve_figure(nothing), projection.reserve_per_life_figure(nothing),
                projection.profit_figure(nothing), projection.profit_so_far_figure(nothing), projection.lives_figure(nothing),
                projection.persistency_figure(nothing), projection.split_figure(nothing, "premium", "bars", []),
                projection.scenario_figure(nothing, "premium"),
                investments.holdings_figure(nothing, "rating"), investments.value_figure(nothing), investments.unrealized_figure(nothing),
                investments.split_figure(nothing, "book_value", []), investments.cash_figure(nothing), investments.income_figure(nothing),
                investments.reserve_figure(nothing), investments.cover_figure(nothing), investments.scenario_figure(nothing, "book_value")):
        assert not fig.data and fig.layout.annotations[0].text


def test_the_cash_flow_chart_adds_up_to_the_net():
    x = bd.lives(bd.policies("both", "whole life", LEVEL))
    fig = projection.cash_flow_figure(x)
    parts, net = [t for t in fig.data if t.type == "bar"], next(t for t in fig.data if t.type == "scatter")
    np.testing.assert_allclose(sum(np.asarray(bar.y) for bar in parts), net.y, atol=1e-6)
    pensions = projection.lives_figure(bd.lives(bd.policies("both", "pensions", LEVEL)))
    assert {t.name for t in pensions.data} <= {"Paying the member", "Paying a survivor", "Not yet retired"} and pensions.data


def test_every_cash_flow_has_a_colour_of_its_own():
    """In the whole company too, which has every kind: maturity benefits and lump sums, both paid once at the end, are one bar there."""
    x = bd.lives(bd.policies("both", COMPANY, LEVEL))
    x[list(bd.BENEFITS)] = 1.0
    bars = [t for t in projection.cash_flow_figure(x).data if t.type == "bar"]
    assert len({t.marker.color for t in bars}) == len(bars) == 8 and "Maturity benefits and lump sums" in {t.name for t in bars}
    alone = projection.cash_flow_figure(x.assign(maturity_benefit=0.0))
    assert "Lump sums" in {t.name for t in alone.data}


def test_a_heat_map_has_figures_on_it_only_where_they_fit():
    few, many = (theme.heatmap(pd.DataFrame(np.ones((2, n))), theme.fmt_money).data[0] for n in (12, 13))
    assert few.texttemplate and many.texttemplate is None and many.text[0][0] == "$1"                           # still there under the pointer


def test_the_projection_page_answers_its_controls():
    ids = [{"type": projection.FILTER, "feature": "gender"}, {"type": projection.FILTER, "feature": "not a feature of this block"}]
    chosen, kept = ("both", "whole life", LEVEL, 30), ([["Female"], ["x"]], ids)
    cards, *charts = projection._update_block(*chosen, *kept)
    assert len(cards) == 6 and len(charts) == 7 and all(fig.data for fig in charts)
    controls, offered, first = projection._update_features("both", "whole life")
    assert len(controls) == len(offered) and first == offered[0]["value"]
    for how in ("bars", "heatmap"):
        chart, data, columns = projection._update_feature(*chosen, "gender", "benefits", how, [None, None], ids)
        assert chart.data and [row["gender"] for row in data] == ["Female", "Male"] and columns[1]["name"] == "Lives"
    assert "nothing to split" in projection._update_feature(*chosen, "no such feature", "benefits", "bars", *kept)[0].layout.annotations[0].text
    assert "the same in every" in projection._update_scenarios("both", "whole life", 0, "premium", *kept)[1]
    assert "interest rates of each" in projection._update_scenarios("both", "annuities", 0, "benefits", [], [])[1]
    assert projection._update_choices("both")[1] == "annuities"
    assert projection._update_block("both", "gone", LEVEL, 30, [], [])[0] is projection.no_update


def test_the_assets_page_answers_its_controls():
    ids = [{"type": investments.FILTER, "feature": "rating"}]
    rating = bd.features("both", "assets", "annuities")["rating"][0]
    chosen, kept = ("both", "annuities", LEVEL), ([[rating]], ids)
    cards, chart, data, columns = investments._update_holdings(*chosen, LAST, "rating", *kept)
    assert len(cards) == 6 and chart.data and [row["rating"] for row in data] == [rating] and columns[-1]["name"] == "Share of book value"
    assert all(fig.data for fig in investments._update_time(*chosen, [None], ids))
    assert investments._update_make_up(*chosen, "holding", "book_value", *kept).data
    assert all(fig.data for fig in investments._update_reserve(*chosen))
    assert investments._update_scenarios("both", COMPANY, "market_value", [None], ids).data
    assert investments._update_choices("paying")[-1] and not investments._update_choices("both")[-1]                # which run the assets are from
    assert len(investments._update_filters("both", COMPANY)) == len(bd.features("both", "assets", COMPANY))
    assert investments._update_filters("both", "gone") is investments.no_update
