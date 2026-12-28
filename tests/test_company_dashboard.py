"""
What these tests prove: the Company and Dividends pages show the figures of the run they were written from. A statement, its ratio and its
target are the run's; what the blocks save adds up, over pairs, sources and shares; a what-if's change is its figure less the company's as it
stands; the parts of a dividend add up to it, and the value at a discount rate is the run's own at that rate. A company valued during a year
has a name for each of that year's two dates, every chart is drawn from what is there and says so when nothing is, and every control of a
page gets an answer.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dash")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))

import company_data as cd  # noqa: E402
from pages import company, dividends  # noqa: E402

from amw.runner import COMPANY, financial_statements  # noqa: E402

LEVEL, LAST = "level", "2029"
BLOCKS = ["annuities", "pensions", "whole life"]


@pytest.fixture(autouse=True)
def folders(company_folders, monkeypatch):
    monkeypatch.setattr(cd, "COMPANIES", company_folders)


def _lines(result, regime, block=COMPANY, scenario=LEVEL):
    x = financial_statements(result, regime, block).frame
    return x[x["scenario"] == scenario].set_index("year")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def test_the_folders_of_one_company_are_told_apart():
    assert cd.companies() == {"paying": "Sample life company (paying)", "both": "Sample life company (both)"}
    assert cd.companies("dividends") == {"paying": "Sample life company"}
    assert list(cd.blocks("both")) == [COMPANY, *BLOCKS] and cd.dates("both") == ["2026", "2027", "2028", LAST]


def test_two_valuation_dates_of_a_company_are_told_apart(company_folders, tmp_path, monkeypatch):
    for folder, date in (("then", "2025-12-31"), ("now", "2026-12-31")):
        shutil.copytree(company_folders / "paying", tmp_path / folder)
        about = json.loads((tmp_path / folder / "about.json").read_text(encoding="utf-8"))
        (tmp_path / folder / "about.json").write_text(json.dumps({**about, "valuation_date": date}), encoding="utf-8")
    monkeypatch.setattr(cd, "COMPANIES", tmp_path)
    assert cd.companies() == {"then": "Sample life company, 2025-12-31", "now": "Sample life company, 2026-12-31"}


@pytest.mark.parametrize("regime, ratio, target", [("us", "company_action_ratio", 4.0), ("bermuda", "bscr_ratio", 1.2)])
def test_capital_and_its_target_are_the_runs(small_company_run, regime, ratio, target):
    held, needed, _ = cd.CAPITAL_LINES[regime]
    for block in (COMPANY, "pensions"):
        rows, lines = cd.by_year("both", regime, block), _lines(small_company_run, regime, block)
        assert rows["scenario"].unique().tolist() == ["level", "up 3%"]
        rows = rows[rows["scenario"] == LEVEL]
        np.testing.assert_allclose(rows["held"], lines[held]); np.testing.assert_allclose(rows["needed"], lines[needed])
        np.testing.assert_allclose(rows["ratio"], lines[ratio]); np.testing.assert_allclose(rows["target"], target, rtol=1e-9)
        assert np.isnan(rows["net_income"].iloc[0])                                        # no year has passed at the valuation date
        np.testing.assert_allclose(rows["net_income"].iloc[1:], lines["net_income"].iloc[1:])


def test_statements_are_in_millions_with_ratios_in_percent(small_company_run):
    sheet, lines = cd.statement("both", "us", COMPANY, LEVEL, "balance sheet").set_index("label"), _lines(small_company_run, "us")
    assert list(sheet.columns) == ["total", "2026", "2027", "2028", LAST]
    assert sheet.at["Capital and surplus", LAST] == pytest.approx(lines.at[2029, "surplus"] / 1e6)
    assert (sheet.loc[~sheet["total"]].drop(columns="total").abs().max(axis=1) > 0).all()  # a line that is nothing is left out
    capital = cd.statement("both", "us", COMPANY, LEVEL, "capital").set_index("label")
    assert capital.at["RBC ratio (company action level), %", LAST] == pytest.approx(100.0 * lines.at[2029, "company_action_ratio"], abs=0.051)
    assert list(cd.statement("both", "us", COMPANY, LEVEL, "income statement").columns) == ["label", "total", "2027", "2028", LAST]


def test_the_headline_of_a_year(small_company_run):
    lines = _lines(small_company_run, "us")
    found = cd.headline("both", "us", COMPANY, LEVEL, LAST)
    assert found["Capital and surplus"] == pytest.approx(lines.at[2029, "surplus"])
    assert found["Net income"] == pytest.approx(lines.at[2029, "net_income"])
    assert np.isnan(cd.headline("both", "us", COMPANY, LEVEL, "2026")["Net income"])
    assert set(cd.checks("both")["Holds"]) == {"yes"} and cd.headline("both", "us", COMPANY, LEVEL, "1999") == {}


@pytest.mark.parametrize("regime", ["us", "bermuda"])
def test_what_the_blocks_save_adds_up(regime):
    saves = cd.saving("both", regime, LEVEL, LAST)
    assert saves["benefit"] == pytest.approx(saves["apart"] - saves["together"]) and saves["benefit"] > 0
    assert saves["benefit_share"] == pytest.approx(saves["benefit"] / saves["apart"])
    shares = cd.shares("both", regime, LEVEL, LAST)
    assert shares["block"].tolist() == BLOCKS
    assert shares["alone"].sum() == pytest.approx(saves["apart"]) and shares["average_share"].sum() == pytest.approx(saves["together"])
    assert cd.sources("both", regime, LEVEL, LAST)["benefit"].sum() == pytest.approx(saves["benefit"], abs=2.0)
    assert cd.saving_by_year("both", regime, LEVEL).set_index("date").at[LAST, "benefit"] == pytest.approx(saves["benefit"])
    assert cd.saving_by_size("both", regime, LEVEL, LAST).loc[1.0].to_numpy() == pytest.approx(shares["alone"] - shares["adds_last"])
    pairs = cd.pair_matrix("both", regime, LEVEL, LAST)
    assert pairs.notna().to_numpy().tolist() == [[True, False], [True, True]]              # each pair once
    share = cd.pair_matrix("both", regime, LEVEL, LAST, share=True)
    assert ((share >= 0) | share.isna()).all().all() and (share.max() < 1).all()


def test_a_run_takes_the_place_of_the_one_before(company_folders):
    left = {path.name for path in (company_folders / "both").iterdir()}
    assert "what_ifs.parquet" not in left and "notes.txt" in left


def test_a_what_if_is_compared_with_the_company_as_it_stands():
    assert cd.what_ifs("both", "us", COMPANY, LEVEL, LAST).empty and cd.what_if_figures("both", "us", COMPANY) == {}
    table = cd.what_ifs("paying", "us", COMPANY, LEVEL, LAST)
    assert table["what_if"].tolist() == ["as it stands", "mortality +10%", "expenses +10%"]
    changes = cd.what_if_changes(table, "surplus")
    assert changes["what_if"].tolist() == ["mortality +10%", "expenses +10%"]
    np.testing.assert_allclose(changes["change"], table["surplus"].iloc[1:] - table["surplus"].iloc[0])
    assert changes["change"].iloc[1] < 0 and cd.what_if_changes(table, "no such figure").empty


def test_the_parts_of_a_dividend_add_up_and_values_are_the_runs(small_company_paying):
    view = small_company_paying["us"].dividends
    for block in (COMPANY, "annuities"):
        rows = cd.year_ends("paying", "us", block, LEVEL)
        np.testing.assert_allclose(rows["distributable_earnings"], view[block].scenario(LEVEL)["distributable_earnings"])
        np.testing.assert_allclose(rows[list(cd.DIVIDEND_PARTS)].iloc[1:].sum(axis=1), rows["distributable_earnings"].iloc[1:], atol=1e-4)
        values = view[block].values.query("scenario == 'level' and discount_rate == 0.10").iloc[0]
        found = cd.value_at("paying", "us", block, LEVEL, 0.10)
        assert found["value_of_business"] == pytest.approx(values["value_of_business"])
        assert found["appraisal_value"] == pytest.approx(values["appraisal_value"])
    curve = cd.value_by_rate("paying", "us", COMPANY)
    assert list(curve.columns) == cd.dividend_scenarios("paying", "us") == ["level", "up 3%"]
    assert curve.loc[0.10, LEVEL] == pytest.approx(cd.value_at("paying", "us", COMPANY, LEVEL, 0.10)["value_of_business"])
    assert len(cd.value_table("paying", "us", 0.08)) == 4 * 2 and cd.dividend_scenarios("paying", "bermuda") == []


def test_a_valuation_during_a_year_has_two_dates_in_it(company_folders, tmp_path, monkeypatch):
    """The same tables as if valued on June 30: half a year to the first December 31."""
    folder = tmp_path / "june"
    shutil.copytree(company_folders / "paying", folder)
    about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    (folder / "about.json").write_text(json.dumps({**about, "valuation_date": "2026-06-30"}), encoding="utf-8")
    for file in folder.glob("*.parquet"):
        table = pd.read_parquet(file)
        if "month" in table:
            later = table["month"] > 0
            table.assign(month=table["month"] - 6 * later, year=table["year"] - later).to_parquet(file)
    monkeypatch.setattr(cd, "COMPANIES", tmp_path)
    assert cd.dates("june") == ["Jun 2026", "2026", "2027", "2028"]
    assert list(cd.statement("june", "us", COMPANY, LEVEL, "surplus account").columns) == ["label", "total", "2026", "2027", "2028"]
    assert np.isnan(cd.headline("june", "us", COMPANY, LEVEL, "Jun 2026")["Net income"]) and cd.saving("june", "us", LEVEL, "2026")
    assert cd.year_ends("june", "us", COMPANY, LEVEL)["date"].tolist() == cd.dates("june")
    company.build_layout(cd.companies()), dividends.build_layout(cd.companies("dividends"))


def test_a_run_that_leaves_some_of_bermudas_dates_out(company_folders, tmp_path, monkeypatch):
    """The same tables as if the run had left out the two year-ends in the middle: they cannot be chosen under Bermuda's rules, and the
    income since the date before says which years it covers."""
    folder = tmp_path / "fewer"
    shutil.copytree(company_folders / "both", folder)
    for name in ("statements", "diversification_pairs"):
        table = pd.read_parquet(folder / f"{name}.parquet")
        table[(table["regime"] == "us") | table["year"].isin([2026, 2029])].to_parquet(folder / f"{name}.parquet")
    monkeypatch.setattr(cd, "COMPANIES", tmp_path)
    assert cd.dates("fewer", "us") == cd.dates("fewer") == ["2026", "2027", "2028", LAST] and cd.dates("fewer", "bermuda") == ["2026", LAST]
    assert company._update_dates("fewer", "us", "2027")[1] == "2027" and company._update_dates("fewer", "bermuda", "2027")[1] == LAST
    us, bermuda = company._update_pairs("fewer", LEVEL, "2027", "dollars")
    assert us.children[-1].figure.data and bermuda.children[-1].figure.layout.annotations[0].text == "The run left this date out"
    assert list(cd.statement("fewer", "bermuda", COMPANY, LEVEL, "income statement").columns) == ["label", "total", "2027-2029"]
    assert list(cd.statement("fewer", "bermuda", COMPANY, LEVEL, "balance sheet").columns) == ["label", "total", "2026", LAST]
    assert "Net income, 2027-2029" in cd.headline("fewer", "bermuda", COMPANY, LEVEL, LAST)
    rows = cd.by_year("fewer", "bermuda", COMPANY)
    assert list(company.income_figure(rows[rows["scenario"] == LEVEL]).data[0].x) == ["2027-2029"]


# ---------------------------------------------------------------------------
# Charts and callbacks
# ---------------------------------------------------------------------------

def test_every_chart_of_the_company_page():
    rows, matrix = cd.by_year("both", "us", COMPANY), cd.pair_matrix("both", "us", LEVEL, LAST)
    one, table = rows[rows["scenario"] == LEVEL], cd.what_ifs("paying", "us", COMPANY, LEVEL, LAST)
    drawn = [company.capital_figure(one), company.ratio_figure(rows, LEVEL), company.income_figure(one), company.pair_figure(matrix, False, 0.0),
             company.pair_figure(matrix, True, 0.0), company.source_figure(cd.sources("both", "bermuda", LEVEL, LAST)),
             company.share_figure(cd.shares("both", "us", LEVEL, LAST)), company.together_figure(cd.saving_by_year("both", "us", LEVEL)),
             company.size_figure(cd.saving_by_size("both", "us", LEVEL, LAST)),
             company.change_figure(cd.what_if_changes(table, "ratio"), "ratio", "Capital ratio")]
    assert all(fig.data for fig in drawn)
    # the names of the scenarios, at the last date
    assert [note.x for note in company.ratio_figure(rows, LEVEL).layout.annotations] == [3, 3]
    close = pd.concat([one.assign(scenario="up 3%", ratio=one["ratio"] * 1.001), one])
    lower, upper = company.ratio_figure(close, LEVEL).layout.annotations
    assert (lower.text, upper.text) == (LEVEL, "up 3%") and upper.y > 1.05 * lower.y                             # moved up, clear of the other
    held = company.ratio_figure(cd.by_year("paying", "us", COMPANY), LEVEL)
    assert not held.data and "400% in every scenario and year" in held.layout.annotations[0].text               # dividends hold it at the target
    nothing = pd.DataFrame()
    empty = [company.capital_figure(nothing), company.ratio_figure(nothing, LEVEL), company.income_figure(pd.DataFrame({"net_income": [np.nan]})),
             company.pair_figure(nothing, False, 0.0), company.source_figure(nothing), company.share_figure(nothing),
             company.together_figure(nothing),
             company.size_figure(nothing), company.change_figure(nothing, "ratio", "Capital ratio")]
    assert all(not fig.data and fig.layout.annotations[0].text for fig in empty)


def test_every_chart_of_the_dividends_page():
    rows = cd.year_ends("paying", "us", COMPANY, LEVEL)
    parts = dividends.parts_figure(rows)
    np.testing.assert_allclose(sum(np.asarray(bar.y) for bar in parts.data), rows["distributable_earnings"].iloc[1:], atol=1e-4)
    assert dividends.dividend_figure(rows).data and dividends.capital_figure(rows).data and dividends.charge_figure(rows).data
    assert dividends.value_figure(cd.value_by_rate("paying", "us", COMPANY), 0.10).data
    nothing = pd.DataFrame()
    assert not any(fig.data for fig in (dividends.dividend_figure(nothing), dividends.parts_figure(nothing), dividends.capital_figure(nothing),
                                        dividends.charge_figure(nothing), dividends.value_figure(nothing, 0.1)))
    assert dividends.value_cards({}) == [] and len(dividends.value_cards(cd.value_at("paying", "us", COMPANY, LEVEL, 0.1))) == 6


def test_the_company_page_answers_its_controls():
    chosen = ("both", "bermuda", "pensions", LEVEL, LAST)
    cards, capital, ratio, income, statements, owner = company._update_statements(*chosen)
    assert len(cards) == 6 and capital.data and ratio.data and income.data and len(statements) == 4 and "Nothing is paid" in owner
    assert "Dividends page" in company._update_statements("paying", "us", COMPANY, LEVEL, LAST)[-1]
    assert len(company._update_pairs("both", LEVEL, LAST, "share")) == 2 and len(company._update_pairs("paying", LEVEL, LAST, "dollars")) == 1
    title, *charts, data, columns = company._update_diversification("both", "bermuda", LEVEL, LAST)
    assert "Bermuda" in title and all(fig.data for fig in charts) and len(data) == 3 and len(columns) == 6
    offered, first = company._update_figures("paying", "us", COMPANY, None)
    assert first == offered[0]["value"] == "above_requirement" and company._update_figures("paying", "us", COMPANY, "ratio")[1] == "ratio"
    assert company._update_figures("both", "us", COMPANY, "ratio") == ([], None)
    chart, data, _ = company._update_what_ifs("paying", "us", COMPANY, LEVEL, LAST, "ratio")
    assert chart.data and len(data) == 3 and "--what-ifs" in company._update_what_ifs(*chosen, None)[0].layout.annotations[0].text
    assert len(company._update_checks("both")[0]) == len(cd.checks("both"))
    assert company._update_choices("both")[0] == [{"label": label, "value": regime} for regime, label in cd.REGIMES.items()]
    # a choice this company lacks
    assert company._update_statements("paying", "bermuda", COMPANY, LEVEL, LAST) == (company.no_update,) * 6


def test_the_dividends_page_answers_its_controls():
    assert dividends._update_choices("paying")[1] == "us" and dividends._update_scenarios("paying", "us", "up 3%")[1] == "up 3%"
    assert dividends._update_scenarios("paying", "us",
                                       "gone")[1] == LEVEL and dividends._update_scenarios("paying", "bermuda", LEVEL)[0] is dividends.no_update
    *charts, data, columns, words = dividends._update_years("paying", "us", "annuities", LEVEL)
    assert all(fig.data for fig in charts) and [row["date"] for row in data] == cd.dates("paying") and "risk-based capital" in words
    cards, chart, data, columns = dividends._update_value("paying", "us", COMPANY, LEVEL, 10)
    assert len(cards) == 6 and chart.data and len(data) == 8 and {"id": "return_on_capital"}.items() <= columns[-1].items()
