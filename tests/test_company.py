"""
What these tests prove: a company of several blocks holds together in both regimes (Steps C1-C4,
F1-F4, V1-V4 and W1-W2).

A company file is read as it is written, and a setting it would ignore is refused. The company is
its blocks added up with the formula applied to the total. Statements reconcile with the capital
calculation and roll from one year-end to the next, with and without dividends, and lines are
rebuilt here from the monthly run. The benefit of diversification is the same from every side:
over all orders of the blocks, by source, and at other sizes. A what-if runs again only the blocks
it touches.

The company under test is three blocks of a thousand policies in eight cells each, whose cover ends within about twenty years.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetShock
from amw.core import AssumptionType, IncomeTax, PolicyExpense
from amw.projection import ProjectionEngine
from amw.runner import combine_rbc, market_rates
from amw.runner.bscr import combine_bscr, scale_bscr
from amw.runner.company import COMPANY, run_company
from amw.runner.company_files import default_companies_root, read_company
from amw.runner.company_tables import check_output, default_company_output, write_company
from amw.runner.diversification import _shapley, diversification, size_sensitivity
from amw.runner.statements import financial_statements, reconcile, years_covered
from amw.runner.what_if import AS_IS, WhatIf, read_what_ifs, run_what_ifs, standard_what_ifs

BLOCKS = ("annuities", "pensions", "whole life")


@pytest.fixture(scope="module")
def small(small_company):
    return small_company


@pytest.fixture(scope="module")
def both(small_company_run):
    return small_company_run


@pytest.fixture(scope="module")
def paying(small_company_paying):
    return small_company_paying


# ---------------------------------------------------------------------------
# Reading a company
# ---------------------------------------------------------------------------

def test_the_sample_company_is_what_its_file_says():
    company = read_company("sample")
    assert list(company.blocks) == ["annuities", "pensions", "whole life", "long-term care"]
    assert company.valuation_date == "2026-12-31" and company.years == 10 and company.rbc.issuers == company.bscr.issuers == 500
    assert company.income_tax == IncomeTax() and company.imr_limits is not None                       # on unless the file says otherwise
    assert all(block.basis.policy_expense is not None and block.cover == 1.05 for block in company.blocks.values())
    level, up = company.scenarios["level"], company.scenarios["up 3%"]
    np.testing.assert_allclose(up.spot_rates[0], level.spot_rates[0])                               # every scenario starts from today's curve
    np.testing.assert_allclose(up.spot_rates[24] - level.spot_rates[24], 0.03)
    assert level.spreads.keys() == up.spreads.keys()


def _written(folder, **changes):
    """The sample company's file with changes, in a folder of its own."""
    source = default_companies_root() / "sample" / "2026-12-31"
    given = {**json.loads((source / "company.json").read_text()), **changes}
    for block in given["blocks"].values():
        block.update({key: str(source / block[key]) for key in ("model_points", "assets", "assumption_set") if key in block})
    (folder / "company.json").write_text(json.dumps(given))
    return folder


def test_settings_in_a_company_file(tmp_path):
    given = json.loads((_written(tmp_path) / "company.json").read_text())["blocks"]
    given["annuities"].update(multipliers={"mortality": 1.05, "lapse": 0.9}, policy_expense={"per_policy": 100.0, "inflation": 0.03}, cover=None)
    company = read_company(_written(tmp_path, blocks=given, income_tax=False, years=5, rbc={"target_ratio": 7.0},
                                    dividends={"discount_rates": [0.09]}))
    block = company.blocks["annuities"]
    assert block.basis.overlays[AssumptionType.MORTALITY] == 1.05 and block.basis.overlays[AssumptionType.LAPSE] == 0.9
    assert block.basis.policy_expense == PolicyExpense(100.0, 0.03) and block.cover is None
    assert company.income_tax is None and company.years == 5 and company.rbc.target_ratio == 7.0 and company.dividends.discount_rates == (0.09,)
    for changes, words in (({"incom_tax": {}}, "unknown setting \\['incom_tax'\\]"), ({"rbc": {"target": 8}}, "rbc: unknown setting \\['target'\\]"),
                           ({"blocks": {"a": {"product": "myga"}}}, "it needs \\['model_points', 'assets'\\]"),
                           ({"blocks": {COMPANY: given["annuities"]}}, "cannot be called 'company'")):
        with pytest.raises(ValueError, match=words):
            read_company(_written(tmp_path, **changes))
    with pytest.raises(FileNotFoundError, match="No company.json"):
        read_company("not there")


def test_blocks_on_two_dates_are_refused(small):
    late = small.blocks["pensions"].model_points.assign(valuation_date="2027-12-31")
    with pytest.raises(ValueError, match="valued on one date"):
        run_company(small.with_block("pensions", model_points=late), ("us",))
    with pytest.raises(ValueError, match="Regimes are any of"):
        run_company(small, ("canada",))


# ---------------------------------------------------------------------------
# The company and its statements
# ---------------------------------------------------------------------------

def test_the_company_is_its_blocks_with_the_formula_on_the_total(both, small):
    us, bermuda = both["us"].capital, both["bermuda"].capital
    assert list(us) == [*BLOCKS, COMPANY] == list(bermuda)
    pd.testing.assert_frame_equal(us[COMPANY].frame, combine_rbc([us[b] for b in BLOCKS], small.rbc).frame)
    pd.testing.assert_frame_equal(bermuda[COMPANY].frame, combine_bscr([bermuda[b] for b in BLOCKS], small.bscr).frame)
    for column in ("market_value", "best_estimate"):
        np.testing.assert_allclose(bermuda[COMPANY].frame[column], sum(bermuda[b].frame[column] for b in BLOCKS))
    assert (us[COMPANY].frame["total_adjusted_capital"] >= sum(us[b].frame["total_adjusted_capital"] for b in BLOCKS) - 1e-6).all()


def test_statements_reconcile_in_both_regimes(both):
    checks = reconcile(both)
    assert checks["holds"].all() and len(checks) == 4 * 4 * 2 + 3
    assert set(checks["name"]) == {*BLOCKS, COMPANY} and set(checks["regime"]) == {"us", "bermuda"}
    broken = dataclasses.replace(both, regimes={"us": dataclasses.replace(both["us"], capital={
        k: dataclasses.replace(v, frame=v.frame.assign(total_adjusted_capital=v.frame["total_adjusted_capital"] + 1000.0))
        for k, v in both["us"].capital.items()})})
    assert not reconcile(broken)["holds"].all()                                                     # it can fail


def test_a_block_opens_with_its_own_balances(both, small):
    """Its IMR is on the first balance sheet and released in equal parts. The acquisition expense of past years is deducted by the block
    that capitalized it and by no other: by the end of 2026, 30 of the 180 months for 2024 and 18 for 2025."""
    for name in BLOCKS:
        assert both["us"].alm[name].scenario("level")["imr_balance"].iloc[0] == small.blocks[name].opening_imr
    opening = financial_statements(both, "us").frame.query("scenario == 'level' and year == 2026").iloc[0]
    assert opening["imr_liability"] == pytest.approx(600_000.0 - 250_000.0)                              # one asset, one liability: netted
    cash = both["us"].alm["annuities"].assets["level"].frame.query("asset_id == 'cash'").set_index("month")
    np.testing.assert_allclose(cash.loc[1:30, "imr_amortization"], 20_000.0)
    assert abs(cash.loc[31:, "imr_amortization"]).max() < 1e-6

    left = both["us"].alm["annuities"].scenario("level")["undeducted_acquisition_expense"]
    assert left.iloc[0] == pytest.approx(2.0e6 * 150 / 180 + 0.9e6 * 162 / 180)
    estimated = dataclasses.replace(small.blocks["annuities"], opening_acquisition_expense=None)
    without = run_company(dataclasses.replace(small, blocks={**small.blocks, "annuities": estimated}, years=1), ("us",), workers=3)
    for name in ("pensions", "whole life"):
        assert without["us"].alm[name].scenario("level")["undeducted_acquisition_expense"].iloc[0] == pytest.approx(
            both["us"].alm[name].scenario("level")["undeducted_acquisition_expense"].iloc[0], abs=1e-6)


def test_the_lines_come_from_the_monthly_run(both):
    """The second year of the pensions, line by line from the months of the run."""
    run = both["us"].alm["pensions"]
    year, rows = slice(12, 24), run.scenario("up 3%")
    liability, assets = run.liability_of("up 3%").iloc[year], run.assets["up 3%"].total_by_month().iloc[13:25]
    s = financial_statements(both, "us", "pensions").frame.query("scenario == 'up 3%' and year == 2028").iloc[0]
    for line in ("annuity_payment", "lump_sum", "maint_expense", "premium"):
        assert s[line] == pytest.approx(liability[line].sum())
    for line in ("investment_income", "investment_expense", "default_loss"):
        assert s[line] == pytest.approx(assets[line].sum())
    assert s["net_income"] == pytest.approx(rows["net_income"].iloc[year].sum())
    assert s["reserve_increase"] == pytest.approx(rows["total_reserve"].iloc[24] - rows["total_reserve"].iloc[12])
    assert s["surplus"] == pytest.approx(rows["surplus"].iloc[24]) and s["invested_assets"] == pytest.approx(rows["asset_book_value"].iloc[24])
    economic = financial_statements(both, "bermuda", "pensions").frame.query("scenario == 'up 3%' and year == 2028").iloc[0]
    assert economic["total_assets"] == pytest.approx(rows["asset_market_value"].iloc[24])
    assert economic["current_tax"] == pytest.approx(rows["current_tax"].iloc[year].sum())
    assert economic["unrealized_gains"] == pytest.approx((rows["asset_market_value"] - rows["asset_book_value"]).iloc[[12, 24]].diff().iloc[1])


def test_a_statement_as_a_table(both):
    s = financial_statements(both, "us")
    sheet, income = s.table("balance sheet", "level", 1e6), s.table("income statement", "level", 1e6)
    # the valuation date closes no year
    assert sheet.columns.tolist() == [2026, 2027, 2028, 2029] and income.columns.tolist() == [2027, 2028, 2029]
    assert sheet.index[-1] == "Capital and surplus" and "Collateralized mortgage obligations" not in sheet.index       # none are held
    assert sheet.loc["Total assets"].tolist() == pytest.approx((sheet.loc["Total liabilities"] + sheet.loc["Capital and surplus"]).tolist())
    assert income.loc["Net gain from operations"].tolist() == pytest.approx(
        (income.loc["Total revenue"] - income.loc["Total benefits and expenses"] - income.loc["Less: federal income tax"]).tolist())
    ratio = s.table("capital", "level", 1e6).loc["RBC ratio (authorized control level)"]
    assert ratio.tolist() == pytest.approx(both["us"].capital[COMPANY].scenario("level")["rbc_ratio"].tolist())        # a ratio is not in millions
    for statement, scenario in (("cash flow", "level"), ("capital", "down")):
        with pytest.raises(KeyError):
            s.table(statement, scenario)


def test_the_years_a_column_covers():
    assert years_covered([2026, 2027, 2028], [0, 12, 24]) == [2027, 2028]
    assert years_covered([2026, 2027, 2031], [0, 12, 60]) == [2027, "2028-2031"]
    assert years_covered([2026, 2026, 2027], [0, 6, 18]) == [2026, 2027]                              # valued on June 30
    assert years_covered([2026, 2028], [0, 30]) == ["2026-2028"] and years_covered([2026], [0]) == []


def test_bermuda_at_chosen_year_ends(both, small):
    """The figures of the full run at those dates, with the income of the years between added up."""
    alone = dataclasses.replace(small, blocks={"whole life": small.blocks["whole life"]}, scenarios={"level": small.scenarios["level"]})
    chosen = run_company(alone, ("bermuda",), workers=6, bermuda_years=(2029,))
    assert chosen.bermuda_years == (2026, 2029)                                                                   # the valuation date is always there
    ours, full = financial_statements(chosen, "bermuda", "whole life"), financial_statements(both, "bermuda", "whole life")
    every = full.frame.query("scenario == 'level'").reset_index(drop=True)
    for column in ("total_assets", "best_estimate", "risk_margin", "capital", "bscr"):
        np.testing.assert_allclose(ours.frame[column], every[column].iloc[[0, 3]], rtol=1e-6, err_msg=column)
    for column in ("premium", "death_benefit", "investment_income", "net_income"):
        assert ours.frame[column].iloc[1] == pytest.approx(every[column].iloc[1:].sum(), rel=1e-6), column
    assert ours.table("income statement", "level").columns.tolist() == ["2027-2029"]
    assert ours.table("balance sheet", "level").columns.tolist() == [2026, 2029] and reconcile(chosen)["holds"].all()
    with pytest.raises(ValueError, match="no year-end \\[2040\\]: it covers 2026 to 2029"):                               # before anything runs
        run_company(alone, ("bermuda",), bermuda_years=(2040,))
    with pytest.raises(ValueError, match="at every year-end"):
        run_company(alone, ("bermuda",), dividends=True, bermuda_years=(2029,))


# ---------------------------------------------------------------------------
# Diversification
# ---------------------------------------------------------------------------

def test_the_average_share_by_hand():
    """Three blocks that need 6, 8 and 10 alone, 10, 14 and 15 in pairs and 18 together."""
    needed = {frozenset(k): np.array([v]) for k, v in {"a": 6.0, "b": 8.0, "c": 10.0, "ab": 10.0, "ac": 14.0, "bc": 15.0, "abc": 18.0}.items()}
    # a: first of three 6 (twice), after b 2, after c 4, last 3 (twice)
    assert _shapley(needed, "abc", "a")[0] == pytest.approx((2 * 6 + 2 + 4 + 2 * 3) / 6)
    assert sum(_shapley(needed, "abc", name)[0] for name in "abc") == pytest.approx(18.0)


@pytest.mark.parametrize("regime", ["us", "bermuda"])
def test_the_benefit_is_the_same_from_every_side(both, regime):
    found = diversification(both, regime)
    first = next(iter(found.company["measure"]))
    company = found.company[found.company["measure"] == first]
    needs = both[regime].capital
    np.testing.assert_allclose(company["apart"], sum(needs[b].frame[first] for b in BLOCKS))
    np.testing.assert_allclose(company["together"], needs[COMPANY].frame[first])
    assert (company["benefit"] > 0).all()
    by_block = found.by_block[found.by_block["measure"] == first].groupby(["scenario", "month"], sort=False)
    np.testing.assert_allclose(by_block["average_share"].sum(), company["together"])
    np.testing.assert_allclose(by_block["benefit"].sum(), company["benefit"])
    np.testing.assert_allclose(found.sources.groupby(["scenario", "month"], sort=False)["benefit"].sum(), company["benefit"], rtol=1e-9)
    pair = found.matrix("level", 2027)
    assert (pair.to_numpy() == pair.to_numpy().T).all() and (np.diag(pair) == 0).all()
    two = (combine_rbc if regime == "us" else combine_bscr)([needs["pensions"], needs["whole life"]],
                                                            getattr(both.company, "rbc" if regime == "us" else "bscr"))
    alone = [needs[b].scenario("level").set_index("year").loc[2027, first] for b in ("pensions", "whole life")]
    assert pair.loc["pensions", "whole life"] == pytest.approx(sum(alone) - two.scenario("level").set_index("year").loc[2027, first])
    # in the US the source of a mortality and a longevity block together is that the two offset
    if regime == "us":
        offset = found.at("sources", "level", 2026).set_index("source")["benefit"]
        assert offset["Mortality against longevity"] > 0


@pytest.mark.parametrize("regime", ["us", "bermuda"])
def test_a_block_at_other_sizes(both, regime):
    sizes = size_sensitivity(both, regime, "pensions", (0.0, 1.0, 2.0))
    first = "required_capital" if regime == "us" else "target_capital"
    whole = both[regime].capital[COMPANY].frame[first].to_numpy()
    np.testing.assert_allclose(sizes.loc[sizes["size"] == 1.0, "together"], whole)
    none = sizes[sizes["size"] == 0.0]
    np.testing.assert_allclose(none["together"], none["others"])
    double = sizes[sizes["size"] == 2.0]
    assert (double["together"].to_numpy() > whole).all() and (double["benefit"] > 0).all()
    if regime == "bermuda":
        scaled = scale_bscr(both["bermuda"].capital["pensions"], 2.0).frame
        for column in ("market_value", "best_estimate", "risk_margin", "longevity", "capital"):                       # nothing here depends on size
            np.testing.assert_allclose(scaled[column], 2.0 * both["bermuda"].capital["pensions"].frame[column], rtol=1e-9)
    with pytest.raises(KeyError, match="No block"):
        size_sensitivity(both, regime, "cars")


# ---------------------------------------------------------------------------
# What if
# ---------------------------------------------------------------------------

def test_a_what_if_runs_again_only_what_it_touches(both):
    longer = WhatIf("pensioners live longer", {"mortality": 0.8}, blocks=["pensions"])
    twice = WhatIf("twice the pensions", size=2.0, blocks=["pensions"])
    found = run_what_ifs(dataclasses.replace(both, regimes={"us": both["us"]}), [longer, twice])
    changed = found.results["pensioners live longer"]
    assert changed["us"].alm["annuities"] is both["us"].alm["annuities"] and changed["us"].alm["pensions"] is not both["us"].alm["pensions"]
    table = found.table("us", "level", 2029, unit=1e6)
    assert table.index.tolist() == [AS_IS, "pensioners live longer", "twice the pensions"]
    assert table.loc["pensioners live longer", "surplus"] < table.loc[AS_IS, "surplus"]                          # more is paid out
    assert found.table("us", "level", 2026).loc["pensioners live longer", "reserves"] == pytest.approx(             # reserves are locked in
        found.table("us", "level", 2026).loc[AS_IS, "reserves"])
    change = found.changes("us", "level", 2029, unit=1e6)
    assert change.loc["twice the pensions", "reserves"] == pytest.approx(
        both["us"].alm["pensions"].scenario("level")["total_reserve"].iloc[36] / 1e6)
    # projecting twice the policies gives what scaling what they are charged on does
    double = size_sensitivity(both, "us", "pensions", (2.0,)).query("scenario == 'level' and year == 2029")["together"].iloc[0]
    assert table.loc["twice the pensions", "requirement"] * 1e6 == pytest.approx(double, rel=1e-6)


def test_what_a_what_if_changes(small):
    dearer = WhatIf("dearer", expenses=1.2, expense_inflation=0.01, blocks=["annuities"]).apply(small)
    was, now = small.blocks["annuities"].basis.policy_expense, dearer.blocks["annuities"].basis.policy_expense
    assert now.per_policy == pytest.approx(1.2 * was.per_policy * (1 + was.inflation) ** (2026 - was.base_year)) and now.base_year is None
    assert now.inflation == was.inflation + 0.01 and now.share_of_account_value == pytest.approx(1.2 * was.share_of_account_value)
    assert dearer.blocks["pensions"] is small.blocks["pensions"]
    stressed = small.with_block("annuities", basis=small.blocks["annuities"].basis.stressed("x", {AssumptionType.MORTALITY: 1.05}))
    basis = WhatIf("m", {"mortality": 0.9}, mortality_improvement=0.01).apply(stressed).blocks["annuities"].basis
    # on top of the block's own multiple
    assert basis.overlays[AssumptionType.MORTALITY] == pytest.approx(0.945) and basis.mortality_improvement == 0.01
    twice = WhatIf("twice", size=2.0).apply(small).blocks["annuities"]
    assert twice.opening_imr == 1.2e6 and twice.opening_acquisition_expense == {2024: 4.0e6, 2025: 1.8e6}
    up = WhatIf("up", market=AssetShock("s", rate_shift=0.01)).apply(small)
    np.testing.assert_allclose(up.scenarios["level"].spot_rates, small.scenarios["level"].spot_rates + 0.01)
    assert WhatIf("none", settings={"income_tax": None}).apply(small).income_tax is None
    for bad, error in ((dict(assumptions={"mortalty": 1.1}), ValueError), (dict(size=0.0), ValueError),
                       (dict(assumptions={"lapse": -1.0}), ValueError)):
        with pytest.raises(error):
            WhatIf("bad", **bad)
    with pytest.raises(ValueError, match="no block \\['cars'\\]"):
        WhatIf("bad", blocks=["cars"]).apply(small)


def test_what_ifs_in_a_company_file(tmp_path):
    assert [w.name for w in read_what_ifs("sample")] == [w.name for w in standard_what_ifs()]
    own = [{"name": "bad year", "assumptions": {"mortality": 1.2}, "market": {"rate_shift": -0.01, "default_multiplier": 3.0},
            "blocks": ["whole life"]},
           {"name": "no tax, lower target", "income_tax": False, "rbc": {"target_ratio": 7.0}}]
    first, second = read_what_ifs(_written(tmp_path, what_ifs=own))
    assert first.assumptions == {"mortality": 1.2} and first.market.default_multiplier == 3.0 and first.blocks == ["whole life"]
    assert second.settings["income_tax"] is None and second.settings["rbc"].target_ratio == 7.0
    with pytest.raises(ValueError, match="what-if 'x': unknown setting \\['assumption'\\]"):
        read_what_ifs(_written(tmp_path, what_ifs=[{"name": "x", "assumption": {}}]))


# ---------------------------------------------------------------------------
# With dividends, and written out
# ---------------------------------------------------------------------------

def test_a_company_that_pays_out_what_it_can(paying, small):
    view, target = paying["us"], small.rbc.target_ratio
    company = view.capital[COMPANY].frame
    np.testing.assert_allclose(company["total_adjusted_capital"], target * company["authorized_control_level"], rtol=1e-3)
    assert reconcile(paying)["holds"].all()                                                         # dividends included
    s = financial_statements(paying, "us").frame.query("scenario == 'level'")
    np.testing.assert_allclose(s["dividend"].iloc[1:], view.dividends[COMPANY].scenario("level")["distributable_earnings"].iloc[1:])
    np.testing.assert_allclose(view.dividends[COMPANY].frame["surplus_held"], company["total_adjusted_capital"])
    # inside the company the blocks hold their share of its requirement, so the parts still add up to it
    found = diversification(paying, "us")
    np.testing.assert_allclose(found.company["together"], company["required_capital"], rtol=1e-9)
    # the company opens short of its target, so the owner puts the difference in on the first day
    opening, first = paying.before_dividends["us"].capital[COMPANY].frame.iloc[0], view.dividends[COMPANY].frame.iloc[0]
    assert opening["total_adjusted_capital"] < opening["required_capital"] and first["distributable_earnings"] < 0
    assert first["surplus_before"] == pytest.approx(opening["total_adjusted_capital"])


def test_the_tables_written_for_the_dashboard(paying, tmp_path):
    what_ifs = run_what_ifs(paying, [WhatIf("half", size=0.5, blocks=["annuities"])])
    folder = write_company(paying, what_ifs, tmp_path / "new" / "folder")
    assert {p.stem for p in folder.glob("*.parquet")} == {
        "statements", "checks", "policies", "assets", "what_ifs", "dividends",
        *(f"diversification_{n}" for n in ("company", "by_block", "pairs", "sources", "sizes"))}
    assert json.loads((folder / "about.json").read_text())["blocks"] == list(BLOCKS)
    lines = pd.read_parquet(folder / "statements.parquet")
    one = lines.query("regime == 'us' and block == 'company' and statement == 'surplus account' and line == 'surplus' and scenario == 'level'")
    np.testing.assert_allclose(one["value"], paying["us"].capital[COMPANY].scenario("level")["total_adjusted_capital"])
    assert set(pd.read_parquet(folder / "what_ifs.parquet")["what_if"]) == {AS_IS, "half"}
    with pytest.raises(ValueError, match="need a company that paid them"):
        run_what_ifs(paying.before_dividends, [], dividends=True)


def test_results_never_take_the_place_of_other_files(small_company_run, tmp_path):
    """A run writes `policies` and `assets`: names that a company's own files could have."""
    (tmp_path / "policies.parquet").write_text("the user's own")
    with pytest.raises(ValueError, match="has files that are not a run's results"):
        write_company(small_company_run, folder=tmp_path)
    assert (tmp_path / "policies.parquet").read_text() == "the user's own"
    with pytest.raises(ValueError, match="is a file"):
        check_output(tmp_path / "policies.parquet")
    assert check_output(tmp_path / "new") == tmp_path / "new"
    assert default_company_output("Acme Life & Annuity (NY)", "2026-12-31").name == "acme-life-annuity-ny-2026-12-31"
    assert default_company_output("&", "2026-12-31").name == "company-2026-12-31"
    assert default_company_output("Société Générale", "2025-12-31").name == "société-générale-2025-12-31"


# ---------------------------------------------------------------------------
# What a run reports does not depend on how long it is
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["annuities", "pensions", "whole life", "long-term care"])
def test_a_short_run_reports_what_a_long_one_does(name):
    """Every column of the first two years, the last month's increase in reserves included, from a
    run of two years and from one of five."""
    company = read_company("sample")
    block = company.blocks[name]
    points = block.model_points.iloc[::60].reset_index(drop=True)
    basis = dataclasses.replace(block.basis, market=market_rates(company.base_scenario))
    short, long = (ProjectionEngine(horizon_months=n).project(points, basis, product=block.product).frame for n in (24, 60))
    long = long[long["month"] < 24].reset_index(drop=True)
    assert list(short.columns) == list(long.columns) and len(short) == len(long) == 24 * len(points)
    for column in short.columns.drop(["model_point_id", "month"]):
        if short[column].dtype.kind == "f":
            np.testing.assert_allclose(short[column], long[column], rtol=1e-9, atol=1e-6, err_msg=column)
