"""
What these tests prove: the statements workbook carries each block's balance sheet forward from the opening one, works out its income
tax and gives the statements that the engine gives, in both regimes. Its formulas, evaluated by a program that knows nothing of the
engine, tie to it for every line, block and month; so they do for a block that files its own tax return with losses to carry back and
forward and assets whose tax basis is not their book value. A changed input goes through income, tax and surplus as it should.

The company is the small one of `conftest.py`, mostly two of its blocks over two years.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from openpyxl import load_workbook

from amw.audit import excel_is_installed, recalculate, write_statements
from amw.runner import COMPANY, read_company, run_company
from amw.runner.statements import financial_statements

from workbook_cells import column_cells, line_cell


def _part(company, blocks, years, scenario="level", **more):
    """Some of a company's blocks, in one scenario and for fewer years."""
    return replace(company, blocks={b: company.blocks[b] for b in blocks}, scenarios={scenario: company.scenarios[scenario]}, years=years, **more)


@pytest.fixture(scope="module")
def two_blocks(small_company):
    return run_company(_part(small_company, ("annuities", "whole life"), 1), workers=2)


@pytest.mark.parametrize("regime", ("us", "bermuda"))
def test_the_formulas_tie_to_the_engine(two_blocks, regime, tmp_path):
    done = recalculate(write_statements(tmp_path / f"{regime}.xlsx", two_blocks, regime), with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    sizes, us = done.check.set_index("what")["size"], regime == "us"
    company = financial_statements(two_blocks, regime, COMPANY).frame
    assert sizes["Net income" if us else "Net income on the economic balance sheet"] >= abs(company["net_income"]).max() * (1 - 1e-9)
    assert sizes["Total assets" if us else "Total assets at market value"] == pytest.approx(company["total_assets"].max())
    by_month = [f"{block}, month by month: {what}" for block in two_blocks.blocks for what in ("assets at book value", "IMR", "current tax",
                                                                                               "net income")]
    assert (sizes[["Total benefits and expenses", *by_month]] > 1e3).all()


def test_tax_returns_with_losses_tie(small_company, tmp_path):
    """Every block files its own return. Rates rise: the pensions sell assets bought below book value at a gain, then at a loss that is carried
    back, and the annuities have operating losses to use later. Rates fall: the whole life uses a capital loss of the year before."""
    blocks = {}
    for name, shares in (("annuities", (0.90, 1.05)), ("pensions", (0.85, 0.85)), ("whole life", (1.0, 1.0))):
        assets = small_company.blocks[name].assets
        basis = np.where(assets["asset_class"] == "cash", np.nan, assets["book_value"] * np.linspace(*shares, len(assets)))
        blocks[name] = replace(small_company.blocks[name], assets=assets.assign(tax_basis=basis, tax_exempt=np.arange(len(assets)) % 5 == 0))
    scenarios = {"up 3%": small_company.scenarios["up 3%"], "down 2%": read_company("sample").scenarios["down 2%"]}
    result = run_company(replace(small_company, blocks=blocks, scenarios=scenarios, years=2,
                                 income_tax=replace(small_company.income_tax, stand_alone=True)), ("us",), workers=3)
    assets = {(name, scenario): run.assets[scenario] for name, run in result["us"].alm.items() for scenario in scenarios}
    assert assets["pensions", "up 3%"].tax_years["capital_losses_carried_back"].max() > 1e5
    assert assets["whole life", "down 2%"].tax_years["capital_losses_used"].max() > 1e4
    assert assets["annuities", "up 3%"].income_tax["operating_losses_used"].max() > 1e4
    path = write_statements(tmp_path / "alone.xlsx", result, "us")
    for scenario in scenarios:
        done = recalculate(path, change={"Scenario": scenario}, with_excel=False)
        assert done.errors == [] and done.ties, scenario + "\n" + done.check.to_string()


@pytest.mark.parametrize("regime, held", (("us", "Capital and surplus"), ("bermuda", "Economic capital and surplus")))
def test_a_changed_claim_goes_through_tax_and_surplus(two_blocks, regime, held, tmp_path):
    """$1,000 more of surrenders in a month costs the company 79 cents on the dollar by year-end, with the tax on it back."""
    path = write_statements(tmp_path / f"{regime}.xlsx", two_blocks, regime)
    claims = column_cells(path, "annuities inputs", "Surrender benefits", 6).split(":")[1]                          # the fifth month's
    before = load_workbook(path)["annuities inputs"][claims].value
    income, tax = ("Net income", "Less: federal income tax") if regime == "us" else ("Net income on the economic balance sheet", "Less: current tax")
    changes = {"Surrender benefits": 1000.0, tax: -210.0, income: -790.0, "Cash (borrowed when negative)": -790.0, held: -790.0}
    cells = {line: "{}:D{}".format(at := line_cell(path, "Side by side", line), at.split("!B")[1]) for line in changes}
    was, now = (recalculate(path, change=change, read=list(cells.values()), with_excel=False).cells
                for change in ({}, {f"annuities inputs!{claims}": before + 1000.0}))
    for line, change in changes.items():
        np.testing.assert_allclose((now[cells[line]] - was[cells[line]]).astype(float).ravel(), [change, 0.0, change], atol=1e-6, err_msg=line)


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
@pytest.mark.parametrize("regime", ("us", "bermuda"))
def test_excel_gives_the_same_for_the_whole_company(small_company_run, regime, tmp_path):
    path = write_statements(tmp_path / f"{regime}.xlsx", small_company_run, regime)
    done = recalculate(path, trials=[{"Scenario": "up 3%", "Business": "pensions"}])
    assert done.errors == [] and done.ties, f"{done.tried}\n{done.check.to_string()}"
