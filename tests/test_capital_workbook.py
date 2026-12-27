"""
What these tests prove: the two capital workbooks work out risk-based capital and Bermuda solvency capital as the engine does. Their
formulas, evaluated by a program that knows nothing of the engine, tie to it for every block, the company, what blocks save each
other and where the saving comes from; and a size or a rule changed in the workbook gives what the engine gives on the same change.

The company is the small one of `conftest.py`, whose assets name their issuers. Two of its blocks at two dates are enough for the
formula library, which is slow; Excel, where it is installed, works out all of it.
"""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from amw.assets import default_strategy
from amw.assets.bscr import bscr_assets
from amw.assets.rbc import asset_risk
from amw.audit import capital, capital_inputs, excel_is_installed, recalculate, write_bermuda_capital, write_us_capital
from amw.runner.alm import operating_cash_flow
from amw.runner.bscr import combine_bscr, scale_bscr
from amw.runner.company import COMPANY
from amw.runner.rbc import combine_rbc, scale_rbc

from workbook_cells import HEADINGS, line_cell

WRITE = {"us": write_us_capital, "bermuda": write_bermuda_capital}
COMBINE, SCALE = {"us": combine_rbc, "bermuda": combine_bscr}, {"us": scale_rbc, "bermuda": scale_bscr}
NEEDED = {"us": "required_capital", "bermuda": "target_capital"}
TABLES = ("frame", "exposures", "by_issuer", "by_year", "by_counterparty")
REGIMES = pytest.mark.parametrize("regime", ["us", "bermuda"])


@pytest.fixture(scope="module", autouse=True)
def fewer_rows():
    """Two sizes to try and two empty rows for assets: fewer formulas for the library to load."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capital, "SIZES", (0.5, 2.0))
        patch.setattr(capital_inputs, "SPARE_ASSETS", 2)
        yield


def _rules(company, regime):
    return company.rbc if regime == "us" else company.bscr


def _part_of(result, regime, blocks, dates, change=lambda part, run: (part, run)):
    """The first scenario and dates of some of a company's blocks in one regime, each after `change`. The Bermuda risk margin looks
    six years ahead only, in the engine's figures too."""
    view, name = result[regime], next(iter(result.company.scenarios))
    months = np.sort(view.capital[COMPANY].frame["month"].unique())[:dates]

    def cut(part):
        rows = {f.name: (t := getattr(part, f.name))[(t["scenario"] == name) & t["month"].isin(months)].reset_index(drop=True) for f in fields(part)
                if f.name in TABLES}
        if regime == "bermuda":
            rows["by_year"] = rows["by_year"][rows["by_year"]["ahead"] < 6].reset_index(drop=True)
        return COMBINE[regime]([replace(part, **rows)], part.rules)
    changed = {block: change(cut(view.capital[block]), view.alm[block]) for block in blocks}
    parts = {block: part for block, (part, _) in changed.items()}
    company = replace(result.company, blocks={b: result.company.blocks[b] for b in blocks}, scenarios={name: result.company.scenarios[name]})
    whole = COMBINE[regime](list(parts.values()), _rules(company, regime))
    return replace(result, company=company,
                   regimes={regime: replace(view, alm={b: run for b, (_, run) in changed.items()}, capital={**parts, COMPANY: whole})})


@pytest.fixture(scope="module")
def workbooks(small_company_run, tmp_path_factory):
    """Two blocks at two dates in each regime: the part of the company's results and its workbook."""
    folder = tmp_path_factory.mktemp("capital")
    parts = {regime: _part_of(small_company_run, regime, ("annuities", "pensions"), 2) for regime in WRITE}
    return {regime: (part, WRITE[regime](folder / f"{regime}.xlsx", part)) for regime, part in parts.items()}


@REGIMES
def test_the_formulas_tie_to_the_engine(workbooks, regime):
    part, path = workbooks[regime]
    done = recalculate(path, with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    sizes = done.check.set_index("what")["size"]
    assert sizes["Capital needed at the target"] == pytest.approx(part[regime].capital[COMPANY].frame[NEEDED[regime]].max())
    named = "Charge on the ten largest again" if regime == "us" else "Concentration"
    assert (sizes[[named, "What each pair saves", "Where the saving comes from"]] > 1e5).all()


@REGIMES
def test_changed_sizes_and_rules_give_what_the_engine_gives(workbooks, regime):
    """Half of one block and twice the other at the second date, with another number of issuers and another choice in the formula."""
    part, path = workbooks[regime]
    name, value, rule = {"us": ("Target_ratio", 6.0, {"target_ratio": 6.0}),
                         "bermuda": ("Operational_risk", 0.15, {"operational_risk": 0.15})}[regime]
    needed = line_cell(path, "Summary", "Capital needed at the target")
    line = f"{needed}:E{needed.split('!B')[1]}"
    done = recalculate(path, change={"Year_end": pd.Timestamp("2027-12-31"), "Size_1": 0.5, "Size_2": 2.0, "Company_issuers": 40.0, name: value},
                       read=[line], with_excel=False)
    rules = replace(_rules(part.company, regime), issuers=40, **rule)
    scaled = [SCALE[regime](one, size) for one, size in zip(part[regime].block_capital().values(), (0.5, 2.0))]

    def at_date(blocks):
        frame = COMBINE[regime](blocks, rules).frame
        return frame.loc[frame["month"] == 12, NEEDED[regime]].item()
    alone = [at_date([one]) for one in scaled]
    np.testing.assert_allclose(done.cells[line].ravel().astype(float), [*alone, sum(alone), at_date(scaled)], rtol=1e-12)


@REGIMES
def test_small_holdings_added_up_give_the_same_capital(small_company_run, regime, tmp_path, monkeypatch):
    """Every asset cut into three unequal holdings of different issuers, with few of them listed: the rest are added up by class and
    rating, and the ten largest names and the number of issuers still come out right."""
    monkeypatch.setattr(capital_inputs, "HOLDINGS_LISTED", 1)
    shares = {"a": 0.5, "b": 0.3, "c": 0.2}

    def cut(part, run):
        scenario, months = part.frame["scenario"].iloc[0], part.frame["month"].to_numpy()
        whole, held = run.asset_inventory[run.asset_inventory["asset_class"] != "cash"], run.assets[scenario].frame
        amounts = [c for c in held.select_dtypes("number") if c != "month"]
        opening = held["asset_id"].isin(whole["asset_id"])
        inventory = pd.concat([run.asset_inventory.drop(whole.index), *(
            whole.assign(asset_id=whole["asset_id"] + k, issuer=whole["asset_id"] + k, **{c: whole[c] * s for c in ("par", "book_value")})
            for k, s in shares.items())], ignore_index=True)
        pieces = [held[opening].assign(asset_id=held["asset_id"] + k, **{c: held[c] * s for c in amounts}) for k, s in shares.items()]
        assets = replace(run.assets[scenario], frame=pd.concat([held[~opening], *pieces], ignore_index=True))
        run = replace(run, asset_inventory=inventory, assets={scenario: assets})
        given = (assets, inventory, (run.inputs["strategy"] or default_strategy()).templates, months,
                 part.factors, operating_cash_flow(assets)[months])
        if regime == "us":
            found = asset_risk(*given)
            part = replace(part, by_issuer=found.exposures.assign(scenario=scenario), exposures=part.exposures.assign(issuers=float(found.issuers)))
        else:
            part = replace(part, by_counterparty=bscr_assets(*given, part.rules.cash_rating).exposures.assign(scenario=scenario))
        return COMBINE[regime]([part], part.rules), run
    path = WRITE[regime](tmp_path / "many.xlsx", _part_of(small_company_run, regime, ("annuities", "pensions"), 1, cut))
    assets = load_workbook(path)["Assets"]
    column = next(cell.column for cell in assets[HEADINGS] if cell.value == "Names it stands for")
    stands_for = [assets.cell(row, column).value for row in range(HEADINGS + 1, assets.max_row + 1)]
    assert sum(1 for names in stands_for if names and names > 1) >= 2                       # some rows stand for many names
    done = recalculate(path, with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()


def test_a_company_of_one_block(small_company_run, tmp_path):
    done = recalculate(write_us_capital(tmp_path / "one.xlsx", _part_of(small_company_run, "us", ("whole life",), 1)), with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
@REGIMES
def test_excel_itself_ties_for_the_whole_company(small_company_run, regime, tmp_path):
    """Three blocks and two scenarios, as written and at another scenario, date and block to size."""
    path = WRITE[regime](tmp_path / "whole.xlsx", small_company_run)
    for change in ({}, {"Scenario": "up 3%", "Year_end": pd.Timestamp("2029-12-31"), "Sized_block": "whole life"}):
        done = recalculate(path, change=change)
        assert done.by == "Excel" and done.errors == [] and done.ties, done.check.to_string()


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_when_dividends_are_paid(small_company_paying, tmp_path):
    done = recalculate(write_us_capital(tmp_path / "paying.xlsx", small_company_paying))
    assert done.errors == [] and done.ties, done.check.to_string()


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_a_workbook_open_in_another_program_is_not_worked_out(workbooks):
    _, path = workbooks["us"]
    with open(path, "rb"), pytest.raises(PermissionError, match="Close it there first"):
        recalculate(path)
