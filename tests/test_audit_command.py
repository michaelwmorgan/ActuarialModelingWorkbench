"""
What these tests prove: `python -m amw.audit` writes the workbooks asked for, for the blocks, regimes and years asked for, with the
reserve workbook of each block's product, and picks policies of different kinds for them; and that no formula of theirs is too long to follow. That
each workbook ties to the engine is for its own tests; with Excel installed the command says so for every one it writes, and names the policies for
which one does not.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from openpyxl import load_workbook

from amw.audit import __main__ as command
from amw.audit import Recalculated, excel_is_installed
from amw.runner import read_company
from workbook_cells import hard_to_follow


@pytest.fixture()
def company(small_company, tmp_path, monkeypatch):
    """The small company with some long-term care, in place of one read from a folder, and its workbooks in a folder of the test's own."""
    care = read_company("sample").blocks["long-term care"]
    old = care.model_points.sort_values("issue_age", ascending=False).head(3).assign(maturity_age=95).reset_index(drop=True)
    given = replace(small_company, blocks={"annuities": small_company.blocks["annuities"], "long-term care": replace(care, model_points=old)},
                    scenarios={"level": small_company.scenarios["level"]})
    monkeypatch.setattr(command, "read_company", lambda name: given)
    monkeypatch.setattr(command, "default_company_output", lambda name: tmp_path)
    return tmp_path / "excel"


def _files(folder):
    return sorted(path.name for path in folder.glob("*.xlsx"))


def _hard_to_follow(folder):
    return [line for path in folder.glob("*.xlsx") for line in hard_to_follow(path)][:5]


def test_everything_but_dividends_is_written_unless_asked(company, capsys):
    command.main(["small", "--years", "1", "--months", "12", "--policies", "2", "--workers", "2", *([] if excel_is_installed() else ["--no-check"])])
    assert _files(company) == ["annuity_reserve_annuities.xlsx", "bermuda_capital.xlsx", "bermuda_statements.xlsx", "bond_values_annuities.xlsx",
                               "bond_values_long-term_care.xlsx", "ltc_projection_long-term_care.xlsx", "ltc_reserve_long-term_care.xlsx",
                               "us_capital.xlsx", "us_statements.xlsx"]
    assert not _hard_to_follow(company)
    said = capsys.readouterr().out
    assert said.count("ties to the engine" if excel_is_installed() else "see its Check sheet") == 9 and "DIFFERS" not in said
    if excel_is_installed():
        assert "ties to the engine for every policy (2)" in said and "ties to the engine for every policy and scenario (2)" in said
    titles = {name: load_workbook(company / f"{name}.xlsx", read_only=True).worksheets[0]["A1"].value
              for name in ("annuity_reserve_annuities", "ltc_projection_long-term_care", "ltc_reserve_long-term_care", "bond_values_long-term_care")}
    assert list(titles.values()) == [f"Sample life company: {what}" for what in ("annuities, 2 policies", "long-term care, 2 policies",
                                                                                 "long-term care, 2 policies", "bonds of long-term care")]


def test_only_what_is_asked_for_is_written(company, capsys):
    command.main(["small", "--only", "bonds", "dividends", "--blocks", "annuities", "--regimes", "us", "--years", "1", "--months", "12", "--workers",
                  "2", "--no-check"])
    assert _files(company) == ["bond_values_annuities.xlsx", "us_dividends.xlsx"]
    assert not _hard_to_follow(company)
    with pytest.raises(SystemExit):
        command.main(["small", "--blocks", "pensions"])
    assert "no block ['pensions']" in capsys.readouterr().err
    command.main(["small", "--only", "whole_life", "--no-check"])
    assert "Nothing to write: none of these blocks has what" in capsys.readouterr().out


def test_each_product_has_its_reserve_workbook(tmp_path, monkeypatch, capsys):
    """Two policies of each of the sample company's other blocks."""
    given = read_company("sample")
    blocks = {name: replace(block, model_points=command.some_policies(block.model_points, 2, block.product.name))
              for name, block in given.blocks.items() if name in ("whole life", "pensions")}
    monkeypatch.setattr(command, "read_company", lambda name: replace(given, blocks=blocks))
    monkeypatch.setattr(command, "default_company_output", lambda name: tmp_path)
    command.main(["sample", "--only", "whole_life", "annuity", "pension", *([] if excel_is_installed() else ["--no-check"])])
    assert _files(tmp_path / "excel") == ["pension_reserve_pensions.xlsx", "whole_life_reserve_whole_life.xlsx"]
    assert not _hard_to_follow(tmp_path / "excel")
    said = capsys.readouterr().out
    if excel_is_installed():
        assert "ties to the engine for every policy (2)" in said and "ties to the engine for every policy and scenario (6)" in said


def test_a_policy_that_does_not_tie_is_named(monkeypatch, tmp_path):
    path, found = tmp_path / "a.xlsx", dict(path=tmp_path / "a.xlsx", verdict="ties", errors=[], cells={}, by="Excel")
    lines = pd.DataFrame({"what": ["Reserve"], "difference": [0.0], "size": [1.0], "share": [0.0], "result": ["ties"]})
    monkeypatch.setattr(command, "recalculate", lambda path, trials: Recalculated(check=lines, tried=["ties", "differs"], **found))
    points = pd.DataFrame({"model_point_id": ["p1", "p2", "p3"]})
    assert command._verdict(path, command._every_choice(points)) == "DIFFERS: see its Check sheet  for p3"
    assert command._every_choice(points[:2], ["level", "up"]) == [
        {"Chosen_policy": "p1", "Chosen_scenario": "up"}, {"Chosen_policy": "p2", "Chosen_scenario": "level"},
        {"Chosen_policy": "p2", "Chosen_scenario": "up"}]


def test_a_company_that_cannot_be_read_is_named():
    with pytest.raises(SystemExit, match="Nothing was written. No company.json in not there"):
        command.main(["not there"])


def test_a_workbook_that_does_not_cover_a_block_is_passed_over(company, small_company, monkeypatch, capsys):
    """Without a table of claim costs there is no reserve workbook; the others are written, and the reason is given."""
    given = command.read_company("small")
    care = given.blocks["long-term care"]
    built_up = replace(care.basis, reserve_basis=replace(care.basis.reserve_basis, claim_cost_reserve=False))
    monkeypatch.setattr(command, "read_company", lambda name: replace(given, blocks={"long-term care": replace(care, basis=built_up)}))
    command.main(["small", "--only", "ltc", "--policies", "1", "--no-check"])
    assert _files(company) == ["ltc_projection_long-term_care.xlsx"]
    said = capsys.readouterr().out
    assert "ltc_reserve_long-term_care.xlsx               not written. The workbook needs a reserve on a table of claim costs" in said


def test_an_open_workbook_is_passed_over_and_any_name_makes_a_file(company, monkeypatch, capsys):
    given = command.read_company("small")
    named = {"LTC (NY) 2004/05": given.blocks["long-term care"], "LTC: NY 2004-05": given.blocks["annuities"],
             "ltc ny 2004-05": given.blocks["annuities"]}
    monkeypatch.setattr(command, "read_company", lambda name: replace(given, blocks=named))
    monkeypatch.setattr(command, "is_open_elsewhere", lambda path: "projection" in path.name or "reserve" in path.name)
    command.main(["small", "--only", "ltc", "bonds", "--months", "2", "--no-check"])
    assert _files(company) == ["bond_values_LTC_NY_2004-05_2.xlsx", "bond_values_LTC_NY_2004_05.xlsx", "bond_values_ltc_ny_2004-05_3.xlsx"]
    assert capsys.readouterr().out.count("not written. Another program has it open") == 2


def test_policies_of_different_kinds_are_picked():
    points = pd.DataFrame({"status": ["active"] * 8 + ["claim"] * 2, "benefit_period_months": [36, 60] * 5, "issue_age": range(50, 60)})
    picked = command.some_policies(points, 4, "ltc")
    assert len(picked) == 4 and set(picked["status"]) == {"active", "claim"} and set(picked["benefit_period_months"]) == {36, 60}
    assert len(command.some_policies(points, 50, "ltc")) == 10 and picked["issue_age"].is_unique


def test_the_rarest_kinds_are_picked_too():
    """10 of the sample's 1,000 certificates have no life left and 82 can take a lump sum: eight certificates are enough for some of every kind."""
    blocks = read_company("sample").blocks
    census = command.some_policies(blocks["pensions"].model_points, 8, "prt")
    for column in ("member_status", "certain_period_years", "survivor_percentage", "lump_sum_share", "early_retirement_reduction"):
        assert set(census[column].fillna(-1.0)) == set(blocks["pensions"].model_points[column].fillna(-1.0)), column
    life = command.some_policies(blocks["whole life"].model_points, 6, "whole_life")
    assert set(life["issue_date"].dt.year // 10) == {200, 201, 202} and set(life["premium_mode"]) == {1, 2, 4, 12}
    assert set(life["premium_paying_years"].isna()) == {True, False}               # paid for life, and for a number of years
