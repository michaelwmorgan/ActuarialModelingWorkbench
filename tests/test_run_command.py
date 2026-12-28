"""What these tests prove: `python -m amw.runner <folder>` takes a company from the files of a folder, CSV or Excel, to the figures that a
run in Python gives, leaving out a policy that has lapsed; and when something in the folder cannot be right it says what and where in one
sentence, before anything is run."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.runner import financial_statements
from amw.runner.__main__ import main


@pytest.fixture(scope="module")
def files(tmp_path_factory, small_company):
    """The small company as a company would send it. One policy file is a workbook, and another has a policy that has lapsed."""
    folder = tmp_path_factory.mktemp("company")
    blocks = {}
    for name, block in small_company.blocks.items():
        policies = block.model_points.rename(columns={"model_point_id": "policy_number"}).drop(columns="product")
        blocks[name] = {"product": block.product.name, "model_points": f"{name}.csv", "assets": f"{name} assets.csv", "cover": block.cover,
                        "assumption_set": str(block.basis.provider.library.dir), "opening_imr": block.opening_imr,
                        "opening_imr_months": block.opening_imr_months, "opening_acquisition_expense": block.opening_acquisition_expense}
        if name == "pensions":
            blocks[name]["model_points"] = "pensions.xlsx"
            policies.to_excel(folder / "pensions.xlsx", index=False)
        else:
            if name == "whole life":
                policies = pd.concat([policies, policies.tail(1).assign(policy_number="old", status="Lapsed")])
            policies.to_csv(folder / f"{name}.csv", index=False, date_format="%m/%d/%Y")
        block.assets.to_csv(folder / f"{name} assets.csv", index=False)
    given = {"name": "A company", "years": 3, "blocks": blocks, "rbc": {}, "bscr": {},
             "scenarios": {"treasury_month": "2026-11", "credit_set": "illustrative", "shifts": {"level": 0.0, "up 3%": 0.03}},
             "what_ifs": [{"name": "deaths +10%", "assumptions": {"mortality": 1.1}, "blocks": ["whole life"]}]}
    (folder / "company.json").write_text(json.dumps(given))
    return folder


def test_results_do_not_go_among_a_companys_files(files):
    with pytest.raises(SystemExit, match="Nothing was run. .* has files that are not a run's results"):
        main([str(files), "--regimes", "us", "--out", str(files)])


def _changed(files, folder, *path, value):
    """The company in another folder, with one setting changed."""
    given = json.loads((files / "company.json").read_text())
    for block in given["blocks"].values():
        block.update({key: str(files / block[key]) for key in ("model_points", "assets")})
    at = given
    for name in path[:-1]:
        at = at.setdefault(name, {})
    at[path[-1]] = value
    (folder / "company.json").write_text(json.dumps(given))
    return folder


def test_a_folder_of_files_gives_what_a_run_in_python_gives(files, small_company_run, tmp_path, capsys):
    main([str(files), "--regimes", "us", "--what-ifs", "--workers", "6", "--out", str(tmp_path / "out")])
    said = capsys.readouterr().out
    assert "Note: Left out 1 model points that are no longer in force (1 lapsed)." in said
    assert "A company, valued at 2026-12-31: annuities, pensions, whole life" in said
    assert "United States: statutory surplus and risk-based capital (level, $ millions)" in said and "Bermuda" not in said
    assert "What if, at the end of 2029 ($ millions)" in said and "deaths +10%" in said and "DIFFER" not in said
    held, _, checks = [line for line in said.splitlines() if "checks of the statements hold" in line][0].split()[:3]
    assert held == checks

    written = pd.read_parquet(tmp_path / "out" / "statements.parquet").query("block == 'company' and regime == 'us'")
    expected = financial_statements(small_company_run, "us").frame
    for statement, line in (("balance sheet", "total_liabilities"), ("balance sheet", "surplus"), ("capital", "required_capital")):
        found = written[(written["statement"] == statement) & (written["line"] == line)].set_index(["scenario", "month"])["value"]
        np.testing.assert_allclose(found[pd.MultiIndex.from_frame(expected[["scenario", "month"]])], expected[line], rtol=1e-9)
    assert {path.name for path in (tmp_path / "out").iterdir()} >= {"about.json", "checks.parquet", "policies.parquet", "what_ifs.parquet"}


@pytest.mark.parametrize("path, value, says", [
    (("blocks", "annuities", "model_points"), "annuty.csv", "block 'annuities': no policy file or folder 'annuty.csv' in"),
    (("rbc", "target_ratio"), "400%", "rbc: `target_ratio` must be a number, and it is \"400%\""),
    (("rbc", "year"), 2031, "The RBC factors held run from year-end 2023 to 2026, not 2031"),
    (("what_ifs",), [{"name": "x", "blocks": ["cars"]}], "What-if 'x': the company has no block \\['cars'\\]"),
    (("what_ifs",), [{"name": "x", "rbc": {"year": 2031}}], "The RBC factors held run from year-end 2023 to 2026, not 2031"),
    (("what_ifs",), [{"name": "x"}, {"name": "x"}], "a name of its own"),
])
def test_a_mistake_in_the_settings_is_named_before_the_run(files, tmp_path, path, value, says):
    with pytest.raises(SystemExit, match=f"Nothing was run. .*{says}"):
        main([str(_changed(files, tmp_path, *path, value=value)), "--what-ifs"])


@pytest.mark.parametrize("options, says", [
    (["--bermuda-years", "2040"], r"The run has no year-end \[2040\]: it covers 2026 to 2029"),
    (["--bermuda-years", "2028", "--dividends"], "Dividends are measured at every year-end"),
    (["--years", "0"], "A company is projected for 1 to 100 years, not 0"),
])
def test_options_that_do_not_fit_are_named_before_the_run(files, options, says):
    with pytest.raises(SystemExit, match=f"Nothing was run. {says}"):
        main([str(files), *options])


def test_a_mistake_in_a_file_is_named_before_the_run(files, tmp_path):
    bonds = pd.read_csv(files / "annuities assets.csv")
    bonds.assign(par=bonds["par"].astype(object).where(bonds.index > 0, "1,000")).to_csv(tmp_path / "bonds.csv", index=False)
    with pytest.raises(SystemExit, match=r"block 'annuities': assets \(.*bonds.csv\): `par` must be an amount .* has '1,000'"):
        main([str(_changed(files, tmp_path, "blocks", "annuities", "assets", value=str(tmp_path / "bonds.csv")))])
    bonds.assign(rating="A--").to_csv(tmp_path / "bonds.csv", index=False)
    with pytest.raises(SystemExit, match="block 'annuities', assets: .* no credit spread for rating 'A--'"):
        main([str(tmp_path)])
    (tmp_path / "company.json").write_text("{'name': }")
    with pytest.raises(SystemExit, match="company.json: Expecting property name"):
        main([str(tmp_path), "--review"])


def test_the_review_says_when_the_capital_factors_of_the_year_are_not_held(files, tmp_path, capsys):
    main([str(_changed(files, tmp_path, "rbc", "year", value=2031)), "--review"])
    assert "United States: The RBC factors held run from year-end 2023 to 2026, not 2031" in capsys.readouterr().out
