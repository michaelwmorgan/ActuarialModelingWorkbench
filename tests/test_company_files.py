"""What these tests prove: a setting of `company.json` that cannot be right is refused before anything is run, with where it is and what
it must be. No percentage is taken for a fraction, in any setting of any kind, and none that is misspelled or of another kind is passed over.
Policies are read from a plain file or a folder, in any of the formats."""

from __future__ import annotations

import json
from dataclasses import fields
from typing import get_type_hints

import pandas as pd
import pytest

from amw.assets import AssetShock
from amw.core import PolicyExpense, write_valuation_run
from amw.runner import WhatIf, read_company, read_what_ifs
from amw.runner.company_files import _BLOCK_SETTINGS, _COMPANY_SETTINGS, RULES, _in_words, default_companies_root

SAMPLE = default_companies_root() / "sample" / "2026-12-31"


@pytest.fixture()
def written(tmp_path):
    """A function that writes the sample company's annuities with one setting changed (`None`: left out), and gives the folder."""
    given = json.loads((SAMPLE / "company.json").read_text())
    block = given["blocks"]["annuities"]
    block.update({key: str(SAMPLE / block[key]) for key in ("model_points", "assets", "assumption_set")})
    given = {**given, "blocks": {"annuities": block}}

    def write(*path, value):
        at = given
        for name in path[:-1]:
            at = at.setdefault(name, {})
        if value is None:
            del at[path[-1]]
        else:
            at[path[-1]] = value
        (tmp_path / "company.json").write_text(json.dumps(given))
        return tmp_path
    return write


BLOCK = ("blocks", "annuities")


@pytest.mark.parametrize("path, value, says", [
    (("blocks",), None, r"it needs \['blocks'\]"),
    (("blocks",), [], "`blocks` must be settings by name in braces, and it is \\[\\]"),
    (BLOCK, "myga", "`blocks` must be settings by name in braces"),
    ((*BLOCK, "cover"), "105%", "block 'annuities': `cover` must be a number, or null, and it is \"105%\""),
    ((*BLOCK, "cover"), 105, "such as 1.05 for 105%, and it is 105"),
    ((*BLOCK, "covr"), 1.05, r"unknown setting \['covr'\]. It takes \['assets', 'assumption_set', 'cover'"),
    ((*BLOCK, "product"), "fia", "product 'fia' is not registered"),
    ((*BLOCK, "product"), "prt", "its product is 'prt', and its policy file has \\['myga'\\]"),
    ((*BLOCK, "assumption_set"), "anuity", "Assumption set 'anuity' not found"),
    ((*BLOCK, "multipliers"), {"mortality": "110%"}, "`multipliers` must be names in braces, each with a number"),
    ((*BLOCK, "multipliers"), {"mortality": 110}, "multipliers: `mortality` must be a multiple such as 1.1 for 10% more"),
    ((*BLOCK, "multipliers"), {"mortalty": 1.1}, "multipliers: no projection reads the assumption"),
    ((*BLOCK, "policy_expense"), {"inflation": 0.02}, r"policy_expense: it needs \['per_policy'\]"),
    ((*BLOCK, "policy_expense"), {"per_policy": 65, "inflation": 2.5}, "`inflation` must be a rate a year as a fraction"),
    ((*BLOCK, "prior_year_premium"), -5, "`prior_year_premium` must be an amount of 0 or more"),
    ((*BLOCK, "opening_imr"), "1.5m", "`opening_imr` must be a number, and it is \"1.5m\""),
    ((*BLOCK, "opening_imr_months"), 0, "`opening_imr_months` must be a whole number of months, at least 1, and it is 0"),
    ((*BLOCK, "opening_acquisition_expense"), {"2025": -5}, "`opening_acquisition_expense` must be an amount of 0 or more"),
    (("income_tax", "opening_acquisition_expense"), {"2025": 1e6}, "The acquisition expense of past years is a block's"),
    ((*BLOCK, "model_points"), "annuty.csv", "no policy file or folder 'annuty.csv' in"),
    ((*BLOCK, "assets"), "bonds.csv", "There is no file .*bonds.csv"),
    (("years",), "ten", "`years` must be a whole number, and it is \"ten\""),
    (("years",), 0, "1 to 100 years, not 0"),
    (("income_tax",), True, "income_tax: it must be settings by name in braces, and it is true"),
    (("rbc",), {"target_ratio": "400%"}, "rbc: `target_ratio` must be a number"),
    (("rbc",), {"target_ratio": 400}, "rbc: `target_ratio` must be a multiple of the authorized control level, such as 8"),
    (("bscr",), {"retail": "yes"}, "bscr: `retail` must be true or false, and it is \"yes\""),
    (("bscr",), {"cash_rating": "Baa2"}, "`cash_rating` has \\['Baa2'\\], which is not a rating as Standard & Poor's writes them"),
    (("dividends",), {"discount_rates": 0.1}, "`discount_rates` must be a list in brackets, each a number, and it is 0.1"),
    (("dividends",), {"discount_rates": [8, 10]}, "`discount_rates` must be a rate as a fraction, such as 0.1 for 10%, and it is 8"),
    (("dividends",), {"bermuda_target": 120}, "such as 1.2 for 120%, and it is 120"),
    (("imr_limits",), {"liquidity_losses_to_income_from": "soon"}, "imr_limits: .*soon"),
    (("investment_expenses",), {"rates": {"bonds": 0.001}}, r"`rates` has \['bonds'\], which is not an asset class"),
    (("prepayment",), {"structured_cpr": {"cbms": 0.1}}, r"`structured_cpr` has \['cbms'\]"),
    (("sba_rules",), {"sellable_types": ["bonds"]}, r"Unknown SBA types \['bonds'\]"),
    (("scenarios",), {"treasury_month": "1950-01"}, "There are no Treasury rates for 1950-01: the file has 1953-04 to"),
    (("scenarios",), {}, r"scenarios: it needs \['treasury_month'\]"),
    (("scenarios",), {"set": "mine"}, "No economic scenario set at"),
    (("scenarios",), {"set": "illustrative", "names": ["base", "upp"]}, r"has no scenario \['upp'\]. It has \['base', "),
    (("scenarios", "shifts"), {"up": 3}, "`shifts` must be a change of a yearly rate as a fraction, such as 0.01 for 1%, and it is 3"),
    (("scenarios", "shifts"), {}, "`shifts` needs at least one"),
    (("scenarios", "floor"), 0.25, "`floor` must be a rate as a fraction, such as 0.0025 for 0.25%"),
])
def test_a_setting_that_cannot_be_right_is_refused(written, path, value, says):
    with pytest.raises((ValueError, FileNotFoundError), match=f"^company.json.*{says}"):
        read_company(written(*path, value=value))


@pytest.mark.parametrize("what_if, says", [
    ("up", "`what_ifs` must be a list in brackets, each settings by name in braces"),
    ({"size": 2.0}, r"what-if 1: it needs \['name'\]"),
    ({"name": "x", "size": 200}, "what-if 'x': `size` must be a multiple such as 1.1 for 10% more"),
    ({"name": "x", "mortality_improvement": 1}, "`mortality_improvement` must be a change of a yearly rate"),
    ({"name": "x", "market": 0.01}, "`market` must be settings by name in braces, or null, and it is 0.01"),
    ({"name": "x", "market": {"rate_shift": -1}}, "what-if 'x': market: `rate_shift` must be a change of a yearly rate"),
    ({"name": "x", "market": {"spread_shift": "1%"}}, "`spread_shift` must be a number, or names in braces, each with a number"),
    ({"name": "x", "market": {"term_shift": [["10y", 0.01]]}}, "`term_shift` must be a list in brackets, each a list"),
    ({"name": "x", "blocks": "annuities"}, "`blocks` must be a list in brackets, each text in quotes, or null"),
    ({"name": "x", "rbc": {"target": 7}}, r"what-if 'x': rbc: unknown setting \['target'\]"),
])
def test_a_what_if_that_cannot_be_right_is_refused(written, what_if, says):
    with pytest.raises(ValueError, match=f"^company.json.*{says}"):
        read_what_ifs(written("what_ifs", value=[what_if]))


def test_a_what_if_that_does_not_fit_the_company_is_refused(written):
    company = read_company(written("years", value=5))
    for what_if, says in ((WhatIf("x", blocks=["cars"]), r"the company has no block \['cars'\]. It has \['annuities'\]"),
                          (WhatIf("x", cover=110), "such as 1.05 for 105%, and it is 110"),
                          (WhatIf("x", market=AssetShock("wider", spread_shift={"Baa": 0.01})), r"`spread_shift` has \['Baa'\]")):
        with pytest.raises(ValueError, match=f"What-if 'x': .*{says}"):
            what_if.apply(company)


@pytest.mark.parametrize("kind", [*RULES.values(), PolicyExpense], ids=lambda kind: kind.__name__)
def test_no_percentage_is_taken_for_a_fraction(kind):
    """Every setting whose usual value is a fraction, with 100 times that. (How closely dividends are solved for is not one.)"""
    needed = {"per_policy": 65.0} if kind is PolicyExpense else {}
    shares = {f.name: f.default for f in fields(kind) if isinstance(f.default, float) and 0.0 < f.default < 1.0 and f.name != "tolerance"}
    for name, usual in shares.items():
        kind(**needed, **{name: usual})
        with pytest.raises(ValueError, match=f"`{name}` must be"):
            kind(**needed, **{name: 100.0 * usual})


def test_every_setting_is_of_a_kind_that_can_be_checked():
    known = {**_COMPANY_SETTINGS, **_BLOCK_SETTINGS}
    for kind in (*RULES.values(), PolicyExpense, AssetShock):
        known.update({f"{kind.__name__}.{name}": declared for name, declared in get_type_hints(kind).items()})
    unread = {name for name, declared in known.items() if not _in_words(declared)}
    assert unread == {"notes", "policy_expense", *RULES}                       # a note can be anything, and the others are read by `read_options`


def test_a_block_brings_its_own_balances(written):
    """A file can only have the years of past acquisition expense as text."""
    company = read_company(written("blocks", "annuities", "opening_acquisition_expense", value={"2024": 1000000, "2025": 2.5e6}))
    assert company.blocks["annuities"].opening_acquisition_expense == {2024: 1e6, 2025: 2.5e6}
    assert company.block_income_tax("annuities").opening_acquisition_expense == {2024: 1e6, 2025: 2.5e6}
    company = read_company(written("blocks", "annuities", "opening_imr", value=-1.5e6))
    engine = company.block_asset_engine("annuities")
    assert (engine.opening_imr, engine.opening_imr_months) == (-1.5e6, 60) and engine.horizon_months == company.asset_engine().horizon_months


def test_policies_are_read_from_a_file_or_a_folder(written, tmp_path):
    """The same policies as the sample's CSV file, a parquet file, a workbook and a folder with a manifest, each beside the `company.json`."""
    expected = read_company(written("years", value=5)).blocks["annuities"].model_points
    source = pd.read_csv(SAMPLE / "policies" / "annuities.csv")
    source.to_parquet(tmp_path / "annuities.parquet", index=False)
    source.to_excel(tmp_path / "annuities.xlsx", index=False)
    write_valuation_run("in_force", source, root=tmp_path, manifest={"valuation_date": "2026-12-31"})
    for name in ("annuities.parquet", "annuities.xlsx", "in_force"):
        found = read_company(written(*BLOCK, "model_points", value=name)).blocks["annuities"].model_points
        pd.testing.assert_frame_equal(found, expected, check_dtype=False)
    pd.DataFrame().to_csv(tmp_path / "annuities.txt")
    with pytest.raises(ValueError, match="annuities.txt is not a .csv, .parquet or .xlsx file"):
        read_company(written(*BLOCK, "model_points", value="annuities.txt"))
