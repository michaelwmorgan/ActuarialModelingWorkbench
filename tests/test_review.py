"""
What these tests prove: the review of a company's files (`python -m amw.runner <company> --review`)
says what is in them. Its totals are the files' own; a misspelled column is found, and named in a
warning when the company is read; a blank or missing column is listed with what stands in for it,
only where it matters; an assumption factor that the policies lack the column for is listed.

What it goes by is complete: every column that the engine reads from a policy file is declared by a
product, and the data dictionary describes every one.

Back-trace: `amw.runner.review`; `docs/guide.md`; `docs/data-dictionary.md`.
"""

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from amw.assets import AssetSchema
from amw.core import PRODUCT_REGISTRY, ModelPointSchema
from amw.runner import read_company, review_company
from amw.runner.__main__ import main
from amw.runner.company_files import default_companies_root, likely_misspelled
from amw.runner.review import _figures

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = default_companies_root() / "sample" / "2026-12-31"


@pytest.fixture()
def folder_of(tmp_path):
    """Two blocks of thirty records each, in a folder as a company would send it, and a function that rewrites it."""
    source = SAMPLE
    given = json.loads((source / "company.json").read_text())
    given["blocks"] = {name: {**given["blocks"][name], "model_points": f"in_force/{name}", "assets": f"{name}.csv",
                              "assumption_set": str(source / given["blocks"][name]["assumption_set"])}
                       for name in ("annuities", "long-term care")}

    def write(policies=lambda name, frame: frame, assets=lambda name, frame: frame, **block):
        for name, file in (("annuities", "annuities.csv"), ("long-term care", "long_term_care.csv")):
            folder = tmp_path / "in_force" / name
            folder.mkdir(parents=True, exist_ok=True)
            points = pd.read_csv(source / "policies" / file)
            points = points.sort_values("issue_date").iloc[::34].reset_index(drop=True)
            policies(name, points).to_csv(folder / "model_points.csv", index=False)
            (folder / "manifest.json").write_text(json.dumps({"valuation_date": "2026-12-31", "model_points_file": "model_points.csv"}))
            assets(name, pd.read_csv(source / "assets" / file)).to_csv(tmp_path / f"{name}.csv", index=False)
            given["blocks"][name].update(block)
        (tmp_path / "company.json").write_text(json.dumps(given))
        return tmp_path
    return write


def _finding(review, block, file, column):
    found = review.columns.query("block == @block and file == @file and column == @column")
    return tuple(found[["finding", "records", "taken_as"]].iloc[0]) if len(found) else None


def test_the_totals_are_the_files_own(folder_of):
    folder = folder_of()
    review = review_company(folder)
    for name, amount in (("annuities", "account_value"), ("long-term care", "benefit_monthly")):
        points, assets = pd.read_csv(folder / "in_force" / name / "model_points.csv"), pd.read_csv(folder / f"{name}.csv")
        figures = review.blocks[name]
        assert figures["records"] == figures["policies"] == str(len(points)) and figures["records with no amount"] == 0
        assert figures["amount in force"] == amount and figures["amount in force ($)"] == pytest.approx((points["count"] * points[amount]).sum())
        assert figures["annual premium ($)"] == pytest.approx((points["count"] * points.get("annual_premium", 0.0)).sum())
        assert figures["issued"] == f"{points['issue_date'].min()[:4]} to {points['issue_date'].max()[:4]}"
        assert figures["on claim"] == (points.get("status", pd.Series(dtype=str)) == "claim").sum()
        assert figures["assets at par ($)"] == figures["assets at book ($)"] == assets["par"].sum() and figures["statutory reserve ($)"] > 0
        held = assets[assets["asset_class"] != "cash"]
        coupon, years = ((held["par"] * held[column]).sum() / held["par"].sum() for column in ("coupon_rate", "maturity_months"))
        assert figures["average coupon"] == f"{coupon:.2%}" and figures["average years to maturity"] == f"{years / 12:.1f}"
        # at par, twice-yearly coupons yield a little more than the coupon rate, and monthly ones more again
        assert coupon < float(figures["average book yield"].rstrip("%")) / 100 < 1.05 * coupon
        assert float(figures["book value / reserve"]) == pytest.approx(assets["par"].sum() / figures["statutory reserve ($)"], abs=0.005)
    assert review.company.name in review.text() and "long-term care" in review.text()


def test_the_reserve_is_the_one_a_run_opens_with(small_company, small_company_run):
    """The same block, taken by the review's one-month projection and by a whole run (the whole life net of its deferred premiums)."""
    for name, block in small_company.blocks.items():
        opening = small_company_run["us"].alm[name].frame.query("scenario == 'level'")["total_reserve"].iloc[0]
        assert _figures(block, small_company.base_scenario, "", 0, 0)["statutory reserve ($)"] == pytest.approx(opening, rel=1e-12), name


def test_ended_and_paid_up_policies_are_told_apart(folder_of):
    """An ended policy is left out of every total; one that is paid up counts, but not its premium."""
    def with_ended(name, frame):
        if name == "long-term care":
            active = frame.index[frame["status"] == "active"]
            frame.loc[active[:2], "status"] = "lapsed"
            frame.loc[active[2], "status"] = "paid_up"
        return frame

    folder = folder_of(policies=with_ended)
    with pytest.warns(UserWarning, match="Left out 2 model points"):
        figures = review_company(folder).blocks["long-term care"]
    points = pd.read_csv(folder / "in_force" / "long-term care" / "model_points.csv")
    held, paying = points[points["status"] != "lapsed"], points[points["status"].isin(["active", "claim"])]
    assert (figures["records"], figures["lapsed or dead, left out"]) == ("28", 2)
    assert figures["amount in force ($)"] == pytest.approx((held["count"] * held["benefit_monthly"]).sum())
    assert figures["annual premium ($)"] == pytest.approx((paying["count"] * paying["annual_premium"]).sum())


def test_market_values_in_the_file_are_used_and_odd_ones_asked_about(folder_of):
    """Every bond is marked at 97% of par but one, a two-year bond at 80% of it."""
    def marked(name, frame):
        return frame if name != "annuities" else frame.assign(market_value=[0.8 * frame["par"][0], *(0.97 * frame["par"][1:])])

    review = review_company(folder_of(assets=marked))
    assets = marked("annuities", pd.read_csv(SAMPLE / "assets" / "annuities.csv"))
    figures = review.blocks["annuities"]
    assert figures["at the file's market value"] == str(len(assets)) and review.blocks.loc["at the file's market value", "long-term care"] == "0"
    priced = assets["market_value"].where(assets["asset_class"] != "cash", assets["par"])
    assert figures["assets at market ($)"] == pytest.approx(priced.sum(), rel=1e-10)
    assert "annuities: check the rating, coupon and maturity of holdings whose market value takes a spread more than 2% away from their " \
           f"rating's: {assets['asset_id'][0]}." in review.notes


def test_assets_are_taken_as_they_are_unless_a_cover_is_given(folder_of):
    """The sample scales its assets to 105% of the reserve, which the review says; without a `cover` they are what the file has."""
    scaled = review_company(folder_of())
    assert "The run scales the assets of these blocks to a multiple of their reserve, their `cover`: annuities (1.05), long-term care (1.05). " \
           "Leave `cover` out to take the assets as the files have them." in scaled.notes
    assert scaled.blocks.loc["scaled to", "annuities"] == "1.05"
    folder = folder_of()
    given = json.loads((folder / "company.json").read_text())
    for block in given["blocks"].values():
        del block["cover"]
    (folder / "company.json").write_text(json.dumps(given))
    as_given = review_company(folder)
    assert not as_given.notes and (as_given.blocks.loc["scaled to"] == "as they are").all()
    assert all(block.cover is None for block in read_company(folder).blocks.values())


def test_a_misspelled_column_is_found(folder_of):
    folder = folder_of(policies=lambda name, frame: frame.rename(columns={"account_value": "acount_value", "status": "Status"})
                       .assign(region="North"),
                    assets=lambda name, frame: frame.assign(book_valu=1.0))
    with pytest.warns(UserWarning) as said:
        read_company(folder)
    assert {"`acount_value` of the policy file. Is it `account_value`", "`Status` of the policy file. Is it `status`",
            "`book_valu` of the asset file. Is it `book_value`"} <= {
        str(w.message).split("the column ")[-1].rstrip("?") for w in said}
    with pytest.warns(UserWarning):
        review = review_company(folder_of(policies=lambda name, frame: frame.rename(columns={"benefit_period_months": "benefit_period_month"})
                                       .assign(region="North")))
    assert _finding(review, "long-term care", "policies", "benefit_period_month") == ("not read", 30, "benefit_period_months")
    assert _finding(review, "long-term care", "policies", "region") == ("not read", 30, "")                                  # a label
    assert _finding(review, "long-term care", "policies", "benefit_period_months") == ("not in the file, so taken as", 30,
                                                                                       "a lifetime benefit period")
    assert "benefit_period_month (is it benefit_period_months?); region" in review.text()
    # a pension's file may have whole life's `premium_mode`, which is not a slip for `premium_date`
    assert likely_misspelled(["premium_mode", "premium_dat"], PRODUCT_REGISTRY.get("prt").policy_columns) == {"premium_dat": "premium_date"}


def test_blanks_are_counted_where_they_matter(folder_of):
    def with_gaps(name, frame):
        if "market_rate_at_issue" in frame:
            frame.loc[frame.index[:4], ["has_mva", "market_rate_at_issue"]] = [0, None]
        return frame

    def with_calls(name, frame):
        bond = frame["asset_class"] == "bond"
        frame["call_type"] = None
        frame.loc[frame.index[bond][:1], "call_type"] = "fixed"
        return frame.assign(first_call_months=12)

    review = review_company(folder_of(policies=with_gaps, assets=with_calls))
    bonds = int((pd.read_csv(SAMPLE / "assets" / "annuities.csv")["asset_class"] == "bond").sum())
    assert _finding(review, "annuities", "policies", "market_rate_at_issue") == ("blank, so taken as", 4, "needed with a market value adjustment")
    assert _finding(review, "annuities", "assets", "call_type") == ("blank, so taken as", bonds - 1, "none")                 # not the loans or cash
    # only the bond with a call
    assert _finding(review, "annuities", "assets", "call_price") == ("not in the file, so taken as", 1, "1.0")
    assert _finding(review, "annuities", "assets", "sinking_fund_rate") is None and _finding(review, "annuities", "assets", "pac_share") is None


def test_a_factor_the_policies_cannot_use_is_listed(folder_of):
    """The company's own assumption set, in its own folder, with a mortality factor by region."""
    folder = folder_of()
    own = folder / "our_ltc"
    shutil.copytree(ROOT / "inputs" / "assumptions" / "illustrative", own)
    manifest = json.loads((own / "manifest.json").read_text())
    manifest["tables"]["best_estimate"]["modifiers"]["mortality"].append("mortality_region_factor.csv")
    (own / "manifest.json").write_text(json.dumps(manifest))
    pd.DataFrame({"region": ["North", "South"], "rate": [0.9, 1.1]}).to_csv(own / "mortality_region_factor.csv", index=False)
    given = json.loads((folder / "company.json").read_text())
    given["blocks"] = {"long-term care": {**given["blocks"]["long-term care"], "assumption_set": "our_ltc"}}
    (folder / "company.json").write_text(json.dumps(given))
    review = review_company(folder)
    assert review.factors.to_dict("records") == [{"block": "long-term care", "basis": "best_estimate", "table": "mortality_region_factor.csv",
                                                  "needs": "region"}]
    assert "assumption factors that do not apply - mortality_region_factor.csv (by region)" in review.text()

    points = folder / "in_force" / "long-term care" / "model_points.csv"
    pd.read_csv(points).assign(region="North").to_csv(points, index=False)
    review = review_company(folder)
    # a table is by it: it is read
    assert review.factors.empty and _finding(review, "long-term care", "policies", "region") is None


def test_a_block_holds_one_product(folder_of):
    folder = folder_of()
    given = json.loads((folder / "company.json").read_text())
    given["blocks"]["annuities"]["product"] = "whole_life"
    (folder / "company.json").write_text(json.dumps(given))
    with pytest.raises(ValueError, match="its product is 'whole_life', and its policy file has \\['myga'\\]"):
        read_company(folder)


def test_the_command_shows_it_and_runs_nothing(folder_of, capsys, monkeypatch):
    monkeypatch.setattr("amw.runner.__main__.run_company", lambda *a, **k: pytest.fail("it ran the company"))
    main([str(folder_of()), "--review"])
    said = capsys.readouterr().out
    assert "what its files say at 2026-12-31" in said and "statutory reserve ($ millions)" in said


# ---------------------------------------------------------------------------
# The lists of columns are complete
# ---------------------------------------------------------------------------

def _columns_read() -> set:
    """Every column the projection takes from the policies, as the code has it."""
    by_helper = r'(?:_col|_given|_text|_dates|_genders)\(\s*[a-z_.\[\]]+,\s*"([a-z_]+)"'
    by_name = r'(?:model_points|points|held)(?:\.get\(|\[)"([a-z_]+)"'
    in_a_list = r'\("([a-z_]+)", (?:0\.0|terms\.[a-z_]+)\)'
    files = [*(ROOT / "src/amw/projection").rglob("*.py"), ROOT / "src/amw/core/model_point.py", ROOT / "src/amw/runner/bscr_liability.py"]
    return {name for path in files for pattern in (by_helper, by_name, in_a_list) for name in re.findall(pattern, path.read_text(encoding="utf-8"))}


def test_every_column_read_is_declared_by_a_product():
    declared = {column for name in PRODUCT_REGISTRY for column in PRODUCT_REGISTRY.get(name).policy_columns}
    read = _columns_read()
    assert len(read) > 40 and read - declared == set(ModelPointSchema.REQUIRED)
    looked_up_in_tables = {"underwriting_class", "smoker_status"}
    assert declared - read == looked_up_in_tables


def test_every_column_is_in_the_data_dictionary():
    text = (ROOT / "docs" / "data-dictionary.md").read_text(encoding="utf-8")
    declared = {column for name in PRODUCT_REGISTRY for column in PRODUCT_REGISTRY.get(name).policy_columns}
    missing = [c for c in sorted({*declared, *ModelPointSchema.ALL_COLUMNS, *AssetSchema.ALL_COLUMNS}) if f"`{c}`" not in text]
    assert not missing
