"""What these tests prove: a company's folder holds several valuation dates and its assumption sets, the latest is read unless one is named,
files left from another date are refused, and the folder still works when it is copied elsewhere, as for a company of your own. The sample's
two dates are one history: a policy or a holding in both is the same one a year older, and a whole life policy's reserve is then the one
that was projected."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amw.assets import read_assets
from amw.assumptions import BaseTableLibrary
from amw.assumptions.tables import default_assumptions_root
from amw.runner import read_company
from amw.runner.company_files import read_settings
from sample_policies import FILES, SAMPLE, sample_policies

THEN, NOW = "2025-12-31", "2026-12-31"
BLOCKS = ("annuities", "pensions", "whole life", "long-term care")


@pytest.fixture(scope="module")
def example():
    """`examples/compare_two_dates.py`."""
    path = Path(__file__).resolve().parent.parent / "examples" / "compare_two_dates.py"
    spec = importlib.util.spec_from_file_location("compare_two_dates", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def two_dates():
    return read_company(f"sample/{THEN}"), read_company(f"sample/{NOW}")


@pytest.fixture()
def copied(tmp_path):
    """The sample's folder under another name in another place."""
    return Path(shutil.copytree(SAMPLE, tmp_path / "acme"))


# ---------------------------------------------------------------------------
# The folder
# ---------------------------------------------------------------------------

def test_the_latest_date_is_read_unless_one_is_named(copied):
    for given, date in (("sample", NOW), (f"sample/{THEN}", THEN), (copied, NOW), (copied / THEN, THEN)):
        folder, _ = read_settings(given)
        assert folder.name == date and read_company(given).valuation_date == date
    (copied / "2027-12-31 draft").mkdir()
    shutil.copy(copied / NOW / "company.json", copied / "2027-12-31 draft")                             # not a date, so not looked at
    assert read_settings(copied)[0].name == NOW
    with pytest.raises(FileNotFoundError, match="nor in a folder there that is named by its valuation date, such as 2026-12-31"):
        read_company(copied / "assumptions")


def test_a_copy_reads_as_the_sample_does_with_the_shipped_tables_it_names(copied):
    here, there = read_company("sample"), read_company(copied)
    assert list(there.blocks) == list(BLOCKS)
    for name, block in there.blocks.items():
        pd.testing.assert_frame_equal(block.model_points, here.blocks[name].model_points)
        library = block.basis.provider.library
        assert library.dir.resolve() == (copied / "assumptions" / here.blocks[name].basis.provider.library.dir.name).resolve()


def test_a_set_takes_its_own_table_before_a_shipped_one(copied):
    """`life/lapse.csv` is the shipped set's, unless the set has a folder of that name with the file in it."""
    folder = copied / "assumptions" / "whole_life_2026"

    def lapses(assumption_set):
        return BaseTableLibrary(assumption_set).load("life/lapse.csv").lookup(policy_year=np.arange(1, 5))

    shipped = pd.read_csv(default_assumptions_root() / "life" / "lapse.csv").set_index("policy_year")["rate"]
    np.testing.assert_array_equal(lapses(folder), shipped.loc[1:4])
    (folder / "life").mkdir()
    pd.DataFrame({"policy_year": [1, 2], "rate": [0.31, 0.32]}).to_csv(folder / "life" / "lapse.csv", index=False)
    np.testing.assert_allclose(lapses(folder), [0.31, 0.32, 0.32, 0.32])
    with pytest.raises(FileNotFoundError, match="lapses.csv"):
        BaseTableLibrary(folder).load("life/lapses.csv")


def test_policies_left_from_another_date_are_refused(copied):
    for file in FILES.values():
        shutil.copy(copied / THEN / "policies" / f"{file}.csv", copied / NOW / "policies")
    with pytest.raises(ValueError, match=f"its folder is for {NOW}, and the policies' valuation_date is {THEN}"):
        read_company(copied)


# ---------------------------------------------------------------------------
# The sample's two dates
# ---------------------------------------------------------------------------

NEVER_CHANGES = {
    "myga": ["issue_date", "issue_age", "gender", "single_premium", "guarantee_period_years", "renewal", "tax_qualified", "has_mva"],
    "prt": ["issue_date", "issue_age", "gender", "date_of_birth", "contract_number", "normal_retirement_age", "benefit_increase_rate"],
    "whole_life": ["issue_date", "issue_age", "gender", "smoker_status", "premium_mode"],
    "ltc": ["issue_date", "issue_age", "gender", "underwriting_class", "annual_premium", "benefit_monthly", "elimination_period_months"],
}


@pytest.mark.parametrize("product", FILES)
def test_a_policy_at_both_dates_is_the_same_one_a_year_older(product):
    then, now = (sample_policies(product, date).set_index("model_point_id") for date in (THEN, NOW))
    assert then.index.is_unique and now.index.is_unique
    both = then.index.intersection(now.index)
    assert 800 < len(both) < len(then)                                                                 # some have ended
    pd.testing.assert_frame_equal(then.loc[both, NEVER_CHANGES[product]], now.loc[both, NEVER_CHANGES[product]])
    issued = pd.to_datetime(now["issue_date"])
    assert issued[both].max() <= pd.Timestamp(THEN) < issued.drop(both).min() or len(now) == len(both)      # what is new was issued since
    assert pd.to_datetime(then["issue_date"]).max() <= pd.Timestamp(THEN)
    if product != "prt":
        assert (now.loc[both, "duration_months"] - then.loc[both, "duration_months"] == 12).all()


def test_an_annuitys_account_value_grows_at_what_it_was_credited():
    """No withdrawals: over a year with no renewal the account value grows at the credited rate."""
    then, now = (sample_policies("myga", date).set_index("model_point_id") for date in (THEN, NOW))
    both = then.index.intersection(now.index)
    then, now = then.loc[both], now.loc[both]
    steady = (then["duration_months"] > 0) & (then["credited_rate"] == now["credited_rate"])
    assert steady.sum() > 600
    np.testing.assert_allclose(now["account_value"][steady], (then["account_value"] * (1 + then["credited_rate"]))[steady], atol=0.02, rtol=0)
    assert then.loc[then["duration_months"] == 0, "account_value"].isna().all()             # its premium is still to come


def test_the_holdings_kept_are_a_year_nearer_their_maturity(example, two_dates):
    changes = example.changes_in_the_files(*two_dates, months=12)
    assert (changes["of them not older"] == "none").all() and (changes["holdings kept"] >= 5).all()
    assert (changes[["gone", "bought"]] != "").all(axis=None)
    assert changes["assumptions"].to_dict() == {
        "annuities": "annuities_2025", "pensions": "pensions_2025 -> pensions_2026", "whole life": "whole_life_2025 -> whole_life_2026",
        "long-term care": "long_term_care_2025"}
    for file in FILES.values():
        then, now = (read_assets(SAMPLE / date / "assets" / f"{file}.csv").set_index("asset_id") for date in (THEN, NOW))
        kept = [name for name in now.index.intersection(then.index) if now.loc[name, "asset_class"] != "cash"]
        columns = ["asset_class", "rating", "coupon_rate"]                                                # more can be bought of one
        pd.testing.assert_frame_equal(then.loc[kept, columns], now.loc[kept, columns])


def test_a_holding_that_was_not_updated_is_shown(example, two_dates):
    then, now = two_dates
    stale = now.with_block("annuities", assets=now.blocks["annuities"].assets.assign(
        maturity_months=lambda a: a["maturity_months"].where(a["asset_id"] != "corp_A_2028", a["maturity_months"] + 12)))
    assert example.changes_in_the_files(then, stale, 12).loc["annuities", "of them not older"] == "corp_A_2028"


def test_a_whole_life_reserve_is_the_one_projected_a_year_before(example, two_dates):
    then, now = two_dates
    expected, actual = example.in_force(then, then.blocks["whole life"], 12), example.in_force(now, now.blocks["whole life"])
    premium = [company.blocks["whole life"].model_points.set_index("model_point_id")["annual_premium"] for company in two_dates]
    both = expected.index.intersection(actual.index)
    same = both[(premium[0][both] == premium[1][both]).to_numpy()]               # did not go paid-up in the year
    assert len(same) > 900
    np.testing.assert_allclose((actual["reserve"] / actual["policies"])[same], (expected["reserve"] / expected["policies"])[same], rtol=1e-9)
