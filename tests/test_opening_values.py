"""What these tests prove: a holding whose file gives its market value opens at it, whatever its class, because the spread over its rating's
that gives that value is solved; the other holdings are valued at their rating's spread. The spread is solved once, on today's curve: a what-if
that moves rates moves the value. A price where dollars belong, or a value that no spread can give, is refused with the holding's name.

Back-trace: `amw.assets.opening`; `amw.core.solve`; `docs/formula-map.md` Step A3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetProjectionEngine, AssetShock, coerce_assets, load_economic_scenarios, match_market_values, opening_values
from amw.core.solve import false_position
from amw.runner import WhatIf

POOL = dict(coupon_rate=0.05, wac=0.056, maturity_months=330, age_months=30)
#: A holding of every class, and a bond for each way of repaying it.
HOLDINGS = {
    "bullet": dict(asset_class="bond", coupon_rate=0.045, maturity_months=117, rating="BBB"),
    "zero": dict(asset_class="bond", coupon_rate=0.0, maturity_months=360, rating="AA"),
    "sinker": dict(asset_class="bond", coupon_rate=0.05, maturity_months=180, amortization="sinking_fund", sinking_fund_rate=0.05),
    "callable": dict(asset_class="bond", coupon_rate=0.065, maturity_months=240, call_type="fixed", first_call_months=24, call_price=1.03),
    "make whole": dict(asset_class="bond", coupon_rate=0.065, maturity_months=240, call_type="make_whole"),
    "pool": dict(asset_class="mbs", **POOL),
    "pac": dict(asset_class="cmo", tranche_type="pac", pac_share=0.6, **POOL),
    "cmbs": dict(asset_class="cmbs", coupon_rate=0.05, maturity_months=100, amortization_months=360, collateral_rating="BB", attachment=0.2,
                 detachment=0.3),
    "abs": dict(asset_class="abs", coupon_rate=0.055, maturity_months=60, rating="AAA"),
    "clo": dict(asset_class="clo", coupon_rate=0.06, maturity_months=130, reinvestment_months=36),
    "loan": dict(asset_class="mortgage_loan", coupon_rate=0.055, maturity_months=110, amortization_months=330, ltv=0.6, dscr=1.7),
    "cash": dict(asset_class="cash"),
}


@pytest.fixture(scope="module")
def today():
    return load_economic_scenarios("illustrative")["base"]


@pytest.fixture(scope="module")
def inventory():
    return coerce_assets(pd.DataFrame([{"asset_id": name, "par": 1.0e6, **terms} for name, terms in HOLDINGS.items()]))


def test_every_class_opens_at_its_own_market_value(inventory, today):
    """The value at a known spread gives that spread back, and the month-0 value of a projection is the one given."""
    spreads = np.where(inventory["asset_class"] == "cash", 0.0, np.linspace(-0.01, 0.06, len(inventory)))
    given = opening_values(inventory.assign(spread_adjustment=spreads), today)["market_value"].to_numpy()
    matched = match_market_values(inventory.assign(market_value=given), today)
    np.testing.assert_allclose(matched["spread_adjustment"], spreads, atol=1e-10)
    frame = AssetProjectionEngine(horizon_months=2).project(matched, today).frame.query("month == 0")
    np.testing.assert_allclose(frame.set_index("asset_id")["market_value"][inventory["asset_id"]], given, rtol=1e-10)


def test_the_other_holdings_keep_their_spread(inventory, today):
    own = inventory.assign(spread_adjustment=0.004, market_value=[0.93e6] + [np.nan] * (len(inventory) - 1))
    matched = match_market_values(own, today)
    assert matched["spread_adjustment"].iloc[0] != 0.004 and (matched["spread_adjustment"].iloc[1:] == 0.004).all()
    assert opening_values(matched, today)["market_value"].iloc[0] == pytest.approx(0.93e6, rel=1e-10)


def test_the_spread_is_solved_once(inventory, today):
    """The market value has been used, so a stressed curve moves the value and leaves the spread."""
    matched = match_market_values(inventory.assign(market_value=0.97e6), today)
    assert matched["market_value"].isna().all()
    stressed = AssetShock("up 1%", rate_shift=0.01).apply(today)
    pd.testing.assert_series_equal(match_market_values(matched, stressed)["spread_adjustment"], matched["spread_adjustment"])
    assert opening_values(matched, stressed)["market_value"]["bullet"] < 0.92e6


@pytest.mark.parametrize("value, says", [
    (97.25, "`market_value` must be in dollars, and from 1% to 500% of `par`. Row bullet has 97.25"),
    (0.0, "`market_value` must be in dollars, and from 1% to 500% of `par`. Row bullet has 0.0"),
    (12_000.0, "`market_value` must be what a spread between -5% and 25% over the rating's can give. Row bullet has 12000.0"),
    (3.0e6, "`market_value` must be what a spread between -5% and 25% over the rating's can give. Row bullet has 3000000.0"),
    ("n/a.", "`market_value` must be an amount of 0 or more, without commas or a currency sign. Row bullet has 'n/a.'"),
])
def test_a_value_that_cannot_be_right_is_refused(inventory, today, value, says):
    given = inventory.assign(market_value=[value] + [None] * (len(inventory) - 1))
    with pytest.raises(ValueError) as error:
        match_market_values(given, today)
    assert says in str(error.value)


def test_a_company_opens_at_the_market_values_of_its_files(small_company):
    held = small_company.blocks["annuities"].assets
    values = opening_values(held, small_company.base_scenario)["market_value"].to_numpy() * np.where(held["asset_class"] == "cash", 1.0, 0.96)
    company = small_company.with_block("annuities", assets=held.assign(market_value=values))
    matched = company.blocks["annuities"].assets
    np.testing.assert_allclose(opening_values(matched, company.base_scenario)["market_value"], values, rtol=1e-10)
    assert company.blocks["pensions"].assets is small_company.blocks["pensions"].assets

    # a what-if that moves today's curve keeps the spread that gives the company's own value on the curve as it is
    moved = WhatIf("rates up 1%", market=AssetShock("up 1%", rate_shift=0.01)).apply(company)
    pd.testing.assert_series_equal(moved.blocks["annuities"].assets["spread_adjustment"], matched["spread_adjustment"])
    assert opening_values(moved.blocks["annuities"].assets, moved.base_scenario)["market_value"].sum() < 0.99 * values.sum()

    with pytest.raises(ValueError, match="The assets of block 'annuities': `market_value` must be in dollars"):
        small_company.with_block("annuities", assets=held.assign(market_value=99.5))


def test_the_search_finds_a_zero_in_every_row():
    """A straight line at the first step, a steep curve, and a row whose answer is the end it starts from."""
    def excess(x: np.ndarray) -> np.ndarray:
        return np.array([2.0 * x[0] - 1.0, np.exp(8.0 * x[1]) - 5.0, x[2]])

    low, high = np.zeros(3), np.ones(3)
    found = false_position(excess, low, excess(low), high, excess(high))
    np.testing.assert_allclose(found, [0.5, np.log(5.0) / 8.0, 0.0], atol=1e-12)
