"""
What these tests prove: with nothing but cash earning the short rate, the
solved requirement is the closed-form amount that keeps the account at zero in
its worst month (so the solve and the engine's cash account agree); at the
solved multiple the cash account never goes below zero, and slightly fewer
assets would borrow; a block whose own cash flows never go negative is flagged
with minus their present value; the BEL is the largest requirement over the
scenarios, each valuing the starting assets at today's prices, with the cost
of mismatch measured from the base; assets that may
not be sold, or may not back the BEL at all, raise the requirement or are left
out; and a liability that has not run off, or an asset horizon too short for
it, is refused.

Back-trace: `docs/formula-map.md` Steps S5 and S6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import (
    AssetProjectionEngine,
    AssetShock,
    PurchaseTemplate,
    ReinvestmentStrategy,
    SbaAssetRules,
    flat_economic_scenario,
)
from amw.runner.liability_spread import liability_pv, solve_liability_spread
from amw.runner.sba import (
    _scaled,
    cash_only_requirement,
    required_starting_assets,
    runoff_feed,
    sba_best_estimate,
    short_rate_accumulation,
)

from run_options import NO_EXPENSES

TOL = 1e-5
BASE = flat_economic_scenario(rate=0.04, spread=0.01, name="base")
UP = AssetShock("up", rate_shift=0.015).apply(BASE)
DOWN = AssetShock("down", rate_shift=-0.015).apply(BASE)


def _liability(outgo=(10_000.0,) * 60, premium=(), months=80):
    """A block as a table by month: premium in, benefits out (from month 1)."""
    prem = np.zeros(months)
    ben = np.zeros(months)
    prem[1:1 + len(premium)] = premium
    ben[1:1 + len(outgo)] = outgo
    return pd.DataFrame({"month": np.arange(months), "premium": prem, "benefit": ben,
                         "total_reserve": np.zeros(months)})


def _bond(asset_id, par, maturity, coupon=0.05, rating="A", **extra):
    return {"asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": coupon,
            "coupon_interval_months": 1, "maturity_months": maturity, "rating": rating, **extra}


def _portfolio():
    return pd.DataFrame([_bond("short", 200_000.0, 24), _bond("long", 300_000.0, 120, coupon=0.055),
                         {"asset_id": "cash", "asset_class": "cash", "par": 10_000.0}])


def _strategy(target_cash=0.0):
    return ReinvestmentStrategy(name="t", templates=(PurchaseTemplate("a_5y", rating="A", maturity_months=60),),
                                target_cash=target_cash, sale_order="pro_rata")


def _min_cash(result):
    f = result.frame
    return float(f.loc[f["asset_id"] == "cash", "cash_balance"].min())


def test_cash_only_requirement_is_the_closed_form():
    _, feed, n = runoff_feed(_liability(premium=(3_000.0,) * 12))
    engine = AssetProjectionEngine(horizon_months=n, **NO_EXPENSES)
    cash = pd.DataFrame([{"asset_id": "cash", "asset_class": "cash", "par": 1_000.0}])
    for scn in (BASE, UP):
        acc = short_rate_accumulation(scn, n)
        need = cash_only_requirement(feed, acc)
        rolled = np.cumsum(feed / acc)
        assert need == pytest.approx(-rolled.min())
        solved = required_starting_assets(feed, cash, scn, _strategy(target_cash=1e12), engine, tolerance=TOL)
        assert not solved.negative
        assert solved.required_assets == pytest.approx(need, rel=2 * TOL)
        assert solved.required_assets >= need * (1 - 1e-9)


def test_at_the_solved_multiple_the_cash_never_goes_below_zero_and_fewer_assets_borrow():
    _, feed, n = runoff_feed(_liability())
    engine = AssetProjectionEngine(horizon_months=n)
    solved = required_starting_assets(feed, _portfolio(), BASE, _strategy(), engine, tolerance=TOL)
    assert solved.required_assets == pytest.approx(solved.scale * solved.opening_market_value)
    assert _min_cash(solved.result) >= -1e-6 * solved.required_assets
    assert solved.asset_sales > 0
    fewer = engine.project(_scaled(_portfolio(), solved.scale * (1 - 3 * TOL)), BASE, _strategy(),
                           external_cashflows=feed)
    assert _min_cash(fewer) < 0
    passed = [k for k, room in solved.trace if room >= -1e-6 * solved.required_assets]
    assert solved.scale == min(passed) and len(solved.trace) == solved.trials < 15


def test_a_block_that_never_needs_cash_is_flagged_with_minus_its_present_value():
    _, feed, n = runoff_feed(_liability(outgo=(), premium=(500.0,) * 24))
    engine = AssetProjectionEngine(horizon_months=n)
    solved = required_starting_assets(feed, _portfolio(), BASE, _strategy(), engine)
    acc = short_rate_accumulation(BASE, n)
    assert solved.negative and solved.result is None and solved.trials == 0
    assert solved.required_assets == pytest.approx(-np.sum(feed / acc))
    assert solved.required_assets < 0


def test_bel_is_the_largest_requirement_and_mismatch_is_measured_from_the_base():
    res = sba_best_estimate(_liability(), _portfolio(), {"base": BASE, "up": UP, "down": DOWN}, _strategy(),
                            tolerance=TOL)
    table = res.by_scenario.set_index("scenario")
    assert res.bel == pytest.approx(table["required_assets"].max())
    biting = res.biting_scenario
    assert biting == table["required_assets"].idxmax() != "base"
    assert res.cost_of_mismatch == pytest.approx(res.bel - table.loc["base", "required_assets"])
    assert res.cost_of_mismatch > 0
    assert table.loc[biting, "asset_sales_share_of_bel"] == pytest.approx(table.loc[biting, "asset_sales"] / res.bel)
    assert bool(table.loc[biting, "biting"]) and table["biting"].sum() == 1
    # every scenario values the starting assets at today's prices (the base curve)
    assert table["opening_market_value"].nunique() == 1
    assert table["required_assets"].to_numpy() == pytest.approx(
        (table["scale"] * table["opening_market_value"]).to_numpy())
    assert res.meta["horizon_months"] == 62


def test_a_liability_that_moves_with_rates_brings_each_scenario_its_own_cash_flows():
    scenarios = {"base": BASE, "up": UP}
    one, more = _liability(), _liability(outgo=(12_000.0,) * 40)
    run = lambda liability: sba_best_estimate(liability, _portfolio(), scenarios, _strategy(), tolerance=TOL)
    apart = run({"base": one, "up": more})
    needs = apart.by_scenario.set_index("scenario")["required_assets"]
    assert needs["base"] == pytest.approx(run(one).by_scenario.set_index("scenario")["required_assets"]["base"], rel=1e-9)
    assert needs["up"] == pytest.approx(run(more).by_scenario.set_index("scenario")["required_assets"]["up"], rel=1e-4)
    assert apart.base_requirement == needs["base"] and apart.feed.sum() == pytest.approx(-600_000.0)
    with pytest.raises(KeyError, match="No liability projection for scenarios"):
        run({"base": one})


def test_the_spread_that_gives_a_value_is_the_one_it_was_discounted_at():
    """One payment in ten years on a level 4% curve is worth 1.04^-10 of it, and 1.05^-10 at a spread of 1%."""
    feed = np.zeros(121)
    feed[120] = -1_000_000.0
    flat = flat_economic_scenario(rate=0.04, name="flat")
    assert liability_pv(feed, flat) == pytest.approx(1e6 * 1.04 ** -10)
    assert solve_liability_spread(feed, flat, 1e6 * 1.05 ** -10) == pytest.approx(0.01)


def test_assets_that_may_not_be_sold_or_may_not_back_the_bel_raise_the_requirement():
    portfolio = pd.concat([_portfolio(), pd.DataFrame([_bond("junk", 100_000.0, 60, rating="CCC")])],
                          ignore_index=True)
    sellable = sba_best_estimate(_liability(), portfolio, {"base": BASE}, _strategy())
    held = sba_best_estimate(_liability(), portfolio, {"base": BASE}, _strategy(),
                             rules=SbaAssetRules(sellable_types=()))
    assert "junk" not in sellable.portfolio.inventory["asset_id"].tolist()
    assert sellable.meta["excluded_market_value"] > 0
    assert held.by_scenario["asset_sales"].iloc[0] == 0.0
    assert held.bel > sellable.bel


def test_a_liability_that_has_not_run_off_or_a_short_asset_horizon_is_refused():
    with pytest.raises(ValueError, match="run-off"):
        runoff_feed(_liability(outgo=(10_000.0,) * 79))
    with pytest.raises(ValueError, match="horizon of at least 62"):
        sba_best_estimate(_liability(), _portfolio(), {"base": BASE}, _strategy(),
                          asset_engine=AssetProjectionEngine(horizon_months=40))
    with pytest.raises(ValueError, match="feed has"):
        required_starting_assets(np.zeros(5), _portfolio(), BASE, _strategy(), AssetProjectionEngine(horizon_months=6))
