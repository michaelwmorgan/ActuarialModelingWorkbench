"""
What these tests prove: statutory surplus (book value of assets less the IMR
less the reserve) moves each month by exactly that month's statutory earnings
(operating cash flow plus statutory net investment income less default losses
less the reserve increase), in every scenario, with defaults, investment
expenses and forced sales running through the IMR; a claim reserve backed by
assets equal to it and earning exactly the valuation interest rate holds zero
surplus every month until it has run off; the balance sheet opens on the asset
inventory and the reserve as given; the assets receive exactly the block's
operating cash flow and come out the same as a run wired by hand; sizing
scales the opening assets to the asked multiple of the reserve and leaves a
block with no reserve alone; and a liability that stops short of the
horizon is refused.

Back-trace: `docs/formula-map.md` Steps S1-S3.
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
    flat_economic_scenario,
)
from amw.core import AssumptionType, Basis, BasisKind, ConstantRateProvider, DiscountCurve
from amw.projection import ProjectionEngine
from amw.runner import liability_series, project_alm, size_assets_to_reserve

from run_options import BEFORE_TAX, NO_EXPENSES

RATE = 0.04                                  # valuation rate and flat market rate
Y = (1 + RATE) ** (1 / 12) - 1               # the same rate, monthly
CONT = 0.97 ** np.arange(400)
HORIZON = 60                                 # ALM months; the asset run is 61 months


def _policy(mp_id, status="active", claim_duration=0, duration=120, count=100.0):
    return {
        "model_point_id": mp_id, "product": "ltc", "issue_age": 60, "gender": "Female",
        "count": count, "annual_premium": 2400.0, "benefit_monthly": 4500.0,
        "benefit_period_months": 60, "elimination_period_months": 3,
        "duration_months": duration, "status": status, "claim_duration_months": claim_duration,
    }


def _basis():
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.004, AssumptionType.INCIDENCE: 0.006},
        continuance=CONT)
    return Basis(name="stat", kind=BasisKind.STATUTORY, provider=prov, discount=DiscountCurve(annual_rate=RATE))


def _liability(*policies, months=240):
    return ProjectionEngine(horizon_months=months).project(pd.DataFrame(list(policies)), _basis())


def _bond(asset_id, par, coupon=12 * Y, maturity=36, rating="A"):
    return {"asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": coupon,
            "coupon_interval_months": 1, "maturity_months": maturity, "rating": rating}


def _strategy():
    return ReinvestmentStrategy(name="test", templates=(PurchaseTemplate("only", rating="A", maturity_months=60),),
                                target_cash=0.0, sale_order="pro_rata")


def _mixed_portfolio():
    return pd.DataFrame([
        _bond("short", 400_000.0, coupon=0.03, maturity=24),
        _bond("long", 900_000.0, coupon=0.06, maturity=120, rating="BBB"),
        _bond("mid", 600_000.0, coupon=0.045, maturity=60, rating="AA"),
        {"asset_id": "cash", "asset_class": "cash", "par": 50_000.0},
    ])


def _scenarios():
    """Keyed by scenario name; a shocked scenario is named `<base>+<shock>`."""
    flat = flat_economic_scenario(rate=RATE, name="flat")
    credit = flat_economic_scenario(rate=RATE, spread=0.01, annual_default_rate=0.02, recovery_rate=0.4,
                                    name="credit")
    up = AssetShock("up", rate_shift=0.02).apply(flat)
    down = AssetShock("down", rate_shift=-0.02).apply(flat)
    return {s.name: s for s in (flat, credit, up, down)}


@pytest.fixture(scope="module")
def mixed_run():
    """An active cell and a cell already on claim, so the feed turns from premium
    income to claim outgo; defaults, expenses and forced sales all in play."""
    liability = _liability(_policy("a", count=200.0), _policy("c", "claim", 10, count=150.0))
    engine = AssetProjectionEngine(horizon_months=HORIZON + 1)
    alm = project_alm(liability, _mixed_portfolio(), _scenarios(), _strategy(), engine, size_to_reserve=1.05, **BEFORE_TAX)
    return liability, engine, alm


def test_surplus_rolls_forward_by_statutory_earnings_in_every_scenario(mixed_run):
    _, _, alm = mixed_run
    assert alm.meta["scenarios"] == ["flat", "credit", "flat+up", "flat+down"]
    for name in alm.meta["scenarios"]:
        f = alm.scenario(name)
        surplus = f["surplus"].to_numpy()
        earnings = f["statutory_earnings"].to_numpy()
        np.testing.assert_allclose(surplus[1:], surplus[:-1] + earnings[:-1], rtol=0, atol=1e-6, err_msg=name)
        rebuilt = (f["operating_cash_flow"] + f["net_investment_income"] - f["default_loss"]
                   - f["reserve_increase"]).to_numpy()
        np.testing.assert_allclose(earnings[:-1], rebuilt[:-1], rtol=0, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(f["reserve_increase"].to_numpy()[:-1], np.diff(f["total_reserve"]), rtol=0, atol=1e-9)
        assert np.isnan(earnings[-1])                     # the horizon row is a closing balance sheet
    # the test exercises every term: defaults, the IMR, and negative cash flow
    assert alm.scenario("credit")["default_loss"].iloc[:-1].sum() > 0.0
    assert alm.scenario("flat+up")["imr_balance"].abs().max() > 0.0
    assert (alm.scenario("flat")["operating_cash_flow"].iloc[:-1] < 0.0).any()


def test_net_investment_income_is_the_asset_runs_statutory_income_for_the_month(mixed_run):
    """Income during ALM month t is the asset engine's month t + 1."""
    _, _, alm = mixed_run
    res = alm.assets["credit"].total_by_month(
        ["investment_income", "investment_expense", "imr_amortization", "default_loss"]).set_index("month")
    f = alm.scenario("credit")
    for t in (0, 1, 17, HORIZON - 1):
        nxt = res.loc[t + 1]
        assert f["net_investment_income"].iloc[t] == pytest.approx(
            nxt["investment_income"] - nxt["investment_expense"] + nxt["imr_amortization"], rel=1e-12)
        assert f["default_loss"].iloc[t] == pytest.approx(nxt["default_loss"], rel=1e-12, abs=1e-12)


def test_reserve_backed_at_the_valuation_rate_holds_zero_surplus():
    """A block on claim, backed by par bonds equal to its reserve that earn exactly
    the valuation rate, with no spread, defaults or expenses: each month the
    assets pay the claims and grow at the rate the reserve is discounted at, so
    assets equal the reserve and surplus is zero every month."""
    liability = _liability(_policy("c", "claim", 10, count=150.0))
    engine = AssetProjectionEngine(horizon_months=HORIZON + 1, **NO_EXPENSES)
    alm = project_alm(liability, pd.DataFrame([_bond("b", 1000.0)]), flat_economic_scenario(rate=RATE, name="flat"),
                      _strategy(), engine, size_to_reserve=1.0, **BEFORE_TAX)
    f = alm.scenario("flat")
    assert f["total_reserve"].iloc[0] > 1e6
    assert f["total_reserve"].iloc[-1] == 0.0                # run off inside the horizon
    np.testing.assert_allclose(f["asset_book_value"], f["total_reserve"], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(f["surplus"], 0.0, atol=1e-3)
    np.testing.assert_allclose(f["statutory_earnings"].iloc[:-1], 0.0, atol=1e-3)


def test_balance_sheet_opens_on_the_inventory_and_the_reserve(mixed_run):
    liability, _, alm = mixed_run
    opening_book = alm.asset_inventory["par"].sum()      # par bonds and cash: book = par
    reserve0 = liability.total_by_month(["total_reserve"])["total_reserve"].iloc[0]
    for name in alm.meta["scenarios"]:
        f = alm.scenario(name)
        assert f["asset_book_value"].iloc[0] == pytest.approx(opening_book, rel=1e-12)
        assert f["total_reserve"].iloc[0] == pytest.approx(reserve0, rel=1e-12)
        assert f["surplus"].iloc[0] == pytest.approx(opening_book - reserve0, rel=1e-12)
    assert list(alm.scenario("flat")["month"]) == list(range(HORIZON + 1))


def test_assets_receive_the_operating_cash_flow_and_match_a_hand_wired_run(mixed_run):
    liability, engine, alm = mixed_run
    monthly = liability.total_by_month()
    operating = (monthly["premium"] - monthly["benefit"] - monthly["maint_expense"]
                 - monthly["claim_expense"]).to_numpy()[: HORIZON + 1]
    fed = alm.assets["flat"].total_by_month(["external_cashflow"])["external_cashflow"].to_numpy()
    np.testing.assert_allclose(fed, operating, rtol=0, atol=1e-9)

    by_hand = engine.project(alm.asset_inventory, _scenarios()["flat+up"], _strategy(), external_cashflows=operating)
    pd.testing.assert_frame_equal(alm.assets["flat+up"].frame, by_hand.frame)


def test_size_assets_to_reserve():
    portfolio = _mixed_portfolio()
    sized = size_assets_to_reserve(portfolio, reserve=4_000_000.0, cover=1.10)
    assert sized["par"].sum() == pytest.approx(4_400_000.0, rel=1e-12)
    np.testing.assert_allclose(sized["par"] / portfolio["par"], 4_400_000.0 / portfolio["par"].sum())
    # however small the reserve, the assets are what was asked for
    assert size_assets_to_reserve(portfolio, reserve=1_000.0, cover=1.10)["par"].sum() == pytest.approx(1_100.0)
    # no reserve (new business): the inventory is the opening surplus, as given
    assert size_assets_to_reserve(portfolio, reserve=0.0, cover=1.10) is portfolio


def test_liability_table_path_inventory_and_single_scenario(tmp_path):
    """A table of the projection's values gives the same series as the result
    itself; an inventory file and a single scenario are accepted."""
    liability = _liability(_policy("a", count=200.0), _policy("c", "claim", 10, count=150.0))
    pd.testing.assert_frame_equal(liability_series(liability), liability_series(liability.frame))
    path = tmp_path / "assets.csv"
    _mixed_portfolio().to_csv(path, index=False)
    alm = project_alm(liability.frame, str(path), flat_economic_scenario(rate=RATE, name="flat"), _strategy(),
                      AssetProjectionEngine(horizon_months=13), **BEFORE_TAX)
    assert alm.meta["scenarios"] == ["flat"]
    assert len(alm.scenario("flat")) == 13


def test_liability_shorter_than_the_horizon_is_refused():
    liability = _liability(_policy("a"), months=24)
    with pytest.raises(ValueError, match="months 0..36"):
        project_alm(liability, _mixed_portfolio(), flat_economic_scenario(rate=RATE), _strategy(),
                    AssetProjectionEngine(horizon_months=37))
