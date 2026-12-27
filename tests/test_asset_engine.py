"""
What these tests prove: the asset engine's accounting closes. Every month, the
movement in the cash account equals the sum of every row's net cash flow, and
each holding's book value moves by exactly accrual income minus cash received
minus default write-offs — the same double-entry discipline an investment
accountant would impose. On top of that: a portfolio earning exactly the market
rate compounds at exactly that rate; surplus cash is invested and shortfalls
are met by selling at market value (in the strategy's chosen order, with the
realized gain or loss the rate environment implies); defaults shrink par and
recover the assumed share; the external cash-flow feed changes purchases
dollar for dollar; and multi-scenario / sensitivity runs return one labelled
result per scenario with the directional effects an actuary would expect.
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

from run_options import NO_EXPENSES

RATE = 0.05


def monthly(rate: float) -> float:
    return (1 + rate) ** (1 / 12) - 1


def par_monthly_bond(asset_id="b1", par=1000.0, rate=RATE, maturity=120, rating="A", **overrides):
    row = {
        "asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": rate,
        "coupon_interval_months": 1, "maturity_months": maturity, "rating": rating,
    }
    row.update(overrides)
    return row


def strategy(target_cash=0.0, sale_order="pro_rata", maturity=120, rate_rating="A"):
    return ReinvestmentStrategy(
        name="test",
        templates=(PurchaseTemplate("only", rating=rate_rating, maturity_months=maturity),),
        target_cash=target_cash,
        sale_order=sale_order,
    )


def project(assets, scenario=None, strat=None, horizon=61, **kwargs):
    scenario = scenario or flat_economic_scenario(rate=RATE)
    return AssetProjectionEngine(horizon_months=horizon, **NO_EXPENSES).project(
        pd.DataFrame(assets), scenario, strat or strategy(), **kwargs
    )


# ---------------------------------------------------------------------------
# The accounting closes
# ---------------------------------------------------------------------------

class TestConservation:
    def test_cash_movement_equals_sum_of_net_cashflows(self):
        res = project(
            [par_monthly_bond(), par_monthly_bond("b2", coupon_rate=0.04, maturity=24, book_value=980.0),
             {"asset_id": "c", "asset_class": "cash", "par": 250.0}],
            scenario=flat_economic_scenario(rate=RATE, annual_default_rate=0.01, recovery_rate=0.4),
            strat=strategy(target_cash=100.0),
        )
        cash = res.frame[res.frame.asset_id == "cash"].set_index("month")
        net = res.frame.groupby("month")["net_asset_cashflow"].sum()
        for t in range(1, 61):
            movement = cash.loc[t, "cash_balance"] - cash.loc[t - 1, "cash_balance"]
            assert movement == pytest.approx(net.loc[t], abs=1e-8), f"month {t}"

    def test_holding_book_rolls_by_income_minus_receipts_minus_writeoffs(self):
        # purchases live on the template row, so they never disturb b1's own
        # identity; with surplus cash there are no forced sales either
        res = project(
            [par_monthly_bond(book_value=1050.0)],
            scenario=flat_economic_scenario(rate=RATE, annual_default_rate=0.02, recovery_rate=0.5),
        )
        b = res.frame[res.frame.asset_id == "b1"].set_index("month")
        for t in range(1, 61):
            expected = (
                b.loc[t, "investment_income"] - b.loc[t, "coupon"] - b.loc[t, "principal"]
                - b.loc[t, "default_loss"] - b.loc[t, "recovery"]
            )
            assert b.loc[t, "book_value"] - b.loc[t - 1, "book_value"] == pytest.approx(expected, abs=1e-8)

    def test_portfolio_earning_market_rate_compounds_at_market_rate(self):
        # a par bond earning exactly the flat curve (coupon = the nominal rate
        # equivalent to RATE effective, matching how the engine prices its own
        # purchases), reinvested at the same rate, no spread or defaults:
        # total assets grow at exactly the monthly-equivalent rate
        nominal = 12 * monthly(RATE)
        res = project([par_monthly_bond(maturity=36, rate=nominal)], horizon=121)
        total = res.total_by_month(["book_value"]).set_index("month")["book_value"]
        y = monthly(RATE)
        for t in range(1, 121):
            assert total.loc[t] == pytest.approx(total.loc[t - 1] * (1 + y), rel=1e-9), f"month {t}"


# ---------------------------------------------------------------------------
# Reinvestment and the cash account
# ---------------------------------------------------------------------------

class TestReinvestment:
    def test_surplus_cash_is_invested_to_target(self):
        res = project([{"asset_id": "c", "asset_class": "cash", "par": 1000.0}], strat=strategy(target_cash=0.0))
        purchases = res.frame[res.frame.asset_id == "purchase_only"].set_index("month")
        cash = res.frame[res.frame.asset_id == "cash"].set_index("month")
        assert purchases.loc[1, "purchase"] == pytest.approx(1000.0 * (1 + monthly(RATE)))
        assert cash.loc[1, "cash_balance"] == pytest.approx(0.0, abs=1e-9)
        # purchased at par at the market yield -> income equals the coupon
        assert purchases.loc[2, "investment_income"] == pytest.approx(purchases.loc[2, "coupon"])

    def test_external_feed_changes_purchases_dollar_for_dollar(self):
        base = project([par_monthly_bond()])
        feed = np.zeros(61)
        feed[12] = 500.0
        fed = project([par_monthly_bond()], external_cashflows=feed)
        dp = (
            fed.frame[fed.frame.asset_id == "purchase_only"].set_index("month")["purchase"]
            - base.frame[base.frame.asset_id == "purchase_only"].set_index("month")["purchase"]
        )
        assert dp.loc[12] == pytest.approx(500.0)
        assert dp.loc[:11].abs().max() == 0.0

    def test_external_drain_forces_sales_with_rate_driven_loss(self):
        # rates above the coupon -> market below book -> forced sales realize losses
        feed = np.zeros(61)
        feed[6] = -400.0
        res = project(
            [par_monthly_bond()],
            scenario=flat_economic_scenario(rate=0.08),
            external_cashflows=feed,
        )
        b = res.frame[res.frame.asset_id == "b1"].set_index("month")
        assert b.loc[6, "sale_proceeds"] > 0
        assert b.loc[6, "realized_gain_loss"] < 0
        cash = res.frame[res.frame.asset_id == "cash"].set_index("month")
        assert cash.loc[6, "cash_balance"] == pytest.approx(0.0, abs=1e-6)

    def test_shortest_first_sells_the_short_bond_only(self):
        feed = np.zeros(61)
        feed[6] = -200.0
        res = project(
            [par_monthly_bond("short", maturity=24), par_monthly_bond("long", maturity=240)],
            external_cashflows=feed,
            strat=strategy(sale_order="shortest_first"),
        )
        by_id = res.frame[res.frame.month == 6].set_index("asset_id")
        assert by_id.loc["short", "sale_proceeds"] > 0
        assert by_id.loc["long", "sale_proceeds"] == 0.0

    def test_cash_goes_negative_only_when_everything_is_sold(self):
        feed = np.zeros(25)
        feed[3] = -2000.0  # more than the whole portfolio is worth
        res = project([par_monthly_bond(par=500.0, maturity=12)], external_cashflows=feed, horizon=25)
        month3 = res.frame[res.frame.month == 3].set_index("asset_id")
        assert month3.loc["b1", "book_value"] == pytest.approx(0.0, abs=1e-8)   # sold out
        assert month3.loc["cash", "cash_balance"] < 0                            # borrowing


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_defaults_shrink_par_and_recover_the_assumed_share(self):
        scn = flat_economic_scenario(rate=RATE, annual_default_rate=0.03, recovery_rate=0.4)
        res = project([par_monthly_bond()], scenario=scn)
        b = res.frame[res.frame.asset_id == "b1"].set_index("month")
        assert b.loc[12, "par_outstanding"] == pytest.approx(1000.0 * (1 - 0.03))
        # at par, book written off each month equals par defaulted, so
        # recovery / (loss + recovery) is the recovery rate
        t = 5
        assert b.loc[t, "recovery"] / (b.loc[t, "default_loss"] + b.loc[t, "recovery"]) == pytest.approx(0.4)

    def test_par_outstanding_leaves_the_books_at_maturity(self):
        res = project([par_monthly_bond(maturity=24)])
        b = res.frame[res.frame.asset_id == "b1"].set_index("month")
        assert b.loc[23, "par_outstanding"] == pytest.approx(1000.0)
        assert b.loc[24, "principal"] == pytest.approx(1000.0)
        # repaid at month 24: par goes with the book value, not after it
        assert (b.loc[24:, "par_outstanding"] == 0.0).all()
        assert (b.loc[24:, "book_value"] == 0.0).all()

    def test_matured_bond_stops_defaulting(self):
        scn = flat_economic_scenario(rate=RATE, annual_default_rate=0.05, recovery_rate=0.4)
        res = project([par_monthly_bond(maturity=12)], scenario=scn, horizon=25)
        b = res.frame[res.frame.asset_id == "b1"].set_index("month")
        assert b.loc[12, "recovery"] > 0.0          # can still default in its maturity month
        assert (b.loc[13:, ["recovery", "default_loss"]] == 0.0).all().all()
        # and the survivors are repaid their par
        assert b.loc[12, "principal"] == pytest.approx(1000.0 * (1 - 0.05))

    def test_default_free_rating_is_untouched(self):
        scn = flat_economic_scenario(rate=RATE)
        res = project([par_monthly_bond()], scenario=scn)
        b = res.frame[res.frame.asset_id == "b1"]
        assert b["default_loss"].abs().sum() == 0.0
        assert b["recovery"].abs().sum() == 0.0


# ---------------------------------------------------------------------------
# Scenarios, shocks, output plumbing
# ---------------------------------------------------------------------------

class TestScenarioRuns:
    def test_project_scenarios_returns_labelled_results(self):
        engine = AssetProjectionEngine(horizon_months=25, **NO_EXPENSES)
        scns = {
            "low": flat_economic_scenario(rate=0.03, name="low"),
            "high": flat_economic_scenario(rate=0.07, name="high"),
        }
        out = engine.project_scenarios(pd.DataFrame([par_monthly_bond()]), scns, strategy())
        assert set(out) == {"low", "high"}
        mv = {k: v.frame[(v.frame.asset_id == "b1") & (v.frame.month == 0)]["market_value"].iloc[0]
              for k, v in out.items()}
        assert mv["high"] < mv["low"]

    def test_a_shock_moves_market_value_the_right_way(self):
        engine = AssetProjectionEngine(horizon_months=25, **NO_EXPENSES)
        base = flat_economic_scenario(rate=RATE, spread=0.01, annual_default_rate=0.005, name="base")
        shocks = [AssetShock("base"), AssetShock("up", rate_shift=0.02)]
        out = engine.project_scenarios(pd.DataFrame([par_monthly_bond()]), [shock.apply(base) for shock in shocks], strategy())
        assert set(out) == {"base+base", "base+up"}
        mv0 = lambda r: r.frame[(r.frame.asset_id == "b1") & (r.frame.month == 0)]["market_value"].iloc[0]  # noqa: E731
        assert mv0(out["base+up"]) < mv0(out["base+base"])

    def test_rating_detail_matches_asset_detail_totals(self):
        assets = [par_monthly_bond("a1", rating="A"), par_monthly_bond("a2", rating="A"),
                  par_monthly_bond("bbb", rating="BBB")]
        scn = flat_economic_scenario(rate=RATE, annual_default_rate=0.01)
        by_asset = project(assets, scenario=scn)
        by_rating = project(assets, scenario=scn, detail="rating")
        ids = set(by_rating.frame["asset_id"])
        assert {"holdings_A", "holdings_BBB", "cash", "purchase_only"} <= ids
        a = by_asset.total_by_month(["book_value", "investment_income"])
        r = by_rating.total_by_month(["book_value", "investment_income"])
        assert np.allclose(a["book_value"], r["book_value"], atol=1e-8)
        assert np.allclose(a["investment_income"], r["investment_income"], atol=1e-8)

    def test_projecting_from_a_file(self, tmp_path):
        path = tmp_path / "inventory.csv"
        pd.DataFrame([par_monthly_bond()]).to_csv(path, index=False)
        res = AssetProjectionEngine(horizon_months=13).project(str(path), flat_economic_scenario(rate=RATE))
        assert res.meta["n_bonds"] == 1

    def test_result_meta_records_the_run(self):
        res = project([par_monthly_bond(), {"asset_id": "c", "asset_class": "cash", "par": 50.0}])
        assert res.meta["n_bonds"] == 1
        assert res.meta["opening_cash"] == 50.0
        assert res.meta["opening_book_value"] == pytest.approx(1050.0)
        assert res.scenario == "flat"
        assert res.strategy == "test"
