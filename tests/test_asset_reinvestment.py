"""
What these tests prove: reinvestment, the interest maintenance reserve,
investment expenses and the BMA scenario set follow the conventions a US or
Bermuda valuation actuary would check them against.

  - **Purchases of every class.** A template can buy any asset class the
    inventory takes. Every purchase is priced at par on the engine's own
    market value, on a sloped and moving curve, in every scenario, so it earns
    the market rate for its class, term and rating. A plain bond pushed
    through the general cohort path reproduces the closed-form ledger, sales
    included. Templates are checked the way the inventory is, and take their
    rating by class.
  - **A callable bond bought from a template** is born at par whether rates
    then fall, stay level or rise; it is called on its first call date when
    rates fall and not at all while they rise. On an inverted curve, where a
    call would cost the holder, its coupon is set to worst and so sits above a
    bullet's.
  - **The default strategy** is the insurer mix, and the old A ladder is still
    there by name.
  - **The accounting closes** with every class bought and then sold: cash
    movement equals net cash flows, and every row's book value moves by
    income plus purchases less receipts, write-offs and book value sold.
  - **IMR.** The balance is what has been deferred less what has been
    released; one sale's gain is released in equal monthly amounts over the
    sold asset's remaining life; opening IMR runs off over the months given;
    the IMR never moves cash.
  - **Investment expenses** are the class rate times the prior month's book
    value, paid out of cash; none unless asked for.
  - **BMA SBA.** Nine scenarios; the base rolls today's curve forward on its
    forward rates; the eight stresses have the prescribed sizes and shapes;
    spreads and defaults are untouched; the set on disk is the same set.
  - **Spread adjustment** raises the coupon a purchase earns, and lowers the
    value of a holding, by the extra spread.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assets import (
    BMA_SBA_STRESSES,
    CASH_ROW_ID,
    AssetProjectionEngine,
    EconomicScenario,
    InvestmentExpenses,
    PurchaseTemplate,
    ReinvestmentStrategy,
    bma_sba_scenarios,
    default_strategy,
    flat_economic_scenario,
    forward_curve_path,
    load_economic_scenarios,
)

from run_options import NO_EXPENSES

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "AGENCY", "CM1", "CM2", "CM3", "CM4", "CM5")
SPREADS = {"AAA": 0.004, "AA": 0.0055, "A": 0.0075, "BBB": 0.012, "BB": 0.025, "B": 0.04,
           "AGENCY": 0.011, "CM1": 0.013, "CM2": 0.016, "CM3": 0.02, "CM4": 0.028, "CM5": 0.04}
DEFAULTS = {"AAA": 0.0002, "AA": 0.0004, "A": 0.0008, "BBB": 0.002, "BB": 0.009, "B": 0.035,
            "AGENCY": 0.0, "CM1": 0.001, "CM2": 0.002, "CM3": 0.005, "CM4": 0.012, "CM5": 0.03}


def sloped_scenario(n: int = 400, drift: float = -0.015, name: str = "sloped") -> EconomicScenario:
    """An upward-sloping curve (3.0% short, 4.5% long) that moves by `drift`
    in parallel over the first five years, with spreads and defaults by rating."""
    tenors = np.array([3.0, 12.0, 60.0, 120.0, 240.0, 360.0, 600.0])
    curve = np.array([0.030, 0.033, 0.038, 0.041, 0.044, 0.045, 0.045])
    shift = drift * np.minimum(np.arange(n) / 60.0, 1.0)
    one = np.ones(n)
    return EconomicScenario(
        name=name, tenor_months=tenors, spot_rates=curve[None, :] + shift[:, None],
        spreads={r: one * SPREADS[r] for r in RATINGS},
        default_rates={r: one * DEFAULTS[r] for r in RATINGS},
        recovery_rates={r: 0.5 for r in RATINGS},
    )


def cash(amount: float = 1.0e6) -> pd.DataFrame:
    return pd.DataFrame([{"asset_id": "c", "asset_class": "cash", "par": amount}])


def portfolio() -> pd.DataFrame:
    return pd.DataFrame([
        {"asset_id": "bond_a", "asset_class": "bond", "par": 4.0e6, "coupon_rate": 0.05, "maturity_months": 96,
         "rating": "A"},
        {"asset_id": "callable", "asset_class": "bond", "par": 2.0e6, "coupon_rate": 0.058, "maturity_months": 144,
         "rating": "BBB", "call_type": "fixed", "first_call_months": 36, "call_price": 1.02},
        {"asset_id": "pool", "asset_class": "mbs", "par": 2.0e6, "coupon_rate": 0.05, "wac": 0.059,
         "maturity_months": 330, "age_months": 30},
        {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 1.5e6, "coupon_rate": 0.057,
         "maturity_months": 96, "amortization_months": 360, "lockout_months": 24, "ltv": 0.6, "dscr": 1.6},
        {"asset_id": "c", "asset_class": "cash", "par": 0.5e6},
    ])


def rows(frame: pd.DataFrame, asset_id: str) -> pd.DataFrame:
    return frame[frame.asset_id == asset_id].set_index("month")


def deposits_then_drain(n: int) -> np.ndarray:
    feed = np.zeros(n)
    feed[1:36] = 3.0e5           # three years of deposits: purchases of every template
    feed[36:] = -4.0e5           # then a drain: holdings sold first, then the purchases
    return feed


# ---------------------------------------------------------------------------
# Purchase templates
# ---------------------------------------------------------------------------

class TestPurchaseTemplates:
    def test_a_purchase_earns_interest_from_the_month_it_is_bought(self):
        """63 months to run and a coupon every 6: the first comes after 3 months and is half of the next. The purchase is worth par."""
        odd = PurchaseTemplate("odd", rating="A", maturity_months=63, terms={"coupon_interval_months": 6})
        frame = AssetProjectionEngine(horizon_months=14).project(cash(), sloped_scenario(), ReinvestmentStrategy("one", (odd,))).frame
        b = rows(frame, "purchase_odd")
        bought = int(b.index[b["purchase"] > 0][0])
        assert b.loc[bought, "market_value"] == pytest.approx(b.loc[bought, "purchase"], rel=1e-9)
        assert list(b.index[b["coupon"] > 0][:3]) == [bought + 3, bought + 6, bought + 9]               # the second is the first one reinvested
        assert b.loc[bought + 3, "coupon"] / b.loc[bought + 9, "coupon"] == pytest.approx(0.5, rel=1e-3)     # some of it has defaulted by then

    def test_template_rating_follows_the_class(self):
        assert PurchaseTemplate("b").rating == "A"
        assert PurchaseTemplate("m", asset_class="mbs", maturity_months=360).rating == "AGENCY"
        loan = PurchaseTemplate("l", asset_class="mortgage_loan", terms={"ltv": 0.55, "dscr": 1.8})
        assert loan.rating.startswith("CM")

    def test_template_terms_are_checked_like_the_inventory(self):
        with pytest.raises(ValueError, match="asset_class"):
            PurchaseTemplate("x", asset_class="equity")
        with pytest.raises(ValueError, match="cannot be template terms"):
            PurchaseTemplate("x", terms={"coupon_rate": 0.05})
        with pytest.raises(ValueError, match="cannot be template terms"):
            PurchaseTemplate("x", asset_class="mbs", terms={"wac": 0.06})
        with pytest.raises(ValueError):
            PurchaseTemplate("x", asset_class="clo", terms={"collateral_rating": "B"})  # no tranche slice

    def test_plain_bullet_is_a_bond_with_no_terms(self):
        assert PurchaseTemplate("b", terms={"sector": "utility"}).is_plain_bullet
        assert not PurchaseTemplate("b", terms={"coupon_interval_months": 6}).is_plain_bullet
        assert not PurchaseTemplate("m", asset_class="mbs").is_plain_bullet

    def test_default_strategy_spreads_new_money_like_an_insurer(self):
        mix = default_strategy()
        assert sum(mix.weights) == pytest.approx(1.0)
        bought = {t.asset_class for t in mix.templates}
        assert bought == {"bond", "mbs", "mortgage_loan", "cmbs", "clo", "abs"}

    @pytest.mark.parametrize("drift", [-0.02, 0.0, 0.02])
    def test_every_purchase_is_bought_at_par(self, drift):
        scenario = sloped_scenario(drift=drift)
        frame = AssetProjectionEngine(horizon_months=40).project(cash(), scenario, default_strategy()).frame
        purchases = frame[frame.asset_id.str.startswith("purchase_")]
        month1 = purchases[purchases.month == 1].set_index("asset_id")
        assert (month1["market_value"] / month1["book_value"]).to_numpy() == pytest.approx(1.0, abs=1e-9)
        # and later purchases too: a lone purchase in month 30 is born at par
        feed = np.zeros(40)
        feed[30] = 1.0e6
        later = AssetProjectionEngine(horizon_months=40).project(
            cash(0.0), scenario, default_strategy(), external_cashflows=feed).frame
        m30 = later[(later.month == 30) & later.asset_id.str.startswith("purchase_")].set_index("asset_id")
        assert (m30["market_value"] / m30["book_value"]).to_numpy() == pytest.approx(1.0, abs=1e-9)

    def test_par_pricing_on_a_sloped_curve_pays_less_than_the_spot_rate(self):
        # on an upward-sloping curve a par bond's yield sits below the zero rate at its term
        scenario = sloped_scenario(drift=0.0)
        frame = AssetProjectionEngine(horizon_months=4).project(
            cash(), scenario, ReinvestmentStrategy("one", (PurchaseTemplate("a10", rating="A"),))).frame
        p = rows(frame, "purchase_a10")
        coupon = 12 * p.loc[2, "coupon"] / p.loc[1, "book_value"]
        spot = scenario.spot(1, [120])[0] + SPREADS["A"]
        assert coupon < 12 * ((1 + spot) ** (1 / 12) - 1)

    def test_flat_curve_coupon_is_the_market_rate(self):
        frame = AssetProjectionEngine(horizon_months=4).project(
            cash(), flat_economic_scenario(rate=0.05, spread=0.01),
            ReinvestmentStrategy("one", (PurchaseTemplate("a10", rating="A"),))).frame
        p = rows(frame, "purchase_a10")
        assert 12 * p.loc[2, "coupon"] / p.loc[1, "book_value"] == pytest.approx(12 * (1.06 ** (1 / 12) - 1))

    def test_general_cohort_path_reproduces_the_closed_form_ledger(self):
        n = 121
        scenario = sloped_scenario()
        feed = deposits_then_drain(n)
        ledger = ReinvestmentStrategy("l", (PurchaseTemplate("a10", rating="A"),))
        general = ReinvestmentStrategy("g", (PurchaseTemplate("a10", rating="A", terms={"coupon_interval_months": 1}),))
        engine = AssetProjectionEngine(horizon_months=n, **NO_EXPENSES)
        a = rows(engine.project(portfolio(), scenario, ledger, external_cashflows=feed).frame, "purchase_a10")
        b = rows(engine.project(portfolio(), scenario, general, external_cashflows=feed).frame, "purchase_a10")
        assert b["sale_proceeds"].sum() > 0
        for col in ("purchase", "coupon", "principal", "book_value", "market_value", "investment_income",
                    "default_loss", "sale_proceeds", "realized_gain_loss", "imr_amortization"):
            assert b[col].to_numpy() == pytest.approx(a[col].to_numpy(), rel=1e-8, abs=1e-6), col

    def test_spread_adjustment_earns_the_extra_spread(self):
        scenario = flat_economic_scenario(rate=0.04, spread=0.01)
        strat = ReinvestmentStrategy("t", (
            PurchaseTemplate("plain", rating="BBB", weight=0.5),
            PurchaseTemplate("private", rating="BBB", weight=0.5, spread_adjustment=0.004),
        ))
        frame = AssetProjectionEngine(horizon_months=4).project(cash(), scenario, strat).frame
        yld = {k: 12 * rows(frame, f"purchase_{k}").loc[2, "coupon"] / rows(frame, f"purchase_{k}").loc[1, "book_value"]
               for k in ("plain", "private")}
        assert yld["private"] == pytest.approx(12 * (1.054 ** (1 / 12) - 1))
        assert yld["private"] - yld["plain"] == pytest.approx(0.004, abs=2e-4)

    def test_spread_adjustment_lowers_a_holdings_value(self):
        bond = {"asset_id": "b", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.05,
                "maturity_months": 120, "rating": "A"}
        engine = AssetProjectionEngine(horizon_months=2)
        scenario = flat_economic_scenario(rate=0.04, spread=0.01)
        plain = rows(engine.project(pd.DataFrame([bond]), scenario).frame, "b").loc[0, "market_value"]
        wider = rows(engine.project(pd.DataFrame([{**bond, "spread_adjustment": 0.005}]), scenario).frame,
                     "b").loc[0, "market_value"]
        assert wider < plain


# ---------------------------------------------------------------------------
# A callable bond bought from a template
# ---------------------------------------------------------------------------

CALLABLE = PurchaseTemplate("callable_a10", rating="A", maturity_months=120,
                            terms={"call_type": "fixed", "first_call_months": 24, "call_price": 1.0})


def without_defaults(scenario: EconomicScenario) -> EconomicScenario:
    """The same scenario with no credit defaults, so every dollar bought is
    still outstanding unless it is called."""
    return replace(scenario, default_rates={r: np.zeros_like(v) for r, v in scenario.default_rates.items()})


def inverted_scenario(n: int = 61) -> EconomicScenario:
    """A level, inverted curve (5.5% short, 4.0% long) with no defaults."""
    tenors = np.array([3.0, 12.0, 60.0, 120.0, 240.0, 360.0, 600.0])
    curve = np.array([0.055, 0.052, 0.046, 0.042, 0.040, 0.040, 0.040])
    one = np.ones(n)
    return EconomicScenario(
        name="inverted", tenor_months=tenors, spot_rates=np.tile(curve, (n, 1)),
        spreads={r: one * SPREADS[r] for r in RATINGS}, default_rates={r: one * 0.0 for r in RATINGS},
        recovery_rates={r: 0.5 for r in RATINGS},
    )


def callable_purchases(scenario: EconomicScenario, template: PurchaseTemplate = CALLABLE) -> pd.DataFrame:
    """Five years of buying `template` with $1m of opening cash and every
    coupon and call proceed after it."""
    frame = AssetProjectionEngine(horizon_months=61, **NO_EXPENSES).project(
        cash(), scenario, ReinvestmentStrategy("c", (template,))).frame
    return rows(frame, f"purchase_{template.name}")


class TestCallablePurchases:
    @pytest.mark.parametrize("drift", [-0.02, 0.0, 0.02])
    def test_born_at_par_whichever_way_rates_move(self, drift):
        p = callable_purchases(without_defaults(sloped_scenario(drift=drift)))
        assert p.loc[1, "book_value"] == pytest.approx(p.loc[1, "purchase"])
        assert p.loc[1, "market_value"] / p.loc[1, "book_value"] == pytest.approx(1.0, abs=1e-9)

    def test_called_on_the_first_call_date_when_rates_fall(self):
        p = callable_purchases(without_defaults(sloped_scenario(drift=-0.02)))
        called = p.index[p["prepayment"] > 0]
        assert called[0] == 1 + 24                       # bought in month 1, first call 24 months later
        assert p.loc[25, "prepayment"] == pytest.approx(p.loc[1, "purchase"])  # the whole first purchase
        assert p.loc[25, "prepayment_premium"] == 0.0     # called at par

    def test_not_called_when_rates_rise(self):
        p = callable_purchases(without_defaults(sloped_scenario(drift=0.02)))
        assert p["prepayment"].sum() == 0.0
        assert p.loc[60, "par_outstanding"] == pytest.approx(p["purchase"].sum())  # all still held

    def test_coupon_is_set_to_worst_when_a_call_would_cost_the_holder(self):
        # On an inverted curve the bond is worth least if called at the first date,
        # so it needs a higher coupon than a bullet to be worth par to worst.
        callable_ = callable_purchases(inverted_scenario())
        bullet = callable_purchases(inverted_scenario(), PurchaseTemplate(
            "bullet_a10", rating="A", maturity_months=120, terms={"coupon_interval_months": 6}))
        assert callable_.loc[1, "market_value"] / callable_.loc[1, "book_value"] == pytest.approx(1.0, abs=1e-9)
        assert callable_.loc[7, "coupon"] > bullet.loc[7, "coupon"]


# ---------------------------------------------------------------------------
# The accounting with every class bought and sold
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mixed_run():
    n = 121
    engine = AssetProjectionEngine(horizon_months=n,
                                   opening_imr=50_000.0, opening_imr_months=24)
    frame = engine.project(portfolio(), sloped_scenario(), default_strategy(),
                           external_cashflows=deposits_then_drain(n)).frame
    return frame, n


class TestAccounting:
    def test_every_template_was_bought_and_sold(self, mixed_run):
        frame, _ = mixed_run
        purchases = frame[frame.asset_id.str.startswith("purchase_")].groupby("asset_id")
        assert (purchases["purchase"].sum() > 0).all()
        assert (purchases["sale_proceeds"].sum() > 0).all()

    def test_cash_movement_equals_net_cashflows(self, mixed_run):
        frame, n = mixed_run
        cash_row = rows(frame, CASH_ROW_ID)
        net = frame.groupby("month")["net_asset_cashflow"].sum()
        movement = cash_row["cash_balance"].diff().iloc[1:]
        assert movement.to_numpy() == pytest.approx(net.iloc[1:].to_numpy(), abs=1e-6)

    def test_book_value_rolls_forward_on_every_row(self, mixed_run):
        frame, _ = mixed_run
        for asset_id, g in frame[frame.asset_id != CASH_ROW_ID].groupby("asset_id"):
            g = g.set_index("month")
            expected = (g.investment_income + g.purchase - g.coupon - g.principal - g.prepayment
                        - g.prepayment_premium - g.recovery - g.default_loss
                        - (g.sale_proceeds - g.realized_gain_loss))
            assert g.book_value.diff().iloc[1:].to_numpy() == pytest.approx(
                expected.iloc[1:].to_numpy(), abs=1e-6), asset_id


# ---------------------------------------------------------------------------
# Interest maintenance reserve and investment expenses
# ---------------------------------------------------------------------------

class TestIMR:
    def test_balance_is_deferred_less_released(self, mixed_run):
        frame, _ = mixed_run
        for asset_id, g in frame.groupby("asset_id"):
            g = g.set_index("month")
            deferred = g.realized_gain_loss.cumsum() + (50_000.0 if asset_id == CASH_ROW_ID else 0.0)
            assert (deferred - g.imr_amortization.cumsum()).to_numpy() == pytest.approx(
                g.imr_balance.to_numpy(), abs=1e-6), asset_id

    def test_opening_imr_runs_off_straight_line(self, mixed_run):
        frame, _ = mixed_run
        c = rows(frame, CASH_ROW_ID)
        assert c.loc[1:24, "imr_amortization"].to_numpy() == pytest.approx(50_000.0 / 24)
        assert c.loc[25:, "imr_amortization"].abs().max() == pytest.approx(0.0, abs=1e-9)

    def test_one_sales_gain_is_released_evenly_over_the_remaining_life(self):
        bond = {"asset_id": "b", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.06,
                "coupon_interval_months": 1, "maturity_months": 60, "rating": "A"}
        feed = np.zeros(80)
        feed[12] = -300.0
        frame = AssetProjectionEngine(horizon_months=80, **NO_EXPENSES).project(
            pd.DataFrame([bond]), flat_economic_scenario(rate=0.04),
            ReinvestmentStrategy("short", (PurchaseTemplate("a", maturity_months=24),)),
            external_cashflows=feed).frame
        b = rows(frame, "b")
        gain = b.loc[12, "realized_gain_loss"]
        assert gain > 0
        # sold at month 12, matures at month 60: released over months 13-60
        assert b.loc[13:60, "imr_amortization"].to_numpy() == pytest.approx(gain / 48)
        assert b.loc[61:, "imr_amortization"].abs().max() == pytest.approx(0.0, abs=1e-12)
        assert b.loc[60, "imr_balance"] == pytest.approx(0.0, abs=1e-9)

    def test_imr_never_moves_cash(self):
        n = 61
        scenario = sloped_scenario(drift=0.02)
        feed = np.zeros(n)
        feed[6:] = -2.0e5
        plain = AssetProjectionEngine(horizon_months=n).project(portfolio(), scenario, external_cashflows=feed)
        with_imr = AssetProjectionEngine(horizon_months=n, opening_imr=1e6).project(
            portfolio(), scenario, external_cashflows=feed)
        assert with_imr.frame["imr_amortization"].abs().sum() > 0
        assert rows(with_imr.frame, CASH_ROW_ID)["cash_balance"].to_numpy() == pytest.approx(
            rows(plain.frame, CASH_ROW_ID)["cash_balance"].to_numpy())


class TestInvestmentExpenses:
    def test_charged_unless_left_out(self):
        charged = AssetProjectionEngine(horizon_months=25).project(portfolio(), sloped_scenario()).frame
        free = AssetProjectionEngine(horizon_months=25, **NO_EXPENSES).project(portfolio(), sloped_scenario()).frame
        assert charged["investment_expense"].sum() > 0.0 == free["investment_expense"].abs().sum()

    def test_expense_is_the_class_rate_on_prior_book(self, mixed_run):
        frame, _ = mixed_run
        rates = InvestmentExpenses()
        for asset_id, g in frame.groupby("asset_id"):
            g = g.set_index("month")
            prior = (g.cash_balance.clip(lower=0) if asset_id == CASH_ROW_ID else g.book_value).shift(1).iloc[1:]
            expected = rates.rate(g.asset_class.iloc[0]) / 12 * prior
            assert g.investment_expense.iloc[1:].to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-9)

    def test_rates_are_checked(self):
        with pytest.raises(ValueError):
            InvestmentExpenses({"bond": 0.2})
        assert InvestmentExpenses({"BOND": 0.001}).rate("bond") == 0.001


# ---------------------------------------------------------------------------
# BMA scenario-based approach
# ---------------------------------------------------------------------------

class TestBmaSba:
    def test_shifted_scenario_starts_later(self):
        s = sloped_scenario(n=100)
        later = s.shifted(30)
        assert later.spot(5, [12, 120]) == pytest.approx(s.spot(35, [12, 120]))
        assert later.spot(500, [120]) == pytest.approx(s.spot(99, [120]))

    def test_base_rolls_forward_on_forward_rates(self):
        tenors = np.array([3.0, 12.0, 60.0, 120.0, 360.0])
        curve = np.array([0.03, 0.032, 0.037, 0.041, 0.045])
        path = forward_curve_path(tenors, curve, 200)
        months = np.arange(0, 1000, dtype=float)
        growth = (1 + np.interp(months, tenors, curve)) ** (months / 12)
        for t in (12, 60, 150):
            for k, m in enumerate(tenors):
                lhs = (1 + path[t, k]) ** (m / 12)
                assert lhs == pytest.approx(growth[int(t + m)] / growth[t], rel=1e-12)

    def test_nine_scenarios_with_the_prescribed_shapes(self):
        base = sloped_scenario(n=601)
        sba = bma_sba_scenarios(base)
        assert list(sba) == ["base"] + [name for name, _, _ in BMA_SBA_STRESSES]
        fwd = sba["base"]

        def shift(name, month, tenor):
            return float(sba[name].spot(month, [tenor])[0] - fwd.spot(month, [tenor])[0])

        assert shift("decrease", 0, 120) == pytest.approx(0.0)
        assert shift("decrease", 12, 120) == pytest.approx(-0.0015)
        assert shift("decrease", 120, 120) == pytest.approx(-0.015)
        assert shift("increase", 300, 120) == pytest.approx(0.015)
        assert shift("down_up", 60, 120) == pytest.approx(-0.015)
        assert shift("down_up", 120, 120) == pytest.approx(0.0, abs=1e-12)
        assert shift("up_down", 72, 120) == pytest.approx(0.012)
        for name, (y1, y10, y30) in {
            "decrease_positive_twist": (-0.015, -0.010, -0.005),
            "decrease_negative_twist": (-0.005, -0.010, -0.015),
            "increase_positive_twist": (0.005, 0.010, 0.015),
            "increase_negative_twist": (0.015, 0.010, 0.005),
        }.items():
            assert [shift(name, 120, t) for t in (12, 120, 360)] == pytest.approx([y1, y10, y30]), name
            assert shift(name, 60, 120) == pytest.approx(y10 / 2), name

    def test_spreads_and_defaults_are_untouched(self):
        base = sloped_scenario(n=601)
        for scenario in bma_sba_scenarios(base).values():
            assert scenario.spread(50, "BBB") == base.spread(50, "BBB")
            assert scenario.monthly_default_rate(50, "B") == base.monthly_default_rate(50, "B")

    def test_the_set_on_disk_is_the_same_set(self):
        illustrative = load_economic_scenarios("illustrative")
        on_disk = load_economic_scenarios("bma_sba")
        built = bma_sba_scenarios(illustrative["base"], horizon_months=601)
        assert list(on_disk) == list(built)
        for name, scenario in built.items():
            n = min(on_disk[name].horizon_months, scenario.horizon_months)
            assert on_disk[name].spot_rates[:n] == pytest.approx(scenario.spot_rates[:n], abs=1e-6), name

    def test_a_prefix_keeps_names_apart(self):
        sba = bma_sba_scenarios(replace(sloped_scenario(n=601), name="x"), prefix="sba_")
        assert all(name.startswith("sba_") and s.name == name for name, s in sba.items())
