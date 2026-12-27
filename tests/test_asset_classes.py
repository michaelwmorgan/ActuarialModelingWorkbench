"""
What these tests prove: the asset classes beyond a plain bullet bond behave the
way an investment actuary would check them by hand.

  - **Bonds.** Level-payment bonds pay level installments and amortize to zero;
    sinking funds retire their share each year. A callable bond is called
    when rates fall below its coupon and not when they rise, its premium
    amortizes to the call price, and its market value never exceeds the
    same bond without the call. A make-whole call is never exercised to
    refinance, and `call_month` forces a call.
  - **Agency MBS.** A PSA 100 pool reproduces the textbook month-by-month
    pass-through calculation to the cent. Prepayments speed up when rates fall,
    slow when they rise, ramp up with seasoning and burn out. The market
    value shows negative convexity, and in a level-rate scenario it equals
    the present value of the pool's own projected flows.
  - **CMO tranches.** Sequential slices add back up to the pass-through and
    pay in order. A PAC pays the same at any constant speed inside its bands
    while the support absorbs the difference, and PAC plus support is the
    collateral.
  - **Commercial mortgage loans.** No prepayment in lockout. Yield maintenance
    is paid when rates have fallen and not when they have risen. The balloon
    repays what amortization leaves.
  - **Structured tranches.** Losses reach a tranche only after collateral losses
    pass its attachment point, and they wipe it out at the detachment point.
    A mezzanine tranche's loss is nonlinear in the default rate. A CLO
    repays no principal while it reinvests.
  - **The accounting still closes** for a mixed portfolio with defaults and
    forced sales: cash movement equals the net cash flows, and every
    holding's book value moves by income less receipts, write-offs and the
    book value sold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import (
    AssetProjectionEngine,
    AssetShock,
    EconomicScenario,
    PrepaymentAssumptions,
    PurchaseTemplate,
    ReinvestmentStrategy,
    coerce_assets,
    commercial_mortgage_category,
    cpr_to_smm,
    flat_economic_scenario,
    psa_cpr,
)

from run_options import NO_EXPENSES

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "AGENCY", "CM1", "CM2", "CM3", "CM4", "CM5")


def strategy() -> ReinvestmentStrategy:
    return ReinvestmentStrategy(name="t", templates=(PurchaseTemplate("only", rating="A", maturity_months=60),))


def run(assets, scenario=None, horizon=121, prepayment=None, external=None, detail="asset"):
    scenario = scenario or flat_economic_scenario(rate=0.04)
    engine = AssetProjectionEngine(horizon_months=horizon, prepayment=prepayment or PrepaymentAssumptions(), **NO_EXPENSES)
    return engine.project(pd.DataFrame(assets), scenario, strategy(), external, detail)


def rows_of(result, asset_id) -> pd.DataFrame:
    return result.frame[result.frame.asset_id == asset_id].set_index("month")


def stepped_scenario(before: float, after: float, step_month: int, n: int = 400, spread: float = 0.0) -> EconomicScenario:
    """A level curve at `before` that moves to `after` at `step_month`."""
    rates = np.where(np.arange(n) < step_month, before, after)
    one = np.ones(n)
    return EconomicScenario(
        name=f"step_{before}_{after}", tenor_months=np.array([3.0, 600.0]),
        spot_rates=np.repeat(rates[:, None], 2, axis=1),
        spreads={r: one * spread for r in RATINGS},
        default_rates={r: one * 0.0 for r in RATINGS},
        recovery_rates={r: 0.0 for r in RATINGS},
    )


def mbs(asset_id="pool", par=1000.0, coupon=0.055, wac=0.06, wam=360, age=60, **extra):
    row = {"asset_id": asset_id, "asset_class": "mbs", "par": par, "coupon_rate": coupon,
           "wac": wac, "maturity_months": wam, "age_months": age}
    row.update(extra)
    return row


def cmo(asset_id, par, **extra):
    row = {"asset_id": asset_id, "asset_class": "cmo", "par": par, "coupon_rate": 0.05,
           "wac": 0.06, "maturity_months": 300, "age_months": 24}
    row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Prepayment conventions
# ---------------------------------------------------------------------------

class TestPrepaymentConventions:
    def test_psa_ramp_and_smm_round_trip(self):
        assert psa_cpr(1, 100) == pytest.approx(0.002)
        assert psa_cpr(15, 100) == pytest.approx(0.03)
        assert psa_cpr(30, 100) == pytest.approx(0.06)
        assert psa_cpr(200, 150) == pytest.approx(0.09)
        cpr = np.array([0.0, 0.06, 0.25, 0.6])
        assert 1 - (1 - cpr_to_smm(cpr)) ** 12 == pytest.approx(cpr)
        assert cpr_to_smm(0.06) == pytest.approx(1 - 0.94 ** (1 / 12))

    def test_rate_driven_cpr_rises_with_incentive_and_falls_with_burnout(self):
        a = PrepaymentAssumptions()
        incentives = np.linspace(-0.03, 0.03, 13)
        cpr = a.agency_cpr(incentives, 360, 0.0)
        assert np.all(np.diff(cpr) > 0)
        assert a.agency_cpr(0.015, 360, 3.0) < a.agency_cpr(0.015, 360, 0.0)
        assert a.agency_cpr(0.0, 6, 0.0) == pytest.approx(0.2 * a.agency_cpr(0.0, 360, 0.0))


# ---------------------------------------------------------------------------
# Bonds: amortization and calls
# ---------------------------------------------------------------------------

class TestBondSchedules:
    def test_level_payment_bond_pays_level_installments_and_amortizes_to_zero(self):
        res = run([{"asset_id": "amort", "asset_class": "bond", "par": 1200.0, "coupon_rate": 0.06,
                    "maturity_months": 60, "amortization": "level", "coupon_interval_months": 6}])
        b = rows_of(res, "amort")
        payments = (b.coupon + b.principal)[b.coupon + b.principal > 0]
        assert len(payments) == 10
        assert payments.to_numpy() == pytest.approx(np.full(10, payments.iloc[0]))
        i = 0.03
        assert payments.iloc[0] == pytest.approx(1200 * i / (1 - (1 + i) ** -10))
        assert b.principal.sum() == pytest.approx(1200.0)
        assert b.loc[60, "par_outstanding"] == 0.0 and b.loc[60, "book_value"] == pytest.approx(0.0, abs=1e-9)

    def test_sinking_fund_retires_its_share_each_year(self):
        res = run([{"asset_id": "sf", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.05,
                    "maturity_months": 60, "amortization": "sinking_fund", "sinking_fund_rate": 0.10,
                    "sinking_fund_start_months": 24, "coupon_interval_months": 12}])
        b = rows_of(res, "sf")
        assert b.principal[b.principal > 0].to_dict() == {24: 100.0, 36: 100.0, 48: 100.0, 60: 700.0}
        # each coupon is on the par outstanding during its year
        assert b.coupon[b.coupon > 0].to_dict() == pytest.approx({12: 50.0, 24: 50.0, 36: 45.0, 48: 40.0, 60: 35.0})


def callable_bond(**extra):
    row = {"asset_id": "call", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.07,
           "maturity_months": 120, "call_type": "fixed", "first_call_months": 24, "call_price": 1.0}
    row.update(extra)
    return row


class TestCalls:
    def test_called_when_rates_fall_below_the_coupon_and_not_when_they_rise(self):
        low = rows_of(run([callable_bond()], flat_economic_scenario(rate=0.03)), "call")
        assert low.loc[24, "prepayment"] == pytest.approx(1000.0)
        assert low.loc[25:, "coupon"].sum() == 0.0 and low.loc[24:, "par_outstanding"].sum() == 0.0
        high = rows_of(run([callable_bond()], flat_economic_scenario(rate=0.09)), "call")
        assert high.prepayment.sum() == 0.0
        assert high.loc[120, "principal"] == pytest.approx(1000.0)

    def test_issuer_waits_until_rates_fall(self):
        res = run([callable_bond(first_call_months=12)], stepped_scenario(0.08, 0.03, 40))
        b = rows_of(res, "call")
        assert b.prepayment[b.prepayment > 0].index.tolist() == [42]  # first coupon date after the drop

    def test_premium_amortizes_to_the_call_price(self):
        res = run([callable_bond(book_value=1060.0, call_price=1.02)], flat_economic_scenario(rate=0.03))
        b = rows_of(res, "call")
        assert b.loc[24, "prepayment_premium"] == pytest.approx(20.0)
        assert b.loc[24, "book_value"] == pytest.approx(0.0, abs=1e-9)
        cash = b.coupon.sum() + b.prepayment.sum() + b.prepayment_premium.sum()
        assert b.investment_income.sum() == pytest.approx(cash - 1060.0)

    def test_market_value_never_exceeds_the_same_bond_without_the_call(self):
        for rate in (0.02, 0.05, 0.09):
            scn = flat_economic_scenario(rate=rate)
            callable_mv = rows_of(run([callable_bond(first_call_months=60)], scn), "call").market_value
            straight_mv = rows_of(run([callable_bond(call_type="none")], scn), "call").market_value
            assert np.all(callable_mv.loc[:59] <= straight_mv.loc[:59] + 1e-9)
        # far out of the money the call is worthless
        scn = flat_economic_scenario(rate=0.12)
        assert rows_of(run([callable_bond()], scn), "call").market_value.loc[0] == pytest.approx(
            rows_of(run([callable_bond(call_type="none")], scn), "call").market_value.loc[0]
        )

    def test_make_whole_is_never_called_and_call_month_forces_a_call(self):
        scn = flat_economic_scenario(rate=0.02)
        mw = rows_of(run([callable_bond(call_type="make_whole", first_call_months=np.nan)], scn), "call")
        assert mw.prepayment.sum() == 0.0
        forced = rows_of(run([callable_bond(call_type="none", call_month=36, call_price=1.01)],
                             flat_economic_scenario(rate=0.09)), "call")
        assert forced.loc[36, "prepayment"] == pytest.approx(1000.0)
        assert forced.loc[36, "prepayment_premium"] == pytest.approx(10.0)
        # between the coupon dates 30 and 36, the interest for the two months since the last coupon comes with the call
        between = rows_of(run([callable_bond(call_type="none", call_month=32)], flat_economic_scenario(rate=0.09)), "call")
        assert between.loc[32, "coupon"] == pytest.approx(1000.0 * 0.07 * 2 / 12) and between.loc[33:, "coupon"].sum() == 0.0


# ---------------------------------------------------------------------------
# Agency MBS
# ---------------------------------------------------------------------------

def textbook_pass_through(par, wac, coupon, wam, age, psa, months):
    """The classic pass-through calculation, month by month."""
    r = wac / 12
    balance = par
    out = []
    for k in range(1, months + 1):
        remaining = wam - k + 1
        payment = balance * r / (1 - (1 + r) ** -remaining)
        scheduled = payment - balance * r
        smm = 1 - (1 - min(age + k, 30) / 30 * 0.06 * psa / 100) ** (1 / 12)
        prepaid = (balance - scheduled) * smm
        out.append((balance * coupon / 12, scheduled, prepaid))
        balance -= scheduled + prepaid
    return np.array(out), balance


class TestAgencyMBS:
    def test_psa_pool_matches_the_textbook_pass_through(self):
        res = run([mbs(age=0, prepay_psa=150)], horizon=121)
        p = rows_of(res, "pool")
        flows, balance = textbook_pass_through(1000.0, 0.06, 0.055, 360, 0, 150, 120)
        assert p.coupon.loc[1:120].to_numpy() == pytest.approx(flows[:, 0], rel=1e-10)
        assert p.principal.loc[1:120].to_numpy() == pytest.approx(flows[:, 1], rel=1e-10)
        assert p.prepayment.loc[1:120].to_numpy() == pytest.approx(flows[:, 2], rel=1e-10)
        assert p.loc[120, "par_outstanding"] == pytest.approx(balance, rel=1e-10)

    def test_prepayments_speed_up_as_rates_fall(self):
        first_five_years = [
            rows_of(run([mbs()], flat_economic_scenario(rate=rate)), "pool").prepayment.loc[1:60].sum()
            for rate in (0.02, 0.035, 0.05, 0.065)
        ]
        assert first_five_years == sorted(first_five_years, reverse=True)
        assert first_five_years[0] > 3 * first_five_years[-1]

    def test_constant_cpr_override(self):
        p = rows_of(run([mbs(prepay_cpr=0.12)], flat_economic_scenario(rate=0.02)), "pool")
        going_in = p.par_outstanding.shift(1)
        smm = p.prepayment / (going_in - p.principal)
        assert smm.loc[1:100].to_numpy() == pytest.approx(np.full(100, cpr_to_smm(0.12)))

    def test_seasoning_ramp_and_burnout(self):
        scn = flat_economic_scenario(rate=0.02)
        new = rows_of(run([mbs(age=0)], scn), "pool")
        seasoned = rows_of(run([mbs(age=60)], scn), "pool")
        assert new.prepayment.loc[1:6].sum() < 0.5 * seasoned.prepayment.loc[1:6].sum()

        def year_five_smm(burnout_rate):
            p = rows_of(run([mbs()], scn, prepayment=PrepaymentAssumptions(burnout_rate=burnout_rate)), "pool")
            return p.loc[60, "prepayment"] / (p.loc[59, "par_outstanding"] - p.loc[60, "principal"])
        assert year_five_smm(0.3) < 0.5 * year_five_smm(0.0)

    def test_market_value_shows_negative_convexity(self):
        base = flat_economic_scenario(rate=0.04)

        def value(asset, shift):
            scn = AssetShock("s", rate_shift=shift).apply(base) if shift else base
            return rows_of(run([asset], scn, horizon=13), asset["asset_id"]).market_value.loc[0]

        pool = mbs(wac=0.0625, coupon=0.0575)
        gain = value(pool, -0.01) - value(pool, 0.0)
        loss = value(pool, 0.0) - value(pool, 0.01)
        assert gain < loss          # an MBS gains less from a rally than it loses in a sell-off
        bond = {"asset_id": "bond", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.0575,
                "maturity_months": 120}
        assert value(bond, -0.01) - value(bond, 0.0) > value(bond, 0.0) - value(bond, 0.01)

    def test_level_rate_market_value_equals_pv_of_the_projected_flows(self):
        rate, spread = 0.04, 0.005
        scn = flat_economic_scenario(rate=rate, spread=spread)
        assets = [mbs(wam=300), cmo("seq", 400.0, tranche_type="sequential", tranche_start=0.3, tranche_end=0.7),
                  cmo("pac", 600.0, tranche_type="pac", pac_share=0.6)]
        res = run(assets, scn, horizon=301)
        df_rate = (1 + rate + spread) ** (-1 / 12)
        for asset_id in ("pool", "seq", "pac"):
            p = rows_of(res, asset_id)
            cash = (p.coupon + p.principal + p.prepayment).to_numpy()
            for t in (0, 12, 60, 150):
                pv = np.sum(cash[t + 1:] * df_rate ** np.arange(1, len(cash) - t))
                assert p.loc[t, "market_value"] == pytest.approx(pv, rel=1e-9), (asset_id, t)


# ---------------------------------------------------------------------------
# CMO tranches
# ---------------------------------------------------------------------------

class TestCMOTranches:
    def test_sequential_slices_add_up_to_the_pass_through(self):
        scn = flat_economic_scenario(rate=0.03)
        slices = [(0.0, 0.2), (0.2, 0.5), (0.5, 1.0)]
        assets = [cmo(f"s{i}", 1000.0 * (b - a), tranche_type="sequential", tranche_start=a, tranche_end=b)
                  for i, (a, b) in enumerate(slices)]
        assets.append(cmo("whole", 1000.0))
        res = run(assets, scn, horizon=301)
        whole = rows_of(res, "whole")
        parts = [rows_of(res, f"s{i}") for i in range(3)]
        for column in ("coupon", "principal", "prepayment", "par_outstanding"):
            assert sum(p[column] for p in parts).to_numpy() == pytest.approx(whole[column].to_numpy(), abs=1e-9)
        # paid in order: the senior is retired before the next slice sees principal
        senior_done = parts[0].index[parts[0].par_outstanding == 0][0]
        second = parts[1].principal + parts[1].prepayment
        assert second.loc[: senior_done - 1].sum() == 0.0 and second.loc[senior_done:].sum() > 0

    def test_pac_pays_to_schedule_anywhere_inside_its_bands(self):
        def pac_balance(psa):
            res = run([cmo("pac", 600.0, tranche_type="pac", pac_share=0.6, prepay_psa=psa),
                       cmo("sup", 400.0, tranche_type="support", pac_share=0.6, prepay_psa=psa),
                       cmo("all", 1000.0, prepay_psa=psa)], horizon=301)
            pac, sup, whole = rows_of(res, "pac"), rows_of(res, "sup"), rows_of(res, "all")
            assert (pac.par_outstanding + sup.par_outstanding).to_numpy() == pytest.approx(
                whole.par_outstanding.to_numpy(), abs=1e-9)
            return pac.par_outstanding.to_numpy(), sup.par_outstanding.to_numpy()

        pac_low, sup_low = pac_balance(110)
        pac_high, sup_high = pac_balance(290)
        assert pac_low == pytest.approx(pac_high, abs=1e-6)
        assert sup_low[60] > sup_high[60] + 50          # the support absorbed the speed difference
        pac_fast, _ = pac_balance(800)                   # far outside the bands the PAC breaks
        assert pac_fast[60] < pac_low[60] - 50


# ---------------------------------------------------------------------------
# Commercial mortgage loans
# ---------------------------------------------------------------------------

def loan(**extra):
    row = {"asset_id": "cml", "asset_class": "mortgage_loan", "par": 1000.0, "coupon_rate": 0.065,
           "maturity_months": 120, "amortization_months": 360, "lockout_months": 24,
           "yield_maintenance_months": 108, "ltv": 0.55, "dscr": 1.6}
    row.update(extra)
    return row


class TestCommercialMortgageLoans:
    def test_no_prepayment_in_lockout_and_yield_maintenance_when_rates_fall(self):
        low = rows_of(run([loan()], flat_economic_scenario(rate=0.03)), "cml")
        assert low.loc[:24, "prepayment"].sum() == 0.0
        assert low.loc[25:108, "prepayment"].sum() > 0
        assert (low.loc[25:108, "prepayment_premium"] > 0).all()
        assert low.loc[109:, "prepayment_premium"].sum() == 0.0
        high = rows_of(run([loan()], flat_economic_scenario(rate=0.09)), "cml")
        assert high.prepayment_premium.sum() == 0.0  # a below-market loan owes no yield maintenance

    def test_balloon_repays_what_amortization_leaves(self):
        b = rows_of(run([loan(prepay_cpr=0.0)]), "cml")
        assert b.loc[119, "par_outstanding"] > 800      # 30-year amortization leaves most of it
        # the final month repays that month's amortization plus the balloon: everything left
        assert b.loc[120, "principal"] == pytest.approx(b.loc[119, "par_outstanding"], rel=1e-12)
        assert b.loc[120, "par_outstanding"] == 0.0

    def test_risk_category_from_ltv_and_dscr(self):
        assert commercial_mortgage_category([0.5, 0.65, 0.5, 1.1], [2.0, 2.0, 1.2, 2.0]).tolist() == [
            "CM1", "CM1", "CM2", "CM2"]                 # the NAIC's table; tests/test_rbc.py checks its edges
        table = coerce_assets(pd.DataFrame([loan(), loan(asset_id="given", rating="CM4")]))
        assert table.rating.tolist() == ["CM1", "CM4"]


# ---------------------------------------------------------------------------
# Structured tranches
# ---------------------------------------------------------------------------

def tranche(asset_id, start, end, **extra):
    row = {"asset_id": asset_id, "asset_class": "clo", "par": 1000.0 * (end - start), "coupon_rate": 0.07,
           "maturity_months": 120, "amortization_months": 0, "prepay_cpr": 0.0,
           "tranche_type": "sequential", "tranche_start": start, "tranche_end": end,
           "collateral_rating": "B", "rating": "BBB"}
    row.update(extra)
    return row


class TestStructuredTranches:
    def test_losses_reach_a_tranche_between_its_attachment_and_detachment(self):
        annual, recovery = 0.04, 0.40
        scn = flat_economic_scenario(rate=0.04, annual_default_rate=annual, recovery_rate=recovery)
        res = run([tranche("senior", 0.0, 0.7), tranche("equity", 0.9, 1.0)], scn, horizon=119)
        monthly_loss = (1 - (1 - annual) ** (1 / 12)) * (1 - recovery)
        months = np.arange(119)
        expected_equity = 1 - np.clip(months * monthly_loss / 0.10, 0, 1)
        equity = rows_of(res, "equity").par_outstanding / 100.0
        assert equity.to_numpy() == pytest.approx(expected_equity, abs=1e-12)
        assert rows_of(res, "senior").default_loss.sum() == 0.0
        assert rows_of(res, "equity").recovery.sum() == 0.0

    def test_mezzanine_loss_is_nonlinear_in_the_default_rate(self):
        def mezz_loss(annual):
            scn = flat_economic_scenario(rate=0.04, annual_default_rate=annual, recovery_rate=0.4)
            return rows_of(run([tranche("mezz", 0.75, 0.90)], scn, horizon=119), "mezz").default_loss.sum()
        assert mezz_loss(0.01) == 0.0                         # losses stay inside the 10% below it
        assert mezz_loss(0.02) > 0
        assert mezz_loss(0.04) > 4 * mezz_loss(0.02)         # twice the defaults, many times the loss
        assert mezz_loss(0.08) == pytest.approx(150.0)        # and no more than the whole tranche

    def test_clo_repays_no_principal_while_it_reinvests(self):
        res = run([tranche("aaa", 0.0, 0.65, amortization_months=84, reinvestment_months=48, prepay_cpr=0.2)])
        a = rows_of(res, "aaa")
        assert (a.principal + a.prepayment).loc[:48].sum() == 0.0
        assert (a.principal + a.prepayment).loc[49:].sum() > 0

    def test_without_collateral_rating_a_tranche_defaults_by_its_own_rating(self):
        scn = flat_economic_scenario(rate=0.04, annual_default_rate=0.02, recovery_rate=0.5)
        a = rows_of(run([tranche("abs", 0.0, 1.0, asset_class="abs", collateral_rating="")], scn), "abs")
        assert a.recovery.sum() > 0 and a.default_loss.sum() > 0


# ---------------------------------------------------------------------------
# The accounting closes for a mixed portfolio
# ---------------------------------------------------------------------------

def mixed_portfolio():
    return [
        {"asset_id": "corp", "asset_class": "bond", "par": 1000.0, "coupon_rate": 0.05, "maturity_months": 84,
         "book_value": 1020.0, "rating": "BBB"},
        callable_bond(book_value=1030.0),
        {"asset_id": "sink", "asset_class": "bond", "par": 800.0, "coupon_rate": 0.045, "maturity_months": 96,
         "amortization": "sinking_fund", "sinking_fund_rate": 0.1},
        mbs(book_value=1010.0),
        cmo("pac", 600.0, tranche_type="pac", pac_share=0.6, book_value=590.0),
        cmo("seq", 300.0, tranche_type="sequential", tranche_start=0.5, tranche_end=0.8),
        loan(book_value=990.0),
        tranche("clo_mezz", 0.75, 0.9, book_value=140.0),
        tranche("cmbs", 0.0, 0.7, asset_class="cmbs", collateral_rating="CM3", amortization_months=360),
        {"asset_id": "abs", "asset_class": "abs", "par": 500.0, "coupon_rate": 0.05, "maturity_months": 48,
         "rating": "AAA"},
        {"asset_id": "c", "asset_class": "cash", "par": 300.0},
    ]


class TestMixedPortfolioAccounting:
    @staticmethod
    @pytest.fixture(scope="class")
    def result():
        scn = AssetShock("down", rate_shift=-0.01).apply(
            flat_economic_scenario(rate=0.045, spread=0.01, annual_default_rate=0.02, recovery_rate=0.45))
        feed = np.full(121, -90.0)
        feed[0] = 0.0
        return run(mixed_portfolio(), scn, external=feed)

    def test_cash_movement_equals_sum_of_net_cashflows(self, result):
        cash = rows_of(result, "cash").cash_balance
        net = result.frame.groupby("month")["net_asset_cashflow"].sum()
        assert (cash.diff().loc[1:] - net.loc[1:]).abs().max() < 1e-8
        assert result.frame.sale_proceeds.sum() > 0  # the feed forced sales

    def test_every_holding_book_rolls_forward(self, result):
        for asset_id in [a["asset_id"] for a in mixed_portfolio() if a["asset_class"] != "cash"]:
            h = rows_of(result, asset_id)
            receipts = h.coupon + h.principal + h.prepayment + h.prepayment_premium
            written_off = h.default_loss + h.recovery
            book_sold = h.sale_proceeds - h.realized_gain_loss
            expected = h.investment_income - receipts - written_off - book_sold
            assert (h.book_value.diff().loc[1:] - expected.loc[1:]).abs().max() < 1e-7, asset_id

    def test_opening_book_values_and_classes_carry_through(self, result):
        opening = result.frame[result.frame.month == 0].set_index("asset_id")
        assert opening.loc["pool", "book_value"] == pytest.approx(1010.0)
        assert opening.loc["pac", "book_value"] == pytest.approx(590.0)
        assert opening.loc["cml", "asset_class"] == "mortgage_loan"
        assert opening.loc["pool", "rating"] == "AGENCY"

    def test_rating_detail_groups_by_class(self):
        res = run(mixed_portfolio(), detail="rating", horizon=25)
        ids = set(res.frame.asset_id)
        assert {"holdings_BBB", "holdings_mbs_AGENCY", "holdings_cmo_AGENCY", "holdings_mortgage_loan_CM1"} <= ids
        full = run(mixed_portfolio(), horizon=25)
        assert res.frame.book_value.sum() == pytest.approx(full.frame.book_value.sum())


# ---------------------------------------------------------------------------
# Inventory validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row, message", [
    ({"asset_class": "bond", "amortization": "balloon"}, "amortization"),
    ({"asset_class": "bond", "call_type": "fixed"}, "first_call_months"),
    ({"asset_class": "cmo", "tranche_type": "sequential", "tranche_start": 0.6, "tranche_end": 0.4}, "`tranche_end` must be more"),
    ({"asset_class": "cmo", "tranche_type": "pac"}, "pac_share"),
    ({"asset_class": "mbs", "tranche_type": "sequential"}, "pass-through"),
    ({"asset_class": "abs", "collateral_rating": "BB"}, "attachment"),
    ({"asset_class": "loan"}, "`asset_class` must be one of"),
])
def test_inventory_validation(row, message):
    base = {"asset_id": "x", "par": 100.0, "coupon_rate": 0.05, "maturity_months": 60}
    with pytest.raises(ValueError, match=message):
        coerce_assets(pd.DataFrame([{**base, **row}]))


def test_blank_cells_take_the_column_default():
    table = coerce_assets(pd.DataFrame([
        {"asset_id": "a", "asset_class": "bond", "par": 1.0, "maturity_months": 12},
        {"asset_id": "b", "asset_class": "bond", "par": 1.0, "maturity_months": 12, "coupon_interval_months": 12,
         "call_type": "none", "rating": "BBB"},
        {"asset_id": "m", "asset_class": "mbs", "par": 1.0, "maturity_months": 300},
    ]))
    assert table.coupon_interval_months.tolist() == [6, 12, 6]
    assert table.call_type.tolist() == ["none"] * 3
    assert table.rating.tolist() == ["A", "BBB", "AGENCY"]
    assert table.sector.tolist() == ["corporate", "corporate", "agency_rmbs"]
