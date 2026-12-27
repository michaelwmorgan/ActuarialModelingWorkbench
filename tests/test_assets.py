"""
What these tests prove: the asset building blocks are trustworthy on their own,
before any portfolio logic runs. The inventory schema fills sensible defaults
and rejects malformed holdings; economic scenarios serve the curve, spread,
default and recovery numbers they were built from (including interpolating the
illustrative set's annual nodes to months); a bond's scheduled cash flows land
on the right months; the solved purchase yield reprices book value exactly; the
constant-yield book value amortizes a premium or discount to zero at maturity;
and market value equals book value whenever the market rate equals the purchase
yield — the parity that makes the two columns comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import (
    AssetShock,
    coerce_assets,
    flat_economic_scenario,
    load_economic_scenarios,
    read_assets,
)
from amw.assets.bonds import (
    annual_effective_to_monthly,
    bond_schedule,
    book_value_path,
    default_survival_grid,
    market_value_path,
    solve_purchase_yield_monthly,
)


def bond_row(**overrides) -> dict:
    row = {
        "asset_id": "b1", "asset_class": "bond", "par": 1000.0,
        "coupon_rate": 0.05, "coupon_interval_months": 6, "maturity_months": 120,
        "rating": "A",
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestAssetSchema:
    def test_coerce_fills_defaults_and_book_equals_par(self):
        out = coerce_assets(pd.DataFrame([{"asset_id": "b1", "asset_class": "bond", "par": 100.0,
                                           "maturity_months": 60}]))
        assert out.loc[0, "book_value"] == 100.0
        assert out.loc[0, "rating"] == "A"
        assert out.loc[0, "coupon_interval_months"] == 6

    def test_bond_without_maturity_rejected(self):
        with pytest.raises(ValueError, match="maturity_months"):
            coerce_assets(pd.DataFrame([{"asset_id": "b1", "asset_class": "bond", "par": 100.0}]))

    def test_duplicate_ids_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            coerce_assets(pd.DataFrame([bond_row(), bond_row()]))

    def test_unknown_asset_class_rejected(self):
        with pytest.raises(ValueError, match="asset_class"):
            coerce_assets(pd.DataFrame([bond_row(asset_class="equity")]))

    def test_file_roundtrip_maps_cusip_alias(self, tmp_path):
        df = pd.DataFrame([bond_row()]).rename(columns={"asset_id": "cusip"})
        path = tmp_path / "assets.csv"
        df.to_csv(path, index=False)
        out = read_assets(path)
        assert list(out["asset_id"]) == ["b1"]
        out.to_parquet(tmp_path / "assets.parquet", index=False)
        again = read_assets(tmp_path / "assets.parquet")
        assert len(again) == 1


# ---------------------------------------------------------------------------
# Economic scenarios
# ---------------------------------------------------------------------------

class TestEconomicScenarios:
    def test_flat_scenario_serves_its_inputs(self):
        scn = flat_economic_scenario(rate=0.04, spread=0.01, annual_default_rate=0.012, recovery_rate=0.5)
        assert scn.spot(0, [12])[0] == pytest.approx(0.04)
        assert scn.spot(360, [240])[0] == pytest.approx(0.04)
        assert scn.spread(5, "A") == pytest.approx(0.01)
        assert scn.annual_default_rate(5, "BBB") == pytest.approx(0.012)
        assert scn.monthly_default_rate(5, "BBB") == pytest.approx(1 - (1 - 0.012) ** (1 / 12))
        assert scn.recovery_rate("A") == 0.5
        # a notched rating takes its letter's values, in either agency's notation; one the
        # scenario does not have is an error, not a riskless asset
        assert scn.spread(0, "BBB+") == scn.spread(0, "Baa1") == pytest.approx(0.01)
        for ask in (scn.spread, scn.annual_default_rate):
            with pytest.raises(ValueError, match="for rating 'unrated'"):
                ask(0, "unrated")
        with pytest.raises(ValueError, match="recovery rate for rating 'NR'"):
            scn.recovery_rate("NR")

    def test_shock_shifts_compose_on_base(self):
        base = flat_economic_scenario(rate=0.04, spread=0.01, annual_default_rate=0.010)
        shocked = AssetShock("s", rate_shift=0.01, spread_shift=0.005, default_multiplier=2.0).apply(base)
        assert shocked.spot(0, [120])[0] == pytest.approx(0.05)
        assert shocked.spread(0, "A") == pytest.approx(0.015)
        assert shocked.annual_default_rate(0, "A") == pytest.approx(0.020)
        assert shocked.name == "flat+s"

    def test_spread_shock_can_be_graded_by_rating(self):
        base = flat_economic_scenario(rate=0.04, spread=0.01, annual_default_rate=0.010)
        shocked = AssetShock("g", spread_shift={"A": 0.01, "BBB": 0.02}).apply(base)
        assert shocked.spread(0, "A") == pytest.approx(0.02)
        assert shocked.spread(0, "BBB") == pytest.approx(0.03)
        assert shocked.spread(0, "AAA") == pytest.approx(0.01)   # left out -> unchanged
        assert shocked.spot(0, [120])[0] == pytest.approx(0.04)  # rates untouched

    def test_illustrative_set_loads_and_interpolates(self):
        scns = load_economic_scenarios("illustrative")
        assert set(scns) >= {"base", "up_200bps", "ramp_up", "adverse_credit"}
        base, ramp = scns["base"], scns["ramp_up"]
        # +200bps ramp over 60 months, written at annual nodes: month 6 is
        # halfway through the first year's climb of 40bps.
        assert ramp.spot(6, [120])[0] == pytest.approx(base.spot(6, [120])[0] + 0.002, abs=1e-9)
        assert ramp.spot(600, [120])[0] == pytest.approx(base.spot(600, [120])[0] + 0.02, abs=1e-9)
        # tenor interpolation between the 60m and 120m nodes
        mid = base.spot(0, [90])[0]
        assert base.spot(0, [60])[0] < mid < base.spot(0, [120])[0]


# ---------------------------------------------------------------------------
# Bond arithmetic
# ---------------------------------------------------------------------------

class TestBondMath:
    def test_scheduled_cashflows_land_on_coupon_months(self):
        bonds = coerce_assets(pd.DataFrame([bond_row(maturity_months=24)]))
        coupons, principal, _ = bond_schedule(bonds, 30)
        # semiannual 5% on 1000 par -> 25 at months 6, 12, 18, 24; nothing at 0
        assert coupons[0, 0] == 0.0
        assert list(np.flatnonzero(coupons[0])) == [6, 12, 18, 24]
        assert coupons[0, 6] == pytest.approx(25.0)
        assert principal[0, 24] == pytest.approx(1000.0)
        assert principal[0].sum() == pytest.approx(1000.0)

    @pytest.mark.parametrize("terms, dates", [
        (dict(maturity_months=57), [3, *range(9, 58, 6)]),                               # counted back from the maturity
        (dict(maturity_months=24, months_to_next_coupon=2), [2, 8, 14, 20, 24]),
        (dict(maturity_months=24, months_to_next_coupon=0), [6, 12, 18, 24]),            # a coupon paid on the valuation date itself
        (dict(maturity_months=5), [5]),
        (dict(maturity_months=5, months_to_next_coupon=5), [5]),
        (dict(maturity_months=26, coupon_interval_months=12), [2, 14, 26]),
    ])
    def test_a_bond_earns_interest_every_month_to_maturity(self, terms, dates):
        """Each coupon is for the months since the one before it, and the first for those since the valuation date."""
        bonds = coerce_assets(pd.DataFrame([bond_row(**terms)]))
        coupons, _, _ = bond_schedule(bonds, 61)
        assert list(np.flatnonzero(coupons[0])) == dates
        assert coupons[0, dates] == pytest.approx(1000.0 * 0.05 * np.diff([0, *dates]) / 12)
        assert coupons.sum() == pytest.approx(1000.0 * 0.05 * terms["maturity_months"] / 12)

    def test_a_bond_between_coupon_dates_is_priced_without_accrued_interest(self):
        """At a yield equal to its coupon a bond is worth par on a coupon date, and within 0.1% of it on any other date."""
        bonds = coerce_assets(pd.DataFrame([bond_row(asset_id=str(m), maturity_months=m) for m in range(55, 67)]))
        coupons, principal, _ = bond_schedule(bonds, 67)
        worth = (coupons + principal) @ 1.025 ** (-np.arange(67) / 6)
        assert worth[bonds["maturity_months"] % 6 == 0] == pytest.approx(1000.0, abs=1e-9)
        assert np.abs(worth - 1000.0).max() < 1.0

    def test_par_monthly_bond_yield_is_its_coupon(self):
        bonds = coerce_assets(pd.DataFrame([bond_row(coupon_rate=0.06, coupon_interval_months=1,
                                                     maturity_months=120)]))
        coupons, principal, _ = bond_schedule(bonds, 121)
        y = solve_purchase_yield_monthly(coupons + principal, np.array([1000.0]))
        assert y[0] == pytest.approx(0.06 / 12, abs=1e-10)

    def test_solved_yield_reprices_book_and_orders_with_price(self):
        bonds = coerce_assets(pd.DataFrame([
            bond_row(asset_id="premium", book_value=1080.0),
            bond_row(asset_id="par", book_value=1000.0),
            bond_row(asset_id="discount", book_value=920.0),
        ]))
        coupons, principal, _ = bond_schedule(bonds, 121)
        cf = coupons + principal
        y = solve_purchase_yield_monthly(cf, bonds["book_value"].to_numpy())
        t = np.arange(cf.shape[1])
        for i, book in enumerate([1080.0, 1000.0, 920.0]):
            assert np.sum(cf[i] * (1 + y[i]) ** (-t.astype(float))) == pytest.approx(book, abs=1e-6)
        assert y[0] < y[1] < y[2]  # pay more, earn less

    def test_book_value_amortizes_to_zero_at_maturity(self):
        bonds = coerce_assets(pd.DataFrame([
            bond_row(asset_id="premium", book_value=1080.0, maturity_months=60),
            bond_row(asset_id="discount", book_value=920.0, maturity_months=60),
            bond_row(asset_id="zero", coupon_rate=0.0, book_value=700.0, maturity_months=60),
        ]))
        coupons, principal, _ = bond_schedule(bonds, 61)
        cf = coupons + principal
        y = solve_purchase_yield_monthly(cf, bonds["book_value"].to_numpy())
        book = book_value_path(cf, y)
        assert book[:, 0] == pytest.approx(bonds["book_value"].to_numpy(), abs=1e-6)
        assert np.all(np.abs(book[:, 60:]) < 1e-6)          # nothing left after maturity
        # a zero-coupon bond is pure accretion: strictly rising to par
        zero = book[2, :60]
        assert np.all(np.diff(zero) > 0)
        assert zero[-1] * (1 + y[2]) == pytest.approx(1000.0, abs=1e-6)

    def test_market_value_equals_book_when_market_rate_is_purchase_yield(self):
        bonds = coerce_assets(pd.DataFrame([bond_row(book_value=1000.0, coupon_rate=0.05,
                                                     coupon_interval_months=1, maturity_months=120)]))
        coupons, principal, _ = bond_schedule(bonds, 121)
        cf = coupons + principal
        y = solve_purchase_yield_monthly(cf, np.array([1000.0]))
        scn = flat_economic_scenario(rate=float((1 + y[0]) ** 12 - 1), spread=0.0)
        mv = market_value_path(cf, bonds["rating"], scn, 121)
        book = book_value_path(cf, y)
        assert np.allclose(mv[:, :120], book[:, :120], atol=1e-6)

    def test_higher_rates_mean_lower_market_value(self):
        bonds = coerce_assets(pd.DataFrame([bond_row()]))
        coupons, principal, _ = bond_schedule(bonds, 121)
        cf = coupons + principal
        low = market_value_path(cf, bonds["rating"], flat_economic_scenario(rate=0.03), 1)
        high = market_value_path(cf, bonds["rating"], flat_economic_scenario(rate=0.06), 1)
        spread = market_value_path(cf, bonds["rating"], flat_economic_scenario(rate=0.03, spread=0.03), 1)
        assert high[0, 0] < low[0, 0]
        assert spread[0, 0] == pytest.approx(high[0, 0])  # spread discounts like rate

    def test_default_survival_compounds_the_monthly_decrement(self):
        bonds = coerce_assets(pd.DataFrame([bond_row(rating="BB")]))
        scn = flat_economic_scenario(annual_default_rate=0.012)
        surv, by_rating = default_survival_grid(bonds["rating"], scn, 25)
        assert surv[0, 0] == 1.0
        assert surv[0, 12] == pytest.approx(1 - 0.012)    # twelve monthly slices = the annual rate
        assert surv[0, 24] == pytest.approx((1 - 0.012) ** 2)
        assert "BB" in by_rating

    def test_monthly_rate_compounds_to_the_annual_rate(self):
        annual = np.array([0.05, 0.0])
        assert (1 + annual_effective_to_monthly(annual)) ** 12 - 1 == pytest.approx(annual)
