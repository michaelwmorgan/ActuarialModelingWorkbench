"""
What these tests prove: today's interest rates are read the way cash flows are discounted (Step A12).
Treasury yields are for bonds priced at par with two coupons a year; the spot rates worked out
from them price those bonds back at par. Scenarios that shift the curve start from today's and
arrive at the shift when they say.
"""

import numpy as np
import pytest

from amw.assets import load_economic_scenarios, shifted_scenarios
from amw.assumptions import par_to_spot, treasury_market, treasury_spot_curve
from amw.assumptions.treasury import SPOT_TERMS


def _price(years: float, coupon: float, terms, spot) -> float:
    """A bond of 100 with two coupons a year, discounted at annual effective spot rates."""
    due = np.arange(0.5, years + 0.25, 0.5)
    paid = np.full(len(due), 100.0 * coupon / 2.0)
    paid[-1] += 100.0
    return float((paid * (1.0 + np.interp(due, terms, spot)) ** -due).sum())


def test_a_flat_curve_by_hand():
    """5% twice a year is (1.025)^2 - 1 a year at every term."""
    np.testing.assert_allclose(par_to_spot(np.array([0.25, 30.0]), np.array([0.05, 0.05])), 1.025**2 - 1.0, rtol=1e-12)


def test_two_years_by_hand():
    """Par yields of 4% at a year and 5% at two: each discount factor from the ones before it."""
    got = par_to_spot(np.array([0.5, 1.0, 2.0]), np.array([0.04, 0.04, 0.05]), np.array([0.5, 1.0, 1.5, 2.0]))
    v = [1 / 1.02]
    for c in (0.02, 0.0225, 0.025):
        v.append((1 - c * sum(v)) / (1 + c))
    np.testing.assert_allclose(got, [v[0] ** -2 - 1, v[1] ** -1 - 1, v[2] ** (-1 / 1.5) - 1, v[3] ** -0.5 - 1], rtol=1e-12)


@pytest.mark.parametrize("month", ["2026-11", "2020-03", "2007-02"])
def test_treasury_spot_rates_price_treasuries_at_par(month):
    """At every term the Treasury publishes. Between the 12 terms kept, rates are interpolated,
    which moves a price by a few cents at most."""
    par, spot = treasury_market(month), treasury_spot_curve(month)
    np.testing.assert_allclose(spot.tenor_years, SPOT_TERMS)
    for years in (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0):
        coupon = float(np.interp(years, par.tenor_years, par.rates[0]))
        assert _price(years, coupon, spot.tenor_years, spot.rates[0]) == pytest.approx(100.0, abs=0.06), years


def test_scenarios_that_shift_todays_curve():
    credit = load_economic_scenarios("illustrative")["base"]
    today = np.array([0.03, 0.04, 0.05])
    made = shifted_scenarios(credit, np.array([12.0, 60.0, 120.0]), today, {"level": 0.0, "up": 0.03, "down": -0.04}, over_months=24)
    assert list(made) == ["level", "up", "down"] and made["up"].name == "up"
    for name, shift in (("level", 0.0), ("up", 0.03), ("down", -0.04)):
        # a quarter of the way after six months, then for good
        for month, share in ((0, 0.0), (6, 0.25), (24, 1.0), (300, 1.0)):
            np.testing.assert_allclose(made[name].spot(month, np.array([12.0, 60.0, 120.0])), np.maximum(today + shift * share, 0.0025), atol=1e-15)
        assert made[name].spread(0, "A") == credit.spread(0, "A") and made[name].monthly_default_rate(0, "BB") == credit.monthly_default_rate(0, "BB")
    next_month = shifted_scenarios(credit, np.array([12.0]), np.array([0.03]), {"up": 0.01}, over_months=1)["up"]
    assert [next_month.spot(t, np.array([12.0]))[0] for t in (0, 1, 2)] == pytest.approx([0.03, 0.04, 0.04])
    with pytest.raises(ValueError, match="AssetShock"):                                              # no shift at all would look like a result
        shifted_scenarios(credit, np.array([12.0]), np.array([0.03]), {"up": 0.01}, over_months=0)
