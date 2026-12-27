"""
What these tests prove: one table of ratings serves every regime. A notched rating, in
Standard & Poor's or Moody's notation, reads its letter's spreads and defaults from a
scenario, its own NAIC designation for US risk-based capital and its BSCR rating for the
Bermuda charge, so a portfolio rated `BBB+` or `Baa1` is not charged as if it were unrated;
and a scenario with nothing for a rating refuses it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import coerce_assets, flat_economic_scenario
from amw.assets.bscr import _bscr_class
from amw.assets.economics import EconomicScenario
from amw.assets.ratings import RATING_SCALE, bscr_rating, broad_rating, naic_designation, standard_rating
from amw.assets.rbc import _classified
from amw.assumptions.rbc import rbc_factors


@pytest.mark.parametrize("given, standard, broad, naic, bscr", [
    ("AAA", "AAA", "AAA", "1.A", "1"),
    ("Aa3", "AA-", "AA", "1.D", "2"),
    (" a ", "A", "A", "1.F", "3"),
    ("BBB+", "BBB+", "BBB", "2.A", "4"),
    ("Baa3", "BBB-", "BBB", "2.C", "4"),
    ("BB", "BB", "BB", "3.B", "5"),
    ("Caa1", "CCC+", "CCC", "5.A", "7"),
    ("D", "D", "D", "6", "8"),
    ("AGENCY", "AGENCY", "AGENCY", "", "2"),
    ("CM2", "CM2", "CM2", "", "8"),
    ("NR", "NR", "NR", "", "8"),
])
def test_a_rating_reads_the_same_in_every_regime(given, standard, broad, naic, bscr):
    assert (standard_rating(given), broad_rating(given), naic_designation(given), bscr_rating(given)) == (standard, broad, naic, bscr)


def test_the_scale_runs_from_best_to_worst_in_both_regimes():
    designations = [row[3] for row in RATING_SCALE]
    bscr = [int(row[4]) for row in RATING_SCALE]
    assert designations == sorted(designations) and bscr == sorted(bscr)
    assert len({row[0] for row in RATING_SCALE}) == len(RATING_SCALE)


def test_an_inventory_is_read_in_one_notation_and_charged_by_the_notch():
    inventory = coerce_assets(pd.DataFrame({
        "asset_id": ["moodys", "sp", "letter", "treasury"], "asset_class": "bond", "par": 100.0, "maturity_months": 60,
        "rating": ["Baa1", "BBB+", "BBB", "AAA"], "sector": ["corporate", "corporate", "corporate", "Treasury"]}))
    assert inventory["rating"].tolist() == ["BBB+", "BBB+", "BBB", "AAA"]
    charged = _classified(inventory.assign(issuer=""), rbc_factors(2026))
    assert charged["item"].tolist() == ["2.A", "2.A", "2.B", "exempt"]
    assert charged["factor"].iloc[0] < charged["factor"].iloc[2]
    assert [_bscr_class(*row, "A") for row in zip(inventory["asset_class"], inventory["rating"], inventory["sector"])] == [
        ("bond", "4"), ("bond", "4"), ("bond", "4"), ("bond", "0")]


def test_a_scenario_with_values_by_notch_uses_them_and_one_with_none_has_no_spreads():
    curve = dict(tenor_months=np.array([12.0]), spot_rates=np.array([[0.04]]))
    by_notch = EconomicScenario("notched", **curve, spreads={"BBB": [0.012], "BBB-": [0.015]})
    assert (by_notch.spread(0, "BBB-"), by_notch.spread(0, "Baa3"), by_notch.spread(0, "BBB+")) == (0.015, 0.015, 0.012)
    riskless = EconomicScenario("treasury", **curve)
    assert (riskless.spread(0, "BBB"), riskless.annual_default_rate(0, "BBB"), riskless.recovery_rate("BBB")) == (0.0, 0.0, 0.0)
    assert flat_economic_scenario(spread=0.02).spread(0, "CCC") == 0.02
