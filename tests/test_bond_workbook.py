"""
What these tests prove: the bond workbook values bonds as the engine does. Its formulas, evaluated by a program that knows nothing
of the engine, tie to it for every kind of bond, month and scenario; and a bond or a curve changed in the workbook gives what the
engine gives on the same change.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.assets import AssetProjectionEngine, EconomicScenario, InvestmentExpenses, PurchaseTemplate, ReinvestmentStrategy
from amw.audit import excel_is_installed, recalculate, write_bond_values
from workbook_cells import column_cells


def _scenario(name: str, move: float, months: int = 6) -> EconomicScenario:
    """A sloping curve that moves by `move` over some months, with spreads that widen as it does."""
    reached = np.minimum(np.arange(months) / (months - 1), 1.0)[:, None]
    spread = np.linspace(0.01, 0.01 + abs(move) / 2, months)
    return EconomicScenario(name, np.array([3.0, 12.0, 60.0]), np.array([[0.03, 0.035, 0.045]]) + move * reached,
                            spreads={"A": 0.6 * spread, "BBB": spread},
                            default_rates={"A": np.full(months, 0.004), "BBB": np.linspace(0.01, 0.03, months)})


SCENARIOS = {"level": _scenario("level", 0.0), "down": _scenario("down", -0.03)}


@pytest.fixture(scope="module")
def bonds() -> pd.DataFrame:
    """One of each kind, short enough for the formula library."""
    rows = [
        {"asset_id": "bullet", "rating": "A", "coupon_rate": 0.05, "maturity_months": 20, "months_to_next_coupon": 2, "book_value": 97.0},
        {"asset_id": "sinking", "rating": "BBB+", "coupon_rate": 0.06, "maturity_months": 24, "coupon_interval_months": 3,
         "amortization": "sinking_fund",
         "sinking_fund_start_months": 7, "sinking_fund_rate": 0.4},
        {"asset_id": "level", "rating": "BBB", "coupon_rate": 0.08, "maturity_months": 18, "coupon_interval_months": 1, "amortization": "level",
         "spread_adjustment": 0.005},
        {"asset_id": "callable", "rating": "A", "coupon_rate": 0.046, "maturity_months": 24, "coupon_interval_months": 3, "call_type": "fixed",
         "first_call_months": 5,
         "call_price": 1.04, "par_call_months": 15},
        # called between two coupon dates, months 4 and 10
        {"asset_id": "known_call", "rating": "Baa2", "coupon_rate": 0.07, "maturity_months": 22, "call_price": 1.02, "call_month": 8},
        {"asset_id": "own_yield", "rating": "A", "coupon_rate": 0.0, "maturity_months": 11, "book_value": 95.0, "purchase_yield": 0.055},
    ]
    return pd.DataFrame(rows).assign(asset_class="bond", par=100.0)


@pytest.fixture(scope="module")
def workbook(bonds, tmp_path_factory):
    return write_bond_values(tmp_path_factory.mktemp("bonds") / "bonds.xlsx", bonds, SCENARIOS, months=16)


def _engine(bonds: pd.DataFrame, scenario: EconomicScenario, figure: str = "market_value") -> pd.DataFrame:
    new_money = ReinvestmentStrategy("one", (PurchaseTemplate("new_money", rating="A", maturity_months=12, weight=1.0),))
    frame = AssetProjectionEngine(horizon_months=24, investment_expenses=InvestmentExpenses.none()).project(bonds, scenario, new_money).frame
    return frame.pivot(index="asset_id", columns="month", values=figure)


@pytest.mark.parametrize("scenario, is_called", [("level", False), ("down", True)])
def test_its_formulas_tie_to_the_engine(workbook, bonds, scenario, is_called):
    """Every bond and month, on both scenarios. Rates that fall make the issuer call the callable bond, in the month the engine has it repaid."""
    done = recalculate(workbook, change={"Scenario": scenario, "Bond": "callable", "Valuation_month": 3},
                       read=["Called_in", "Value_then", "Reported_then"], with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    assert done.check["size"].iloc[:3].min() > 90.0
    repaid = _engine(bonds, SCENARIOS[scenario], "prepayment").loc["callable"].to_numpy().nonzero()[0]
    assert done.cells["Called_in"] == (repaid[0] if is_called else 0) and len(repaid) == is_called
    assert 0.0 < done.cells["Reported_then"] < done.cells["Value_then"]                      # some of it has defaulted by month 3


def test_a_changed_bond_and_curve_give_what_the_engine_gives(workbook, bonds):
    """A new bond typed into an empty row, another bond's coupon and one point of the curve."""
    new = {"asset_id": "new", "rating": "Baa1", "par": 250.0, "coupon_rate": 0.065, "maturity_months": 21}
    typed = {f"Bonds!{column}13": new[name] for column, name in zip("ABCDE", new)}
    done = recalculate(workbook, change={**typed, "Bonds!D7": 0.03, "Curves!E7": 0.06, "Bond": "new", "Valuation_month": 5},
                       read=["Reported value!B7:R13", "Reported_then"], with_excel=False)
    changed = pd.concat([bonds, pd.DataFrame([{**new, "asset_class": "bond"}])], ignore_index=True)
    changed.loc[0, "coupon_rate"] = 0.03
    level = SCENARIOS["level"]
    curve = level.spot_rates.copy()
    curve[:, 2] = 0.06                                                          # the level scenario keeps one month: its rates never change
    engine = _engine(changed, replace(level, spot_rates=curve)).loc[changed["asset_id"]].to_numpy()[:, :17]
    np.testing.assert_allclose(done.cells["Reported value!B7:R13"].astype(float), engine, rtol=1e-12, atol=1e-9)
    assert done.cells["Reported_then"] == pytest.approx(engine[-1, 5], rel=1e-12)


def test_a_file_that_cannot_be_written_says_what_to_do(bonds, tmp_path):
    """A folder in the file's place stands in for a workbook that another program has open."""
    (tmp_path / "bonds.xlsx").mkdir()
    with pytest.raises(PermissionError, match="bonds.xlsx could not be written. If it is open in another program, close it there first."):
        write_bond_values(tmp_path / "bonds.xlsx", bonds, SCENARIOS, 3)


def test_only_bonds_on_one_set_of_terms_are_taken(bonds, tmp_path):
    with pytest.raises(ValueError, match="values bonds"):
        write_bond_values(tmp_path / "a.xlsx", bonds.assign(asset_class="mbs"), SCENARIOS)
    other = replace(SCENARIOS["down"], tenor_months=np.array([3.0, 24.0, 60.0]))
    with pytest.raises(ValueError, match="one set of terms"):
        write_bond_values(tmp_path / "b.xlsx", bonds, {**SCENARIOS, "other": other})
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_long_bonds(tmp_path):
    rows = [{"asset_id": "30y", "rating": "AA", "coupon_rate": 0.04, "maturity_months": 360},
            {"asset_id": "callable", "rating": "BBB", "coupon_rate": 0.07, "maturity_months": 240, "call_type": "fixed", "first_call_months": 24,
             "call_price": 1.05, "par_call_months": 96}]
    curve = _scenario("down", -0.02)
    scenario = replace(curve, spreads={**curve.spreads, "AA": 0.5 * curve.spreads["A"]},
                       default_rates={**curve.default_rates, "AA": 0.5 * curve.default_rates["A"]})
    path = write_bond_values(tmp_path / "long.xlsx", pd.DataFrame(rows).assign(asset_class="bond", par=1e6), {"down": scenario})
    called = column_cells(path, "Bond terms", "Month it is called (0 = not)", 2)
    done = recalculate(path, read=[called])
    assert done.by == "Excel" and done.ties, done.check.to_string()
    assert done.cells[called][1] >= 24
