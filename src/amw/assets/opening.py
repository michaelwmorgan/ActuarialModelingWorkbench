"""
amw.assets.opening
==================
**Step A3 at the valuation date: what each holding is worth, and the spread at which it is worth the market value its file gives.**

Inputs : an asset inventory, the economic scenario at month 0, and how borrowers prepay.
Calc   : the engine's own values at month 0. For a holding with a `market_value` of its own the spread over its rating's is solved: a value
         falls as its spread rises, so one spread at most gives it.
Outputs: each holding's market value and book yield; or the inventory with the solved spreads in `spread_adjustment`.

A company's own market value has in it what a rating's spread cannot know: the issuer, the sector, how easily the bond trades. Solved once, on
today's curve, the spread then goes with the holding through every month, scenario and stress.

Upstream  : `engine.holdings` (Steps A1-A4), `engine.purchases` (a value in one month), `schema`, `amw.core.solve`.
Downstream: `amw.runner.company` (`match_market_values`); `sba` and `duration`, `amw.runner.bscr`, `amw.runner.sba` and `amw.runner.review`
            (opening values).
Back-trace: `docs/formula-map.md` Step A3; `docs/methods.md`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR
from amw.core.solve import false_position
from amw.core.table_files import refuse_rows

from .economics import EconomicScenario
from .engine.holdings import _project_holdings
from .engine.purchases import values_when_bought
from .prepayment import PrepaymentAssumptions
from .schema import AssetClass, AssetSchema, coerce_assets


def opening_values(
    inventory: pd.DataFrame, scenario: EconomicScenario, prepayment: Optional[PrepaymentAssumptions] = None,
) -> pd.DataFrame:
    """Each holding at the valuation date (month 0), indexed by `asset_id`, on
    exactly the basis the asset engine takes it: `market_value` (Step A3) and
    `book_yield`, the annual effective yield that gives its book value (Step A2).
    Cash is its balance, and has no yield of its own."""
    table = coerce_assets(inventory)
    cash = (table["asset_class"] == AssetClass.CASH.value).to_numpy()
    out = pd.DataFrame({"market_value": table["par"].to_numpy(dtype=float), "book_yield": np.nan}, index=table["asset_id"].to_numpy())
    rows = table[~cash].reset_index(drop=True)
    if len(rows):
        grids = _project_holdings(rows, scenario, 2, prepayment or PrepaymentAssumptions())
        out.loc[~cash, "market_value"] = grids.mv[:, 0] * grids.surv[:, 0]
        out.loc[~cash, "book_yield"] = (1.0 + grids.y_m) ** MONTHS_PER_YEAR - 1.0
    return out


def opening_market_values(
    inventory: pd.DataFrame, scenario: EconomicScenario, prepayment: Optional[PrepaymentAssumptions] = None,
) -> pd.Series:
    """The market values of `opening_values`."""
    return opening_values(inventory, scenario, prepayment)["market_value"]


def match_market_values(
    inventory: pd.DataFrame, scenario: EconomicScenario, prepayment: Optional[PrepaymentAssumptions] = None,
) -> pd.DataFrame:
    """The inventory with, for each holding that has a `market_value`, the `spread_adjustment` at which it is worth that under `scenario` at
    month 0, in place of any it had. The others keep theirs.

    `market_value` comes back blank, because it has been used: the spreads are for today's curve, and are not to be solved again on a
    stressed one."""
    table = coerce_assets(inventory)
    given = (table["asset_class"] != AssetClass.CASH.value) & (table["par"] > 0) & table["market_value"].notna()
    if given.any():
        rows = table[given].reset_index(drop=True)
        target, limits = rows["market_value"].to_numpy(dtype=float), AssetSchema.NUMBERS["spread_adjustment"]
        n_full, prepayment = int(rows["maturity_months"].max()) + 2, prepayment or PrepaymentAssumptions()

        # FORMULA-MAP: Step A3 — a holding's own market value: solve MV[0](adj) = market_value by false position.
        def excess(spread: np.ndarray) -> np.ndarray:
            return 1.0 - values_when_bought(rows.assign(spread_adjustment=spread), scenario, n_full, prepayment) / target

        low, high = np.full(len(rows), limits.least), np.full(len(rows), limits.most)
        f_low, f_high = excess(low), excess(high)
        refuse_rows(rows, "market_value", (f_low > 0) | (f_high < 0),
                    f"what a spread between {limits.least:.0%} and {limits.most:.0%} over the rating's can give", "asset_id")
        table.loc[given, "spread_adjustment"] = false_position(excess, low, f_low, high, f_high)
    table["market_value"] = np.nan
    return table


__all__ = ["match_market_values", "opening_market_values", "opening_values"]
