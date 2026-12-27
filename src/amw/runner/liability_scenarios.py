"""
amw.runner.liability_scenarios
==============================
**Step S0 — a liability projected on each economic scenario's interest rates.**

Inputs : model points, a basis and a product; economic scenarios.
Calc   : a deferred annuity's renewal credited rate, its dynamic lapses and its market value
         adjustment read market interest rates (Step 1c), and so do the lump sums of a pension,
         so their cash flows and reserves differ by scenario. `market_rates` turns a
         scenario's yield curves into the `amw.core.MarketRates` a basis carries, and the block
         is projected once for each scenario on its own rates. Nothing flows back from the
         liability into the rates.
Outputs: one projection for each scenario, or its totals by month.

Upstream  : `amw.projection` (the engine), `amw.assets.economics` (the scenarios).
Downstream: `alm`, `sba`, `bscr_liability` and `company`.
Back-trace: `docs/formula-map.md` Step S0.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, Mapping, Optional, Union

import numpy as np
import pandas as pd

from amw.assets import EconomicScenario, EconomicScenarioSet
from amw.core import Basis, MarketRates, ProjectionResult
from amw.projection import Product, ProjectionEngine

Scenarios = Union[EconomicScenario, Mapping[str, EconomicScenario], Iterable[EconomicScenario], EconomicScenarioSet]


def market_rates(scenario: EconomicScenario, rating: Optional[str] = None) -> MarketRates:
    """A scenario's spot curves as the market rates a liability reads: annual
    effective rates by month and tenor (`tenor_months / 12` years), plus the
    scenario's credit spread for `rating` when given (a corporate yield rather
    than a risk-free one)."""
    # FORMULA-MAP: Step S0 — market rate[t, k] = spot[t, k] (+ the rating's spread[t]).
    rates = np.array(scenario.spot_rates, dtype=float)
    if rating is not None:
        rates = rates + np.array([scenario.spread(t, rating) for t in range(rates.shape[0])])[:, None]
    return MarketRates(np.asarray(scenario.tenor_months, dtype=float) / 12.0, rates, name=scenario.name)


def _scenario_map(scenarios: Scenarios) -> Dict[str, EconomicScenario]:
    if isinstance(scenarios, EconomicScenario):
        return {scenarios.name: scenarios}
    if isinstance(scenarios, EconomicScenarioSet):
        return scenarios.scenarios()
    if isinstance(scenarios, Mapping):
        return dict(scenarios)
    return {scn.name: scn for scn in scenarios}


def project_liability_scenarios(
    model_points: pd.DataFrame,
    basis: Basis,
    scenarios: Scenarios,
    engine: Optional[ProjectionEngine] = None,
    product: Optional[Product] = None,
    rating: Optional[str] = None,
    totals: bool = False,
) -> Dict[str, Union[ProjectionResult, pd.DataFrame]]:
    """Project the liability once per scenario, on that scenario's market rates.

    Each run uses a copy of `basis` with `market = market_rates(scenario, rating)`
    (its reserve basis unchanged; a market value adjustment in the reserve reads
    the same scenario's rates). Returns `{scenario name: ProjectionResult}`, the
    form `project_alm` takes for a liability per scenario. A product with no
    rate-sensitive terms gives the same result in every scenario.

    With `totals`, only the sums by month are kept (`ProjectionEngine.project_segments`): all
    the asset side needs, in far less memory than every policy's own rows."""
    engine = engine or ProjectionEngine()
    run = engine.project_segments if totals else engine.project
    return {name: run(model_points, dataclasses.replace(basis, market=market_rates(scenario, rating)), product=product, scenario=name)
            for name, scenario in _scenario_map(scenarios).items()}


__all__ = ["market_rates", "project_liability_scenarios"]
