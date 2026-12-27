"""
amw.runner.sba
==============
**Steps S5-S6 — the starting assets a block needs in a scenario, and the BMA SBA best estimate liability.**

Inputs : a liability projection on the best estimate basis, valued to run-off;
         an asset inventory; economic scenarios (by default the BMA's nine,
         `bma_sba_scenarios`); a reinvestment strategy; an asset engine; the
         SBA asset rules (`amw.assets.sba.SbaAssetRules`).
Calc   : Step S5, for one scenario: pay the block's operating cash flow into the
         asset cash account each month and find the smallest multiple `k` of
         the starting portfolio for which the cash account never goes below
         zero. Shortfalls are met by forced sales of the sellable assets only;
         once those are gone the account would have to borrow, which the SBA
         does not allow (and negative cash may not be rolled forward). The
         required assets are `k` times the portfolio's opening market value.

         `k` is found by bracketing. Each trial projects the assets and is
         measured by the room it leaves: the least cash and sellable assets
         held at any month-end, discounted to the valuation date at the
         scenario's short rates. Assets are sold before the account goes below
         zero, so a trial that borrows has negative room, its worst deficit.
         The next trial is where the line between the largest failing and the
         smallest passing multiple crosses zero room (the Illinois method: an
         end that has not moved twice running counts for half), or halfway
         between them when that does not close in. It stops when the two are
         within `tolerance` of each other, and reports the passing one. The
         portfolio is valued at today's prices (for the SBA, the base
         scenario's month-0 curve, which the nine scenarios share).

         When the block's own cash flows, accumulated at the short rate, never
         go negative even with no assets, the requirement is zero or below. It
         is then reported as minus their present value at the short rates: the
         loan at the short rate, taken at the valuation date in place of any
         assets, that they repay by run-off (`negative = True`, no asset
         projection). The SBA allows no borrowing, so a negative BEL is a
         flag for review, not an amount to book.

         Step S6: run Step S5 under each scenario (on several cores). The BEL is
         the largest requirement; that scenario is the biting scenario. The
         cost of mismatch is the BEL less the base scenario's requirement.
Outputs: `RequiredAssets` per scenario; `SbaBelResult` with the BEL, the
         biting scenario, a table by scenario (requirement, multiple, asset
         sales and purchases as a share of the BEL), the eligible portfolio and
         purchase menu used, and the asset projection at each solved multiple.

Upstream  : `amw.assets` (the engine, the scenarios, and `sba`, which assets may back a best estimate); a best estimate liability.
Downstream: `liability_spread` (Step S7), `bscr` (Steps B2 and B8), `company` (Step C2).
Back-trace: `docs/formula-map.md` Steps S5-S6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import (
    CASH_ROW_ID,
    PURCHASE_ROW_PREFIX,
    AssetBalance,
    AssetFlow,
    AssetProjectionEngine,
    AssetResult,
    EconomicScenario,
    EconomicScenarioSet,
    ReinvestmentStrategy,
    bma_sba_scenarios,
    coerce_assets,
    default_strategy,
    load_economic_scenarios,
    read_assets,
)
from amw.assets.bonds import annual_effective_to_monthly
from amw.assets.sba import (
    SbaAssetRules,
    SbaPortfolio,
    describe_rules,
    opening_market_values,
    sba_portfolio,
    sba_reinvestment_strategy,
)
from amw.core import Occupancy, ProjectionResult, run_all
from amw.reporting import monthly_totals
from amw.runner.alm import LiabilityInput, LiabilitySource, liability_series

ScenarioArg = Union[None, EconomicScenario, Dict[str, EconomicScenario], List[EconomicScenario],
                    EconomicScenarioSet]

#: largest number of trial projections per scenario before the solve gives up
MAX_TRIALS = 60


@dataclass
class RequiredAssets:
    """Step S5 for one scenario: the starting assets the block needs.

    `required_assets` is the opening market value of `scale` times the
    portfolio (or, when `negative`, the zero-or-negative cash position that
    suffices). `result` is the asset projection at that multiple (`None`
    when negative). `asset_sales` and `purchases` are the sale proceeds and
    purchases over the whole projection; `lowest_cash` is the lowest month-end
    cash balance (0 up to rounding at the solved multiple). `trace` lists
    every trial as `(multiple, room)`, in order: the room is below zero when
    the trial had to borrow."""

    scenario: str
    required_assets: float
    scale: float
    opening_market_value: float
    negative: bool
    trials: int
    lowest_cash: float
    asset_sales: float
    purchases: float
    ending_market_value: float
    result: Optional[AssetResult] = None
    trace: List[Tuple[float, float]] = field(default_factory=list)

    def row(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in ("result", "trace")}


def short_rate_accumulation(scenario: EconomicScenario, n: int) -> np.ndarray:
    """`acc[t]`: $1 at the valuation date rolled up in the cash account to
    month `t`, earning `short_rate(t - 1)` in month `t` (as the asset engine's
    cash account does)."""
    acc = np.ones(n)
    for t in range(1, n):
        acc[t] = acc[t - 1] * (1.0 + float(annual_effective_to_monthly(np.array(scenario.short_rate(t - 1)))))
    return acc


def cash_only_requirement(feed: np.ndarray, acc: np.ndarray) -> float:
    """The opening cash a block needs if it holds nothing but cash earning the
    short rate, with its cash flows `feed` paid in. With `A[t]` the feed rolled
    up at the short rate to month `t`: if `A` goes negative, the smallest
    opening balance that keeps the account at or above zero every month,
    `max over t of -A[t] / acc[t]`; if it never does, minus the present value
    of the whole feed, `-A[N] / acc[N]` (zero or below: a loan the block
    repays by run-off)."""
    # FORMULA-MAP: Step S5 — cash only: need = max_t -A[t]/acc[t] if positive, else -A[N]/acc[N].
    pv_to_date = np.cumsum(feed / acc)                # A[t] / acc[t]
    need = float(np.max(-pv_to_date))
    return need if need > 0 else float(-pv_to_date[-1])


def _scaled(inventory: pd.DataFrame, k: float) -> pd.DataFrame:
    out = inventory.copy()
    for col in ("par", "book_value"):
        if col in out:
            out[col] = out[col] * k
    return out


def _cash_path(result: AssetResult) -> np.ndarray:
    frame = result.frame
    cash = frame[frame["asset_id"] == CASH_ROW_ID].sort_values("month")
    return cash[AssetBalance.CASH.value].to_numpy(dtype=float)


def _sellable_rows(inventory: pd.DataFrame, strategy: ReinvestmentStrategy) -> List[str]:
    """The result rows that may be sold to pay what is due: holdings and purchases."""
    held = inventory.loc[inventory["sellable"].astype(bool), "asset_id"].astype(str)
    return [*held, *(f"{PURCHASE_ROW_PREFIX}{tpl.name}" for tpl in strategy.templates if tpl.sellable)]


def _room(result: AssetResult, acc: np.ndarray, sellable: List[str]) -> float:
    """The least cash and sellable assets at any month-end, discounted to the valuation date at
    the short rates. Below zero it is the worst cash deficit: by then all of them are sold."""
    # FORMULA-MAP: Step S5 — room(k) = min_t (cash[t] + market value of what may be sold[t]) / acc[t]; the requirement is the multiple k where it is
    # zero.
    frame = result.frame
    worth = frame[frame["asset_id"].isin(sellable)].groupby("month")[AssetBalance.MARKET_VALUE.value].sum()
    cash = _cash_path(result)
    return float(np.min((cash + worth.reindex(range(len(cash)), fill_value=0.0).to_numpy()) / acc[: len(cash)]))


def _next_multiple(failing: Tuple[float, float], passing: Tuple[float, float], tolerance: float, halve: bool) -> float:
    """Where the line between a failing and a passing trial, each `(multiple, room)`, crosses
    zero room, but at least `0.9 x tolerance` inside both, so that the last trial closes the
    bracket. Halfway when asked to `halve`, or when the passing trial shows no room (a
    portfolio that may not be sold leaves none however large it is)."""
    (low, short), (high, spare) = failing, passing
    gap = 0.9 * tolerance * high
    if halve or spare <= 0.0 or high - low <= 2.0 * gap:
        return 0.5 * (low + high)
    estimate = low + (high - low) * short / (short - spare)
    return min(max(estimate, low + gap), high - gap)


def required_starting_assets(
    feed,
    inventory: pd.DataFrame,
    scenario: EconomicScenario,
    strategy: ReinvestmentStrategy,
    engine: AssetProjectionEngine,
    tolerance: float = 1e-5,
    keep_result: bool = True,
    valuation_scenario: Optional[EconomicScenario] = None,
) -> RequiredAssets:
    """Step S5: the smallest multiple of `inventory` whose cash account never
    goes below zero with the block's cash flows `feed[t]` paid in (see the
    module docstring). `feed` needs one value per asset-engine month.

    The requirement is that multiple of the portfolio's market value at
    today's prices: on `valuation_scenario`'s month-0 curve (the base
    scenario, for the SBA), or on `scenario`'s own when not given."""
    n = int(engine.horizon_months)
    feed = np.asarray(feed, dtype=float)
    if len(feed) != n:
        raise ValueError(f"feed has {len(feed)} months; the asset engine projects {n}.")
    table = coerce_assets(inventory)
    mv = float(opening_market_values(table, valuation_scenario or scenario, engine.prepayment).sum())
    if mv <= 0:
        raise ValueError("The starting portfolio has no market value to scale.")
    acc = short_rate_accumulation(scenario, n)
    cash_need = cash_only_requirement(feed, acc)
    if cash_need <= 0:
        return RequiredAssets(scenario.name, cash_need, float("nan"), mv, True, 0, 0.0, 0.0, 0.0, 0.0, None)

    cache: Dict = {}
    trace: List[Tuple[float, float]] = []
    sellable = _sellable_rows(table, strategy)
    failing, passing = (0.0, -cash_need), None                    # with no assets, the room is what cash alone falls short by
    res: Optional[AssetResult] = None                             # the run at the passing multiple
    k, last_side, widths = cash_need / mv, 0, []                  # the bracket after each trial
    for count in range(1, MAX_TRIALS + 1):
        run = engine.project(_scaled(table, k), scenario, strategy, external_cashflows=feed, purchase_cache=cache)
        room = _room(run, acc, sellable)
        trace.append((k, room))
        # FORMULA-MAP: Step S5 — a multiple k passes when the cash account never goes below zero (no borrowing).
        side = 1 if room >= -1e-8 * mv * k else -1
        if side > 0:
            passing, res = (k, max(room, 0.0)), run
            if last_side > 0:
                failing = (failing[0], 0.5 * failing[1])
        elif passing is None:
            before, failing = failing, (k, room)
        else:
            failing = (k, room)
            if last_side < 0:
                passing = (passing[0], 0.5 * passing[1])
        last_side = side
        if passing is None:
            if k > 1e9 * max(cash_need / mv, 1.0):
                raise ValueError(f"{scenario.name}: no multiple of the portfolio meets the cash flows without "
                                 "borrowing; the sellable assets and cash cannot pay them when due.")
            slope = (room - before[1]) / (k - before[0])          # go on along the line through the last two
            k = (k - room / slope) * (1.0 + tolerance) if slope > 0.0 else 2.0 * k
            continue
        widths.append(passing[0] - failing[0])
        if widths[-1] <= tolerance * passing[0]:
            break
        k = _next_multiple(failing, passing, tolerance, halve=len(widths) > 4 and widths[-1] > 0.5 * widths[-5])
    else:
        raise RuntimeError(f"{scenario.name}: the required-assets solve did not converge in {MAX_TRIALS} trials.")

    k_hi = passing[0]
    frame = res.frame
    last = frame[frame["month"] == n - 1][AssetBalance.MARKET_VALUE.value].sum()
    return RequiredAssets(
        scenario=scenario.name,
        required_assets=float(k_hi * mv),
        scale=float(k_hi),
        opening_market_value=mv,
        negative=False,
        trials=count,
        lowest_cash=float(_cash_path(res).min()),
        asset_sales=float(frame[AssetFlow.SALE_PROCEEDS.value].sum()),
        purchases=float(frame[AssetFlow.PURCHASE.value].sum()) if AssetFlow.PURCHASE.value in frame else 0.0,
        ending_market_value=float(last),
        result=res if keep_result else None,
        trace=trace,
    )


def _solve_task(args) -> RequiredAssets:
    """Worker task: Step S5 for one scenario."""
    feed, inventory, scenario, strategy, engine, tolerance, keep, valuation = args
    return required_starting_assets(feed, inventory, scenario, strategy, engine, tolerance, keep, valuation)


def solve_scenarios(
    feed, inventory: pd.DataFrame, scenarios: Dict[str, EconomicScenario], strategy: ReinvestmentStrategy,
    engine: AssetProjectionEngine, tolerance: float = 1e-5, workers: int = 1, keep_results: bool = True,
    valuation_scenario: Optional[EconomicScenario] = None,
) -> Dict[str, RequiredAssets]:
    """Step S5 under each scenario, one scenario per worker process when
    `workers` > 1 (`-1` = every core; on Windows call it under
    `if __name__ == "__main__":`). `feed` is the block's cash flows, or
    `{scenario name: cash flows}` when they move with interest rates."""
    feeds = feed if isinstance(feed, Mapping) else {name: feed for name in scenarios}
    tasks = [(feeds[name], inventory, scn, strategy, engine, tolerance, keep_results, valuation_scenario)
             for name, scn in scenarios.items()]
    solved = run_all(_solve_task, tasks, workers)
    for name, one in zip(scenarios, solved):
        one.scenario = name                       # report under the caller's key
    return dict(zip(scenarios, solved))


# ---------------------------------------------------------------------------
# Step S6: the SBA best estimate liability
# ---------------------------------------------------------------------------

@dataclass
class SbaBelResult:
    """The BMA SBA best estimate liability and how it was reached.

    `by_scenario` has one row per scenario: `required_assets`, `scale`,
    `negative`, `trials`, `asset_sales` and `purchases` (also as a share of
    the BEL), `lowest_cash` and `ending_market_value`. `portfolio` is the
    eligible portfolio (`SbaPortfolio`: classification and checks), `menu`
    the purchase templates kept or dropped, `strategy` the menu as run,
    `assets` the asset projection at each scenario's solved multiple,
    `liability` the cash flows fed to the assets and `feed` the same by asset-engine
    month (the base scenario's, with a liability per scenario), `scenarios` the scenarios
    run and `inputs` the arguments given."""

    bel: float
    biting_scenario: str
    base_requirement: float
    cost_of_mismatch: float
    by_scenario: pd.DataFrame
    portfolio: SbaPortfolio
    menu: pd.DataFrame
    strategy: ReinvestmentStrategy
    assets: Dict[str, Optional[AssetResult]]
    liability: pd.DataFrame
    feed: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scenarios: Dict[str, EconomicScenario] = field(default_factory=dict)
    inputs: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def base_scenario(self) -> EconomicScenario:
        return self.scenarios[self.meta["base_scenario"]]


def _scenario_dict(scenarios: ScenarioArg) -> Dict[str, EconomicScenario]:
    if scenarios is None:
        return load_economic_scenarios("bma_sba")
    if isinstance(scenarios, EconomicScenario):
        return bma_sba_scenarios(scenarios)
    if isinstance(scenarios, EconomicScenarioSet):
        return dict(scenarios.scenarios())
    if isinstance(scenarios, dict):
        return dict(scenarios)
    return {s.name: s for s in scenarios}


def _still_in_force(liability: LiabilityInput) -> bool:
    """Whether anyone is in force in the projection's last month; True when it does not say."""
    monthly = liability.total_by_month() if isinstance(liability, ProjectionResult) else monthly_totals(liability)
    lives = [c for c in (Occupancy.ACTIVE.value, Occupancy.CLAIM.value) if c in monthly]
    return not lives or bool(monthly.sort_values("month")[lives].iloc[-1].sum() > 0)


def runoff_feed(liability: LiabilityInput, months: Optional[int] = None,
                runoff_tolerance: float = 1e-6) -> Tuple[pd.DataFrame, np.ndarray, int]:
    """The block's operating cash flow by month, checked to reach run-off.

    Run-off is the month after which what is left of the cash flows (in
    absolute amount, undiscounted) is at most `runoff_tolerance` of their
    total; that immaterial tail (often a few survivors' premiums past the end
    of the mortality table) is dropped. Returns the liability series, the feed
    padded with zeros to `months` values (the asset-engine horizon; by default
    two months past run-off) and that horizon. Raises if policies are still in force
    when the projection ends and its last twelve months hold more than the tolerance
    (project it further), or if run-off falls beyond `months`."""
    series = liability_series(liability)
    cf = series["operating_cash_flow"].to_numpy(dtype=float)
    total = float(np.abs(cf).sum())
    if total <= 0:
        raise ValueError("The liability has no cash flows.")
    left = np.abs(cf)[::-1].cumsum()[::-1]          # left[t] = sum of |cf| from month t on
    if _still_in_force(liability) and left[max(len(cf) - 12, 0)] > runoff_tolerance * total:
        raise ValueError("The liability still has material cash flows in its last projected year: project it to "
                         "run-off (a longer horizon) before solving for the assets it needs.")
    after = np.append(left[1:], 0.0)                 # after[t] = sum of |cf| after month t
    last = int(np.argmax(after <= runoff_tolerance * total))
    n = int(months) if months is not None else last + 2
    if last >= n:
        raise ValueError(f"The liability has cash flows up to month {last}; the asset engine projects only "
                         f"{n} months (0..{n - 1}). Use a horizon of at least {last + 2}.")
    feed = np.zeros(n)
    feed[: last + 1] = cf[: last + 1]
    return series, feed, n


def sba_best_estimate(
    liability: LiabilitySource,
    assets: Union[pd.DataFrame, str],
    scenarios: ScenarioArg = None,
    strategy: Optional[ReinvestmentStrategy] = None,
    asset_engine: Optional[AssetProjectionEngine] = None,
    rules: Optional[SbaAssetRules] = None,
    tolerance: float = 1e-5,
    workers: int = 1,
    runoff_tolerance: float = 1e-6,
) -> SbaBelResult:
    """The BMA scenario-based approach best estimate liability (Steps S4-S6).

    Parameters
    ----------
    liability
        The block on the best estimate basis (a `ProjectionResult`, or a table
        of its values by month), projected to run-off. For a liability that moves
        with interest rates, `{scenario name: projection}` with each scenario's own
        (`project_liability_scenarios` on `bma_sba_scenarios(today's curve)`).
    assets
        The asset inventory assigned to the block (a frame or a file path). Only
        the holdings the SBA rules allow back the BEL (`amw.assets.sba`).
    scenarios
        The nine SBA scenarios: `None` loads the stored `bma_sba` set; one
        `EconomicScenario` is taken as today's curve and the nine are built
        from it (`bma_sba_scenarios`); or pass the scenarios themselves.
    strategy
        The reinvestment strategy (the default insurer mix when omitted),
        cut back to the purchases the SBA rules allow.
    asset_engine
        Its `horizon_months` must reach past the block's last cash flow. By
        default an engine two months past it, which charges investment expenses.
    rules
        `SbaAssetRules` (the BMA defaults when omitted).
    tolerance
        Relative accuracy of each scenario's requirement.
    workers
        Processes for the scenarios (`-1` = every core).
    runoff_tolerance
        The share of the block's total cash flow (in absolute amount) that may
        be left after run-off and dropped (`runoff_feed`).
    """
    scenario_map = _scenario_dict(scenarios)
    if not scenario_map:
        raise ValueError("No scenarios to run.")
    n_given = None if asset_engine is None else int(asset_engine.horizon_months)
    base_name = "base" if "base" in scenario_map else next(iter(scenario_map))
    if isinstance(liability, Mapping):
        missing = [name for name in scenario_map if name not in liability]
        if missing:
            raise KeyError(f"No liability projection for scenarios {missing}: project one for each of the SBA's scenarios.")
        n = n_given or max(runoff_feed(liability[name], None, runoff_tolerance)[2] for name in scenario_map)
        # FORMULA-MAP: Step S6 — a liability that moves with interest rates brings each scenario its own cash flows.
        feeds = {name: runoff_feed(liability[name], n, runoff_tolerance)[1] for name in scenario_map}
        series, feed = liability_series(liability[base_name]), feeds[base_name]
    else:
        series, feed, n = runoff_feed(liability, n_given, runoff_tolerance)
        feeds = feed
    engine = asset_engine or AssetProjectionEngine(horizon_months=n)
    inventory = read_assets(assets) if isinstance(assets, str) or hasattr(assets, "__fspath__") else assets
    portfolio = sba_portfolio(inventory, scenario_map[base_name], rules, engine.prepayment)
    if portfolio.inventory.empty:
        raise ValueError("No holding in the inventory may back the SBA BEL under these rules.")
    run_strategy, menu = sba_reinvestment_strategy(strategy or default_strategy(), portfolio)

    solved = solve_scenarios(feeds, portfolio.inventory, scenario_map, run_strategy, engine, tolerance, workers,
                             valuation_scenario=scenario_map[base_name])

    # FORMULA-MAP: Step S6 — BEL = largest requirement over the scenarios; cost of mismatch = BEL - base.
    table = pd.DataFrame([s.row() for s in solved.values()])
    biting = str(table.loc[table["required_assets"].idxmax(), "scenario"])
    bel = float(table["required_assets"].max())
    base_req = float(table.set_index("scenario").loc[base_name, "required_assets"])
    denom = bel if bel > 0 else np.nan
    table["asset_sales_share_of_bel"] = table["asset_sales"] / denom
    table["purchases_share_of_bel"] = table["purchases"] / denom
    table["biting"] = table["scenario"] == biting
    stresses = table.loc[table["scenario"] != base_name, "required_assets"]
    meta = {
        "base_scenario": base_name,
        "horizon_months": n,
        "scenarios": list(scenario_map),
        "strategy": run_strategy.name,
        "rules": describe_rules(portfolio.rules),
        "tolerance": tolerance,
        "dispersion_std": float(stresses.std(ddof=0)) if len(stresses) else 0.0,
        "dispersion_range": float(stresses.max() - stresses.min()) if len(stresses) else 0.0,
        "eligible_market_value": portfolio.market_value,
        "excluded_market_value": portfolio.excluded_market_value,
    }
    return SbaBelResult(
        bel=bel, biting_scenario=biting, base_requirement=base_req, cost_of_mismatch=bel - base_req,
        by_scenario=table, portfolio=portfolio, menu=menu, strategy=run_strategy,
        assets={name: s.result for name, s in solved.items()}, liability=series, feed=feed,
        scenarios=scenario_map, meta=meta,
        inputs={"liability": liability, "assets": inventory, "strategy": strategy, "asset_engine": asset_engine,
                "rules": rules, "tolerance": tolerance, "runoff_tolerance": runoff_tolerance},
    )
