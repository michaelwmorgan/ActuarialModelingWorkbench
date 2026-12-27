"""
amw.runner.alm
==============
**Steps S1-S3 — a liability block and the assets backing it, under each economic scenario.**

Inputs : a liability projection (a `ProjectionResult`, or a table of its values by
         month) valued to run-off; an asset inventory; economic scenarios; a
         reinvestment strategy and an `AssetProjectionEngine`.
Calc   : optionally scale the opening assets to a multiple of the opening reserve
         (Step S1); pay the block's operating cash flow (premium less benefits,
         commissions and expenses) into the asset cash account each month and
         project the assets under each scenario (Step S2, then Steps A1-A11); put
         the statutory balance sheet and earnings side by side each month (Step S3).
Outputs: `AlmResult` — one row per scenario and month with the reserve, the book
         and market value of the assets, the IMR and the statutory surplus at the
         start of the month, and the operating cash flow, statutory net investment
         income, default losses, reserve increase and statutory earnings during it.

**Timing.** Both engines count months from the valuation date and put a month's
liability cash flows at its start: liability month `t`'s premiums and benefits
happen `t` months after the valuation date, which is where the asset engine
books `external_cashflows[t]` (month 0's into the opening cash). Liability
reserves are valued at the start of the month, before that month's cash flows,
so the ALM balance sheet in month `t` is taken at the same point: the asset
values at asset month `t` less the cash flow just paid in. The asset income and
default losses *during* month `t` are the asset engine's month `t + 1` (asset
month `m` runs from `m - 1` to `m`). An ALM run over `N` months therefore needs
an asset engine with `horizon_months = N + 1` and reserves for months `0..N`.

**Identity.** With statutory surplus = book value of assets - IMR - reserve,

    surplus[t+1] = surplus[t] + statutory_earnings[t]
    statutory_earnings[t] = operating_cash_flow[t] + net_investment_income[t]
                            - default_loss[t] - reserve_increase[t]

holds month by month in every scenario (`tests/test_alm.py`).

**Tax, statutory limits and capital are on by default.** The assets pay the block's federal
income tax each month, so the rows, `net_income` and `tax_returns` are after tax (Steps
T1-T8, `amw.runner.income_tax`). A negative IMR counts only within the statutory limits (Step
T9). US life risk-based capital is worked out at each year-end (Steps R1-R7,
`amw.runner.rbc`), and its ratio decides how much deferred tax and negative IMR count. Pass
`income_tax=None`, `imr_limits=None` or `rbc=None` to leave one out.

Upstream  : `amw.projection` (the liability), `amw.runner.liability_scenarios` (one per
            scenario when it moves with interest rates), `amw.assets` (the asset engine).
Downstream: `bscr`, `distributable`, `company`, `statements`, and the dashboard's Assets page.
Back-trace: `docs/formula-map.md` Steps S1-S3, T1-T9 and R1-R7.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from amw.assets import (
    AssetBalance,
    AssetFlow,
    AssetProjectionEngine,
    AssetResult,
    EconomicScenario,
    EconomicScenarioSet,
    ImrEntry,
    ReinvestmentStrategy,
    default_strategy,
    read_assets,
)
from amw.assets.rbc import asset_risk
from amw.core import BENEFIT_COLUMNS, BLOCK_DETAILS, TAX_COLUMNS, CashFlow, IncomeTax, ProjectionResult, ReserveItem, run_details
from amw.reporting import monthly_totals
from amw.runner.admitted_assets import AdmissionRules, ImrLimits
from amw.runner.income_tax import (
    BlockTax,
    DateLike,
    block_tax,
    check_tax_inputs,
    opening_acquisition_expense,
    tax_return_table,
    with_income_tax,
)
from amw.runner.rbc import BlockRbc, RbcResult, RbcRules, block_rbc, rbc_result, year_end_months

#: The RBC ratio assumed when it is neither given nor worked out: well above 3.0.
ASSUMED_RBC_RATIO = 4.0

#: Liability items paid out of the asset cash account each month (premium comes in).
OPERATING_OUTGO = (
    *BENEFIT_COLUMNS,
    CashFlow.COMMISSION.value,
    CashFlow.MAINT_EXPENSE.value,
    CashFlow.CLAIM_EXPENSE.value,
)

LiabilityInput = Union[ProjectionResult, pd.DataFrame]
#: One liability for every scenario, or one per scenario name (Step S0).
LiabilitySource = Union[LiabilityInput, Mapping[str, LiabilityInput]]
ScenarioInput = Union[EconomicScenario, Mapping[str, EconomicScenario], Iterable[EconomicScenario],
                      EconomicScenarioSet]


@dataclass
class AlmResult:
    """A liability block and its assets, projected together under each scenario.

    `frame` has one row per `(scenario, month)` for months `0..N`: the balance
    sheet at the start of the month (`total_reserve`, `asset_book_value`,
    `asset_market_value`, `imr_balance`, `surplus`) and the flows during it
    (`operating_cash_flow`, `net_investment_income`, `default_loss`,
    `reserve_increase`, `statutory_earnings`). Month `N` is the closing balance
    sheet at the horizon, so its flows are blank (NaN).

    `liability` is the series fed to and valued against the assets (the same in
    every scenario; with a liability per scenario, the first scenario's),
    `liability_by_scenario` each scenario's own series when the liability was
    projected per scenario (empty otherwise), `assets` the full asset
    projection by scenario, and `asset_inventory` the opening assets as
    projected (after any sizing).

    With income tax, `surplus` is after tax, the IMR is net of tax, and `frame` also has the
    tax balances (`tax_reserve`, `current_tax_payable`, `deferred_tax_asset`,
    `admitted_deferred_tax` and others) and flows (`current_tax`, `tax_paid`,
    `net_income` and others); `tax_returns` has one row per scenario and tax year. With
    limits on a negative IMR, `frame` has `nonadmitted_imr` and
    `realized_loss_in_income`. With `rbc` rules, `rbc` has the risk-based capital of each
    year-end. `inputs` are the scenarios, strategy, asset engine and tax rules the assets ran
    on, to value them again at a later date on a shifted curve (`amw.runner.bscr`), and under
    `run` the arguments of the run itself, to repeat it with dividends paid
    (`amw.runner.distributable`).

    With `dividends`, `frame` has `dividend_paid`: what leaves the assets for the owner at the
    end of the month, just before the next month's balance sheet (negative: what the owner
    adds). `surplus` is after it.
    """

    frame: pd.DataFrame
    liability: pd.DataFrame
    assets: Dict[str, AssetResult]
    asset_inventory: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)
    liability_by_scenario: Dict[str, pd.DataFrame] = field(default_factory=dict)
    tax_returns: Optional[pd.DataFrame] = None
    rbc: Optional[RbcResult] = None
    inputs: Dict[str, Any] = field(default_factory=dict)

    def scenario(self, name: str) -> pd.DataFrame:
        """The month-by-month ALM rows of one scenario."""
        return self.frame[self.frame["scenario"] == name].reset_index(drop=True)

    def liability_of(self, name: str) -> pd.DataFrame:
        """The liability by month in one scenario."""
        return self.liability_by_scenario.get(name, self.liability)


def year_totals(monthly: np.ndarray, months: np.ndarray) -> np.ndarray:
    """A monthly flow added up between each of `months` and the one before; 0 at the first."""
    running = np.concatenate([[0.0], np.cumsum(np.nan_to_num(monthly))])
    return np.concatenate([[0.0], np.diff(running[months])])


def liability_totals(liability: Any) -> pd.DataFrame:
    """A liability summed by month, with what the balance sheet, tax and capital steps read from
    its description (`amw.core.BLOCK_DETAILS`): all an ALM run needs, and small enough to keep
    for every block or to hand to a worker process."""
    details = run_details(liability)
    out = monthly_totals(liability)
    out.attrs = {name: details[name] for name in BLOCK_DETAILS if name in details}
    return out


def liability_series(liability: LiabilityInput) -> pd.DataFrame:
    """Monthly operating cash flow and held reserves of a liability projection, with their parts.

    Operating cash flow is premium less benefits (every kind, `BENEFIT_COLUMNS`:
    claims, exit benefits and withdrawals, annuity payments and lump sums),
    commissions, maintenance and claim expenses: the cash that goes
    into (+) or out of (-) the assets. The liability side's own
    `investment_income` and `reserve_increase` stay out: the assets earn the real
    investment income, and the reserve is an accounting balance, not cash.

    A life insurance block's `total_reserve` is taken net of its deferred
    premium asset (the mean reserve's net premiums not yet due, Step 6d), as the
    balance sheet holds it; the asset is a column of its own beside it. A projection on a
    basis with `tax_reserves` adds its tax columns (Steps T1 and T2).
    """
    monthly = liability.total_by_month() if isinstance(liability, ProjectionResult) else monthly_totals(liability)
    out = pd.DataFrame({"month": monthly["month"].astype(int)})
    out["operating_cash_flow"] = monthly[CashFlow.PREMIUM.value]
    out[CashFlow.PREMIUM.value] = monthly[CashFlow.PREMIUM.value]
    for col in OPERATING_OUTGO:
        if col in monthly:
            out["operating_cash_flow"] -= monthly[col]
            out[col] = monthly[col]
    for item in ReserveItem:
        if item.value in monthly:
            out[item.value] = monthly[item.value]
    if ReserveItem.DEFERRED_PREMIUM.value in monthly and ReserveItem.TOTAL.value in out:
        # FORMULA-MAP: Step S2 — reserve held = total reserve - deferred premium asset.
        out[ReserveItem.TOTAL.value] = out[ReserveItem.TOTAL.value] - monthly[ReserveItem.DEFERRED_PREMIUM.value]
    for col in TAX_COLUMNS:
        if col in monthly:
            out[col] = monthly[col]
    return out.reset_index(drop=True)


def size_assets_to_reserve(assets: pd.DataFrame, reserve: float, cover: float) -> pd.DataFrame:
    """Scale an asset inventory so its opening book value is `cover` x `reserve`.

    Step S1. Every holding's `par`, `book_value` and `tax_basis` (and the cash) are multiplied
    by the same factor, so the mix is unchanged. The book value is `book_value`
    where given, else `par`. A block that opens with no reserve (new business) leaves
    the inventory as given: the assets are then the opening surplus the block's
    cash flows build on.
    """
    # FORMULA-MAP: Step S1 — size assets: factor = cover x reserve[0] / opening book value.
    opening = float(assets.get("book_value", assets["par"]).fillna(assets["par"]).sum())
    if opening <= 0 or reserve <= 0:
        return assets
    factor = cover * reserve / opening
    out = assets.copy()
    for col in ("par", "book_value", "tax_basis"):
        if col in out:
            out[col] = out[col] * factor
    return out


def project_alm(
    liability: LiabilitySource,
    assets: Union[pd.DataFrame, str],
    scenarios: ScenarioInput,
    strategy: Optional[ReinvestmentStrategy] = None,
    asset_engine: Optional[AssetProjectionEngine] = None,
    size_to_reserve: Optional[float] = None,
    workers: int = 1,
    valuation_date: Optional[DateLike] = None,
    income_tax: Optional[IncomeTax] = IncomeTax(),
    imr_limits: Optional[ImrLimits] = ImrLimits(),
    rbc_ratio: Optional[float] = None,
    rbc: Optional[RbcRules] = RbcRules(),
    dividends: Optional[Mapping[str, Sequence[float]]] = None,
    purchase_cache: Optional[Dict] = None,
) -> AlmResult:
    """Project a liability block's assets under each scenario and put the
    statutory balance sheet and earnings beside them.

    Parameters
    ----------
    liability
        The liability projection: a `ProjectionResult`, or a table with `month`
        and the projection's value columns (per model point or already summed by
        month). Project it to run-off (not just to the ALM horizon), so the
        reserves near the horizon still value every later payment. It needs
        months `0..N`. A liability whose cash flows move with interest rates (a
        deferred annuity's credited rate and lapses) is projected once per
        scenario: pass `{scenario name: projection}`, as
        `project_liability_scenarios` returns, and each scenario's assets take
        its own liability's cash flow (Step S0).
    assets
        The opening asset inventory (a frame or a `.csv` / `.parquet` path).
    scenarios
        One `EconomicScenario`, a `{name: scenario}` mapping, a list, or an
        `EconomicScenarioSet`. The liability is the same in every scenario
        unless one is given per scenario, and results are keyed by each scenario's `name` (a shocked scenario is named
        `<base>+<shock>`).
    strategy
        Reinvestment strategy (the asset engine's default when omitted).
    asset_engine
        The asset engine to use; its `horizon_months` is `N + 1` (month 0 plus
        `N` months). Defaults to `AssetProjectionEngine(horizon_months=361)`.
    size_to_reserve
        When set (e.g. `1.10`), scale the opening assets to that multiple of the
        opening reserve first (`size_assets_to_reserve`).
    workers
        Worker processes for the scenario runs (`-1` = every core), when the
        liability is the same in every scenario.
    valuation_date
        The date month 0 starts from, which sets the tax years and year-ends. `None`: the
        liability's own, when its model points give one.
    income_tax
        The federal income tax rules. The block's tax is paid from its own assets and results
        are after tax (Steps T3-T8). The liability must be projected on a basis with
        `tax_reserves` (`build_basis` sets them). `None`: before tax.
    imr_limits
        The limits on a negative IMR (Step T9). `None`: it counts in full.
    rbc_ratio
        The company's RBC ratio (total adjusted capital over the authorized control level),
        which decides how much deferred tax and negative IMR may count. `None`: the ratio
        worked out with `rbc`, by year-end, and without it `ASSUMED_RBC_RATIO`, well above
        3.0 (300%).
    rbc
        The choices for US life risk-based capital, worked out at the valuation date and each
        December 31 (Steps R1-R7). The liability must be projected on a basis with
        `rbc_exposures` (`build_basis` sets them). `None`: not worked out.
    dividends
        `{scenario name: dollars by month 0..N}` paid to the owner out of the assets, each just
        before that month's balance sheet (month 0: before the opening one). A negative amount
        is money the owner puts in. `None`: nothing is paid, and surplus builds up.
        `amw.runner.project_distributable_earnings` works out what can be paid.
    purchase_cache
        For repeated runs with dividends that differ only in the amounts paid: an empty
        dictionary, the same one each time with the same scenario and strategy objects. What $1 of
        each purchase does is then worked out once. Results are unchanged.
    """
    first_liability = next(iter(liability.values())) if isinstance(liability, Mapping) else liability
    valuation_date = valuation_date or run_details(first_liability).get("valuation_date")
    arguments = {"liability": liability, "strategy": strategy, "valuation_date": valuation_date, "income_tax": income_tax,
                 "imr_limits": imr_limits, "rbc_ratio": rbc_ratio, "rbc": rbc}
    engine = asset_engine or AssetProjectionEngine(horizon_months=361)
    n_asset = int(engine.horizon_months)
    n = n_asset - 1                                                   # ALM months 0..n

    if isinstance(scenarios, EconomicScenario):
        scenarios = {scenarios.name: scenarios}
    elif isinstance(scenarios, EconomicScenarioSet):
        scenarios = scenarios.scenarios()
    elif not isinstance(scenarios, Mapping):
        scenarios = {scn.name: scn for scn in scenarios}

    by_scenario: Dict[str, pd.DataFrame] = {}
    if isinstance(liability, Mapping):
        missing = [name for name in scenarios if name not in liability]
        if missing:
            raise KeyError(f"No liability projection for scenarios {missing}: project one per scenario "
                           "(amw.runner.project_liability_scenarios).")
        full = {name: liability_series(liability[name]) for name in scenarios}
        by_scenario = {name: _liability_months(full[name], n, n_asset) for name in scenarios}
        series = next(iter(by_scenario.values()))
    else:
        whole = liability_series(liability)
        full = {name: whole for name in scenarios}
        series = _liability_months(whole, n, n_asset)
    if imr_limits is not None and valuation_date is None:
        raise ValueError("The limits on a negative IMR need the valuation_date, for the change in 2028 (imr_limits=None: none).")
    if rbc is not None and valuation_date is None:
        raise ValueError("Risk-based capital needs the valuation_date, which sets the year-ends (rbc=None: not worked out).")
    taxes: Dict[str, BlockTax] = {}
    if income_tax is not None:
        for name in scenarios:
            source = liability[name] if isinstance(liability, Mapping) else liability
            check_tax_inputs(full[name], valuation_date)
            taxes[name] = block_tax(full[name], n, income_tax, valuation_date,
                                    opening_acquisition_expense(source, income_tax))
    entry = ImrEntry(tax_rate=income_tax.rate if income_tax is not None else 0.0,
                     losses_to_income_from=imr_limits.losses_to_income_month(valuation_date) if imr_limits else None)

    inventory = read_assets(assets) if isinstance(assets, str) or hasattr(assets, "__fspath__") else assets
    if size_to_reserve is not None:
        inventory = size_assets_to_reserve(inventory, float(series[ReserveItem.TOTAL.value].iloc[0]),
                                           size_to_reserve)

    # FORMULA-MAP: Step S2 — feed: external_cashflows[t] = operating cash flow of liability month t.
    feed = series["operating_cash_flow"].to_numpy()
    paid = {} if dividends is None else {name: _dividends(dividends, name, n) for name in scenarios}
    if by_scenario or paid:
        results: Dict[str, AssetResult] = {}
        for name, scn in scenarios.items():
            own = by_scenario.get(name, series)["operating_cash_flow"].to_numpy()
            # FORMULA-MAP: Step D1 — with dividends: external_cashflows[t] = operating cash flow - dividend paid just before month t's balance sheet.
            run = engine.project(inventory, scn, strategy, external_cashflows=own - paid[name] if paid else own,
                                 income_tax=taxes[name].feed if taxes else None, imr_entry=entry, purchase_cache=purchase_cache)
            results[run.scenario] = run
    else:
        results = engine.project_scenarios(
            inventory, scenarios, strategy, external_cashflows=feed, workers=workers,
            income_tax=next(iter(taxes.values())).feed if taxes else None, imr_entry=entry)

    capital: Dict[str, BlockRbc] = {}
    if rbc is not None:
        factors, dates = rbc.factors(valuation_date), year_end_months(valuation_date, n)
        templates = (strategy or default_strategy()).templates
        for name, res in results.items():
            paid_in = operating_cash_flow(res, paid.get(name))[dates]
            capital[name] = block_rbc(name, liability[name] if isinstance(liability, Mapping) else liability,
                                      asset_risk(res, inventory, templates, dates, factors, paid_in),
                                      dates, valuation_date, rbc, factors)

    pieces: Dict[str, pd.DataFrame] = {}
    returns = []
    admission = AdmissionRules(imr_limits, rbc_ratio if rbc_ratio is not None or rbc is not None else ASSUMED_RBC_RATIO)
    for name, res in results.items():
        rows = _alm_rows(name, res, by_scenario.get(name, series), paid.get(name))
        if taxes:
            rows = with_income_tax(rows, res, taxes[name])
        rows = admission.apply(rows, capital[name].ratio_by_month if capital else None)
        if taxes:
            returns.append(tax_return_table(name, rows, res, taxes[name]))
        pieces[name] = rows
    frame = pd.concat(list(pieces.values()), ignore_index=True)
    meta = {
        "horizon_months": n,
        "scenarios": list(results.keys()),
        "strategy": next(iter(results.values())).strategy if results else None,
        "size_to_reserve": size_to_reserve,
        "opening_reserve": float(series[ReserveItem.TOTAL.value].iloc[0]),
    }
    if valuation_date is not None:
        meta["valuation_date"] = str(pd.Timestamp(valuation_date).date())
    if income_tax is not None or imr_limits is not None:
        meta["rbc_ratio"] = rbc_ratio if rbc_ratio is not None else "calculated" if rbc is not None else ASSUMED_RBC_RATIO
    inputs = {"scenarios": dict(scenarios), "strategy": strategy, "asset_engine": engine, "imr_entry": entry,
              "tax_feeds": {name: tax.feed for name, tax in taxes.items()}, "dividends": paid, "run": arguments}
    return AlmResult(frame=frame, liability=series, assets=results, asset_inventory=inventory, meta=meta, inputs=inputs,
                     liability_by_scenario=by_scenario,
                     tax_returns=pd.concat(returns, ignore_index=True) if returns else None,
                     rbc=rbc_result(capital, pieces, rbc, factors, admission) if capital else None)


def _liability_months(series: pd.DataFrame, n: int, n_asset: int) -> pd.DataFrame:
    """The liability series for months `0..n`, which an asset run of `n_asset` months needs."""
    series = series[series["month"] <= n].reset_index(drop=True)
    if len(series) < n + 1 or ReserveItem.TOTAL.value not in series:
        raise ValueError(
            f"The liability needs a total_reserve for months 0..{n} to back an asset run of "
            f"{n_asset} months; it has {len(series)} months. Project it further (to run-off)."
        )
    return series


def _dividends(dividends: Mapping[str, Sequence[float]], name: str, n: int) -> np.ndarray:
    """One scenario's dividends for months `0..n`."""
    if name not in dividends:
        raise KeyError(f"No dividends for scenario {name!r}: give an amount for each month, zeros for none.")
    paid = np.asarray(dividends[name], dtype=float)
    if paid.shape != (n + 1,) or not np.isfinite(paid).all():
        raise ValueError(f"Dividends need an amount for each month 0..{n}; scenario {name!r} has {paid.shape} values, or blanks.")
    return paid


def operating_cash_flow(result: AssetResult, dividends: Optional[np.ndarray] = None) -> np.ndarray:
    """The liability's cash flow paid into the assets in each month of an asset run: all the
    outside cash, with any `dividends` put back."""
    outside = result.total_by_month([AssetFlow.EXTERNAL_CASHFLOW.value]).sort_values("month")[AssetFlow.EXTERNAL_CASHFLOW.value].to_numpy()
    return outside if dividends is None else outside + dividends


def _alm_rows(name: str, result: AssetResult, series: pd.DataFrame, dividends: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Step S3: the balance sheet at the start of each month and the statutory
    earnings during it, for one scenario; with Step D1's dividends paid by then."""
    # FORMULA-MAP: Step S3 — surplus[t] = book[t] - external[t] - IMR[t] - reserve[t]; earnings over month t.
    totals = result.total_by_month([
        AssetBalance.BOOK_VALUE.value, AssetBalance.MARKET_VALUE.value, AssetBalance.IMR.value,
        AssetFlow.INVESTMENT_INCOME.value, AssetFlow.INVESTMENT_EXPENSE.value,
        AssetFlow.IMR_AMORTIZATION.value, AssetFlow.DEFAULT_LOSS.value,
        *(c for c in (AssetFlow.REALIZED_LOSS_IN_INCOME.value,) if c in result.frame),
    ]).sort_values("month")
    n = len(series) - 1
    paid_in = operating_cash_flow(result, dividends)[: n + 1]
    reserve = series[ReserveItem.TOTAL.value].to_numpy()

    # Balance sheet at the start of month t: before that month's liability cash flow.
    book = totals[AssetBalance.BOOK_VALUE.value].to_numpy()[: n + 1] - paid_in
    market = totals[AssetBalance.MARKET_VALUE.value].to_numpy()[: n + 1] - paid_in
    imr = totals[AssetBalance.IMR.value].to_numpy()[: n + 1]

    # Flows during month t: the asset engine's month t + 1; none after the horizon.
    def during(col: str) -> np.ndarray:
        out = np.full(n + 1, np.nan)
        out[:n] = totals[col].to_numpy()[1: n + 1]
        return out

    nii = (during(AssetFlow.INVESTMENT_INCOME.value) - during(AssetFlow.INVESTMENT_EXPENSE.value)
           + during(AssetFlow.IMR_AMORTIZATION.value))
    default_loss = during(AssetFlow.DEFAULT_LOSS.value)
    operating = series["operating_cash_flow"].to_numpy().astype(float)
    operating[n] = np.nan
    reserve_increase = np.full(n + 1, np.nan)
    reserve_increase[:n] = np.diff(reserve)

    out = pd.DataFrame({"scenario": name, "month": series["month"].to_numpy()})
    out[ReserveItem.TOTAL.value] = reserve
    for col in (ReserveItem.ALR.value, ReserveItem.DLR.value):
        if col in series:
            out[col] = series[col].to_numpy()
    out["asset_book_value"] = book
    out["asset_market_value"] = market
    out[AssetBalance.IMR.value] = imr
    out["surplus"] = book - imr - reserve
    out["operating_cash_flow"] = operating
    out["net_investment_income"] = nii
    out[AssetFlow.DEFAULT_LOSS.value] = default_loss
    out[CashFlow.RESERVE_INCREASE.value] = reserve_increase
    out["statutory_earnings"] = operating + nii - default_loss - reserve_increase
    if AssetFlow.REALIZED_LOSS_IN_INCOME.value in totals:
        # FORMULA-MAP: Step T9 — a loss kept out of the IMR goes through the month's earnings (it is negative).
        out[AssetFlow.REALIZED_LOSS_IN_INCOME.value] = during(AssetFlow.REALIZED_LOSS_IN_INCOME.value)
        out["statutory_earnings"] += out[AssetFlow.REALIZED_LOSS_IN_INCOME.value]
    if dividends is not None:
        # FORMULA-MAP: Step D1 — surplus[t + 1] = surplus[t] + earnings over month t - dividend paid at its end.
        out["dividend_paid"] = np.concatenate([dividends[1:], [np.nan]])
    return out
