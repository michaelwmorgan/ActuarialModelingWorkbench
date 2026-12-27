"""
amw.assets.engine.runner
========================
**`AssetProjectionEngine`: runs Steps A1-A11 in order, for one scenario or many.**

Inputs : an inventory, a scenario (or a set, or shocks of one) and a strategy; optionally cash paid in or out each month and the income tax
         rules.
Calc   : `project`, read from top to bottom, goes through every step: the holdings before the loop (A1-A4, `holdings`), the month
         loop (A5-A9: `month_loop`, `purchases`, `sales`; the income tax of Steps T4-T6 in `income_tax`), the IMR (A10, `sales`) and the
         result (A11, `frame`). `project_scenarios` does the same for several scenarios, on several cores when
         asked to.
Outputs: `AssetResult`, or one for each scenario by name.

Upstream  : every other module of this package; `amw.assets.schema` (the inventory checked and filled in).
Downstream: `amw.runner.alm` (Step S2), `amw.runner.sba`, `amw.audit.bonds`.
Back-trace: `docs/formula-map.md` Steps A1-A11.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from amw.core import TaxFeed, run_all

from ..economics import EconomicScenario, EconomicScenarioSet
from ..prepayment import PrepaymentAssumptions
from ..result import AssetResult
from ..schema import AssetClass, coerce_assets, read_assets
from ..statutory import ImrEntry, InvestmentExpenses
from ..strategy import ReinvestmentStrategy, default_strategy
from .frame import _assemble_frame, _collapse_holdings_by_rating
from .holdings import _project_holdings, _start_holding_rows
from .income_tax import _start_tax_account
from .month_loop import _start_cash_account, _walk_months
from .purchases import _start_template_rows
from .sales import _imr_balances


@dataclass
class AssetProjectionEngine:
    """Projects an asset inventory forward under an economic scenario.

    Parameters
    ----------
    horizon_months
        Months to project (month 0 is the opening position). Assets maturing
        beyond the horizon keep correct book and market values — their
        schedules are always carried to full maturity internally.
    prepayment
        How borrowers prepay and issuers call (`PrepaymentAssumptions`).
    investment_expenses
        Annual expense rates on book value by asset class. The default rates are
        round and illustrative; `InvestmentExpenses.none()` leaves them out.
    opening_imr, opening_imr_months
        The interest maintenance reserve at the valuation date, released in
        equal monthly amounts over `opening_imr_months` (reported on the cash
        row). Gains and losses on sales during the projection add to it.
    """

    horizon_months: int = 600
    prepayment: PrepaymentAssumptions = field(default_factory=PrepaymentAssumptions)
    investment_expenses: InvestmentExpenses = field(default_factory=InvestmentExpenses)
    opening_imr: float = 0.0
    opening_imr_months: int = 60

    # ------------------------------------------------------------------
    def project(
        self,
        assets: Union[pd.DataFrame, str],
        scenario: EconomicScenario,
        strategy: Optional[ReinvestmentStrategy] = None,
        external_cashflows: Optional[Sequence[float]] = None,
        detail: str = "asset",
        purchase_cache: Optional[Dict] = None,
        income_tax: Optional[TaxFeed] = None,
        imr_entry: Optional[ImrEntry] = None,
    ) -> AssetResult:
        """Run the projection, returning one row per asset per month.

        `assets` may be a DataFrame or a path to an asset file
        (`.csv`/`.parquet`). `external_cashflows[t]` is money arriving in (+)
        or leaving (-) the cash account at month `t` — the place where a
        liability projection's operating cash flow plugs in (see
        docs/methods.md for which liability items belong in the feed).
        `detail="rating"` collapses the opening holdings to one row per rating
        (purchase templates and cash always keep their own rows).

        Timing: reported month `t` carries end-of-month balances and the flows
        during month `t`; month 0 is the opening snapshot.

        `purchase_cache` is for repeated runs of the same scenario and strategy
        that differ only in amounts (for example the starting-assets solve in
        `amw.runner.sba`): pass the same empty dictionary to each run and the
        per-$1 projections of purchases other than plain bullets, which do not
        depend on amounts, are made once and reused. Results are unchanged.

        `income_tax` pays a block's federal income tax from the cash account each
        month (Steps T4-T6), and `imr_entry` says how much of a gain or loss on a
        sale goes into the IMR; `amw.runner.project_alm` sets both. Without them
        there is no tax and every gain and loss is deferred.
        """
        started = time.perf_counter()
        if detail not in ("asset", "rating"):
            raise ValueError(f"detail must be 'asset' or 'rating', got {detail!r}.")
        strategy = strategy or default_strategy()
        table = read_assets(assets) if isinstance(assets, (str,)) or hasattr(assets, "__fspath__") else coerce_assets(assets)
        n = int(self.horizon_months)
        if n < 2:
            raise ValueError("horizon_months must be at least 2.")

        table = table.drop(columns=["_start_month"], errors="ignore")  # opening holdings are held from month 0
        rows = table[table["asset_class"] != AssetClass.CASH.value].reset_index(drop=True)
        opening_cash = float(table.loc[table["asset_class"] == AssetClass.CASH.value, "par"].sum())

        external = np.zeros(n)
        if external_cashflows is not None:
            ext = np.asarray(external_cashflows, dtype=float).ravel()
            external[: min(len(ext), n)] = ext[:n]

        grids = _project_holdings(rows, scenario, n, self.prepayment)                       # A1-A4
        holdings = _start_holding_rows(rows, grids, self.investment_expenses, n)
        cache = None
        if purchase_cache is not None:
            cache = purchase_cache.setdefault((id(scenario), id(strategy.templates), n), {})
        purchases = _start_template_rows(strategy, scenario, self.investment_expenses, self.prepayment, n, cache)
        cash = _start_cash_account(opening_cash, external, self.investment_expenses, n)
        imr_entry = imr_entry or ImrEntry()
        tax = None if income_tax is None else _start_tax_account(income_tax, holdings, purchases, n)
        _walk_months(holdings, purchases, cash, scenario, strategy, n, imr_entry, tax)       # A5-A9
        imr = _imr_balances(holdings, purchases, self.opening_imr, self.opening_imr_months, n)  # A10
        frame = _assemble_frame(holdings, purchases, cash, imr, n, with_tax=tax is not None,  # A11
                                with_losses=imr_entry.losses_to_income_from is not None)
        if detail == "rating":
            frame = _collapse_holdings_by_rating(frame)

        meta = {
            "horizon_months": n,
            "n_bonds": int((rows["asset_class"] == AssetClass.BOND.value).sum()),
            "n_holdings": int(len(rows)),
            "opening_cash": opening_cash,
            "opening_book_value": float(grids.book[:, 0].sum() + opening_cash) if len(rows) else opening_cash,
            "sale_order": strategy.sale_order,
            "runtime_seconds": time.perf_counter() - started,
        }
        return AssetResult(
            frame=frame, scenario=scenario.name, strategy=strategy.name, meta=meta,
            income_tax=None if tax is None else tax.by_month(),
            tax_years=None if tax is None else pd.DataFrame(tax.tax_return.years()),
        )

    # ------------------------------------------------------------------
    def project_scenarios(
        self,
        assets: Union[pd.DataFrame, str],
        scenarios: Union[Dict[str, EconomicScenario], Iterable[EconomicScenario], EconomicScenarioSet],
        strategy: Optional[ReinvestmentStrategy] = None,
        external_cashflows: Optional[Sequence[float]] = None,
        detail: str = "asset",
        workers: int = 1,
        income_tax: Optional[TaxFeed] = None,
        imr_entry: Optional[ImrEntry] = None,
    ) -> Dict[str, AssetResult]:
        """Project the same portfolio under several economic scenarios.

        Scenarios are independent of each other, so `workers` > 1 spreads them
        across CPU cores (one scenario per task); `workers=-1` uses every
        core. *(On Windows/macOS a parallel call must sit under
        `if __name__ == "__main__":` in your script — a Python multiprocessing
        rule, not one of this package.)* Returns `{scenario name: AssetResult}`.
        """
        if isinstance(scenarios, EconomicScenarioSet):
            scenario_list = list(scenarios.scenarios().values())
        elif isinstance(scenarios, dict):
            scenario_list = list(scenarios.values())
        else:
            scenario_list = list(scenarios)

        results = run_all(_project_scenario_task, [(self, assets, scn, strategy, external_cashflows, detail, income_tax, imr_entry)
                                                   for scn in scenario_list], workers)
        return {res.scenario: res for res in results}


def _project_scenario_task(args) -> AssetResult:
    """Worker task for `project_scenarios`: one scenario end to end."""
    engine, assets, scenario, strategy, external, detail, income_tax, imr_entry = args
    return engine.project(assets, scenario, strategy, external, detail, income_tax=income_tax, imr_entry=imr_entry)
