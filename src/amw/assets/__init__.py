"""
amw.assets
==========
**The asset projection: book value, market value, income, purchases and sales of a portfolio, month by month.**

Inputs : - an inventory, one row a holding (`AssetSchema`, `read_assets`): bonds, agency mortgage pools and CMO tranches, CMBS, ABS
           and CLO tranches, commercial mortgage loans and cash;
         - an `EconomicScenario`: yield curves, credit spreads, default and recovery rates (`load_economic_scenarios`,
           `shifted_scenarios`, `bma_sba_scenarios`), and `AssetShock` to change one;
         - `PrepaymentAssumptions` (how borrowers prepay and issuers call), `InvestmentExpenses`, and a `ReinvestmentStrategy` (what
           surplus cash buys, and what is sold to cover a shortfall);
         - optionally, cash paid in or out each month, such as a block's cash flows, and the income tax rules.
Calc   : `AssetProjectionEngine` projects every holding's cash flows under the scenario, its amortized cost and market value, and its
         defaults; it buys at par with surplus cash, sells at market value when short, and defers gains and losses on sales
         through the interest maintenance reserve. `match_market_values` finds the spread at which a holding is worth its own market
         value. `sba_portfolio` says which holdings may back a Bermuda best estimate, and `asset_risk` and `bscr_assets` charge them for capital.
Outputs: `AssetResult`, one row for each asset and month, which adds up over any group of assets.

A run needs nothing from the liabilities. `amw.runner` puts the two together: neither this package nor `amw.projection` may
use the other, which `lint-imports` checks.

Upstream  : `amw.core` (tax return, workers, paths); the capital factors of `amw.assumptions`.
Downstream: `amw.runner`, `amw.audit.bonds`.
Back-trace: `docs/methods.md` (a walk through the calculation); `docs/formula-map.md` Steps A1-A12.
"""

from __future__ import annotations

from .schema import (
    AssetClass,
    AssetSchema,
    coerce_assets,
    commercial_mortgage_category,
    read_assets,
)
from .economics import (
    GRADED_SPREAD_WIDENING,
    BMA_SBA_STRESSES,
    AssetShock,
    EconomicScenario,
    EconomicScenarioSet,
    bma_sba_scenarios,
    default_economic_root,
    flat_economic_scenario,
    forward_curve_path,
    load_economic_scenarios,
    shifted_scenarios,
)
from .prepayment import (
    PrepaymentAssumptions,
    cpr_to_smm,
    psa_cpr,
)
from .strategy import (
    TEMPLATE_TERMS,
    PurchaseTemplate,
    ReinvestmentStrategy,
    default_strategy,
)
from .statutory import ImrEntry, InvestmentExpenses
from .result import (
    ASSET_BALANCE_COLUMNS,
    ASSET_FLOW_COLUMNS,
    ASSET_INDEX_COLUMNS,
    ASSET_VALUE_COLUMNS,
    AssetBalance,
    AssetFlow,
    AssetResult,
)
from .engine import (
    CASH_ROW_ID,
    PURCHASE_ROW_PREFIX,
    AssetProjectionEngine,
)
from .opening import match_market_values, opening_market_values, opening_values
from .sba import (
    SBA_TYPES,
    SbaAssetRules,
    SbaPortfolio,
    classify_sba_assets,
    sba_portfolio,
    sba_reinvestment_strategy,
)

__all__ = [
    "AssetClass",
    "AssetSchema",
    "coerce_assets",
    "commercial_mortgage_category",
    "read_assets",
    "AssetShock",
    "EconomicScenario",
    "EconomicScenarioSet",
    "default_economic_root",
    "flat_economic_scenario",
    "load_economic_scenarios",
    "shifted_scenarios",
    "GRADED_SPREAD_WIDENING",
    "BMA_SBA_STRESSES",
    "bma_sba_scenarios",
    "forward_curve_path",
    "PrepaymentAssumptions",
    "cpr_to_smm",
    "psa_cpr",
    "PurchaseTemplate",
    "ReinvestmentStrategy",
    "default_strategy",
    "TEMPLATE_TERMS",
    "ImrEntry",
    "InvestmentExpenses",
    "AssetBalance",
    "AssetFlow",
    "AssetResult",
    "ASSET_INDEX_COLUMNS",
    "ASSET_FLOW_COLUMNS",
    "ASSET_BALANCE_COLUMNS",
    "ASSET_VALUE_COLUMNS",
    "AssetProjectionEngine",
    "CASH_ROW_ID",
    "PURCHASE_ROW_PREFIX",
    "match_market_values",
    "opening_market_values",
    "opening_values",
    "SBA_TYPES",
    "SbaAssetRules",
    "SbaPortfolio",
    "classify_sba_assets",
    "sba_portfolio",
    "sba_reinvestment_strategy",
]
