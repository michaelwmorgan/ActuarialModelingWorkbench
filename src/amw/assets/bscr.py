"""
amw.assets.bscr
===============
**Step B1 — the Bermuda solvency charge on each asset.**

Inputs : the asset projection (`AssetResult`) and the opening inventory; what the
         reinvestment strategy buys; the Bermuda Monetary Authority's factors (`BscrFactors`).
Calc   : market value times the factor for the kind of asset and its BSCR rating (1 for AAA to
         8 for below CCC-, or not rated). US government bonds are rated 0 and carry no charge.
         Agency mortgage securities are charged as mortgage-backed securities rated 2, since
         the BMA does not treat them as sovereign debt. The ten largest counterparties are
         charged a second time (the concentration charge, Step B6).
Outputs: `BscrAssets`: at each date asked for, the charge, the value exposed to interest rates,
         and each counterparty's value and charge.

Upstream  : `amw.assumptions.bscr` (the factors), `ratings`, `rbc` (the rows held at a date), `result`.
Downstream: `amw.runner.bscr` (fixed income and concentration risk, Steps B1 and B6), `amw.audit.bermuda_capital`.
Back-trace: `docs/formula-map.md` Step B1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from amw.assumptions.bscr import BscrFactors

from .engine.base import CASH_ROW_ID, PURCHASE_ROW_PREFIX
from .ratings import bscr_rating
from .rbc import asset_rows, balances_at, is_government
from .result import AssetBalance, AssetResult
from .schema import AGENCY_CLASSES
from .strategy import PurchaseTemplate

#: Counterparty names for holdings that share one.
GOVERNMENT, BANK = "US government", "bank"


@dataclass
class BscrAssets:
    """The asset side of the BSCR at some dates of one projection.

    `charges` has one row per date (`month`): the `fixed_income` charge, the part of it that
    has a counterparty other than the government (`named_charge`), the `market_value` of all
    the assets and of the bonds and mortgages (`rate_exposed_value`). `exposures` has one row
    per date and counterparty of the opening holdings and the cash, with its value and charge.
    A holding with no `issuer` counts as its own counterparty; what the projection buys is
    taken to be spread over many."""

    charges: pd.DataFrame
    exposures: pd.DataFrame


def _bscr_class(asset_class: str, rating: str, sector: str, cash_rating: str) -> tuple:
    """The factor table's group and item for an asset."""
    if asset_class == "cash":
        return "cash", bscr_rating(cash_rating)
    if asset_class == "mortgage_loan":
        return "mortgage", "commercial"
    if asset_class in AGENCY_CLASSES:
        return "rmbs", bscr_rating(rating)
    if asset_class == "bond":
        return "bond", "0" if is_government(sector) else bscr_rating(rating)
    return "cmbs_abs", bscr_rating(rating)


def counterparty_names(assets: pd.DataFrame) -> pd.Series:
    """The counterparty of each of `asset_rows`: the government for its bonds, one bank for the cash, otherwise the issuer, or without
    one the asset itself."""
    name = assets["issuer"].where(assets["issuer"] != "", assets["asset_id"])
    name = name.where(assets["asset_class"] != "cash", BANK)
    return name.where((assets["asset_class"] != "bond") | ~assets["sector"].map(is_government).astype(bool), GOVERNMENT)


def bscr_assets(result: AssetResult, inventory: pd.DataFrame, templates: Sequence[PurchaseTemplate], months: Sequence[int],
                factors: BscrFactors, paid_in: Optional[np.ndarray] = None, cash_rating: str = "A") -> BscrAssets:
    """The charge on each asset at the end of each of `months` of a projection (Step B1).

    `inventory` is the opening inventory the projection ran from and `templates` what its
    strategy buys. `paid_in` is the outside cash flow booked in each of `months`, taken back
    out of the cash (the ALM balance sheet comes before it, Step S3). `cash_rating` is the
    credit rating of the bank that holds the cash: with one bank there is no reduction for
    spreading it."""
    months = np.asarray(months, dtype=int)
    assets = asset_rows(inventory, templates)
    if set(result.frame["asset_id"]) - set(assets["asset_id"]):
        raise ValueError("The BSCR needs a result row for each asset: project the assets with detail='asset', and give the "
                         "inventory and strategy they were projected with.")
    value = balances_at(result, assets["asset_id"], months, AssetBalance.MARKET_VALUE.value)
    if paid_in is not None:
        value.loc[CASH_ROW_ID] -= np.asarray(paid_in, dtype=float)
    held = value.to_numpy()
    classes = [_bscr_class(*row, cash_rating) for row in zip(assets["asset_class"], assets["rating"], assets["sector"])]
    factor = np.array([factors.factor(group, item) for group, item in classes])
    # FORMULA-MAP: Step B1 — charge = market value x factor for the kind of asset and its BSCR rating.
    charge = np.maximum(held, 0.0) * factor[:, None]
    government = np.array([c == ("bond", "0") for c in classes])
    cash = (assets["asset_class"] == "cash").to_numpy()
    charges = pd.DataFrame({"month": months, "fixed_income": charge.sum(axis=0), "named_charge": charge[~government].sum(axis=0),
                            "market_value": held.sum(axis=0), "rate_exposed_value": held[~cash].sum(axis=0)})
    bought = assets["asset_id"].str.startswith(PURCHASE_ROW_PREFIX).to_numpy()
    rows = np.flatnonzero(~bought)
    long = pd.DataFrame({"month": np.tile(months, len(rows)), "counterparty": np.repeat(counterparty_names(assets).to_numpy()[rows], len(months)),
                         "value": np.maximum(held[rows], 0.0).ravel(), "charge": charge[rows].ravel()})
    exposures = long.groupby(["month", "counterparty"], as_index=False)[["value", "charge"]].sum()
    return BscrAssets(charges=charges, exposures=exposures[exposures["value"] > 0].reset_index(drop=True))


__all__ = ["BscrAssets", "bscr_assets", "counterparty_names"]
