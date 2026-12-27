"""
amw.assets.rbc
==============
**Step R1 — the risk-based capital charge on each asset.**

Inputs : the asset projection (`AssetResult`) and the opening inventory; what the
         reinvestment strategy buys; the NAIC's factors for the year (`RbcFactors`).
Calc   : book value times the factor for the asset's NAIC designation or mortgage risk
         category. US government bonds carry none, agency mortgage securities the best
         designation's. The other bonds are charged again for a short list of issuers (a
         factor for the number of them, Step R5) and the ten largest exposures below the best
         class are charged twice. A callable or prepayable asset held above its call price adds
         half the difference to interest rate risk.
Outputs: `AssetRisk`: the charges before tax at each date asked for, the ten-largest
         exposures by issuer, and the number of issuers.

A blank `naic_designation` is filled from the rating (`amw.assets.ratings`). Ratings stay as
they are through a projection, and so do designations: defaults are written off, but nothing
is downgraded.

Upstream  : `amw.assumptions.rbc` (the factors), `ratings`, `result`, `bonds` (call prices).
Downstream: `amw.runner.rbc` (C-1 and C-3, Steps R1 and R3), `bscr` (the rows held at a date), `amw.audit.us_capital`.
Back-trace: `docs/formula-map.md` Step R1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from amw.assumptions.rbc import RbcFactors

from .bonds import call_price_grid
from .engine.base import CASH_ROW_ID, PURCHASE_ROW_PREFIX
from .ratings import naic_designation
from .result import AssetBalance, AssetResult
from .schema import POOL_CLASSES, coerce_assets
from .strategy import PurchaseTemplate

#: Sector labels of US government bonds, which carry no charge.
GOVERNMENT_SECTORS = ("government", "treasury")
#: How many of the largest exposures are charged twice (LR010).
LARGEST_EXPOSURES = 10

#: The asset charges, each before tax.
CHARGE_COLUMNS = ("bond_charge", "agency_charge", "clo_charge", "mortgage_charge", "cash_charge")


@dataclass
class AssetRisk:
    """The asset side of the RBC formula at some dates of one projection.

    `charges` has one row per date (`month`): `CHARGE_COLUMNS`, the part of them the tax rate
    comes off (`tax_base`) and the callable assets' `callable_excess`. `exposures` has one row
    per date and issuer: `ranked`, the book value that decides which are the ten largest, and
    `charge`, what charging the issuer twice adds. It is empty, and `issuers` is `None`, when
    the inventory does not name its issuers."""

    charges: pd.DataFrame
    exposures: pd.DataFrame
    issuers: Optional[int] = None


def is_government(sector: object) -> bool:
    """Whether a bond's sector says it is the US government's."""
    return str(sector).strip().lower() in GOVERNMENT_SECTORS


def _classified(rows: pd.DataFrame, factors: RbcFactors) -> pd.DataFrame:
    """Each asset's `kind` (exempt, agency, bond, clo, mortgage or cash), `item` of the factor
    table, `factor` and `tax_share`."""
    kinds, items = [], []
    for asset_id, cls, rating, sector, given in zip(rows["asset_id"], rows["asset_class"], rows["rating"], rows["sector"],
                                                    rows["naic_designation"]):
        if cls == "cash":
            kind, item = "cash", ""
        elif cls == "mortgage_loan":
            kind, item = "mortgage", rating
        elif given == "exempt" or (not given and is_government(sector)):
            kind, item = "bond", "exempt"
        elif not given and rating == "AGENCY":
            kind, item = "bond", "agency"
        else:
            kind, item = ("clo" if cls == "clo" and factors.has("clo") else "bond"), given or naic_designation(rating)
        if item not in factors.items(kind):
            raise ValueError(f"Asset {asset_id!r}: no {factors.year} RBC factor for a {cls} with rating {rating!r} and "
                             f"naic_designation {given!r}. Give one of {factors.items(kind)}.")
        kinds.append(kind), items.append(item)
    out = rows[["asset_id", "asset_class", "issuer"]].assign(kind=kinds, item=items)
    out["factor"] = [factors.factor(k, i) for k, i in zip(kinds, items)]
    out["tax_share"] = [factors.tax_share(k, i) for k, i in zip(kinds, items)]
    out["kind"] = np.where(out["item"].isin(("exempt", "agency")), out["item"], out["kind"])
    return out


def asset_rows(inventory: pd.DataFrame, templates: Sequence[PurchaseTemplate]) -> pd.DataFrame:
    """One row per row of the asset projection: the holdings, what is bought, and the cash."""
    held = coerce_assets(inventory)
    held = held[held["asset_class"] != "cash"]
    columns = ["asset_id", "asset_class", "rating", "sector", "naic_designation", "issuer"]
    bought = [{"asset_id": f"{PURCHASE_ROW_PREFIX}{t.name}", "asset_class": t.asset_class, "rating": str(t.rating),
               "sector": t.sector, "naic_designation": str(t.terms.get("naic_designation", "") or ""), "issuer": ""}
              for t in templates]
    cash = {"asset_id": CASH_ROW_ID, "asset_class": "cash", "rating": "cash", "sector": "cash", "naic_designation": "", "issuer": ""}
    return pd.concat([held[columns], pd.DataFrame([*bought, cash], columns=columns)], ignore_index=True)


def repayment_prices(inventory: pd.DataFrame, months: np.ndarray) -> pd.DataFrame:
    """The holdings that can be repaid early, by `asset_id`: the first month each can be
    (`first`), and the price per $1 of par it is repaid at in each of `months`. A bond is
    repaid at its call price, a mortgage loan or a pool of loans at par."""
    held = coerce_assets(inventory).set_index("asset_id")
    rows = held[held["asset_class"].isin(POOL_CLASSES) | ((held["asset_class"] == "bond") & (held["call_type"] == "fixed"))]
    price = np.ones((len(rows), len(months)))
    first = np.maximum(pd.to_numeric(rows["lockout_months"]), pd.to_numeric(rows["yield_maintenance_months"])).to_numpy(dtype=float)
    first = np.where(rows["asset_class"] == "mortgage_loan", first, 0.0)
    calls = (rows["asset_class"] == "bond").to_numpy()
    if calls.any():
        bonds = rows[calls]
        price[calls] = call_price_grid(bonds, int(np.max(months)) + 1)[:, months]
        first[calls] = pd.to_numeric(bonds["first_call_months"]).to_numpy(dtype=float)
    out = pd.DataFrame(price, index=rows.index, columns=list(months))
    out.insert(0, "first", first)
    return out


def _callable_excess(inventory: pd.DataFrame, result: AssetResult, months: np.ndarray, book: pd.DataFrame,
                     share: float) -> np.ndarray:
    """Half of what each callable or prepayable holding's book value is above the price it
    could be repaid at now, summed over the holdings, at each month. A bond not callable yet
    and a mortgage loan in its lockout or yield maintenance period add nothing, nor does an
    asset bought in the projection (at par)."""
    repaid = repayment_prices(inventory, months)
    par = balances_at(result, repaid.index, months, AssetBalance.PAR.value).to_numpy()
    # FORMULA-MAP: Step R1 — callable assets: 50% x (book value - call price x par), where positive, once callable.
    above = np.maximum(book.loc[repaid.index].to_numpy() - repaid[list(months)].to_numpy() * par, 0.0)
    return share * np.where(months[None, :] >= repaid["first"].to_numpy()[:, None], above, 0.0).sum(axis=0)


def balances_at(result: AssetResult, asset_ids: Sequence[str], months: np.ndarray, column: str) -> pd.DataFrame:
    """A balance of each asset (rows) at each month (columns)."""
    frame = result.frame
    frame = frame[frame["month"].isin(months)]
    return frame.pivot(index="asset_id", columns="month", values=column).reindex(index=list(asset_ids), columns=months).fillna(0.0)


def issuer_names(assets: pd.DataFrame) -> pd.Series:
    """The name each of `asset_rows` counts under: its issuer, or without one the asset itself. Bonds and mortgages from one
    issuer are separate names."""
    name = assets["issuer"].where(assets["issuer"] != "", assets["asset_id"])
    return name.where(assets["asset_class"] != "mortgage_loan", "mortgage: " + name)


def _largest_exposures(assets: pd.DataFrame, book: np.ndarray, months: np.ndarray, cap: float) -> pd.DataFrame:
    """By date and name: the book value outside the best class, and what charging everything
    the name has twice adds, up to 45% of book value in all."""
    charged = assets["kind"].isin(("bond", "clo", "mortgage")).to_numpy()
    rows, held = assets[charged], book[charged]
    best = (rows["item"].str.startswith("1.") | (rows["item"] == "CM1")).to_numpy()
    # FORMULA-MAP: Step R1 — a ten-largest exposure is charged its factor again, both together up to 45%.
    extra = np.clip(np.minimum(rows["factor"], cap - rows["factor"]).to_numpy(), 0.0, None)[:, None] * held
    long = pd.DataFrame({"month": np.tile(months, len(rows)), "issuer": np.repeat(issuer_names(rows).to_numpy(), len(months)),
                         "ranked": np.where(best[:, None], 0.0, held).ravel(), "charge": extra.ravel()})
    out = long.groupby(["month", "issuer"], as_index=False)[["ranked", "charge"]].sum()
    return out[out["ranked"] > 0].reset_index(drop=True)


def asset_risk(result: AssetResult, inventory: pd.DataFrame, templates: Sequence[PurchaseTemplate], months: Sequence[int],
               factors: RbcFactors, paid_in: Optional[np.ndarray] = None) -> AssetRisk:
    """The charge on each asset at the end of each of `months` of a projection (Step R1).

    `inventory` is the opening inventory the projection ran from and `templates` what its
    strategy buys. `paid_in` is the outside cash flow booked in each of `months`, taken back
    out of the cash (the ALM balance sheet comes before it, Step S3)."""
    months = np.asarray(months, dtype=int)
    if result.frame["asset_id"].nunique() * (int(result.frame["month"].max()) + 1) != len(result.frame) or (
            set(result.frame["asset_id"]) - set(asset_rows(inventory, templates)["asset_id"])):
        raise ValueError("Risk-based capital needs a result row for each asset: project the assets with detail='asset', and "
                         "give the inventory and strategy they were projected with.")
    assets = _classified(asset_rows(inventory, templates), factors)
    book = balances_at(result, assets["asset_id"], months, AssetBalance.BOOK_VALUE.value)
    if paid_in is not None:
        book.loc[CASH_ROW_ID] -= np.asarray(paid_in, dtype=float)
    held = np.maximum(book.to_numpy(), 0.0)
    # FORMULA-MAP: Step R1 — asset charge = book value x factor for the NAIC designation or mortgage category.
    charge = held * assets["factor"].to_numpy()[:, None]
    out = pd.DataFrame({"month": months})
    for column in CHARGE_COLUMNS:
        out[column] = charge[(assets["kind"] == column[:-len("_charge")]).to_numpy()].sum(axis=0)
    out["tax_base"] = (charge * assets["tax_share"].to_numpy()[:, None]).sum(axis=0)
    out["callable_excess"] = _callable_excess(inventory, result, months, book, factors.factor("callable"))
    holdings = (~assets["asset_id"].str.startswith(PURCHASE_ROW_PREFIX) & (assets["kind"] != "cash")).to_numpy()
    if not (assets.loc[holdings, "issuer"] != "").any():
        return AssetRisk(charges=out, exposures=pd.DataFrame(columns=["month", "issuer", "ranked", "charge"]))
    bonds = assets[holdings & assets["kind"].isin(("bond", "clo")).to_numpy()]
    return AssetRisk(charges=out, issuers=int(issuer_names(bonds).nunique()),
                     exposures=_largest_exposures(assets[holdings], held[holdings], months, factors.factor("concentration_cap")))


__all__ = ["CHARGE_COLUMNS", "GOVERNMENT_SECTORS", "LARGEST_EXPOSURES", "AssetRisk", "asset_risk", "asset_rows", "balances_at", "is_government",
           "issuer_names", "repayment_prices"]
