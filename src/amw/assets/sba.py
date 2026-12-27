"""
amw.assets.sba
==============
**Step S4 — which assets may back a BMA SBA best estimate liability, and which may be sold.**

Inputs : an asset inventory; the month-0 economic scenario (for opening market
         values); `SbaAssetRules`; optionally a reinvestment strategy.
Calc   : each holding gets an SBA type (`public_bond`, `private_placement`,
         `agency_mbs`, `agency_cmo`, `cmbs`, `abs`, `clo`, `commercial_mortgage`
         or `cash`) and a category under the Bermuda Monetary Authority's rules:

           acceptable                generally acceptable, no prior approval:
                                     investment-grade publicly traded bonds, cash
           acceptable_with_approval  investment grade, but the 2024 Rules need
                                     prior approval: non-publicly traded, structured
                                     (agency MBS included), mortgage loans
           limited_basis             below investment grade (formerly para 258E):
                                     approval, at most 10% of the portfolio, never sold
           not_acceptable            CCC and below, unrated, or flagged troubled

         A holding backs the BEL if it is not `not_acceptable` and any approval it
         needs is held. If the limited-basis holdings are more than the limit
         (10%) of the eligible portfolio's opening market value, each is cut back
         by the same share until they are exactly at the limit. A holding may be
         sold in the projection only if its type is in `sellable_types`
         (by default only `public_bond`), it is not limited basis, and the
         inventory does not already mark it unsellable. The purchase menu keeps
         the templates that would back the BEL as holdings, of types the
         portfolio already holds, none limited basis, each sellable by the
         same test.
Outputs: `SbaPortfolio`: the eligible inventory as it backs the BEL (with its
         `sellable` column set), every holding's classification, and the checks
         (limited-basis share and average size, what was excluded).

The rules, their sources and what `amw` leaves out are in `docs/methods.md`.

Upstream  : `schema`, `ratings`, `economics`, `strategy`; `opening` (opening market values).
Downstream: `amw.runner.sba` (the best estimate, Steps S5 and S6).
Back-trace: `docs/formula-map.md` Step S4.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from amw.core.limits import Number, check_limits
from amw.core.table_files import YES_NO, is_blank

from .economics import EconomicScenario
from .opening import opening_market_values
from .prepayment import PrepaymentAssumptions
from .ratings import broad_rating, check_ratings
from .schema import ACCEPTABLE, LIMITED_BASIS, NOT_ACCEPTABLE, WITH_APPROVAL, AssetClass, coerce_assets
from .strategy import ReinvestmentStrategy

#: SBA type of each asset class (bonds split by whether they are publicly traded)
_TYPE_BY_CLASS = {
    AssetClass.MBS.value: "agency_mbs",
    AssetClass.CMO.value: "agency_cmo",
    AssetClass.CMBS.value: "cmbs",
    AssetClass.ABS.value: "abs",
    AssetClass.CLO.value: "clo",
    AssetClass.MORTGAGE_LOAN.value: "commercial_mortgage",
    AssetClass.CASH.value: "cash",
}
SBA_TYPES = ("cash", "public_bond", "private_placement", "agency_mbs", "agency_cmo", "cmbs", "abs", "clo",
             "commercial_mortgage")


@dataclass(frozen=True)
class SbaAssetRules:
    """The BMA's rules on the assets behind an SBA best estimate liability, as
    `amw` applies them (sources and choices in `docs/methods.md`).

    Parameters
    ----------
    investment_grade
        Ratings counted as investment grade. Commercial mortgage categories CM1
        and CM2 count as investment grade, which is this model's choice: the BMA
        asks the insurer to make the split itself.
    limited_basis_ratings
        Ratings acceptable on a limited basis (below investment grade). Any
        other rating (CCC and below, `D`, `NR`, blank) is not acceptable: the
        Handbook (E6.2) excludes troubled assets, and its own stress test
        treats an unrated asset as below CCC.
    approval_types
        SBA types that need the BMA's prior approval even when investment grade
        (2024 Rules: non-publicly traded, structured, mortgage loans).
    approved_types
        The approval types the insurer has been approved for. `None` (the
        default) takes every one as approved; a holding of a type left out
        does not back the BEL.
    limited_basis_approved
        Whether the insurer has approval to use limited-basis assets at all.
    sellable_types
        SBA types the projection may sell to meet a shortfall. By default only
        publicly traded investment-grade bonds: illiquid assets cannot be
        assumed sold, and structured assets only with approval. Limited-basis
        holdings are never sold, whatever their type.
    limited_basis_limit
        Most of the portfolio's opening market value that limited-basis assets
        may make up (10%).
    limited_basis_max_average_size
        Most that the average limited-basis holding may be as a share of the
        portfolio (0.5%). A breach is reported, not corrected.
    reinvest_in_limited_basis
        Keep purchase templates that buy limited-basis assets. Off by default:
        maturing limited-basis assets are reinvested in sellable ones.
    reinvest_only_held_types
        Drop purchase templates of an SBA type the eligible portfolio does not
        hold (the BMA does not allow buying types not already in the approved
        SBA portfolio).
    """

    investment_grade: Tuple[str, ...] = ("AAA", "AA", "A", "BBB", "AGENCY", "CM1", "CM2")
    limited_basis_ratings: Tuple[str, ...] = ("BB", "B", "CM3", "CM4", "CM5")
    approval_types: Tuple[str, ...] = ("private_placement", "agency_mbs", "agency_cmo", "cmbs", "abs", "clo",
                                       "commercial_mortgage")
    approved_types: Optional[Tuple[str, ...]] = None
    limited_basis_approved: bool = True
    sellable_types: Tuple[str, ...] = ("public_bond",)
    limited_basis_limit: float = 0.10
    limited_basis_max_average_size: float = 0.005
    reinvest_in_limited_basis: bool = False
    reinvest_only_held_types: bool = True

    def __post_init__(self) -> None:
        check_limits(self, {"limited_basis_limit": Number(0.0, 0.99, "a share below 1, such as 0.1 for 10%"),
                            "limited_basis_max_average_size": Number(0.0, 0.1, "a share, such as 0.005 for 0.5%")})
        for name in ("investment_grade", "limited_basis_ratings"):
            check_ratings(name, getattr(self, name))
        unknown = sorted(set(self.approval_types) | set(self.sellable_types) | set(self.approved_types or ()))
        unknown = [t for t in unknown if t not in SBA_TYPES]
        if unknown:
            raise ValueError(f"Unknown SBA types {unknown}; expected some of {list(SBA_TYPES)}.")

    def is_approved(self, sba_type: str) -> bool:
        return self.approved_types is None or sba_type in self.approved_types


def sba_type(asset_class: str, sector: str) -> str:
    """The SBA type of a holding: its asset class, with bonds split into
    `public_bond` and `private_placement` (a sector naming `private`)."""
    cls = str(asset_class).lower()
    if cls == AssetClass.BOND.value:
        return "private_placement" if "private" in str(sector).lower() else "public_bond"
    return _TYPE_BY_CLASS[cls]


def classify_sba_assets(inventory: pd.DataFrame, rules: Optional[SbaAssetRules] = None) -> pd.DataFrame:
    """Every holding's SBA classification: the inventory plus `sba_type`,
    `sba_category`, `sba_needs_approval`, `sba_eligible`, `sba_sellable` and
    `sba_reason`.

    Two optional inventory columns override the rules for one holding:
    `sba_category` (`not_acceptable` for a troubled asset, say) and `sba_sellable`
    (true or false).
    """
    rules = rules or SbaAssetRules()
    table = coerce_assets(inventory)
    ig = set(rules.investment_grade)
    limited = set(rules.limited_basis_ratings)
    types, cats, approval, eligible, sellable, reasons = [], [], [], [], [], []
    cat_given, sell_given = ~is_blank(table["sba_category"]), ~is_blank(table["sba_sellable"])
    for i, row in enumerate(table.itertuples(index=False)):
        kind = sba_type(row.asset_class, row.sector)
        rating = broad_rating(row.rating)
        # FORMULA-MAP: Step S4 — category by type and rating: acceptable / with approval / limited basis / not.
        if kind == "cash":
            cat, reason = ACCEPTABLE, "cash"
        elif rating in ig:
            cat = WITH_APPROVAL if kind in rules.approval_types else ACCEPTABLE
            reason = f"investment grade ({row.rating})"
        elif rating in limited:
            cat, reason = LIMITED_BASIS, f"below investment grade ({row.rating}): limited basis"
        else:
            cat, reason = NOT_ACCEPTABLE, f"rating {row.rating!r} is below the limited-basis range or unrated"
        if cat_given.iloc[i]:
            cat = table["sba_category"].iloc[i]
            reason = f"set in the inventory ({cat})"
        needs = cat in (WITH_APPROVAL, LIMITED_BASIS)
        ok = cat != NOT_ACCEPTABLE
        if ok and cat == LIMITED_BASIS and not rules.limited_basis_approved:
            ok, reason = False, "limited-basis assets not approved"
        elif ok and cat == WITH_APPROVAL and not rules.is_approved(kind):
            ok, reason = False, f"needs BMA approval for {kind}, not held"
        can_sell = kind == "cash" or (cat in (ACCEPTABLE, WITH_APPROVAL) and kind in rules.sellable_types)
        if sell_given.iloc[i]:
            can_sell = YES_NO[table["sba_sellable"].iloc[i]]
        types.append(kind)
        cats.append(cat)
        approval.append(needs)
        eligible.append(ok)
        sellable.append(bool(can_sell and ok))
        reasons.append(reason)
    out = table.copy()
    out["sba_type"] = types
    out["sba_category"] = cats
    out["sba_needs_approval"] = approval
    out["sba_eligible"] = eligible
    out["sba_sellable"] = sellable
    out["sba_reason"] = reasons
    return out


@dataclass
class SbaPortfolio:
    """The assets behind an SBA best estimate liability.

    `inventory` is the eligible holdings as they back the BEL: excluded rows
    dropped, limited-basis rows cut back to the limit (their `par` and
    `book_value` scaled), and `sellable` set from the rules (a holding the
    inventory already marks unsellable stays unsellable). `classification`
    has every holding of the input with its SBA columns, its opening market
    value, the share of it used and the market value used. `checks` reports
    each limit with the value found and whether it passed.
    """

    inventory: pd.DataFrame
    classification: pd.DataFrame
    checks: pd.DataFrame
    rules: SbaAssetRules = field(default_factory=SbaAssetRules)

    @property
    def market_value(self) -> float:
        """Opening market value of the eligible portfolio, as used."""
        return float(self.classification["market_value_used"].sum())

    @property
    def excluded_market_value(self) -> float:
        """Opening market value left out (surplus assets)."""
        c = self.classification
        return float((c["opening_market_value"] - c["market_value_used"]).sum())

    def held_types(self) -> List[str]:
        """SBA types the eligible portfolio holds (cash aside)."""
        c = self.classification
        return sorted(set(c.loc[(c["share_used"] > 0) & (c["sba_type"] != "cash"), "sba_type"]))


def sba_portfolio(
    inventory: pd.DataFrame,
    scenario: EconomicScenario,
    rules: Optional[SbaAssetRules] = None,
    prepayment: Optional[PrepaymentAssumptions] = None,
) -> SbaPortfolio:
    """Step S4: classify an inventory under the SBA rules and build the
    portfolio that backs the BEL (see the module docstring)."""
    rules = rules or SbaAssetRules()
    cls = classify_sba_assets(inventory, rules)
    mv = opening_market_values(cls, scenario, prepayment).to_numpy()
    eligible = cls["sba_eligible"].to_numpy(dtype=bool)
    limited = eligible & (cls["sba_category"] == LIMITED_BASIS).to_numpy()
    other = float(mv[eligible & ~limited].sum())
    limited_mv = float(mv[limited].sum())
    # FORMULA-MAP: Step S4 — limited basis at most L of the portfolio: cut each by min(1, L/(1-L) x other / limited).
    room = rules.limited_basis_limit / (1.0 - rules.limited_basis_limit) * other
    cut = min(1.0, room / limited_mv) if limited_mv > 0 else 1.0
    share = np.where(eligible, np.where(limited, cut, 1.0), 0.0)
    cls["opening_market_value"] = mv
    cls["share_used"] = share
    cls["market_value_used"] = mv * share

    kept = cls[share > 0].copy()
    for col in ("par", "book_value"):
        kept[col] = kept[col] * kept["share_used"]
    kept["sellable"] = kept["sba_sellable"].astype(bool) & kept["sellable"].astype(bool)
    inventory_used = kept.drop(columns=["opening_market_value", "share_used", "market_value_used"]).reset_index(
        drop=True)

    total_used = float(cls["market_value_used"].sum())
    limited_used = float(cls.loc[limited, "market_value_used"].sum())
    n_limited = int(limited.sum())
    avg_size = (limited_used / n_limited / total_used) if n_limited and total_used > 0 else 0.0
    before = limited_mv / (other + limited_mv) if other + limited_mv > 0 else 0.0
    checks = pd.DataFrame([
        {"check": "limited_basis_share", "limit": rules.limited_basis_limit,
         "value": limited_used / total_used if total_used > 0 else 0.0, "passed": True,
         "note": f"{before:.2%} of the eligible portfolio before the limit; cut back by {1.0 - cut:.2%}"
                 if cut < 1.0 else f"{before:.2%} of the eligible portfolio, within the limit"},
        {"check": "limited_basis_average_size", "limit": rules.limited_basis_max_average_size,
         "value": avg_size, "passed": avg_size <= rules.limited_basis_max_average_size + 1e-12,
         "note": f"{n_limited} limited-basis holdings"},
        {"check": "excluded_market_value", "limit": np.nan,
         "value": float(mv.sum()) - total_used, "passed": True,
         "note": f"{int((~eligible).sum())} holdings not eligible; the rest of any cut-back limited basis"},
    ])
    return SbaPortfolio(inventory=inventory_used, classification=cls, checks=checks, rules=rules)


def sba_reinvestment_strategy(
    strategy: ReinvestmentStrategy, portfolio: SbaPortfolio,
) -> Tuple[ReinvestmentStrategy, pd.DataFrame]:
    """The purchase menu the SBA projection may use, and why each template was
    kept or dropped.

    Each template is classified like a holding (its asset class, rating and
    sector). Not-acceptable templates are dropped, and so are limited-basis
    ones unless `reinvest_in_limited_basis`, templates of an approval type the
    insurer is not approved for, and (with `reinvest_only_held_types`)
    templates of a type the eligible portfolio does not hold. The others are
    kept, sellable by the same test as a holding. Raises if nothing is left.
    """
    rules = portfolio.rules
    rows = pd.DataFrame([tpl.inventory_row() for tpl in strategy.templates])
    rows["par"] = 1.0
    cls = classify_sba_assets(rows, rules)
    held = set(portfolio.held_types())
    kept, report = [], []
    for tpl, row in zip(strategy.templates, cls.itertuples(index=False)):
        if not row.sba_eligible:
            keep, why = False, row.sba_reason
        elif row.sba_category == LIMITED_BASIS and not rules.reinvest_in_limited_basis:
            keep, why = False, "limited basis: maturities are reinvested in sellable assets"
        elif rules.reinvest_only_held_types and row.sba_type not in held:
            keep, why = False, f"{row.sba_type} is not held in the eligible portfolio"
        else:
            keep, why = True, "kept"
        report.append({"template": tpl.name, "sba_type": row.sba_type, "sba_category": row.sba_category,
                       "weight": tpl.weight, "kept": keep, "sellable": bool(row.sba_sellable) if keep else False,
                       "reason": why})
        if keep:
            kept.append(replace(tpl, sellable=bool(row.sba_sellable)))
    table = pd.DataFrame(report)
    if not kept:
        raise ValueError(
            "No purchase template is allowed under the SBA rules: " + "; ".join(
                f"{r['template']}: {r['reason']}" for r in report))
    total = table.loc[table["kept"], "weight"].sum()
    table["weight_used"] = np.where(table["kept"], table["weight"] / total, 0.0)
    return replace(strategy, templates=tuple(kept)), table


def describe_rules(rules: Optional[SbaAssetRules] = None) -> Dict[str, object]:
    """The rules as a plain dictionary, for reports and results metadata."""
    rules = rules or SbaAssetRules()
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in rules.__dict__.items()}
