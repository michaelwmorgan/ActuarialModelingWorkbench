"""
amw.assets.strategy
===================
**What a portfolio buys with surplus cash, and what it sells when it is short.**

Inputs : `PurchaseTemplate`s: an asset class (any the inventory takes), a rating, a term, terms such as calls, sinking funds or lockout,
         and a weight; the cash to keep, the order of sale and the margin paid on borrowing.
Calc   : cash above the target buys the templates by weight, always at par: the coupon is the one at which the asset's own market
         value that month is par, on the basis every holding is valued on. So a purchase earns the market's rate for what it is, and
         its book and market value both start at par. Cash below the target sells assets at market value in `sale_order`; only when
         nothing sellable is left does the cash account go below zero, borrowing at the short rate plus `borrowing_spread`.
Outputs: `ReinvestmentStrategy`. `default_strategy()` invests like a typical life insurer's general account.

Upstream  : `schema` (what a template may say).
Downstream: `engine.purchases` (Step A8) and `engine.sales` (Step A9); `sba`, which cuts a strategy down to what may back a Bermuda
            best estimate.
Back-trace: `docs/methods.md` (reinvestment); `docs/formula-map.md` Steps A8 and A9.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Tuple

import pandas as pd

from .schema import POOL_CLASSES, AssetClass, AssetSchema, coerce_assets

SALE_ORDERS = ("pro_rata", "shortest_first", "longest_first")

#: inventory columns a template fixes itself, or the engine sets at purchase
#: (coupon solved for par, the agency note rate set to the month's mortgage
#: rate, new loans of age 0): not allowed in `terms`
_NOT_TEMPLATE_TERMS = {
    "asset_id", "asset_class", "par", "coupon_rate", "maturity_months", "book_value", "purchase_yield", "market_value",
    "rating", "spread_adjustment", "wac", "age_months", "call_month", "sellable", "tax_basis", "issuer", "sba_category", "sba_sellable",
}
TEMPLATE_TERMS = tuple(c for c in AssetSchema.OPTIONAL if c not in _NOT_TEMPLATE_TERMS)


@dataclass(frozen=True)
class PurchaseTemplate:
    """One kind of asset the strategy buys, bought at par.

    Parameters
    ----------
    name
        Identifier; the template's result row is `purchase_<name>`.
    rating
        Keys the scenario's spread, default and recovery rates. Blank: by
        class, as for the inventory (`A` for bonds and structured tranches,
        `AGENCY` for agency MBS and CMOs, the CM category from `ltv` / `dscr`
        for commercial mortgage loans).
    maturity_months
        Term at purchase: maturity, WAM, or a loan's balloon.
    weight
        This template's share of each month's investable cash (weights are
        normalized across the strategy's templates).
    asset_class
        Any non-cash inventory class: `bond`, `mbs`, `cmo`, `cmbs`, `abs`,
        `clo` or `mortgage_loan`.
    spread_adjustment
        Annual spread over the rating's spread, earned in the coupon and used in
        every later valuation (for example a private placement premium).
    terms
        Any other inventory columns, counted from the purchase month:
        `{"call_type": "fixed", "first_call_months": 60}`,
        `{"amortization_months": 360, "lockout_months": 36}`,
        `{"tranche_type": "pac", "pac_share": 0.65}`, and so on (see
        `TEMPLATE_TERMS`). The coupon, an agency pool's note rate (the
        month's mortgage rate) and the loan age (0) are set at purchase.
    sellable
        False: what this template buys is held to maturity, never sold to
        meet a cash shortfall. Forced sales then come from the sellable
        holdings and the other templates only.

    A bond template with no `terms` is a plain bullet paying monthly coupons;
    the engine tracks those cohorts in closed form, which is fast.
    """

    name: str
    rating: Optional[str] = None
    maturity_months: int = 120
    weight: float = 1.0
    asset_class: str = "bond"
    spread_adjustment: float = 0.0
    terms: Mapping[str, Any] = field(default_factory=dict)
    sellable: bool = True

    def __post_init__(self) -> None:
        if self.maturity_months <= 0:
            raise ValueError(f"PurchaseTemplate {self.name!r}: maturity_months must be positive.")
        if self.weight < 0:
            raise ValueError(f"PurchaseTemplate {self.name!r}: weight must be >= 0.")
        cls = str(self.asset_class).lower()
        valid = {c.value for c in AssetClass} - {AssetClass.CASH.value}
        if cls not in valid:
            raise ValueError(f"PurchaseTemplate {self.name!r}: asset_class must be one of {sorted(valid)}, got {cls!r}.")
        object.__setattr__(self, "asset_class", cls)
        object.__setattr__(self, "terms", dict(self.terms or {}))
        bad = sorted(set(self.terms) - set(TEMPLATE_TERMS))
        if bad:
            raise ValueError(
                f"PurchaseTemplate {self.name!r}: these cannot be template terms: {bad}. "
                f"Allowed: {list(TEMPLATE_TERMS)}."
            )
        # Check the terms the way the inventory is checked, and settle the rating.
        row = coerce_assets(pd.DataFrame([self.inventory_row()]))
        object.__setattr__(self, "rating", str(row["rating"].iloc[0]))

    def inventory_row(self, coupon_rate: float = 0.0) -> Dict[str, Any]:
        """The template as one inventory row per $1 of par, terms counted from
        the purchase month."""
        row: Dict[str, Any] = {
            "asset_id": self.name,
            "asset_class": self.asset_class,
            "par": 1.0,
            "coupon_rate": coupon_rate,
            "maturity_months": self.maturity_months,
            "spread_adjustment": self.spread_adjustment,
            **self.terms,
        }
        if self.rating not in (None, ""):
            row["rating"] = self.rating
        if self.asset_class in POOL_CLASSES:
            row["age_months"] = 0
        return row

    @property
    def is_plain_bullet(self) -> bool:
        """A bond with no terms beyond a label or a tax status: a bullet paying monthly coupons."""
        return self.asset_class == AssetClass.BOND.value and set(self.terms) <= {"sector", "tax_exempt", "naic_designation"}

    @property
    def tax_exempt(self) -> bool:
        """Whether what it buys pays tax-exempt interest (`terms={"tax_exempt": True}`)."""
        return bool(coerce_assets(pd.DataFrame([self.inventory_row()]))["tax_exempt"].iloc[0])

    @property
    def sector(self) -> str:
        return str(self.terms.get("sector", "purchase"))


@dataclass(frozen=True)
class ReinvestmentStrategy:
    """How the portfolio invests surplus cash and funds shortfalls.

    Parameters
    ----------
    name
        Identifier carried onto results (so strategy comparisons label cleanly).
    templates
        The purchase menu; each month's investable cash is split across these
        by normalized weight.
    target_cash
        The cash balance the strategy steers to: invest what is above it, sell
        to restore it. The default 0 means stay fully invested and sell only
        when cash would otherwise go negative.
    sale_order
        How forced sales pick assets: `"pro_rata"` sells an equal fraction of
        every holding (by market value), `"shortest_first"` / `"longest_first"`
        liquidate whole holdings in maturity order.
    borrowing_spread
        Annual spread over the short rate charged while the cash balance is
        negative (portfolio-level borrowing once everything sellable is gone).
    """

    name: str = "default"
    templates: Tuple[PurchaseTemplate, ...] = field(default_factory=tuple)
    target_cash: float = 0.0
    sale_order: str = "pro_rata"
    borrowing_spread: float = 0.0

    def __post_init__(self) -> None:
        if not self.templates:
            raise ValueError("ReinvestmentStrategy needs at least one PurchaseTemplate.")
        if self.sale_order not in SALE_ORDERS:
            raise ValueError(f"sale_order must be one of {SALE_ORDERS}, got {self.sale_order!r}.")
        total = sum(t.weight for t in self.templates)
        if total <= 0:
            raise ValueError("Template weights must sum to a positive number.")

    @property
    def weights(self) -> Tuple[float, ...]:
        """Template weights normalized to sum to 1."""
        total = sum(t.weight for t in self.templates)
        return tuple(t.weight / total for t in self.templates)


@lru_cache(maxsize=1)
def default_strategy() -> ReinvestmentStrategy:
    """What the platform buys when no strategy is given: new money spread the way a US life insurer's
    general account typically invests it (illustrative weights; set your own from the investment plan):

      - 60% bonds: public corporates AA to BBB from 5 to 20 years, and a
        12-year BBB private placement with a sinking fund earning 40bps over
        public BBB spreads;
      - 10% agency MBS (new 30-year pools);
      - 15% commercial mortgage loans (CM2, 10-year balloon on a 30-year
        schedule, 3 years locked out, then yield maintenance);
      - 15% structured: AAA CMBS, CLO and auto ABS senior tranches.
    """
    return ReinvestmentStrategy(
        name="insurer_mix",
        templates=(
            PurchaseTemplate("corp_aa_5y", rating="AA", maturity_months=60, weight=0.05),
            PurchaseTemplate("corp_a_10y", rating="A", maturity_months=120, weight=0.20),
            PurchaseTemplate("corp_a_20y", rating="A", maturity_months=240, weight=0.10),
            PurchaseTemplate("corp_bbb_10y", rating="BBB", maturity_months=120, weight=0.15),
            PurchaseTemplate(
                "private_bbb_12y", rating="BBB", maturity_months=144, weight=0.10, spread_adjustment=0.0040,
                terms={"amortization": "sinking_fund", "sinking_fund_start_months": 72,
                       "sinking_fund_rate": 0.125, "sector": "private_placement"},
            ),
            PurchaseTemplate("agency_mbs_30y", asset_class="mbs", maturity_months=360, weight=0.10),
            PurchaseTemplate(
                "cml_cm2_10y", asset_class="mortgage_loan", rating="CM2", maturity_months=120, weight=0.15,
                terms={"amortization_months": 360, "lockout_months": 36, "yield_maintenance_months": 114},
            ),
            PurchaseTemplate(
                "cmbs_aaa_10y", asset_class="cmbs", rating="AAA", maturity_months=120, weight=0.05,
                terms={"amortization_months": 360, "tranche_type": "sequential", "tranche_start": 0.0,
                       "tranche_end": 0.70, "collateral_rating": "CM2"},
            ),
            PurchaseTemplate(
                "clo_aaa_8y", asset_class="clo", rating="AAA", maturity_months=96, weight=0.05,
                terms={"amortization_months": 0, "reinvestment_months": 48, "tranche_type": "sequential",
                       "tranche_start": 0.0, "tranche_end": 0.62, "collateral_rating": "B"},
            ),
            PurchaseTemplate(
                "abs_auto_aaa_4y", asset_class="abs", rating="AAA", maturity_months=48, weight=0.05,
                terms={"amortization_months": 48, "tranche_type": "sequential", "tranche_start": 0.0,
                       "tranche_end": 0.80, "collateral_rating": "BB"},
            ),
        ),
    )
