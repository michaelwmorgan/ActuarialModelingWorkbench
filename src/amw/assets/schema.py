"""
amw.assets.schema
=================
**The asset inventory: one row for each holding.**

Inputs : a `.csv`, `.parquet` or `.xlsx` file, for a company in its own folder.
Calc   : `AssetSchema` is the one place where the columns, what their cells can be and their defaults are set. `coerce_assets` checks
         that the needed columns are there and that every cell can be right, and fills in the others.
Outputs: the inventory as the engine reads it.

The classes, and the columns that matter for each:

  - `bond`: corporate, Treasury, agency, municipal, private placement. `par`, `coupon_rate`, `maturity_months` and, when it is not par,
    `book_value` (or the `purchase_yield` behind it). `amortization` is how principal is repaid (`bullet`, `sinking_fund`, `level`),
    and `call_type` adds a call (`fixed`: on coupon dates from `first_call_months` at `call_price`; `make_whole`: never worth calling).
  - `mbs`: an agency pass-through. `par` is the current face, `coupon_rate` the pass-through rate, `wac` the borrowers' note rate,
    `maturity_months` the remaining term (WAM) and `age_months` the loans' age (WALA). It prepays on the model of `prepayment` unless
    `prepay_cpr` or `prepay_psa` is given.
  - `cmo`: a slice of agency collateral, which the mortgage columns above describe. `tranche_type` is `sequential` (principal between
    `tranche_start` and `tranche_end`, as shares of the collateral), `pac` or `support` (`pac_share`, with bands `pac_low_psa` to
    `pac_high_psa`), or `pass_through`.
  - `cmbs`, `abs`, `clo`: the same slices of other collateral, which prepays at a constant rate; a CLO's stays level for
    `reinvestment_months`. With a `collateral_rating` it takes credit losses between its `attachment` and `detachment` points; without
    one it defaults by its own `rating`, like a bond.
  - `mortgage_loan`: a commercial mortgage, amortizing over `amortization_months` with a balloon at `maturity_months`, with
    `lockout_months` and `yield_maintenance_months`. Its `rating` is a CM category, set from `ltv` and `dscr` when blank.
  - `cash`: `par` is the balance. All cash rows go into one account, which earns the scenario's short rate.

For any class, a `market_value` gives the spread it is valued at (`opening`), and `sellable` = False means it is held to maturity whatever
the need for cash. For income tax (Step T4), `tax_exempt` marks a
municipal bond and `tax_basis` a cost that is not the book value. For risk-based capital (Step R1), `naic_designation` and `issuer`. For
the Bermuda best estimate (Step S4), `sba_category` and `sba_sellable` say what the authority's rules make of a holding.

Upstream  : a company's asset file (`inputs/companies/sample/<valuation date>/assets/` has four).
Downstream: `engine.runner`, `opening`, `sba`, `rbc`, `strategy` (a purchase template says what it buys in the same columns).
Back-trace: `docs/data-dictionary.md` (every column); `docs/methods.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import pandas as pd

from amw.core.limits import AMOUNT, MONTHS, RATE, SHARE, Number
from amw.core.table_files import YES_NO, as_words, check_words, is_blank, read_flag, read_numbers, read_table, refuse_rows

from .ratings import RATING_SCALE, standard_rating


class AssetClass(str, Enum):
    BOND = "bond"
    MBS = "mbs"
    CMO = "cmo"
    CMBS = "cmbs"
    ABS = "abs"
    CLO = "clo"
    MORTGAGE_LOAN = "mortgage_loan"
    CASH = "cash"


#: classes projected as a mortgage or loan pool: monthly interest, level-payment
#: amortization and prepayments
POOL_CLASSES = ("mbs", "cmo", "cmbs", "abs", "clo", "mortgage_loan")
#: agency residential classes, which prepay on the rate-driven model
AGENCY_CLASSES = ("mbs", "cmo")
#: non-agency structured classes
STRUCTURED_CLASSES = ("cmbs", "abs", "clo")
#: classes held as a tranche (a slice) of their collateral
TRANCHE_CLASSES = ("cmo", "cmbs", "abs", "clo")
BOND, MORTGAGE_LOAN = ("bond",), ("mortgage_loan",)
#: every class but cash
HELD_CLASSES = BOND + POOL_CLASSES

BOND_AMORTIZATION = ("bullet", "sinking_fund", "level")
CALL_TYPES = ("none", "fixed", "make_whole")
TRANCHE_TYPES = ("pass_through", "sequential", "pac", "support")
#: What the Bermuda authority's rules make of a holding (`amw.assets.sba`).
ACCEPTABLE, WITH_APPROVAL, LIMITED_BASIS, NOT_ACCEPTABLE = "acceptable", "acceptable_with_approval", "limited_basis", "not_acceptable"
SBA_CATEGORIES = (ACCEPTABLE, WITH_APPROVAL, LIMITED_BASIS, NOT_ACCEPTABLE)

#: rating used when an asset row leaves it blank
DEFAULT_RATING = {
    "bond": "A", "mbs": "AGENCY", "cmo": "AGENCY",
    "cmbs": "A", "abs": "A", "clo": "A",
}
#: sector label used when an asset row leaves it blank
DEFAULT_SECTOR = {
    "bond": "corporate", "mbs": "agency_rmbs", "cmo": "agency_cmo", "cmbs": "cmbs",
    "abs": "abs", "clo": "clo", "mortgage_loan": "commercial_mortgage", "cash": "cash",
}


@dataclass(frozen=True)
class AssetColumn:
    """An optional column: its default, the classes that read it, what a blank is taken as where
    the default does not say it, and the choice it goes with (`("call_type", "fixed")`), when it
    is read only for that."""

    default: Any
    classes: Tuple[str, ...] = HELD_CLASSES
    blank: str = ""
    only: Tuple[str, ...] = ()


class AssetSchema:
    """The columns of an inventory: the ones it needs, the names accepted for the id, and the
    optional ones, which are filled in when they are absent."""

    REQUIRED = ("asset_id", "asset_class", "par")

    # Accepted synonyms for the unique id (an investment extract often calls it
    # `cusip`); `read_assets` maps the first one present onto `asset_id`.
    ID_ALIASES = ("asset_id", "cusip", "security_id")

    OPTIONAL: Dict[str, AssetColumn] = {
        # -- every class but cash ----------------------------------------------
        # annual coupon rate (nominal); the pass-through or tranche rate for pools
        "coupon_rate": AssetColumn(0.0),
        # months from the valuation date to the final payment (the balloon, for a loan)
        "maturity_months": AssetColumn(np.nan, blank="needed"),
        "book_value": AssetColumn(np.nan, blank="par"),
        # annual effective
        "purchase_yield": AssetColumn(np.nan, blank="the yield that gives the book value"),
        # at the valuation date, without accrued interest: gives the spread (`match_market_values`)
        "market_value": AssetColumn(np.nan, blank="the value at the rating's spread"),
        "rating": AssetColumn(np.nan, blank="A, AGENCY for agency securities, the CM category for loans"),
        # label for slicing results
        "sector": AssetColumn(np.nan, blank="by class"),
        # annual spread over the rating's spread (a private placement premium, say)
        "spread_adjustment": AssetColumn(0.0),
        # False: held to maturity, never sold to meet a cash shortfall
        "sellable": AssetColumn(True),
        # True: tax-exempt interest (a municipal bond); read only with income tax
        "tax_exempt": AssetColumn(False),
        # cost for tax; read only with income tax
        "tax_basis": AssetColumn(np.nan, blank="the book value"),
        # NAIC designation category ("1.F"), or "exempt" (US government), for risk-based capital
        "naic_designation": AssetColumn("", blank="the middle notch of the rating"),
        # who issued it, for the issuer count and concentration charges
        "issuer": AssetColumn("", blank="not known"),
        # what the Bermuda best estimate's asset rules take the holding as (`SbaAssetRules`)
        "sba_category": AssetColumn("", blank="by class and rating"),
        "sba_sellable": AssetColumn("", blank="by category"),
        # -- bonds ----------------------------------------------------------------
        # months between coupons (6 = semiannual, 12 = annual, 1 = monthly)
        "coupon_interval_months": AssetColumn(6, BOND),
        "months_to_next_coupon": AssetColumn(np.nan, BOND, "counted back from the maturity"),
        # bullet | sinking_fund | level (level payments on coupon dates)
        "amortization": AssetColumn("bullet", BOND),
        "sinking_fund_start_months": AssetColumn(np.nan, BOND, "the first coupon date", ("amortization", "sinking_fund")),
        # share of current par retired per year, paid on coupon dates
        "sinking_fund_rate": AssetColumn(0.0, BOND, only=("amortization", "sinking_fund")),
        # none | fixed (callable on coupon dates) | make_whole
        "call_type": AssetColumn("none", BOND),
        "first_call_months": AssetColumn(np.nan, BOND, "needed", ("call_type", "fixed")),
        # call price per $1 of par at the first call date, and when it has graded down to par
        "call_price": AssetColumn(1.0, BOND, only=("call_type", "fixed")),
        "par_call_months": AssetColumn(np.nan, BOND, "a level call price", ("call_type", "fixed")),
        # called in this month whatever rates do
        "call_month": AssetColumn(np.nan, BOND, "called when it pays the issuer", ("call_type", "fixed")),
        # -- mortgage pools and loans ----------------------------------------------
        # borrowers' note rate, which drives amortization and refinancing
        "wac": AssetColumn(np.nan, POOL_CLASSES, "the coupon rate"),
        # remaining amortization term; 0: interest only
        "amortization_months": AssetColumn(np.nan, POOL_CLASSES, "the maturity"),
        # loan age (WALA)
        "age_months": AssetColumn(np.nan, POOL_CLASSES, "fully seasoned"),
        # a constant annual prepayment rate, and for agency classes a PSA speed (100 = the standard ramp)
        "prepay_cpr": AssetColumn(np.nan, POOL_CLASSES, "the prepayment model"),
        "prepay_psa": AssetColumn(np.nan, AGENCY_CLASSES, "the prepayment model"),
        # no prepayment for this many months, and yield maintenance paid until this month
        "lockout_months": AssetColumn(0, MORTGAGE_LOAN),
        "yield_maintenance_months": AssetColumn(0, MORTGAGE_LOAN),
        # loan-to-value and debt-service coverage, which give the CM category when the rating is blank
        "ltv": AssetColumn(np.nan, MORTGAGE_LOAN, "90%"),
        "dscr": AssetColumn(np.nan, MORTGAGE_LOAN, "1.25"),
        # collateral balance held level (principal reinvested) this long
        "reinvestment_months": AssetColumn(0, ("clo",)),
        # -- tranches ---------------------------------------------------------------
        # pass_through | sequential | pac | support
        "tranche_type": AssetColumn("pass_through", TRANCHE_CLASSES),
        # sequential: the shares of collateral principal paid before this tranche, and by its end
        "tranche_start": AssetColumn(0.0, TRANCHE_CLASSES, only=("tranche_type", "sequential")),
        "tranche_end": AssetColumn(1.0, TRANCHE_CLASSES, only=("tranche_type", "sequential")),
        # pac, support: the PAC's share of the collateral's current balance, and its PSA bands
        "pac_share": AssetColumn(np.nan, ("cmo",), "needed", ("tranche_type", "pac", "support")),
        "pac_low_psa": AssetColumn(100.0, ("cmo",), only=("tranche_type", "pac", "support")),
        "pac_high_psa": AssetColumn(300.0, ("cmo",), only=("tranche_type", "pac", "support")),
        # the rating whose default rate the collateral has
        "collateral_rating": AssetColumn("", STRUCTURED_CLASSES, "the tranche defaults by its own rating"),
        # the collateral losses at which the tranche starts losing principal, and is wiped out
        "attachment": AssetColumn(np.nan, STRUCTURED_CLASSES, "from the tranche's start and end"),
        "detachment": AssetColumn(np.nan, STRUCTURED_CLASSES, "from the tranche's start and end"),
    }

    ALL_COLUMNS = tuple(REQUIRED) + tuple(OPTIONAL)

    #: What the numbers of a column can be. A blank passes, but for `par`.
    NUMBERS: Dict[str, Number] = {
        **dict.fromkeys(("par", "book_value", "market_value", "tax_basis"), AMOUNT),
        **dict.fromkeys(("coupon_rate", "wac"), RATE),
        "purchase_yield": Number(-0.05, 1.0, "a yield as a fraction, such as 0.045 for 4.5%"),
        "spread_adjustment": Number(-0.05, 0.25, "a spread as a fraction, such as 0.002 for 20 basis points"),
        **dict.fromkeys(("maturity_months", "months_to_next_coupon", "sinking_fund_start_months", "first_call_months", "par_call_months",
                         "call_month", "amortization_months", "age_months", "lockout_months", "yield_maintenance_months",
                         "reinvestment_months"), MONTHS),
        "coupon_interval_months": Number(1.0, 12.0, "the months from one coupon to the next: 1, 3, 6 or 12", whole=True),
        "call_price": Number(0.5, 2.0, "a price for $1 of par, such as 1.02"),
        **dict.fromkeys(("sinking_fund_rate", "prepay_cpr", "tranche_start", "tranche_end", "pac_share", "attachment", "detachment"), SHARE),
        **dict.fromkeys(("prepay_psa", "pac_low_psa", "pac_high_psa"), Number(0.0, 5000.0, "a PSA speed, 100 for the standard ramp")),
        "ltv": Number(0.0, 3.0, "a loan to value as a fraction, such as 0.65 for 65%"),
        "dscr": Number(0.0, 100.0, "a debt service coverage ratio, such as 1.5"),
    }
    #: The words a column can have. A blank passes.
    WORDS = {
        "asset_class": tuple(c.value for c in AssetClass),
        "naic_designation": (*dict.fromkeys(designation.lower() for *_, designation, _ in RATING_SCALE), "exempt"),
        "sba_category": SBA_CATEGORIES,
        "sba_sellable": tuple(YES_NO),
    }


#: The NAIC's risk categories for commercial mortgages in good standing on office,
#: industrial, retail and multifamily property (life RBC instructions, LR004 Figure 3; LR009
#: Figure 11 prints the same table): from each debt-service coverage up, the category by
#: loan-to-value, each up to but not including its limit.
CM_CATEGORY_TABLE = (
    (-np.inf, (("CM3", 0.85), ("CM4", 1.05), ("CM5", np.inf))),
    (0.95, (("CM2", 0.75), ("CM3", 1.00), ("CM4", np.inf))),
    (1.15, (("CM2", 1.00), ("CM3", np.inf))),
    (1.50, (("CM1", 0.85), ("CM2", 1.00), ("CM3", np.inf))),
    (1.75, (("CM1", 0.85), ("CM2", np.inf))),
)
#: What a missing measure is taken as, so that a loan with neither is CM2 and one measure
#: alone never makes a loan CM1.
CM_MISSING_LTV, CM_MISSING_DSCR = 0.90, 1.25


def commercial_mortgage_category(ltv, dscr) -> np.ndarray:
    """CM risk category (`"CM1"` best to `"CM5"` worst) from loan-to-value and debt-service
    coverage, by the NAIC's table (`CM_CATEGORY_TABLE`). The two are read together: strong
    coverage makes up for a high loan-to-value, and the other way round.

    As the NAIC has it, loan-to-value is rounded to the nearest percent and coverage down to
    two decimals. A missing measure is taken as `CM_MISSING_LTV` or `CM_MISSING_DSCR`. Hotels
    and farms have tables of their own, not held here: give those loans their category in
    `rating`.
    """
    ltv, dscr = np.broadcast_arrays(np.asarray(ltv, dtype=float), np.asarray(dscr, dtype=float))
    ltv = np.round(np.where(np.isnan(ltv), CM_MISSING_LTV, ltv), 2)
    dscr = np.floor(np.where(np.isnan(dscr), CM_MISSING_DSCR, dscr) * 100.0 + 1e-6) / 100.0
    out = np.full(ltv.shape, "", dtype="<U3")
    for lowest, columns in CM_CATEGORY_TABLE:                        # each band overwrites the weaker ones
        band = np.full(ltv.shape, columns[-1][0], dtype="<U3")
        for category, limit in reversed(columns[:-1]):
            band = np.where(ltv < limit, category, band)
        out = np.where(dscr >= lowest, band, out)
    return out


def coerce_assets(df: pd.DataFrame) -> pd.DataFrame:
    """Check a table of holdings and fill the optional columns with their defaults.

    Refuses a cell that cannot be right (`amw.core.table_files`), an `asset_id` that
    comes twice, and terms that do not go together: every class but cash needs a
    `maturity_months`, a fixed call its first date, a tranche its share of the
    collateral. Fills blank ratings and sectors by asset class and writes every
    rating in Standard & Poor's notation (`Baa1` becomes `BBB+`). Extra columns are
    preserved (they may carry segment keys such as portfolio or legal entity).
    """
    missing = [c for c in AssetSchema.REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Asset table missing required columns: {missing}")

    refuse_rows(df, "asset_id", is_blank(df["asset_id"]).to_numpy(), "given for every holding", "asset_id")
    out = read_numbers(df, AssetSchema.NUMBERS, "asset_id", needed=("par",))
    check_words(out, AssetSchema.WORDS, "asset_id", needed=("asset_class",))
    for col, default in ((name, column.default) for name, column in AssetSchema.OPTIONAL.items()):
        if col not in out.columns:
            out[col] = default
        elif col in AssetSchema.NUMBERS:
            out[col] = out[col].fillna(default)       # a column only some rows use has blanks in the others
    if out["asset_id"].duplicated().any():
        raise ValueError("asset_id must be unique across the asset table.")
    out["asset_class"] = out["asset_class"].astype(str).str.strip().str.lower()
    cls = out["asset_class"]

    # Text columns: blanks take the class default.
    for col, default in (("amortization", "bullet"), ("call_type", "none"), ("tranche_type", "pass_through")):
        out[col] = out[col].where(~is_blank(out[col]), default).astype(str).str.strip().str.lower()
    for col in ("collateral_rating", "issuer"):
        out[col] = out[col].where(~is_blank(out[col]), "").astype(str)
    for col in ("naic_designation", "sba_category", "sba_sellable"):
        out[col] = as_words(out[col]).where(~is_blank(out[col]), "")
    out["naic_designation"] = out["naic_designation"].str.upper().replace("EXEMPT", "exempt")

    rating = out["rating"].astype(object)
    blank_rating = is_blank(rating)
    loans = cls == AssetClass.MORTGAGE_LOAN.value
    fill = cls.map(DEFAULT_RATING).astype(object)
    if loans.any():
        fill.loc[loans] = commercial_mortgage_category(out.loc[loans, "ltv"], out.loc[loans, "dscr"])
    out["rating"] = rating.where(~blank_rating, fill).map(standard_rating)
    out.loc[cls == AssetClass.CASH.value, "rating"] = "cash"
    sector = out["sector"].astype(object)
    out["sector"] = sector.where(~is_blank(sector), cls.map(DEFAULT_SECTOR)).astype(str)

    held = cls != AssetClass.CASH.value
    refuse_rows(out, "maturity_months", (held & ~(out["maturity_months"] > 0)).to_numpy(), "more than 0 for every asset but cash", "asset_id")

    _check_choice(out, cls == "bond", "amortization", BOND_AMORTIZATION)
    _check_choice(out, cls == "bond", "call_type", CALL_TYPES)
    refuse_rows(out, "months_to_next_coupon", ((cls == "bond") & (out["months_to_next_coupon"] > out["maturity_months"])).to_numpy(),
                "no later than `maturity_months`", "asset_id")
    fixed_calls = (cls == "bond") & (out["call_type"] == "fixed")
    refuse_rows(out, "first_call_months", (fixed_calls & ~(out["first_call_months"] > 0)).to_numpy(), "more than 0 where `call_type` is fixed",
                "asset_id")

    tranches = cls.isin(TRANCHE_CLASSES)
    _check_choice(out, tranches, "tranche_type", TRANCHE_TYPES)
    if ((cls == "mbs") & (out["tranche_type"] != "pass_through")).any():
        raise ValueError("An mbs row is a pass-through; use asset_class 'cmo' for a tranche.")
    sequential = tranches & (out["tranche_type"] == "sequential")
    refuse_rows(out, "tranche_end", (sequential & ~(out["tranche_end"] > out["tranche_start"])).to_numpy(),
                "more than `tranche_start` where `tranche_type` is sequential", "asset_id")
    pac = tranches & out["tranche_type"].isin(("pac", "support"))
    refuse_rows(out, "pac_share", (pac & ~((out["pac_share"] > 0) & (out["pac_share"] < 1))).to_numpy(),
                "between 0 and 1 where `tranche_type` is pac or support", "asset_id")

    loss_model = cls.isin(STRUCTURED_CLASSES) & (out["collateral_rating"] != "")
    attach, detach = out["attachment"], out["detachment"]
    derivable = out["tranche_type"] == "sequential"
    need = loss_model & (attach.isna() | detach.isna()) & ~derivable
    if need.any():
        raise ValueError(
            "Structured tranches with a collateral_rating need attachment and detachment "
            f"(or a sequential tranche_start / tranche_end to derive them): {out.loc[need, 'asset_id'].tolist()}"
        )
    refuse_rows(out, "detachment", (loss_model & (detach <= attach)).to_numpy(), "more than `attachment`", "asset_id")
    refuse_rows(out, "prepay_cpr", (out["prepay_cpr"] == 1).to_numpy(), "less than 1", "asset_id")

    out["sellable"] = read_flag(out, "sellable", "asset_id", blank=True)
    out["tax_exempt"] = read_flag(out, "tax_exempt", "asset_id", blank=False)

    # An asset with no explicit book value is carried at par. A value far from par is a price, or in thousands: no yield would make sense of it.
    out["book_value"] = out["book_value"].fillna(out["par"])
    for col in ("book_value", "market_value"):
        far = out[col].notna() & ~out[col].between(0.01 * out["par"], 5.0 * out["par"])
        refuse_rows(out, col, (held & far).to_numpy(), "in dollars, and from 1% to 500% of `par`", "asset_id")
    return out


def _check_choice(table: pd.DataFrame, rows: pd.Series, column: str, allowed: Tuple[str, ...]) -> None:
    """Refuse a word the column does not have, in the rows of the classes that read it."""
    refuse_rows(table, column, (rows & ~table[column].isin(allowed)).to_numpy(), f"one of {', '.join(allowed)}", "asset_id")


def start_months(rows: pd.DataFrame) -> np.ndarray:
    """The month each row is bought: 0 for what is held at the start. The engine adds the column to what it buys."""
    if "_start_month" not in rows.columns:
        return np.zeros(len(rows), dtype=int)
    return rows["_start_month"].fillna(0).to_numpy(dtype=int)


def spread_adjustments(rows: pd.DataFrame) -> np.ndarray:
    """Each row's annual spread over its rating's spread: 0 when it is blank."""
    if "spread_adjustment" not in rows.columns:
        return np.zeros(len(rows))
    return pd.to_numeric(rows["spread_adjustment"], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def read_assets(path: Union[str, Path], coerce: bool = True) -> pd.DataFrame:
    """Read an asset inventory from a `.csv`, `.parquet` or `.xlsx` file, map id aliases onto
    `asset_id`, and coerce it against the schema (`coerce=False`: as the file has it)."""
    df = read_table(path)
    if "asset_id" not in df.columns:
        for alias in AssetSchema.ID_ALIASES:
            if alias in df.columns:
                df = df.rename(columns={alias: "asset_id"})
                break
    return coerce_assets(df) if coerce else df
