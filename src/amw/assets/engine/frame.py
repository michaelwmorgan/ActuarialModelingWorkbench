"""
amw.assets.engine.frame
=======================
**Step A11 — the result frame.**

Inputs : the holdings' and purchase templates' result rows and the cash
         account, filled by the month loop; the IMR columns (Step A10).
Calc   : one row per asset per month: each opening holding (its grids times
         the share surviving default and still held), one row per purchase
         template, then the cash account. A row's `net_asset_cashflow` is
         what it put into the cash account that month.
Outputs: `AssetResult.frame`; with `detail="rating"`, the holdings collapsed to
         one row per asset class and rating.

Upstream  : `holdings`, `purchases` and `month_loop` (the rows), `sales` (the IMR columns).
Downstream: `runner`, which puts it in the `AssetResult`.
Back-trace: `docs/formula-map.md` Step A11.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..result import AssetBalance, AssetFlow
from ..schema import AssetClass
from .base import CASH_ROW_ID, PURCHASE_ROW_PREFIX
from .holdings import _HoldingRows
from .month_loop import _CashAccount
from .purchases import _TemplateRows

_LABEL_COLUMNS = ("asset_id", "month", "asset_class", "rating", "sector")


def _assemble_frame(
    holdings: _HoldingRows, purchases: _TemplateRows, cash: _CashAccount,
    imr: Dict[str, Tuple[np.ndarray, np.ndarray]], n: int,
    with_tax: bool = False, with_losses: bool = False,
) -> pd.DataFrame:
    """Step A11: one row per asset per month: opening holdings, then one row
    per purchase template, then the cash account. The income tax paid and the
    losses kept out of the IMR have a column only in a run that has them."""
    months = np.arange(n)
    pieces = []
    if holdings.count:
        pieces.append(_holding_frame(holdings, imr["holdings"], months))
    pieces += [_template_frame(purchases, j, imr["templates"], months) for j in range(len(purchases.templates))]
    pieces.append(_cash_frame(cash, imr["cash"], months))
    if with_tax:
        pieces[-1][AssetFlow.INCOME_TAX_PAID.value] = cash.tax_paid
    if with_losses:
        rows = [holdings.flows["loss_in_income"].ravel()] if holdings.count else []
        for piece, loss in zip(pieces, rows + list(purchases.flows["loss_in_income"])):
            piece[AssetFlow.REALIZED_LOSS_IN_INCOME.value] = loss

    out = pd.concat(pieces, ignore_index=True)
    value_cols = [c for c in out.columns if c not in _LABEL_COLUMNS]
    out[value_cols] = out[value_cols].fillna(0.0)
    return out


def _net_asset_cashflow(frame: pd.DataFrame) -> pd.Series:
    """What a row put into the cash account in the month."""
    # FORMULA-MAP: Step A11 — net_asset_cashflow = receipts + sale proceeds - purchase - expense.
    net = (
        frame[AssetFlow.COUPON.value] + frame[AssetFlow.PRINCIPAL.value]
        + frame[AssetFlow.PREPAYMENT.value] + frame[AssetFlow.PREPAYMENT_PREMIUM.value]
        + frame[AssetFlow.RECOVERY.value] + frame[AssetFlow.SALE_PROCEEDS.value]
    )
    if AssetFlow.PURCHASE.value in frame.columns:
        net = net - frame[AssetFlow.PURCHASE.value]
    return net - frame[AssetFlow.INVESTMENT_EXPENSE.value]


def _holding_frame(h: _HoldingRows, imr: Tuple[np.ndarray, np.ndarray], months: np.ndarray) -> pd.DataFrame:
    """The opening holdings' rows."""
    n, p, g, flows = len(months), h.count, h.grids, h.flows
    alive = g.surv * h.held_path
    release, imr_balance = imr
    frame = pd.DataFrame({
        "asset_id": np.repeat(h.rows["asset_id"].to_numpy(), n),
        "month": np.tile(months, p),
        "asset_class": np.repeat(h.rows["asset_class"].astype(str).to_numpy(), n),
        "rating": np.repeat(h.rows["rating"].astype(str).to_numpy(), n),
        "sector": np.repeat(h.rows["sector"].astype(str).to_numpy(), n),
        AssetBalance.BOOK_VALUE.value: (g.book * alive).ravel(),
        AssetBalance.MARKET_VALUE.value: (g.mv * alive).ravel(),
        # par stays on the books until it is repaid (the same convention
        # as book value, which is zero from the final payment on)
        AssetBalance.PAR.value: (g.balance * alive).ravel(),
        AssetBalance.IMR.value: imr_balance.ravel(),
        AssetFlow.INVESTMENT_INCOME.value: flows["income"].ravel(),
        AssetFlow.COUPON.value: flows["coupon"].ravel(),
        AssetFlow.PRINCIPAL.value: flows["principal"].ravel(),
        AssetFlow.PREPAYMENT.value: flows["prepayment"].ravel(),
        AssetFlow.PREPAYMENT_PREMIUM.value: flows["premium"].ravel(),
        AssetFlow.RECOVERY.value: flows["recovery"].ravel(),
        AssetFlow.DEFAULT_LOSS.value: flows["default_loss"].ravel(),
        AssetFlow.SALE_PROCEEDS.value: flows["sale_proceeds"].ravel(),
        AssetFlow.REALIZED_GAIN_LOSS.value: flows["realized_gl"].ravel(),
        AssetFlow.INVESTMENT_EXPENSE.value: flows["expense"].ravel(),
        AssetFlow.IMR_AMORTIZATION.value: release.ravel(),
    })
    frame[AssetFlow.NET_ASSET_CASHFLOW.value] = _net_asset_cashflow(frame)
    return frame


def _template_frame(pr: _TemplateRows, j: int, imr: Tuple[np.ndarray, np.ndarray],
                    months: np.ndarray) -> pd.DataFrame:
    """Purchase template `j`'s row, carrying all its cohorts."""
    tpl, flows = pr.templates[j], pr.flows
    release, imr_balance = imr
    frame = pd.DataFrame({
        "asset_id": f"{PURCHASE_ROW_PREFIX}{tpl.name}",
        "month": months,
        "asset_class": tpl.asset_class,
        "rating": str(tpl.rating),
        "sector": tpl.sector,
        AssetBalance.BOOK_VALUE.value: pr.book[j],
        AssetBalance.MARKET_VALUE.value: pr.mv[j],
        AssetBalance.PAR.value: pr.par[j],
        AssetBalance.IMR.value: imr_balance[j],
        AssetFlow.INVESTMENT_INCOME.value: flows["income"][j],
        AssetFlow.COUPON.value: flows["coupon"][j],
        AssetFlow.PRINCIPAL.value: flows["principal"][j],
        AssetFlow.PREPAYMENT.value: flows["prepayment"][j],
        AssetFlow.PREPAYMENT_PREMIUM.value: flows["premium"][j],
        AssetFlow.RECOVERY.value: flows["recovery"][j],
        AssetFlow.DEFAULT_LOSS.value: flows["default_loss"][j],
        AssetFlow.PURCHASE.value: flows["purchase"][j],
        AssetFlow.SALE_PROCEEDS.value: flows["sale_proceeds"][j],
        AssetFlow.REALIZED_GAIN_LOSS.value: flows["realized_gl"][j],
        AssetFlow.INVESTMENT_EXPENSE.value: flows["expense"][j],
        AssetFlow.IMR_AMORTIZATION.value: release[j],
    })
    frame[AssetFlow.NET_ASSET_CASHFLOW.value] = _net_asset_cashflow(frame)
    return frame


def _cash_frame(cash: _CashAccount, imr: Tuple[np.ndarray, np.ndarray], months: np.ndarray) -> pd.DataFrame:
    """The cash account's row; it also carries the opening IMR."""
    release, imr_balance = imr
    frame = pd.DataFrame({
        "asset_id": CASH_ROW_ID,
        "month": months,
        "asset_class": AssetClass.CASH.value,
        "rating": "cash",
        "sector": "cash",
        AssetBalance.BOOK_VALUE.value: cash.balance,
        AssetBalance.MARKET_VALUE.value: cash.balance,
        AssetBalance.PAR.value: cash.balance,
        AssetBalance.CASH.value: cash.balance,
        AssetBalance.IMR.value: imr_balance[0],
        AssetFlow.INVESTMENT_INCOME.value: cash.income,
        AssetFlow.INVESTMENT_EXPENSE.value: cash.expense,
        AssetFlow.IMR_AMORTIZATION.value: release[0],
        AssetFlow.EXTERNAL_CASHFLOW.value: cash.external,
    })
    frame[AssetFlow.NET_ASSET_CASHFLOW.value] = cash.income + cash.external - cash.expense - cash.tax_paid
    return frame


def _collapse_holdings_by_rating(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the per-asset holding rows with one row per asset class and
    rating (the purchase-template and cash rows pass through unchanged).
    Bonds keep the `holdings_<rating>` id; other classes are
    `holdings_<class>_<rating>`."""
    is_holding = ~frame["asset_id"].astype(str).str.startswith(PURCHASE_ROW_PREFIX) & (
        frame["asset_id"] != CASH_ROW_ID
    )
    holdings = frame[is_holding]
    others = frame[~is_holding]
    value_cols = [c for c in frame.columns if c not in _LABEL_COLUMNS]
    grouped = holdings.groupby(["asset_class", "rating", "month"], observed=True)[value_cols].sum().reset_index()
    bond = grouped["asset_class"].astype(str) == AssetClass.BOND.value
    grouped["asset_id"] = np.where(
        bond,
        "holdings_" + grouped["rating"].astype(str),
        "holdings_" + grouped["asset_class"].astype(str) + "_" + grouped["rating"].astype(str),
    )
    grouped["sector"] = "holdings"
    return pd.concat([grouped[frame.columns], others], ignore_index=True)
