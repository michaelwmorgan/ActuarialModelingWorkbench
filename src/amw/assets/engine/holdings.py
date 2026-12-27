"""
amw.assets.engine.holdings
==========================
**Steps A1-A5 — the opening holdings.**

Inputs : the inventory rows (every holding except cash); the economic scenario;
         the prepayment and call assumptions; investment expense rates.
Calc   : before the month loop, everything about a holding that the portfolio's
         decisions cannot change: its cash flows to full maturity (Step A1:
         bonds with their calls, pools and loans with their prepayments,
         tranches with their slice of the collateral), the yield behind its book
         value and the constant-yield book value path (A2), the market value path
         (A3) and the default survival grid (A4). Inside the loop, each month's
         defaults, scheduled flows, accrual income and expenses on the share
         still held (A5). Sales and defaults scale a position; they never change
         the shape of its cash flows.
Outputs: `_HoldingGrids` (per $ of the position held from the start) and the
         holdings' result rows, `_HoldingRows`.

The same code projects purchases other than plain bullets: a row with a
`_start_month` is bought that month, so its terms count from then, its book
value is set then and its survival starts then.

Upstream  : `amw.assets.bonds` (Steps A1-A4 for bonds) and `pools` (for mortgages, loans and tranches).
Downstream: `month_loop` (each month's flows), `purchases` (the same code for what is bought), `sales`, `frame`, `income_tax`;
            `amw.assets.sba` (opening market values).
Back-trace: `docs/formula-map.md` Steps A1-A5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from ..bonds import (
    annual_effective_to_monthly,
    apply_calls,
    bond_schedule,
    book_value_path,
    call_months,
    call_price_grid,
    coupon_dates,
    default_survival_grid,
    first_coupon_months,
    interest_earned,
    market_value_path,
    price_to_worst_path,
    solve_purchase_yield_monthly,
)
from ..economics import EconomicScenario
from ..pools import project_pools
from ..prepayment import PrepaymentAssumptions
from ..schema import POOL_CLASSES, AssetClass, spread_adjustments, start_months
from ..statutory import InvestmentExpenses

#: month-valued bond fields, which count from the purchase month on a purchased bond
_BOND_MONTH_FIELDS = (
    "maturity_months", "sinking_fund_start_months", "first_call_months", "par_call_months", "call_month",
)


# ---------------------------------------------------------------------------
# Rows bought during the projection: terms counted from the purchase month
# ---------------------------------------------------------------------------

def _shift_left(grid: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Each row moved `start[i]` months earlier (zeros fill the end)."""
    if not start.any():
        return grid
    n = grid.shape[1]
    idx = start[:, None] + np.arange(n)[None, :]
    return np.where(idx < n, np.take_along_axis(grid, np.minimum(idx, n - 1), axis=1), 0.0)


def _shift_right(grid: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Each row moved `start[i]` months later (zeros fill the start)."""
    if not start.any():
        return grid
    n = grid.shape[1]
    idx = np.arange(n)[None, :] - start[:, None]
    return np.where(idx >= 0, np.take_along_axis(grid, np.maximum(idx, 0), axis=1), 0.0)


def _absolute_bond_terms(bonds: pd.DataFrame, start: np.ndarray) -> pd.DataFrame:
    """A purchased bond's month fields moved from 'months after purchase' to
    'months after the valuation date', so the bond functions see its calendar."""
    if not start.any():
        return bonds
    out = bonds.copy()
    shift = start.astype(float)
    for column in _BOND_MONTH_FIELDS:
        out[column] = pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float) + shift
    out["months_to_next_coupon"] = first_coupon_months(bonds) + shift
    return out


# ---------------------------------------------------------------------------
# Steps A1-A4: before the month loop
# ---------------------------------------------------------------------------

@dataclass
class _HoldingGrids:
    """Steps A1-A4 for a set of rows, each grid (rows x months 0..n-1), in
    dollars of the position held from the start.

    Flows land during month `t`; balances are at the end of month `t`.
    `surv` is the share surviving default; `final` is each row's month of
    final payment on the full schedule (it may lie past the horizon)."""

    coupons: np.ndarray
    principal: np.ndarray
    prepayment: np.ndarray
    premium: np.ndarray
    balance: np.ndarray
    book: np.ndarray
    mv: np.ndarray
    surv: np.ndarray
    y_m: np.ndarray        # monthly book yield, by row
    recovery: np.ndarray   # share of defaulted par recovered, by row
    final: np.ndarray      # month of final payment, by row


def _project_holdings(
    rows: pd.DataFrame, scenario: EconomicScenario, n: int, prepayment: PrepaymentAssumptions,
) -> _HoldingGrids:
    """Steps A1-A4 for every row at once (every holding except cash)."""
    if not len(rows):
        zero = np.zeros((0, n))
        return _HoldingGrids(
            coupons=zero, principal=zero, prepayment=zero, premium=zero, balance=zero, book=zero, mv=zero,
            surv=zero, y_m=np.zeros(0), recovery=np.zeros(0), final=np.zeros(0, dtype=int),
        )

    p = len(rows)
    start = start_months(rows)
    maturity = rows["maturity_months"].to_numpy(dtype=float)
    n_full = int(max(n, np.max(start + maturity) + 1))
    grids = {name: np.zeros((p, n_full)) for name in ("coupons", "principal", "prepayment", "premium", "balance")}
    mv = np.zeros((p, n))
    # rows whose given purchase yield is used: cash flows that do not depend on the scenario
    fixed_schedule = np.zeros(p, dtype=bool)
    loss_rows = np.zeros(p, dtype=bool)
    loss_survival = np.ones((p, n))

    # FORMULA-MAP: Step A1 — cash flows to full maturity: bonds + calls, pools + prepayments, tranches.
    asset_class = rows["asset_class"].astype(str).to_numpy()
    is_bond = asset_class == AssetClass.BOND.value
    if is_bond.any():
        _project_bonds(rows[is_bond], is_bond, scenario, n, n_full, grids, mv, fixed_schedule,
                       prepayment.call_threshold)

    is_pool = np.isin(asset_class, POOL_CLASSES)
    if is_pool.any():
        pools = project_pools(rows[is_pool], scenario, prepayment, n_full, n)
        for name, values in (("coupons", pools.interest), ("principal", pools.principal),
                             ("prepayment", pools.prepayment), ("premium", pools.premium),
                             ("balance", pools.balance)):
            grids[name][is_pool] = values
        mv[is_pool] = pools.market_value
        idx = np.flatnonzero(is_pool)[pools.loss_rows]
        loss_rows[idx] = True
        loss_survival[idx] = pools.loss_survival[pools.loss_rows]

    # FORMULA-MAP: Step A2 — book yield y: PV(cf at y) = book value; B[t-1] = (B[t] + cf[t]) / (1 + y).
    # Measured from each row's start (the valuation date for opening holdings,
    # the purchase month for purchases).
    cf_full = grids["coupons"] + grids["principal"] + grids["prepayment"] + grids["premium"]
    cf_local = _shift_left(cf_full, start)
    given = rows["purchase_yield"].to_numpy(dtype=float)
    y_m = np.where(
        np.isnan(given) | ~fixed_schedule,
        solve_purchase_yield_monthly(cf_local, rows["book_value"].to_numpy(dtype=float)),
        annual_effective_to_monthly(given),
    )
    book_full = _shift_right(book_value_path(cf_local, y_m), start)

    # FORMULA-MAP: Step A4 — default survival: surv[t] = surv[t-1] x (1 - q_m[t-1]), stopping at the final payment.
    surv = default_survival_grid(rows["rating"], scenario, n)[0]
    if start.any():
        at_start = surv[np.arange(p), np.minimum(start, n - 1)][:, None]
        surv = np.where(np.arange(n)[None, :] >= start[:, None], surv / at_start, 1.0)
    surv[loss_rows] = loss_survival[loss_rows]
    # An asset can default only while it is outstanding. Once fully repaid
    # there is nothing left to default, so its survival stops falling there —
    # otherwise a repaid asset would keep producing recoveries on its old par.
    repaid = grids["balance"] <= 0.0
    final_full = np.where(repaid.any(axis=1), repaid.argmax(axis=1), n_full - 1)
    final = np.clip(final_full, 0, n - 1)
    surv = np.where(np.arange(n)[None, :] > final[:, None], surv[np.arange(p), final][:, None], surv)
    recovery = np.array([scenario.recovery_rate(r) for r in rows["rating"].astype(str)])
    recovery[loss_rows] = 0.0  # a tranche write-down is a loss net of recoveries already

    return _HoldingGrids(
        coupons=grids["coupons"][:, :n], principal=grids["principal"][:, :n],
        prepayment=grids["prepayment"][:, :n], premium=grids["premium"][:, :n],
        balance=grids["balance"][:, :n], book=book_full[:, :n], mv=mv, surv=surv,
        y_m=y_m, recovery=recovery, final=final_full,
    )


def _project_bonds(
    bonds: pd.DataFrame,
    rows: np.ndarray,
    scenario: EconomicScenario,
    n: int,
    n_full: int,
    grids: Dict[str, np.ndarray],
    mv: np.ndarray,
    fixed_schedule: np.ndarray,
    call_threshold: float,
) -> None:
    """Steps A1a and A3 for bonds: cash flows with calls, and market values,
    written into the holding grids at `rows`."""
    bonds = _absolute_bond_terms(bonds, start_months(bonds))
    adj = spread_adjustments(bonds)
    coupons, principal, balance = bond_schedule(bonds, n_full)
    prepayment = np.zeros_like(coupons)
    premium = np.zeros_like(coupons)
    value = np.zeros((len(bonds), n))

    override = bonds["call_month"].notna().to_numpy()
    rate_driven = (bonds["call_type"].astype(str).to_numpy() == "fixed") & ~override
    callable_ = rate_driven | override
    plain = ~callable_
    if plain.any():
        # FORMULA-MAP: Step A3 — market value: remaining flows at the month's curve + rating spread (+ adjustment).
        value[plain] = market_value_path(
            (coupons + principal)[plain], bonds["rating"][plain], scenario, n, adj[plain]
        )
    if callable_.any():
        cb = bonds[callable_]
        cb_adj = adj[callable_]
        contractual = coupons[callable_] + principal[callable_]
        straight = market_value_path(contractual, cb["rating"], scenario, n_full, cb_adj)
        price = call_price_grid(cb, n_full)
        called = call_months(cb, straight, balance[callable_], price, call_threshold)
        c2, p2, pp2, pr2, b2 = apply_calls(
            coupons[callable_], principal[callable_], balance[callable_], called, price, interest_earned(cb, balance[callable_])
        )
        coupons[callable_], principal[callable_], balance[callable_] = c2, p2, b2
        prepayment[callable_], premium[callable_] = pp2, pr2

        # A call fixed by `call_month` is a known cash flow; otherwise the
        # bond is worth the lower of held-to-maturity and called on any
        # remaining call date (price-to-worst), and nothing once called.
        known = market_value_path(c2 + p2 + pp2 + pr2, cb["rating"], scenario, n, cb_adj)
        rd = rate_driven[callable_]
        if rd.any():
            redemption = _call_redemption(cb[rd], price[rd], n_full)
            worst = price_to_worst_path(contractual[rd], redemption, cb["rating"][rd], scenario, n, cb_adj[rd])
            gone = (called[rd, None] >= 0) & (np.arange(n)[None, :] >= called[rd, None])
            known[rd] = np.where(gone, 0.0, worst)
        value[callable_] = known

    idx = np.flatnonzero(rows)
    for name, values in (("coupons", coupons), ("principal", principal), ("prepayment", prepayment),
                         ("premium", premium), ("balance", balance)):
        grids[name][idx] = values
    mv[idx] = value
    fixed_schedule[idx] = plain


def _call_redemption(bonds: pd.DataFrame, price: np.ndarray, n_full: int) -> np.ndarray:
    """Call price x uncalled par outstanding on each eligible call date
    (+inf elsewhere), for price-to-worst. `bonds` has calendar month fields."""
    t = np.arange(n_full, dtype=float)[None, :]
    first = bonds["first_call_months"].to_numpy(dtype=float)[:, None]
    maturity = bonds["maturity_months"].to_numpy(dtype=float)[:, None]
    eligible = coupon_dates(bonds, n_full) & (t >= first) & (t < maturity) & (t >= 1)
    uncalled_balance = bond_schedule(bonds, n_full)[2]
    return np.where(eligible, price * uncalled_balance, np.inf)


# ---------------------------------------------------------------------------
# Step A5: inside the month loop
# ---------------------------------------------------------------------------

@dataclass
class _HoldingRows:
    """The opening holdings' result rows as the month loop fills them.

    `held` is the share of each holding not yet sold (sales shave it);
    `held_path[:, t]` records it at each month end. `flows[name][:, t]` is
    what happened during month `t`; `imr_release` is each sale's gain or loss
    scheduled for release from the IMR. `sellable` is 1 for a holding forced
    sales may sell and 0 for one held to maturity."""

    rows: pd.DataFrame
    grids: _HoldingGrids
    expense_rate: np.ndarray   # monthly, by row
    held: np.ndarray
    held_path: np.ndarray
    flows: Dict[str, np.ndarray]
    imr_release: np.ndarray
    sellable: np.ndarray       # 1.0 or 0.0, by row

    @property
    def count(self) -> int:
        return len(self.rows)


def _start_holding_rows(
    rows: pd.DataFrame, grids: _HoldingGrids, expenses: InvestmentExpenses, n: int,
) -> _HoldingRows:
    """Empty result rows for the holdings, all of each still held."""
    p = len(rows)
    return _HoldingRows(
        rows=rows,
        grids=grids,
        expense_rate=expenses.monthly_rates(rows["asset_class"]) if p else np.zeros(0),
        held=np.ones(p),
        held_path=np.ones((p, n)),
        flows={name: np.zeros((p, n)) for name in (
            "income", "coupon", "principal", "prepayment", "premium", "recovery", "default_loss",
            "sale_proceeds", "realized_gl", "deferred_gl", "loss_in_income", "expense",
        )},
        imr_release=np.zeros((p, n)),
        sellable=_sellable(rows),
    )


def _sellable(rows: pd.DataFrame) -> np.ndarray:
    """1.0 for each row forced sales may sell, 0.0 for one held to maturity."""
    if "sellable" not in rows.columns:
        return np.ones(len(rows))
    return rows["sellable"].astype(bool).to_numpy().astype(float)


def _holding_flows(h: _HoldingRows, t: int) -> None:
    """Step A5: month `t` for the holdings. Expenses on last month's book;
    defaults at the start of the month (recovered par comes back as cash, the
    rest of the book written off); then the projected flows and accrual
    income on what survives and is still held."""
    if not h.count:
        return
    g, flows, held = h.grids, h.flows, h.held
    # FORMULA-MAP: Step A5 — defaults, flows and income on the share surviving (surv) and still held.
    flows["expense"][:, t] = g.book[:, t - 1] * g.surv[:, t - 1] * held * h.expense_rate
    defaulted = (g.surv[:, t - 1] - g.surv[:, t]) * held        # fraction of original par
    flows["recovery"][:, t] = g.recovery * g.balance[:, t - 1] * defaulted
    flows["default_loss"][:, t] = g.book[:, t - 1] * defaulted - flows["recovery"][:, t]
    alive = g.surv[:, t] * held
    flows["coupon"][:, t] = g.coupons[:, t] * alive
    flows["principal"][:, t] = g.principal[:, t] * alive
    flows["prepayment"][:, t] = g.prepayment[:, t] * alive
    flows["premium"][:, t] = g.premium[:, t] * alive
    flows["income"][:, t] = g.book[:, t - 1] * g.y_m * alive
