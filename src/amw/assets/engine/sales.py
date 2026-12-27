"""
amw.assets.engine.sales
=======================
**Steps A9-A10 — forced sales and the interest maintenance reserve.**

Inputs : the cash shortfall below the strategy's target; the holdings' and
         purchase templates' market and book values that month.
Calc   : Step A9 sells at market value: holdings first, in the strategy's
         sale order (an equal share of every holding, or whole holdings
         shortest or longest maturity first), then purchase cohorts pro rata.
         Only what is sellable is sold: a holding marked `sellable = False`,
         or a cohort of a template marked so, is held to maturity. The
         realized gain or loss is market value less book value on the
         share sold. Step A10 builds the IMR from those gains and losses: each
         is deferred (`ImrEntry`: all of it, or what is left after tax and any loss
         that goes to income at once) and released in equal monthly amounts over
         the remaining life of what was sold; the opening IMR runs off over the
         months given.
Outputs: sale proceeds, realized gains and losses and the IMR release
         schedule on the rows sold; the IMR balance and amortization columns.

Upstream  : `month_loop` (the shortfall), `holdings` and `purchases` (what can be sold), `amw.assets.statutory` (the IMR).
Downstream: `frame` (the IMR columns); `amw.runner.alm` (IMR released into earnings, Step S3).
Back-trace: `docs/formula-map.md` Steps A9-A10.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..economics import EconomicScenario
from ..statutory import ImrEntry, imr_columns, schedule_release
from ..strategy import ReinvestmentStrategy
from .base import _EPS
from .holdings import _HoldingRows
from .purchases import _TemplateRows


def _sell(
    need: float, t: int, holdings: _HoldingRows, purchases: _TemplateRows,
    scenario: EconomicScenario, strategy: ReinvestmentStrategy, imr: ImrEntry,
) -> float:
    """Step A9: sell at market value to raise `need` at month `t`, holdings
    first, then purchase cohorts. Returns the proceeds raised, which may be
    less than `need` once everything is gone (the cash account then goes
    negative)."""
    raised = 0.0
    if holdings.count:
        sold = _sell_holdings(need, t, holdings, strategy, imr)
        raised += sold
        need -= sold
    if need > _EPS and purchases.has_cohorts:
        raised += _sell_purchases(need, t, purchases, scenario, imr)
    return raised


def _sell_holdings(need: float, t: int, h: _HoldingRows, strategy: ReinvestmentStrategy, imr: ImrEntry) -> float:
    """Sell the sellable holdings in the strategy's sale order; returns the proceeds."""
    g = h.grids
    sellable_mv = g.mv[:, t] * g.surv[:, t] * h.held * h.sellable
    sellable_book = g.book[:, t] * g.surv[:, t] * h.held * h.sellable
    total = float(sellable_mv.sum())
    if total <= _EPS:
        return 0.0
    if strategy.sale_order == "pro_rata":
        x = min(1.0, need / total)
        sold_share = np.where(h.sellable > 0.0, x, 0.0)
    else:
        order = np.argsort(h.rows["maturity_months"].to_numpy(dtype=float))
        if strategy.sale_order == "longest_first":
            order = order[::-1]
        sold_share = np.zeros(h.count)
        left = need
        for idx in order:
            if left <= _EPS:
                break
            take = min(left, sellable_mv[idx])
            if sellable_mv[idx] > _EPS:
                sold_share[idx] = take / sellable_mv[idx]
                left -= take
    # FORMULA-MAP: Step A9 — proceeds = share sold x MV; realized G/L = share sold x (MV - book).
    proceeds = sold_share * sellable_mv
    gain = proceeds - sold_share * sellable_book
    h.flows["sale_proceeds"][:, t] += proceeds
    h.flows["realized_gl"][:, t] += gain
    deferred = imr.deferred(gain, t)
    h.flows["deferred_gl"][:, t] += deferred
    h.flows["loss_in_income"][:, t] += imr.loss_in_income(gain, t)
    for i in np.flatnonzero(sold_share > 0):
        # FORMULA-MAP: Step A10 — each gain or loss released evenly over the remaining life of what was sold.
        schedule_release(h.imr_release, i, t, float(deferred[i]), g.final[i] - t)
    h.held *= 1.0 - sold_share
    return float(proceeds.sum())


def _sell_purchases(need: float, t: int, pr: _TemplateRows, scenario: EconomicScenario, imr: ImrEntry) -> float:
    """Sell an equal share of every sellable purchase cohort; returns the
    proceeds. A template's remaining life (for the IMR release) is its
    cohorts' market-value-weighted months to maturity or final payment."""
    k = len(pr.templates)
    value, book, life = np.zeros(k), np.zeros(k), np.ones(k)
    for j, led in pr.ledgers.items():
        if not pr.sellable[j]:
            continue
        v, remaining = led.market_values(t, scenario)
        value[j], book[j] = float(v.sum()), float(led.par_alive.sum())
        life[j] = float((v * remaining).sum() / value[j]) if value[j] > 0 else 1.0
    for j, sums in pr.cohort_sums.items():
        if not pr.sellable[j]:
            continue
        value[j] = pr.sale_factor[j] * sums["mv"][t]
        book[j] = pr.sale_factor[j] * sums["book"][t]
        life[j] = sums["life"][t] / sums["mv"][t] if sums["mv"][t] > 0 else 1.0
    total = float(value.sum())
    if total <= _EPS:
        return 0.0
    x = min(1.0, need / total)
    for j, led in pr.ledgers.items():
        if pr.sellable[j]:
            led.par_alive *= 1.0 - x
    for j in pr.general:
        if pr.sellable[j]:
            pr.sale_factor[j] *= 1.0 - x
    gain = x * (value - book)
    pr.flows["sale_proceeds"][:, t] += x * value
    pr.flows["realized_gl"][:, t] += gain
    deferred = imr.deferred(gain, t)
    pr.flows["deferred_gl"][:, t] += deferred
    pr.flows["loss_in_income"][:, t] += imr.loss_in_income(gain, t)
    for j in np.flatnonzero(value > 0):
        schedule_release(pr.release, j, t, float(deferred[j]), life[j])
    return x * total


def _imr_balances(
    holdings: _HoldingRows, purchases: _TemplateRows, opening_imr: float, opening_imr_months: int, n: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Step A10: the IMR amortization and balance on every row, by kind of
    row. The opening IMR sits on the cash row."""
    # FORMULA-MAP: Step A10 — IMR[t] = IMR[t-1] + realized G/L deferred[t] - release[t].
    imr = {
        "holdings": imr_columns(holdings.flows["deferred_gl"], holdings.imr_release),
        "templates": imr_columns(purchases.flows["deferred_gl"], purchases.release),
    }
    opening = np.zeros((1, n))
    opening[0, 0] = opening_imr
    cash_release = np.zeros((1, n))
    schedule_release(cash_release, 0, 0, opening_imr, opening_imr_months)
    imr["cash"] = imr_columns(opening, cash_release)
    return imr
