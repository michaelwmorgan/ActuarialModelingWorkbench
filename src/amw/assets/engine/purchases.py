"""
amw.assets.engine.purchases
===========================
**Steps A6 and A8 — assets bought during the projection.**

Inputs : the reinvestment strategy's purchase templates; the economic scenario;
         each month's cash to invest.
Calc   : each month's purchases are a **cohort** under their template, the way
         claim cohorts work on the liability side: each keeps its own coupon and
         runs off on its own schedule inside the template's one result row.
         Step A6 runs the cohorts for a month: defaults, flows and accrual
         income. Step A8 buys: cash above target is split across the templates
         by weight, and each purchase is bought at par, at the coupon that makes
         its own market value par that month.
Outputs: the purchase templates' result rows, `_TemplateRows`.

A plain bullet template (a bond with no terms) is tracked in closed form by a
`_CohortLedger`. Every other template is projected with the holdings' code
(Steps A1-A4), $1 bought in each purchase month, in blocks of
`_COHORT_BLOCK_MONTHS` months projected together the first time the walk buys
in one of them.

Upstream  : `amw.assets.strategy` (the templates), `holdings`, `bonds` and `pools` (cash flows and values).
Downstream: `month_loop` (Steps A6 and A8 of each month), `sales`, `frame`, `income_tax`.
Back-trace: `docs/formula-map.md` Steps A6 and A8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR
from amw.core.solve import false_position

from ..bonds import bond_schedule, call_price_grid, default_survival_grid, price_to_worst_at_months, value_at_months
from ..economics import EconomicScenario
from ..pools import pool_value_at_start
from ..prepayment import PrepaymentAssumptions
from ..schema import AGENCY_CLASSES, AssetClass, coerce_assets, spread_adjustments, start_months
from ..statutory import InvestmentExpenses
from ..strategy import PurchaseTemplate, ReinvestmentStrategy
from .holdings import _absolute_bond_terms, _call_redemption, _project_holdings

#: purchase months projected together, for templates other than plain bullets
_COHORT_BLOCK_MONTHS = 36
#: what one purchase cohort adds to its template's row, per $1 bought
_UNIT_FLOWS = ("coupon", "principal", "prepayment", "premium", "income", "recovery", "default_loss")
_UNIT_BALANCES = ("book", "mv", "par", "life")


@dataclass
class _CohortLedger:
    """A plain bullet template's running cohorts inside the month loop:
    `par_alive[s]` is the surviving par of the cohort bought at month `s`,
    `coupon[s]` its locked annual coupon rate (paid monthly)."""

    maturity_months: int
    rating: str
    recovery_rate: float
    spread_adjustment: float
    par_alive: np.ndarray  # by birth month
    coupon: np.ndarray     # by birth month, locked at purchase

    def live_births(self, month: int) -> np.ndarray:
        """Birth months of cohorts still running at `month`: born before it,
        not yet past maturity (the cohort maturing this month is included —
        it pays its final coupon and principal now)."""
        start = max(0, month - self.maturity_months)
        births = np.arange(start, month)
        return births[self.par_alive[births] > 0.0]

    def par_coupon(self, month: int, scenario: EconomicScenario) -> float:
        """The annual coupon, paid monthly, at which the bond is worth par at
        `month`: `12 x (1 - DF[T]) / sum of DF[1..T]`, discounting at that
        month's curve plus the rating spread (and adjustment). On a flat curve
        it earns exactly the curve plus spread, annual effective."""
        # FORMULA-MAP: Step A8a — bullet purchase coupon c = 12 x (1 - DF[T]) / sum DF[1..T].
        tenors = np.arange(1, self.maturity_months + 1, dtype=float)
        r = scenario.spot(month, tenors) + scenario.spread(month, self.rating) + self.spread_adjustment
        df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
        return float(MONTHS_PER_YEAR * (1.0 - df[-1]) / df.sum())

    def market_values(self, t: int, scenario: EconomicScenario) -> Tuple[np.ndarray, np.ndarray]:
        """Market value at month `t` of each surviving cohort, and its months
        to maturity. Each cohort is a par bond paying a level monthly coupon,
        so its value is coupon x annuity + principal discounted, at spot + the
        template's rating spread (and adjustment)."""
        births = np.arange(max(0, t - self.maturity_months + 1), t + 1)
        births = births[self.par_alive[births] > 0.0]
        if not len(births):
            return np.zeros(0), np.zeros(0)
        remaining = births + self.maturity_months - t     # months of life left, >= 1
        max_rem = int(remaining.max())
        tenors = np.arange(1, max_rem + 1, dtype=float)
        r = scenario.spot(t, tenors) + scenario.spread(t, self.rating) + self.spread_adjustment
        df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
        annuity = np.cumsum(df)
        par_live = self.par_alive[births]
        coup = self.coupon[births] / MONTHS_PER_YEAR
        return par_live * (coup * annuity[remaining - 1] + df[remaining - 1]), remaining.astype(float)


@dataclass
class _TemplateRows:
    """The purchase templates' result rows as the month loop fills them
    (row `j` is template `j`).

    Plain bullets run in `ledgers`. Every other template keeps running totals
    in `cohort_sums[j][q][t]`: every cohort's quantity `q` at month `t`, each
    cohort weighted by its purchase amount divided by `sale_factor[j]` at
    purchase, so one number per template, `sale_factor[j]` (the share of
    every such cohort not yet sold), applies every later pro-rata sale.
    `sellable[j]` is False for a template whose cohorts are held to maturity.
    `block_*` is the block of purchase months currently projected per $1;
    `block_cache`, when given, keeps every block projected, keyed by its
    first and last month, for later runs of the same scenario and templates
    (what $1 bought does not depend on how much is bought)."""

    templates: Tuple[PurchaseTemplate, ...]
    weights: np.ndarray
    prepayment: PrepaymentAssumptions
    ledgers: Dict[int, _CohortLedger]
    cohort_sums: Dict[int, Dict[str, np.ndarray]]
    general: List[int]                 # rows of templates other than plain bullets
    q_cohort: Dict[str, np.ndarray]    # survival by rating, for the ledgers
    expense_rate: np.ndarray           # monthly, by template
    flows: Dict[str, np.ndarray]
    release: np.ndarray                # IMR release scheduled by each sale
    book: np.ndarray
    mv: np.ndarray
    par: np.ndarray
    sale_factor: np.ndarray            # by template: share of its cohorts not yet sold
    sellable: np.ndarray               # by template: may its cohorts be sold?
    block_first: int = -1
    block_last: int = -1
    block_units: Optional[List[Dict[str, np.ndarray]]] = None
    block_cache: Optional[Dict[Tuple[int, int], List[Dict[str, np.ndarray]]]] = None

    @property
    def has_cohorts(self) -> bool:
        return bool(self.ledgers or self.cohort_sums)


def _start_template_rows(
    strategy: ReinvestmentStrategy, scenario: EconomicScenario, expenses: InvestmentExpenses,
    prepayment: PrepaymentAssumptions, n: int,
    block_cache: Optional[Dict[Tuple[int, int], List[Dict[str, np.ndarray]]]] = None,
) -> _TemplateRows:
    """Empty result rows for the templates: nothing bought yet."""
    templates = strategy.templates
    k = len(templates)
    ledgers: Dict[int, _CohortLedger] = {}
    cohort_sums: Dict[int, Dict[str, np.ndarray]] = {}
    for j, tpl in enumerate(templates):
        if tpl.is_plain_bullet:
            ledgers[j] = _CohortLedger(
                maturity_months=int(tpl.maturity_months), rating=str(tpl.rating),
                recovery_rate=scenario.recovery_rate(str(tpl.rating)),
                spread_adjustment=float(tpl.spread_adjustment),
                par_alive=np.zeros(n), coupon=np.zeros(n),
            )
        else:
            cohort_sums[j] = {q: np.zeros(n) for q in _UNIT_FLOWS + _UNIT_BALANCES}
    ratings = pd.Series([ledger.rating for ledger in ledgers.values()], dtype=object)
    return _TemplateRows(
        templates=templates,
        weights=np.array(strategy.weights),
        prepayment=prepayment,
        ledgers=ledgers,
        cohort_sums=cohort_sums,
        general=sorted(cohort_sums),
        q_cohort=default_survival_grid(ratings, scenario, n)[1],
        expense_rate=expenses.monthly_rates([tpl.asset_class for tpl in templates]),
        flows={name: np.zeros((k, n)) for name in (
            "income", "coupon", "principal", "prepayment", "premium", "recovery", "default_loss",
            "purchase", "sale_proceeds", "realized_gl", "deferred_gl", "loss_in_income", "expense",
        )},
        release=np.zeros((k, n)),
        book=np.zeros((k, n)),
        mv=np.zeros((k, n)),
        par=np.zeros((k, n)),
        sale_factor=np.ones(k),
        sellable=np.array([bool(tpl.sellable) for tpl in templates], dtype=bool),
        block_cache=block_cache,
    )


# ---------------------------------------------------------------------------
# Step A6: the cohorts in a month
# ---------------------------------------------------------------------------

def _template_flows(pr: _TemplateRows, t: int) -> None:
    """Step A6: month `t` for every purchase cohort. Expenses on last month's
    book; for a plain bullet, defaults by rating, then the monthly coupon and,
    at maturity, the principal of the survivors; for every other template,
    its cohorts' projected flows scaled by what has not been sold."""
    flows = pr.flows
    flows["expense"][:, t] = pr.book[:, t - 1] * pr.expense_rate
    # FORMULA-MAP: Step A6 — bullet cohorts: par x (1 - q_m) survives; coupon = par x c / 12 = income.
    for j, ledger in pr.ledgers.items():
        q = pr.q_cohort[ledger.rating]
        dm = 1.0 - q[t] / q[t - 1] if q[t - 1] > 0 else 0.0
        births = ledger.live_births(t)
        if len(births):
            d_par = ledger.par_alive[births] * dm
            ledger.par_alive[births] -= d_par
            lost = float(d_par.sum())
            flows["recovery"][j, t] = ledger.recovery_rate * lost
            flows["default_loss"][j, t] = (1.0 - ledger.recovery_rate) * lost
            coup = float(np.sum(ledger.par_alive[births] * ledger.coupon[births]) / MONTHS_PER_YEAR)
            flows["coupon"][j, t] = coup
            flows["income"][j, t] = coup  # bought at par, so accrual income == coupon
            matured = births[births + ledger.maturity_months == t]
            if len(matured):
                flows["principal"][j, t] = float(ledger.par_alive[matured].sum())
                ledger.par_alive[matured] = 0.0
    for j in pr.general:
        sums = pr.cohort_sums[j]
        for name in _UNIT_FLOWS:
            flows[name][j, t] = pr.sale_factor[j] * sums[name][t]


def _record_template_balances(pr: _TemplateRows, t: int, scenario: EconomicScenario) -> None:
    """Each template's book value, market value and par at the end of month `t`."""
    for j, ledger in pr.ledgers.items():
        pr.book[j, t] = float(ledger.par_alive.sum())
        pr.mv[j, t] = float(ledger.market_values(t, scenario)[0].sum())
        pr.par[j, t] = pr.book[j, t]  # bought at par, so book == par outstanding
    for j in pr.general:
        sums = pr.cohort_sums[j]
        pr.book[j, t] = pr.sale_factor[j] * sums["book"][t]
        pr.mv[j, t] = pr.sale_factor[j] * sums["mv"][t]
        pr.par[j, t] = pr.sale_factor[j] * sums["par"][t]


def _cohort_block(
    templates: Sequence[PurchaseTemplate], first: int, last: int, scenario: EconomicScenario, n: int,
    prepayment: PrepaymentAssumptions,
) -> List[Dict[str, np.ndarray]]:
    """Project the purchases of months `first .. last-1` for each template,
    per $1 bought. Returns, per template, `{quantity: (months x n - first)}`:
    row `b - first` is the cohort bought in month `b`, columns are months
    `first .. n-1`, and each quantity is what that cohort adds to the
    template's row (flows after the purchase month, balances from it,
    all net of defaults)."""
    view = scenario.shifted(first)
    n_view = n - first
    local = np.arange(last - first)
    table = coerce_assets(pd.DataFrame([
        {**tpl.inventory_row(), "asset_id": f"{tpl.name}@{first + b}"} for tpl in templates for b in local
    ]))
    start = np.tile(local, len(templates))
    table["_start_month"] = start
    # Agency pools are new production: the borrowers' rate is that month's mortgage rate.
    agency = table["asset_class"].isin(AGENCY_CLASSES).to_numpy()
    if agency.any():
        tenor = np.array([float(prepayment.mortgage_rate_tenor_months)])
        mortgage = np.array([view.spot(int(b), tenor)[0] for b in local]) + prepayment.mortgage_rate_spread
        table.loc[agency, "wac"] = np.tile(mortgage, len(templates))[agency]
    table["coupon_rate"] = _solve_purchase_coupons(table, view, prepayment)
    h = _project_holdings(table, view, n_view, prepayment)

    cols = np.arange(n_view)[None, :]
    after = cols > start[:, None]
    held = cols >= start[:, None]

    def prior(grid: np.ndarray) -> np.ndarray:
        return np.concatenate([grid[:, :1], grid[:, :-1]], axis=1)

    # FORMULA-MAP: Step A6 — other templates: the holdings' Steps A1-A5 per $1, from the purchase month on.
    surv = h.surv
    defaulted = (prior(surv) - surv) * after
    book_before = prior(h.book)
    recovery = h.recovery[:, None] * prior(h.balance) * defaulted
    mv = h.mv * surv * held
    units = {
        "coupon": h.coupons * surv * after,
        "principal": h.principal * surv * after,
        "prepayment": h.prepayment * surv * after,
        "premium": h.premium * surv * after,
        "income": book_before * h.y_m[:, None] * surv * after,
        "recovery": recovery,
        "default_loss": book_before * defaulted - recovery,
        "book": h.book * surv * held,
        "mv": mv,
        "par": h.balance * surv * held,
        "life": mv * np.maximum(h.final[:, None] - cols, 1),
    }
    size = len(local)
    return [{q: grid[j * size:(j + 1) * size] for q, grid in units.items()} for j in range(len(templates))]


def _cohort_units(pr: _TemplateRows, j: int, t: int, scenario: EconomicScenario, n: int) -> Dict[str, np.ndarray]:
    """What $1 bought in month `t` under template row `j` (not a plain
    bullet) adds to its row at months `t .. n-1`, projecting the next block of
    purchase months when month `t` is not in the current one."""
    if not (pr.block_first <= t < pr.block_last):
        last = min(t + _COHORT_BLOCK_MONTHS, n)
        pr.block_first, pr.block_last = t, last
        cached = None if pr.block_cache is None else pr.block_cache.get((t, last))
        if cached is None:
            general = [pr.templates[g] for g in pr.general]
            cached = _cohort_block(general, t, last, scenario, n, pr.prepayment)
            if pr.block_cache is not None:
                pr.block_cache[(t, last)] = cached
        pr.block_units = cached
    row = t - pr.block_first
    return {q: grid[row, row:] for q, grid in pr.block_units[pr.general.index(j)].items()}


# ---------------------------------------------------------------------------
# Step A8: buying at par
# ---------------------------------------------------------------------------

def _buy(pr: _TemplateRows, surplus: float, t: int, scenario: EconomicScenario, n: int) -> None:
    """Step A8: invest `surplus` at month `t` across the templates by weight,
    each purchase at par at the coupon that makes it worth par."""
    # FORMULA-MAP: Step A8 — purchase[j] = surplus x weight[j], bought at par.
    amounts = surplus * pr.weights
    for j in range(len(pr.templates)):
        if amounts[j] <= 0.0:
            continue
        if j in pr.ledgers:
            pr.ledgers[j].par_alive[t] = amounts[j]
            pr.ledgers[j].coupon[t] = pr.ledgers[j].par_coupon(t, scenario)
        else:
            units = _cohort_units(pr, j, t, scenario, n)
            weight = amounts[j] / pr.sale_factor[j]
            for q, values in units.items():
                pr.cohort_sums[j][q][t:] += weight * values
        pr.flows["purchase"][j, t] = amounts[j]


def values_when_bought(
    rows: pd.DataFrame, scenario: EconomicScenario, n_full: int, prepayment: PrepaymentAssumptions,
) -> np.ndarray:
    """Each row's market value in the month it is bought (month 0 for what is held at the start), on the
    same basis as the holdings' market value in every month (Step A3): a callable bond at price-to-worst,
    a pool or tranche by its projected flows. `n_full` months take in every row's last payment."""
    start = start_months(rows)
    adj = spread_adjustments(rows)
    value = np.zeros(len(rows))
    is_bond = (rows["asset_class"].astype(str) == AssetClass.BOND.value).to_numpy()
    if is_bond.any():
        b = _absolute_bond_terms(rows[is_bond], start[is_bond])
        coupons, principal, _ = bond_schedule(b, n_full)
        contractual = coupons + principal
        out = value_at_months(contractual, b["rating"], scenario, start[is_bond], adj[is_bond])
        fixed = (b["call_type"].astype(str) == "fixed").to_numpy()
        if fixed.any():
            bf = b[fixed]
            redemption = _call_redemption(bf, call_price_grid(bf, n_full), n_full)
            out[fixed] = price_to_worst_at_months(
                contractual[fixed], redemption, bf["rating"], scenario, start[is_bond][fixed], adj[is_bond][fixed]
            )
        value[is_bond] = out
    if (~is_bond).any():
        value[~is_bond] = pool_value_at_start(rows[~is_bond], scenario, prepayment, n_full)
    return value


def _solve_purchase_coupons(
    rows: pd.DataFrame, scenario: EconomicScenario, prepayment: PrepaymentAssumptions,
) -> np.ndarray:
    """Step A8b: the coupon at which each purchase is worth par at its
    purchase month.

    Value rises with the coupon for every class, so the coupon is searched for between -5% (worth less than
    par) and 60% (worth more). Where value is a straight line in the coupon (bullets, sinking funds, agency
    pass-throughs and tranches) the first step lands on it."""
    start = start_months(rows)
    n_full = int(np.max(start + rows["maturity_months"].to_numpy(dtype=float)) + 2)

    # FORMULA-MAP: Step A8b — other templates: solve value(coupon) = par by false position.
    def excess(coupon: np.ndarray) -> np.ndarray:
        return values_when_bought(rows.assign(coupon_rate=coupon), scenario, n_full, prepayment) - 1.0

    low, high = np.full(len(rows), -0.05), np.full(len(rows), 0.60)
    f_low, f_high = excess(low), excess(high)
    if np.any(f_low > 0) or np.any(f_high < 0):
        raise ValueError("Could not price a purchase at par with a coupon between -5% and 60%.")
    return false_position(excess, low, f_low, high, f_high)
