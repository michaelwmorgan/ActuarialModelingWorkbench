"""
amw.assets.bonds
================
**Steps A1-A4 for bonds: cash flows, calls, book yield, book value, market value and defaults.**

Inputs : each bond's terms (principal, coupon, maturity, sinking fund, call dates and price, book value) and the economic scenario.
Calc   : for all bonds at once, `(bonds x months)`:

           - *cash flows* to maturity: bullet, sinking fund or level payments;
           - *calls*: the month a callable bond is called under the scenario's rates, and what is paid then;
           - *book yield*: the monthly rate `y` at which the remaining payments are worth the book value;
           - *book value*, amortized at that yield, so that a premium or discount is gone at maturity::

                 B[t] = B[t-1] x (1 + y) - cf[t]          income[t] = B[t-1] x y

           - *market value*: the same payments discounted at each month's curve plus the bond's spread; a callable bond is worth
             the lower of that and its value if called on any call date left;
           - *survival*: the share not defaulted, a monthly decrement by rating.
Outputs: those arrays, per bond as it is held at the start.

Months run from the valuation date. A payment falls at the end of month `t >= 1`, and a balance is what is left after it, so
month 0 is the opening position. A bond that matures after the projection ends is still valued on all its payments.

Upstream  : `schema` (the bond's terms), `economics` (curves, spreads, defaults).
Downstream: `engine.holdings` (what is held at the start), `engine.purchases` (what is bought), `pools` (discounting), `rbc` (call
            prices).
Back-trace: `docs/formula-map.md` Steps A1-A4; `amw.audit.bonds` works the same out in Excel.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR

from .economics import EconomicScenario
from .schema import start_months


def annual_effective_to_monthly(annual: np.ndarray) -> np.ndarray:
    """Monthly rate equivalent to an annual effective rate: (1+r)^(1/12) - 1."""
    return (1.0 + np.asarray(annual, dtype=float)) ** (1.0 / MONTHS_PER_YEAR) - 1.0


# ---------------------------------------------------------------------------
# Scheduled cash flows
# ---------------------------------------------------------------------------

def first_coupon_months(bonds: pd.DataFrame) -> np.ndarray:
    """The month of each bond's next coupon: `months_to_next_coupon`, or when that is blank, counted back from the maturity in whole
    intervals. At 0 a coupon is paid on the valuation date itself: it is in the opening cash, and the next is a full interval later."""
    given = bonds["months_to_next_coupon"].to_numpy(dtype=float)
    interval = bonds["coupon_interval_months"].to_numpy(dtype=float)
    left = np.mod(bonds["maturity_months"].to_numpy(dtype=float), interval)
    return np.where(np.isnan(given), np.where(left > 0, left, interval), np.where(given > 0, given, interval))


def coupon_dates(bonds: pd.DataFrame, n_months: int) -> np.ndarray:
    """True in the months each bond pays interest (bonds x months): every interval from the next coupon on, and at maturity."""
    first, interval = first_coupon_months(bonds)[:, None], bonds["coupon_interval_months"].to_numpy(dtype=float)[:, None]
    maturity = bonds["maturity_months"].to_numpy(dtype=float)[:, None]
    t = np.arange(n_months, dtype=float)[None, :]
    return (t == maturity) | ((t >= first) & (t < maturity) & (np.mod(t - first, interval) == 0))


def interest_earned(bonds: pd.DataFrame, balance: np.ndarray) -> np.ndarray:
    """The interest each bond owes at the end of each month (bonds x months): `coupon_rate` on the par outstanding, for the months since
    the coupon date before. The first coupon is for the months since the valuation date (or the purchase): the interest accrued before
    that is a separate asset."""
    t, start = np.arange(balance.shape[1], dtype=float)[None, :], start_months(bonds).astype(float)[:, None]
    latest = np.maximum.accumulate(np.where(coupon_dates(bonds, balance.shape[1]), t, start), axis=1)
    before = np.concatenate([bonds["par"].to_numpy(dtype=float)[:, None], balance[:, :-1]], axis=1)
    months = np.maximum(t - np.concatenate([start, latest[:, :-1]], axis=1), 0.0)
    return before * bonds["coupon_rate"].to_numpy(dtype=float)[:, None] * months / MONTHS_PER_YEAR


def bond_schedule(bonds: pd.DataFrame, n_months: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contractual coupons, principal and par outstanding, each (bonds x months).

    Interest is earned every month to maturity and paid on the coupon dates
    (`coupon_dates`, `interest_earned`), so a bond with 57 months left pays 57
    months of interest, whenever its coupons fall.

    The par outstanding after each month's payments follows the bond's
    `amortization`:

      - `bullet`: all principal at maturity;
      - `sinking_fund`: `sinking_fund_rate` of the opening par retired a year,
        in equal parts on each coupon date from `sinking_fund_start_months`
        (default: the first coupon date), and whatever is left at maturity;
      - `level`: level payments of principal and interest on every coupon
        date, paying the bond off at maturity (a mortgage-style amortizing bond).

    Principal is the fall in par outstanding, and all that remains is repaid
    at maturity. Nothing lands at month 0.
    """
    par = bonds["par"].to_numpy(dtype=float)[:, None]
    rate = bonds["coupon_rate"].to_numpy(dtype=float)[:, None]
    interval = bonds["coupon_interval_months"].to_numpy(dtype=float)[:, None]
    maturity = bonds["maturity_months"].to_numpy(dtype=float)[:, None]
    amortization = (
        bonds["amortization"].astype(str).to_numpy() if "amortization" in bonds.columns
        else np.full(len(bonds), "bullet")
    )

    t = np.arange(n_months, dtype=float)[None, :]
    on_schedule = coupon_dates(bonds, n_months)
    live = t < maturity

    # par outstanding after each month's payments, before maturity
    outstanding = np.broadcast_to(par, (len(bonds), n_months)).copy()

    sinking = amortization == "sinking_fund"
    if sinking.any():
        start = bonds["sinking_fund_start_months"].to_numpy(dtype=float)[sinking, None]
        first = np.where(on_schedule[sinking], t, np.inf).min(axis=1, keepdims=True)
        start = np.where(np.isnan(start), first, start)
        sf_rate = bonds["sinking_fund_rate"].to_numpy(dtype=float)[sinking, None]
        retire = on_schedule[sinking] & (t >= start) & live[sinking]
        per_date = sf_rate * par[sinking] * interval[sinking] / MONTHS_PER_YEAR
        retired = np.minimum(np.cumsum(np.where(retire, per_date, 0.0), axis=1), par[sinking])
        outstanding[sinking] = par[sinking] - retired

    level = amortization == "level"
    if level.any():
        i = rate[level] * interval[level] / MONTHS_PER_YEAR
        paid = np.cumsum(on_schedule[level], axis=1).astype(float)
        total = paid[:, -1:]  # every coupon date up to maturity
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = (1.0 + i) ** total
            factor = np.where(
                i > 0,
                (growth - (1.0 + i) ** paid) / (growth - 1.0),
                1.0 - paid / np.maximum(total, 1.0),
            )
        outstanding[level] = par[level] * np.clip(factor, 0.0, 1.0)

    balance = np.where(live, outstanding, 0.0)
    before = np.concatenate([par, balance[:, :-1]], axis=1)  # par outstanding going into each month
    principal = np.where(t >= 1, before - balance, 0.0)
    return np.where(on_schedule, interest_earned(bonds, balance), 0.0), principal, balance


# ---------------------------------------------------------------------------
# Purchase yield and book value (constant-yield amortized cost)
# ---------------------------------------------------------------------------

def solve_purchase_yield_monthly(
    cashflows: np.ndarray,
    book_value: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> np.ndarray:
    """The monthly yield at which PV(scheduled cash flows) equals book value.

    `cashflows` is (bonds x months) with flows at months >= 1; discounting is
    `(1+y)^-t`. Solved for every bond at once by Newton's method — the present
    value falls steadily as the yield rises, so the iteration is well behaved.
    """
    cf = np.asarray(cashflows, dtype=float)
    book = np.asarray(book_value, dtype=float)
    t = np.arange(cf.shape[1], dtype=float)[None, :]

    y = np.full(len(book), 0.004)  # ~4.9% annual starting point
    for _ in range(max_iter):
        v = (1.0 + y[:, None]) ** (-t)
        pv = np.sum(cf * v, axis=1)
        f = pv - book
        # d(PV)/dy = sum of -t * cf * (1+y)^-(t+1)
        fprime = np.sum(-t * cf * v, axis=1) / (1.0 + y)
        step = np.where(fprime != 0.0, f / fprime, 0.0)
        y = np.maximum(y - step, -0.9)
        if np.all(np.abs(f) <= tol * np.maximum(book, 1.0)):
            break
    return y


def book_value_path(cashflows: np.ndarray, yield_monthly: np.ndarray) -> np.ndarray:
    """Constant-yield book value at each month, (bonds x months).

    Built backward from zero after the final cash flow —
    `B[t-1] = (B[t] + cf[t]) / (1 + y)` — so a bond's book value is exactly
    zero from maturity on, and `B[0]` recreates the input book value whenever
    the yield came from `solve_purchase_yield_monthly`. Requires the **full**
    schedule (every bond's maturity inside the grid).
    """
    cf = np.asarray(cashflows, dtype=float)
    n = cf.shape[1]
    y = np.asarray(yield_monthly, dtype=float)
    book = np.zeros_like(cf)
    for t in range(n - 1, 0, -1):
        book[:, t - 1] = (book[:, t] + cf[:, t]) / (1.0 + y)
    return book


# ---------------------------------------------------------------------------
# Market value
# ---------------------------------------------------------------------------

def _spread_groups(ratings, spread_adjustment=None):
    """Rows that discount alike: `(rating, spread adjustment, row indices)`
    for each distinct pair."""
    rating_values = np.asarray(pd.Series(ratings).astype(str).to_numpy())
    adj = (np.zeros(len(rating_values)) if spread_adjustment is None
           else np.nan_to_num(np.asarray(spread_adjustment, dtype=float)))
    groups = []
    for rating in np.unique(rating_values):
        in_rating = rating_values == rating
        for extra in np.unique(adj[in_rating]):
            groups.append((rating, float(extra), np.flatnonzero(in_rating & (adj == extra))))
    return groups


def market_value_path(
    cashflows_full: np.ndarray,
    ratings: pd.Series,
    scenario: EconomicScenario,
    n_months: int,
    spread_adjustment: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Market value at each projected month, (bonds x months 0..n_months-1).

    `MV[t]` re-discounts every remaining scheduled cash flow (months > t, out
    to full maturity) at that month's spot curve plus the bond's rating spread
    (plus any per-row `spread_adjustment`):
    `DF = (1 + spot(t, s-t) + spread(t, rating) + adj)^-((s-t)/12)`. When the
    curve plus spread equals the purchase yield, this reproduces book value to
    the penny — the parity the tests pin down.

    This is the engine's slow step — it re-prices the whole remaining schedule
    at every month's curve — so bonds are grouped by rating (and adjustment)
    and each group's discounting is one matrix product per month.
    """
    cf = np.asarray(cashflows_full, dtype=float)
    n_full = cf.shape[1]
    mv = np.zeros((cf.shape[0], n_months))

    for rating, extra, idx in _spread_groups(ratings, spread_adjustment):
        block = cf[idx]
        for t in range(n_months):
            tenors = np.arange(1, n_full - t, dtype=float)
            if not len(tenors):
                continue
            r = scenario.spot(t, tenors) + scenario.spread(t, rating) + extra
            df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
            mv[idx, t] = block[:, t + 1 :] @ df
    return mv


def value_at_months(
    cashflows_full: np.ndarray,
    ratings: pd.Series,
    scenario: EconomicScenario,
    months: np.ndarray,
    spread_adjustment: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Each row's market value at its own month `months[i]`, on the same basis
    as `market_value_path` (flows after that month, discounted at that month's
    curve plus spread). Used to price a purchase at the month it is made."""
    cf = np.asarray(cashflows_full, dtype=float)
    n_full = cf.shape[1]
    when = np.asarray(months, dtype=int)
    value = np.zeros(len(cf))
    for rating, extra, idx in _spread_groups(ratings, spread_adjustment):
        for t in np.unique(when[idx]):
            rows = idx[when[idx] == t]
            tenors = np.arange(1, n_full - t, dtype=float)
            if not len(tenors):
                continue
            r = scenario.spot(int(t), tenors) + scenario.spread(int(t), rating) + extra
            df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
            value[rows] = cf[rows, t + 1:] @ df
    return value


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------

def call_price_grid(bonds: pd.DataFrame, n_months: int) -> np.ndarray:
    """Call price per $1 of par at each month, (bonds x months).

    `call_price` at the first call date, grading linearly down to par at
    `par_call_months` (level when that is blank), and par from then on.
    """
    price = bonds["call_price"].to_numpy(dtype=float)[:, None]
    first = bonds["first_call_months"].to_numpy(dtype=float)[:, None]
    par_call = bonds["par_call_months"].to_numpy(dtype=float)[:, None]
    t = np.arange(n_months, dtype=float)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.clip((t - first) / (par_call - first), 0.0, 1.0)
    graded = price + (1.0 - price) * share
    return np.where(np.isnan(par_call), price, np.where(t >= par_call, 1.0, graded))


def call_months(
    bonds: pd.DataFrame,
    straight_value: np.ndarray,
    balance: np.ndarray,
    call_price: np.ndarray,
    call_threshold: float,
) -> np.ndarray:
    """Month each bond is called under the scenario, or -1 if it is not.

    A `fixed` callable is called on the first coupon date from
    `first_call_months` (and before maturity) on which the issuer gains by
    refinancing: the bond's value at the issuer's borrowing rate,
    `straight_value` (curve + rating spread, flows after that month), exceeds
    the call price on the par then outstanding by more than `call_threshold`.
    A `call_month` on the row overrides the test. `make_whole` bonds are
    never called by the test, since the make-whole price always covers the
    bond's value.
    """
    n = straight_value.shape[1]
    t = np.arange(n, dtype=float)[None, :]
    maturity = bonds["maturity_months"].to_numpy(dtype=float)[:, None]
    first = bonds["first_call_months"].to_numpy(dtype=float)[:, None]
    fixed = (bonds["call_type"].astype(str).to_numpy() == "fixed")[:, None]

    eligible = fixed & coupon_dates(bonds, n) & (t >= first) & (t < maturity) & (t >= 1)
    worth_calling = straight_value > call_price * balance * (1.0 + call_threshold)
    exercise = eligible & worth_calling
    called = np.where(exercise.any(axis=1), exercise.argmax(axis=1), -1)

    override = bonds["call_month"].to_numpy(dtype=float)
    use = ~np.isnan(override) & (override >= 1) & (override < maturity[:, 0])
    return np.where(use, np.round(override), called).astype(int)


def apply_calls(
    coupons: np.ndarray,
    principal: np.ndarray,
    balance: np.ndarray,
    called: np.ndarray,
    call_price: np.ndarray,
    interest: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cash flows once calls are applied: coupons and scheduled principal stop
    after the call month; at the call, the `interest` earned until then is paid
    (`interest_earned`), the par then outstanding comes back as `prepayment` and
    the call price above par as `premium`.

    Returns (coupons, principal, prepayment, premium, balance).
    """
    n = coupons.shape[1]
    t = np.arange(n)[None, :]
    c = called[:, None]
    is_called = c >= 0
    after = is_called & (t > c)
    at = is_called & (t == c)

    redeemed = np.where(at, balance, 0.0)
    price = np.take_along_axis(call_price, np.clip(c, 0, n - 1), axis=1)
    prepayment = redeemed
    premium = redeemed * (price - 1.0)
    coupons = np.where(at, interest, np.where(after, 0.0, coupons))
    principal = np.where(after, 0.0, principal)
    balance = np.where(is_called & (t >= c), 0.0, balance)
    return coupons, principal, prepayment, premium, balance


def price_to_worst_path(
    cashflows_full: np.ndarray,
    redemption_full: np.ndarray,
    ratings: pd.Series,
    scenario: EconomicScenario,
    n_months: int,
    spread_adjustment: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Market value of callable bonds at each projected month: the lower of the
    value held to maturity and the value if called on each remaining call date.

    `cashflows_full` holds the contractual (uncalled) flows and
    `redemption_full[b, d]` the call price times the par outstanding after
    month `d`'s scheduled payment on each eligible call date (+inf elsewhere).
    Value if called at `d` is the flows up to and including `d` plus that
    redemption, discounted at the month's curve plus the rating spread.
    """
    cf = np.asarray(cashflows_full, dtype=float)
    n_full = cf.shape[1]
    mv = np.zeros((cf.shape[0], n_months))

    for rating, extra, idx in _spread_groups(ratings, spread_adjustment):
        for t in range(n_months):
            tenors = np.arange(1, n_full - t, dtype=float)
            if not len(tenors):
                continue
            r = scenario.spot(t, tenors) + scenario.spread(t, rating) + extra
            df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
            cumulative = np.cumsum(cf[idx, t + 1:] * df, axis=1)
            to_call = (cumulative + redemption_full[idx, t + 1:] * df).min(axis=1)
            mv[idx, t] = np.minimum(cumulative[:, -1], to_call)
    return mv


def price_to_worst_at_months(
    cashflows_full: np.ndarray,
    redemption_full: np.ndarray,
    ratings: pd.Series,
    scenario: EconomicScenario,
    months: np.ndarray,
    spread_adjustment: Optional[np.ndarray] = None,
) -> np.ndarray:
    """`price_to_worst_path`, for each row at its own month `months[i]` only."""
    cf = np.asarray(cashflows_full, dtype=float)
    n_full = cf.shape[1]
    when = np.asarray(months, dtype=int)
    value = np.zeros(len(cf))
    for rating, extra, idx in _spread_groups(ratings, spread_adjustment):
        for t in np.unique(when[idx]):
            rows = idx[when[idx] == t]
            tenors = np.arange(1, n_full - t, dtype=float)
            if not len(tenors):
                continue
            r = scenario.spot(int(t), tenors) + scenario.spread(int(t), rating) + extra
            df = (1.0 + r) ** (-tenors / MONTHS_PER_YEAR)
            cumulative = np.cumsum(cf[rows, t + 1:] * df, axis=1)
            to_call = (cumulative + redemption_full[rows, t + 1:] * df).min(axis=1)
            value[rows] = np.minimum(cumulative[:, -1], to_call)
    return value


# ---------------------------------------------------------------------------
# Credit defaults
# ---------------------------------------------------------------------------

def default_survival_grid(
    ratings: pd.Series,
    scenario: EconomicScenario,
    n_months: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Fraction of each bond surviving default at each month, (bonds x months),
    plus the underlying per-rating survival paths (for purchase cohorts).

    Defaults work exactly like a liability decrement: the month's default rate
    (annual, from the scenario, converted to monthly) removes a slice of the
    surviving position at the start of the month, so `surv[t] =
    surv[t-1] * (1 - default_rate_monthly[t])` with `surv[0] = 1`. The rate in
    force during the month ending at `t` is the scenario's month `t-1` rate.
    """
    rating_values = ratings.astype(str).to_numpy()
    by_rating: Dict[str, np.ndarray] = {}
    for rating in np.unique(rating_values):
        q = np.empty(n_months)
        q[0] = 1.0
        for t in range(1, n_months):
            q[t] = q[t - 1] * (1.0 - scenario.monthly_default_rate(t - 1, rating))
        by_rating[rating] = q

    surv = np.vstack([by_rating[r] for r in rating_values]) if len(rating_values) else np.zeros((0, n_months))
    return surv, by_rating
