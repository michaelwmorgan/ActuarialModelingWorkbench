"""
amw.assets.pools
================
**Steps A1-A4 for mortgage and loan pools and the tranches cut from them: assets whose principal comes back month by month.**

Inputs : rows of class `mbs` (agency pass-throughs), `cmo` (agency CMO tranches), `cmbs`, `abs`, `clo` (other structured tranches) and
         `mortgage_loan` (commercial mortgages held directly); the scenario; the prepayment assumptions.
Calc   : the same three steps for every one of them, all assets at once, `(assets x months)`: the collateral, the tranche, and credit.
Outputs: coupons, principal, prepayments, write-downs and market value per $ of the position.

**1. The collateral**, per $1 of it at the valuation date. The scheduled balance `SB[s]` is a level-payment mortgage at the note rate
(`wac`) over `amortization_months`, with a balloon at `maturity_months`. Prepayment is a monthly decrement `SMM[s]` on what is left
after scheduled amortization::

    C[s]                   = SB[s] x prod over u <= s of (1 - SMM[u])
    scheduled principal[s] = C[s-1] x (1 - SB[s] / SB[s-1])
    prepayment[s]          = C[s-1] x SB[s] / SB[s-1] x SMM[s]

Where the SMM comes from:

  - `mbs`, `cmo`: the residential model of `prepayment`, at the scenario's mortgage rate each month, or the row's own `prepay_cpr` or
    `prepay_psa`;
  - `mortgage_loan`: none in lockout; sales of the property while yield maintenance applies, the borrower then paying a penalty that
    makes the lender whole at Treasury rates; after that a curve that rises as rates fall;
  - `cmbs`, `abs`, `clo`: a constant rate by class (or `prepay_cpr`). A CLO's collateral stays level for `reinvestment_months`.

**2. The tranche** is a slice of the collateral's balance, not a full deal waterfall:

  - `pass_through`: all of the collateral, pro rata. Every `mbs` and `mortgage_loan` is one;
  - `sequential` `[a, b]`: takes principal once a share `a` of the collateral is repaid, and is gone when `b` is. With `p = 1 - C`
    repaid its balance is `max(0, b - max(p, a))`, which is exact for a deal that pays interest in cash and principal in order;
  - `pac` and `support`: the PAC's schedule `S[s]` is its share less, month by month, the lesser of the collateral's principal at the
    two PSA speeds of its band. The support's balance is the running minimum of `max(0, C - S)`, and the PAC has the rest.

Interest is the tranche's coupon on its balance a month earlier. Principal is the fall in its balance, scheduled and prepaid in the
collateral's proportions.

**3. Credit.** Agency classes take the scenario's `AGENCY` default rate (normally zero) and loans that of their CM category. A
structured tranche with a `collateral_rating` loses principal through its subordination: collateral losses add up to a share
`CL[s]`, and the tranche loses `clip((CL - attachment) / (detachment - attachment), 0, 1)`. For a sequential slice `[a, b]` the two
points are `1 - b` and `1 - a` unless given: losses start at the bottom. A write-down is a default with nothing recovered.

**Market value.** An agency pool or tranche is projected forward again from its state each month, with that month's mortgage rate held
level, and discounted at the curve plus spread. So a month of low rates shows the faster prepayments it implies. A commercial loan is
valued on its contractual payments, and a structured tranche on the payments projected under the scenario.

**Bought during the projection.** A row may have an internal `_start_month`, the month it is bought. Its terms then count from that
month, and it lives through the scenario's rates from then on. `engine.purchases` uses this to project what is bought with the same
code as what is held.

Upstream  : `schema` (the terms), `prepayment`, `economics`, `bonds` (discounting).
Downstream: `engine.holdings` and `engine.purchases`.
Back-trace: `docs/methods.md` (pools and tranches); `docs/formula-map.md` Steps A1-A4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR

from .bonds import market_value_path, value_at_months
from .economics import EconomicScenario
from .prepayment import PrepaymentAssumptions, cpr_to_smm, exposure_increment, psa_cpr
from .schema import AGENCY_CLASSES, STRUCTURED_CLASSES, AssetClass, spread_adjustments, start_months

#: loan age assumed when `age_months` is blank: far past any seasoning ramp
_SEASONED_AGE = 360.0


@dataclass
class PoolProjection:
    """Projected flows of the pool rows, in dollars of the position held.

    Flow and balance grids are (rows x months 0..n_full-1). `market_value`
    covers the projected months only. `loss_survival` is the share of the
    position not yet written down by collateral losses; it is only meaningful
    where `loss_rows` is True. The other rows default by rating, in the engine.
    """

    interest: np.ndarray
    principal: np.ndarray
    prepayment: np.ndarray
    premium: np.ndarray
    balance: np.ndarray
    market_value: np.ndarray
    loss_survival: np.ndarray
    loss_rows: np.ndarray


# ---------------------------------------------------------------------------
# Scheduled amortization
# ---------------------------------------------------------------------------

def scheduled_balance_factor(
    note_rate: np.ndarray,
    amortization_months: np.ndarray,
    maturity_months: np.ndarray,
    level_months: np.ndarray,
    n_months: int,
    start_months: np.ndarray = None,
) -> np.ndarray:
    """Scheduled (no-prepayment) balance per $1 at each month, (rows x months).

    A level-payment mortgage at `note_rate` (annual, paid monthly) over
    `amortization_months`, with any balance left repaid at `maturity_months`
    (a balloon). The balance stays level for the first `level_months`
    (a CLO's reinvestment period) before amortization starts. An
    `amortization_months` of 0 means interest only. Every term counts
    from the row's `start_months` (0 when not given); the balance is 1 until then.
    """
    r = (np.asarray(note_rate, dtype=float) / MONTHS_PER_YEAR)[:, None]
    term = np.asarray(amortization_months, dtype=float)[:, None]
    level = np.asarray(level_months, dtype=float)[:, None]
    maturity = np.asarray(maturity_months, dtype=float)[:, None]
    start = np.zeros((len(r), 1)) if start_months is None else np.asarray(start_months, dtype=float)[:, None]
    s = np.arange(n_months, dtype=float)[None, :] - start

    k = np.maximum(s - level, 0.0)
    span = term - level
    interest_only = term <= 0
    span = np.where(interest_only | (span <= 0), np.inf, span)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        growth = (1.0 + r) ** (k - span)            # (1+r)^-(remaining payments)
        start = (1.0 + r) ** (-span)
        amortizing = np.where(r > 0, (1.0 - growth) / (1.0 - start), 1.0 - k / span)
    factor = np.where(np.isinf(span), 1.0, np.clip(amortizing, 0.0, 1.0))
    factor = np.where(k >= span, 0.0, factor)
    factor = np.where(s >= maturity, 0.0, factor)
    return np.where(s < 0, 1.0, factor)


def _collateral_path(sb: np.ndarray, smm: np.ndarray):
    """Collateral balance, scheduled principal and prepayment per $1 of
    collateral, from the scheduled factor and the SMM grid (column 0 unused)."""
    survival = np.cumprod(1.0 - smm, axis=1)
    balance = sb * survival
    prev_balance = np.concatenate([np.ones((len(sb), 1)), balance[:, :-1]], axis=1)
    prev_sb = np.concatenate([np.ones((len(sb), 1)), sb[:, :-1]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev_sb > 0, sb / prev_sb, 0.0)
    scheduled = prev_balance * (1.0 - ratio)
    prepaid = prev_balance * ratio * smm
    scheduled[:, 0] = 0.0
    prepaid[:, 0] = 0.0
    return balance, scheduled, prepaid


# ---------------------------------------------------------------------------
# Tranches
# ---------------------------------------------------------------------------

def _pac_schedule(rows: pd.DataFrame, sb: np.ndarray, age: np.ndarray, n_months: int) -> np.ndarray:
    """PAC scheduled balance per $1 of collateral: the PAC's share, less the
    cumulative lesser of the collateral principal at the two PSA band speeds."""
    s = np.arange(n_months, dtype=float)[None, :] - start_months(rows)[:, None]
    loan_age = age[:, None] + s
    principal = []
    for column in ("pac_low_psa", "pac_high_psa"):
        speed = rows[column].to_numpy(dtype=float)[:, None]
        smm = cpr_to_smm(psa_cpr(np.maximum(loan_age, 0.0), speed))
        smm[s <= 0] = 0.0
        bal, _, _ = _collateral_path(sb, smm)
        prev = np.concatenate([np.ones((len(sb), 1)), bal[:, :-1]], axis=1)
        principal.append(prev - bal)
    paid = np.cumsum(np.minimum(principal[0], principal[1]), axis=1)
    share = rows["pac_share"].to_numpy(dtype=float)[:, None]
    return np.maximum(share - paid, 0.0)


def tranche_balance(
    kind: np.ndarray,
    collateral: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    pac_schedule: np.ndarray,
    support_start: np.ndarray,
) -> np.ndarray:
    """A tranche's balance per $1 of collateral at the valuation date.

    `collateral` is the collateral balance on the same basis. `support_start`
    is the support balance going in (`1 - pac_share` at the valuation date,
    or the support balance reached when continuing a projection).
    """
    kind = np.asarray(kind)[:, None]
    a = np.asarray(start, dtype=float)[:, None]
    b = np.asarray(end, dtype=float)[:, None]
    sequential = np.maximum(0.0, b - np.maximum(1.0 - collateral, a))

    gap = np.maximum(collateral - np.nan_to_num(pac_schedule), 0.0)
    support = np.minimum(np.minimum.accumulate(gap, axis=1), np.asarray(support_start, dtype=float)[:, None])
    pac = collateral - support
    return np.select(
        [kind == "sequential", kind == "pac", kind == "support"],
        [sequential, pac, support],
        default=collateral,
    )


# ---------------------------------------------------------------------------
# Prepayment rates
# ---------------------------------------------------------------------------

def _mortgage_rate_path(scenario: EconomicScenario, assumptions: PrepaymentAssumptions, n_months: int) -> np.ndarray:
    tenor = np.array([float(assumptions.mortgage_rate_tenor_months)])
    spot = np.array([scenario.spot(t, tenor)[0] for t in range(n_months)])
    return spot + assumptions.mortgage_rate_spread


def _loan_rate_paths(
    scenario: EconomicScenario, assumptions: PrepaymentAssumptions, ratings: np.ndarray, n_months: int,
    spread_adjustment: np.ndarray = None,
) -> np.ndarray:
    """Commercial refinancing rate by row and month: spot + the row's rating
    spread (+ its spread adjustment)."""
    tenor = np.array([float(assumptions.mortgage_rate_tenor_months)])
    spot = np.array([scenario.spot(t, tenor)[0] for t in range(n_months)])
    spreads: Dict[str, np.ndarray] = {
        r: np.array([scenario.spread(t, r) for t in range(n_months)]) for r in np.unique(ratings)
    }
    if not len(ratings):
        return np.zeros((0, n_months))
    adj = np.zeros(len(ratings)) if spread_adjustment is None else np.asarray(spread_adjustment, dtype=float)
    return spot[None, :] + np.vstack([spreads[r] for r in ratings]) + adj[:, None]


def _row_values(rows: pd.DataFrame, column: str, default: float = np.nan) -> np.ndarray:
    return pd.to_numeric(rows[column], errors="coerce").fillna(default).to_numpy(dtype=float)


def _smm_grid(
    rows: pd.DataFrame,
    scenario: EconomicScenario,
    assumptions: PrepaymentAssumptions,
    n_months: int,
) -> Dict[str, np.ndarray]:
    """The scenario's SMM for each row and month, plus the state the market
    value projection continues from (incentive, in-the-money exposure)."""
    p = len(rows)
    cls = rows["asset_class"].astype(str).to_numpy()
    start = start_months(rows)
    s = np.arange(n_months, dtype=float)[None, :] - start[:, None]   # months since bought
    wac = _row_values(rows, "wac")
    age = _row_values(rows, "age_months", _SEASONED_AGE)
    cpr_override = _row_values(rows, "prepay_cpr")
    psa_override = _row_values(rows, "prepay_psa")
    cpr = np.zeros((p, n_months))

    # Agency: rate-driven unless overridden. The incentive in month s uses
    # month s-1's rates.
    mortgage = _mortgage_rate_path(scenario, assumptions, n_months)
    prior = np.concatenate([[mortgage[0]], mortgage[:-1]])
    incentive = wac[:, None] - prior[None, :]
    increments = exposure_increment(incentive)
    increments[s <= 0] = 0.0
    exposure_before = np.cumsum(increments, axis=1) - increments  # exposure going into each month
    agency = np.isin(cls, AGENCY_CLASSES)
    if agency.any():
        model = assumptions.agency_cpr(incentive, np.maximum(age[:, None] + s, 0.0), exposure_before)
        psa = psa_cpr(np.maximum(np.where(age >= _SEASONED_AGE, 30.0, age)[:, None] + s, 0.0), psa_override[:, None])
        rate_driven = np.where(~np.isnan(psa_override)[:, None], psa, model)
        agency_cpr = np.where(~np.isnan(cpr_override)[:, None], cpr_override[:, None], rate_driven)
        cpr[agency] = agency_cpr[agency]

    # Commercial mortgage loans: lockout, then yield maintenance, then open.
    loans = cls == AssetClass.MORTGAGE_LOAN.value
    if loans.any():
        ratings = rows["rating"].astype(str).to_numpy()[loans]
        loan_rates = _loan_rate_paths(scenario, assumptions, ratings, n_months, spread_adjustments(rows)[loans])
        loan_prior = np.concatenate([loan_rates[:, :1], loan_rates[:, :-1]], axis=1)
        open_cpr = assumptions.loan_open_cpr(wac[loans, None] - loan_prior)
        lockout = _row_values(rows, "lockout_months", 0.0)[loans, None]
        ym = _row_values(rows, "yield_maintenance_months", 0.0)[loans, None]
        s_l = s[loans]
        cpr_l = np.where(s_l <= ym, assumptions.loan_turnover_cpr, open_cpr)
        cpr_l = np.where(~np.isnan(cpr_override[loans])[:, None], cpr_override[loans, None], cpr_l)
        cpr[loans] = np.where(s_l <= lockout, 0.0, cpr_l)

    # Structured: constant CPR by class, none while a CLO reinvests.
    structured = np.isin(cls, STRUCTURED_CLASSES)
    if structured.any():
        default = np.array([assumptions.structured_class_cpr(c) for c in cls])
        constant = np.where(np.isnan(cpr_override), default, cpr_override)
        reinvest = _row_values(rows, "reinvestment_months", 0.0)
        cpr_s = np.where(s <= reinvest[:, None], 0.0, constant[:, None])
        cpr[structured] = cpr_s[structured]

    smm = cpr_to_smm(cpr)
    smm[s <= 0] = 0.0
    return {"smm": smm, "exposure_before": exposure_before, "mortgage_rate": mortgage, "age": age}


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project_pools(
    rows: pd.DataFrame,
    scenario: EconomicScenario,
    assumptions: PrepaymentAssumptions,
    n_full: int,
    n_months: int,
) -> PoolProjection:
    """Project every pool row under the scenario (see the module docstring).

    `n_full` months hold every row's full schedule; `n_months` is the
    projection horizon reported (market values are computed for these).
    """
    state = _pool_state(rows, scenario, assumptions, n_full, n_months)
    rows, flows = state["rows"], state["flows"]
    cls = rows["asset_class"].astype(str).to_numpy()
    p = len(rows)
    adj = spread_adjustments(rows)

    market_value = np.zeros((p, n_months))
    agency = np.isin(cls, AGENCY_CLASSES)
    structured = np.isin(cls, STRUCTURED_CLASSES)
    loans = cls == AssetClass.MORTGAGE_LOAN.value
    if structured.any():
        cf = flows["interest"] + flows["principal"] + flows["prepayment"] + flows["premium"]
        market_value[structured] = market_value_path(
            cf[structured], rows["rating"][structured], scenario, n_months, adj[structured]
        )
    if loans.any():
        market_value[loans] = _loan_market_value(
            rows[loans], state["sb"][loans], state["unit"][loans], state["par"][loans], scenario, n_months
        )
    if agency.any():
        market_value[agency] = _agency_market_value(
            rows[agency], state["sb"][agency], state["collateral"][agency], state["tranche"][agency],
            state["pac_schedule"][agency], state["rates"], agency, assumptions, scenario, n_months,
        )

    return PoolProjection(
        market_value=market_value, loss_survival=state["loss_survival"], loss_rows=state["loss_rows"], **flows
    )


def pool_value_at_start(
    rows: pd.DataFrame,
    scenario: EconomicScenario,
    assumptions: PrepaymentAssumptions,
    n_full: int,
) -> np.ndarray:
    """Each row's market value at the month it is bought (`_start_month`), on
    the same basis as `project_pools`. The engine solves a purchase's coupon so
    that this equals the price paid."""
    start = start_months(rows)
    state = _pool_state(rows, scenario, assumptions, n_full, 1)
    rows, flows = state["rows"], state["flows"]
    cls = rows["asset_class"].astype(str).to_numpy()
    adj = spread_adjustments(rows)
    value = np.zeros(len(rows))

    structured = np.isin(cls, STRUCTURED_CLASSES)
    if structured.any():
        cf = flows["interest"] + flows["principal"] + flows["prepayment"] + flows["premium"]
        value[structured] = value_at_months(
            cf[structured], rows["rating"][structured], scenario, start[structured], adj[structured]
        )
    loans = cls == AssetClass.MORTGAGE_LOAN.value
    if loans.any():
        # nothing has prepaid yet at the purchase, so this is the contractual value
        contractual = _loan_contractual(rows[loans], state["sb"][loans]) * state["par"][loans, None]
        value[loans] = value_at_months(contractual, rows["rating"][loans], scenario, start[loans], adj[loans])
    agency = np.isin(cls, AGENCY_CLASSES)
    if agency.any():
        value[agency] = _agency_market_value(
            rows[agency], state["sb"][agency], state["collateral"][agency], state["tranche"][agency],
            state["pac_schedule"][agency], state["rates"], agency, assumptions, scenario, 1,
            at_months=start[agency],
        )
    return value


def _pool_state(
    rows: pd.DataFrame,
    scenario: EconomicScenario,
    assumptions: PrepaymentAssumptions,
    n_full: int,
    n_months: int,
) -> Dict[str, object]:
    """Everything about the pool rows short of their market value: the
    collateral, the tranche slice, the flows and the credit write-downs."""
    p = len(rows)
    par = rows["par"].to_numpy(dtype=float)
    cls = rows["asset_class"].astype(str).to_numpy()
    coupon = rows["coupon_rate"].to_numpy(dtype=float)
    wac = _row_values(rows, "wac")
    wac = np.where(np.isnan(wac), coupon, wac)
    rows = rows.assign(wac=wac)
    maturity = np.round(rows["maturity_months"].to_numpy(dtype=float))
    amort = _row_values(rows, "amortization_months")
    amort = np.where(np.isnan(amort), maturity, amort)
    reinvest = np.where(cls == AssetClass.CLO.value, _row_values(rows, "reinvestment_months", 0.0), 0.0)
    start_month = start_months(rows)

    sb = scheduled_balance_factor(wac, amort, maturity, reinvest, n_full, start_month)
    rates = _smm_grid(rows, scenario, assumptions, n_full)
    smm = rates["smm"]
    collateral, sched_c, prepaid_c = _collateral_path(sb, smm)

    kind = rows["tranche_type"].astype(str).to_numpy()
    start = _row_values(rows, "tranche_start", 0.0)
    end = _row_values(rows, "tranche_end", 1.0)
    pac_rows = np.isin(kind, ("pac", "support"))
    pac_schedule = np.full((p, n_full), np.nan)
    if pac_rows.any():
        pac_schedule[pac_rows] = _pac_schedule(rows[pac_rows], sb[pac_rows], rates["age"][pac_rows], n_full)
    support_start = 1.0 - _row_values(rows, "pac_share", 0.0)
    tranche = tranche_balance(kind, collateral, start, end, pac_schedule, support_start)
    opening = tranche[:, 0]
    if (opening <= 0).any():
        raise ValueError(f"Tranches with no balance at the valuation date: {rows['asset_id'][opening <= 0].tolist()}")

    # Per $1 of the position held: interest on the tranche balance going in,
    # principal as the fall in balance, split as the collateral's was.
    # Nothing is paid until after the month the position is bought.
    not_yet = np.arange(n_full)[None, :] <= start_month[:, None]
    unit = tranche / opening[:, None]
    before = np.concatenate([np.ones((p, 1)), unit[:, :-1]], axis=1)
    interest = before * coupon[:, None] / MONTHS_PER_YEAR
    interest[not_yet] = 0.0
    paid = before - unit
    paid[not_yet] = 0.0
    collateral_paid = sched_c + prepaid_c
    with np.errstate(divide="ignore", invalid="ignore"):
        scheduled_share = np.where(collateral_paid > 0, sched_c / collateral_paid, 1.0)
    principal = paid * scheduled_share
    prepayment = paid - principal

    premium = np.zeros((p, n_full))
    loans = cls == AssetClass.MORTGAGE_LOAN.value
    if loans.any():
        premium[loans] = prepayment[loans] * _yield_maintenance(
            rows[loans], sb[loans], scenario, n_full
        )

    # Collateral losses through the tranche's subordination.
    collateral_rating = rows["collateral_rating"].astype(str).to_numpy()
    loss_rows = np.isin(cls, STRUCTURED_CLASSES) & (collateral_rating != "")
    loss_survival = np.ones((p, n_months))
    if loss_rows.any():
        loss_survival[loss_rows] = _loss_survival(
            rows[loss_rows], collateral[loss_rows], scenario, n_months
        )

    scale = par[:, None]
    flows = {
        "interest": interest * scale,
        "principal": principal * scale,
        "prepayment": prepayment * scale,
        "premium": premium * scale,
        "balance": unit * scale,
    }
    return {
        "rows": rows, "flows": flows, "sb": sb, "unit": unit, "par": par, "collateral": collateral,
        "tranche": tranche, "pac_schedule": pac_schedule, "rates": rates,
        "loss_survival": loss_survival, "loss_rows": loss_rows,
    }


def _yield_maintenance(rows: pd.DataFrame, sb: np.ndarray, scenario: EconomicScenario, n_full: int) -> np.ndarray:
    """Yield maintenance per $1 prepaid in each month of the penalty period:
    the value of the loan's remaining contractual payments at the Treasury
    curve, less par. A borrower prepaying a below-market loan pays nothing."""
    p = len(rows)
    factor = np.zeros((p, n_full))
    coupon = rows["wac"].to_numpy(dtype=float)
    start = start_months(rows)
    lockout = start + _row_values(rows, "lockout_months", 0.0)
    ym = start + _row_values(rows, "yield_maintenance_months", 0.0)
    last = int(min(np.max(ym, initial=0.0), n_full - 2))
    for s in range(1, last + 1):
        live = (s > lockout) & (s <= ym) & (sb[:, s] > 0)
        if not live.any():
            continue
        remaining = sb[live, s:] / sb[live, s:s + 1]            # per $1 left after month s
        interest = remaining[:, :-1] * coupon[live, None] / MONTHS_PER_YEAR
        principal = remaining[:, :-1] - remaining[:, 1:]
        tenors = np.arange(1, remaining.shape[1], dtype=float)
        df = (1.0 + scenario.spot(s, tenors)) ** (-tenors / MONTHS_PER_YEAR)
        value = np.sum((interest + principal) * df, axis=1)
        factor[live, s] = np.maximum(value - 1.0, 0.0)
    return factor


def _loss_survival(rows: pd.DataFrame, collateral: np.ndarray, scenario: EconomicScenario, n_months: int) -> np.ndarray:
    """Share of each tranche not yet written down, (rows x months)."""
    p = len(rows)
    ratings = rows["collateral_rating"].astype(str).to_numpy()
    loss_rate = np.zeros((p, n_months))
    for rating in np.unique(ratings):
        idx = ratings == rating
        severity = 1.0 - scenario.recovery_rate(rating)
        q = np.array([0.0] + [scenario.monthly_default_rate(t - 1, rating) for t in range(1, n_months)])
        loss_rate[idx] = q * severity
    loss_rate[np.arange(n_months)[None, :] <= start_months(rows)[:, None]] = 0.0
    going_in = np.concatenate([np.ones((p, 1)), collateral[:, : n_months - 1]], axis=1)
    cumulative_loss = np.cumsum(going_in * loss_rate, axis=1)

    attach = _row_values(rows, "attachment")
    detach = _row_values(rows, "detachment")
    start = _row_values(rows, "tranche_start", 0.0)
    end = _row_values(rows, "tranche_end", 1.0)
    attach = np.where(np.isnan(attach), 1.0 - end, attach)
    detach = np.where(np.isnan(detach), 1.0 - start, detach)
    written_down = np.clip((cumulative_loss - attach[:, None]) / (detach - attach)[:, None], 0.0, 1.0)
    return 1.0 - written_down


def _loan_market_value(
    rows: pd.DataFrame, sb: np.ndarray, unit: np.ndarray, par: np.ndarray,
    scenario: EconomicScenario, n_months: int,
) -> np.ndarray:
    """Loans valued on their contractual flows, scaled to the balance left."""
    contractual = _loan_contractual(rows, sb)
    value = market_value_path(
        contractual * par[:, None], rows["rating"], scenario, n_months, spread_adjustments(rows)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        prepaid_survival = np.where(sb[:, :n_months] > 0, unit[:, :n_months] / sb[:, :n_months], 0.0)
    return value * prepaid_survival


def _loan_contractual(rows: pd.DataFrame, sb: np.ndarray) -> np.ndarray:
    """A loan's contractual payments per $1, from its scheduled balance."""
    coupon = rows["wac"].to_numpy(dtype=float)
    before = np.concatenate([np.ones((len(rows), 1)), sb[:, :-1]], axis=1)
    contractual = before * coupon[:, None] / MONTHS_PER_YEAR + (before - sb)
    contractual[np.arange(sb.shape[1])[None, :] <= start_months(rows)[:, None]] = 0.0
    return contractual


def _agency_market_value(
    rows: pd.DataFrame,
    sb: np.ndarray,
    collateral: np.ndarray,
    tranche: np.ndarray,
    pac_schedule: np.ndarray,
    rates: Dict[str, np.ndarray],
    agency: np.ndarray,
    assumptions: PrepaymentAssumptions,
    scenario: EconomicScenario,
    n_months: int,
    at_months: np.ndarray = None,
) -> np.ndarray:
    """Market value of agency pools and tranches: each month, project forward
    from that month's state with the mortgage rate held flat, then discount
    at the curve plus the rating spread.

    With `at_months`, each row is valued only at its own month `at_months[i]`
    and a vector is returned (the purchase price check)."""
    p, n_full = sb.shape
    par = rows["par"].to_numpy(dtype=float)
    coupon = rows["coupon_rate"].to_numpy(dtype=float)
    wac = rows["wac"].to_numpy(dtype=float)
    age = rates["age"][agency]
    exposure = rates["exposure_before"][agency]
    cpr_override = _row_values(rows, "prepay_cpr")
    psa_override = _row_values(rows, "prepay_psa")
    kind = rows["tranche_type"].astype(str).to_numpy()
    start = _row_values(rows, "tranche_start", 0.0)
    end = _row_values(rows, "tranche_end", 1.0)
    ratings = rows["rating"].astype(str).to_numpy()
    adj = spread_adjustments(rows)
    bought = start_months(rows)
    opening = tranche[:, 0]
    mortgage = rates["mortgage_rate"]
    support = collateral - tranche  # only read for pac / support rows

    single = at_months is not None
    mv = np.zeros(p) if single else np.zeros((p, n_months))
    months = np.unique(np.asarray(at_months, dtype=int)) if single else range(n_months)
    for t in months:
        alive = (tranche[:, t] > 0) & (sb[:, t] > 0) & (bought <= t)
        if single:
            alive &= np.asarray(at_months) == t
        if not alive.any() or t >= n_full - 1:
            continue
        s = np.arange(t + 1, n_full, dtype=float)[None, :]
        incentive = wac[alive, None] - mortgage[t]
        exposure_fwd = exposure[alive, t + 1, None] + (s - t - 1) * exposure_increment(incentive)
        loan_age = age[alive, None] + s - bought[alive, None]
        model = assumptions.agency_cpr(incentive, loan_age, exposure_fwd)
        psa_age = np.where(age[alive] >= _SEASONED_AGE, 30.0, age[alive])[:, None] + s - bought[alive, None]
        psa = psa_cpr(psa_age, psa_override[alive, None])
        cpr = np.where(~np.isnan(psa_override[alive])[:, None], psa, model)
        cpr = np.where(~np.isnan(cpr_override[alive])[:, None], cpr_override[alive, None], cpr)
        smm = cpr_to_smm(cpr)

        ratio = sb[alive, t + 1:] / sb[alive, t:t + 1]
        coll = collateral[alive, t:t + 1] * ratio * np.cumprod(1.0 - smm, axis=1)
        k = kind[alive]
        pac_rows = np.isin(k, ("pac", "support"))
        support_now = np.where(pac_rows, support[alive, t], 0.0)
        schedule = pac_schedule[alive, t + 1:]
        # continuing from month t: the support balance can only fall from where it stands
        path = tranche_balance(k, coll, start[alive], end[alive], schedule, support_now)

        before = np.concatenate([tranche[alive, t:t + 1], path[:, :-1]], axis=1)
        cash = before * coupon[alive, None] / MONTHS_PER_YEAR + (before - path)
        tenors = s - t
        spot = scenario.spot(t, tenors[0])
        spread = np.array([scenario.spread(t, r) for r in ratings[alive]]) + adj[alive]
        df = (1.0 + spot[None, :] + spread[:, None]) ** (-tenors / MONTHS_PER_YEAR)
        value = np.sum(cash * df, axis=1) / opening[alive] * par[alive]
        if single:
            mv[alive] = value
        else:
            mv[alive, t] = value
    return mv


__all__ = [
    "PoolProjection",
    "pool_value_at_start",
    "project_pools",
    "scheduled_balance_factor",
    "tranche_balance",
]
