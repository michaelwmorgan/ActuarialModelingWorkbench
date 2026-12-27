"""
amw.projection.explain
======================
**One long-term care or critical illness policy, month by month, with the working shown.**

Inputs : one model point, a `Basis` and the months to show.
Calc   : takes the engine's own result for the policy and lays beside it what went into it:
         ages and policy years, each month's rates, new claims and recoveries, and the
         present values behind the reserve. Several figures are then worked out again another
         way and compared: the active lives from recoveries added up claim by claim, premium
         and net cash flow from their parts, and the claim reserve from a table of every
         month's claims by duration.
Outputs: `explain_projection` gives one table; `explain_projection_report` splits it into
         tables for a reader who does not need all of it, and can write them to Excel.

Upstream  : `amw.projection.engine` (the steps), `reserves`.
Downstream: for an actuary to read. To rework a block in live Excel formulas instead, use
            `amw.audit`.
Back-trace: `docs/formula-map.md` Steps 0-8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

from amw.core import (
    AssumptionType,
    Basis,
    CashFlow,
    MONTHS_PER_YEAR,
    Occupancy,
    ReserveItem,
    ValuationMethod,
    coerce_model_points,
    duration_grid,
)

from .claim_curves import ClaimCurves
from .engine import Product, ProjectionEngine
from .engine.active import _active_at_start, _build_decrement_arrays
from .engine.base import _BenefitDesign, _DecrementArrays
from .engine.morbidity_streams import MorbidityStreams, _months_to_run_off, _morbidity_streams
from .engine.recovery import _FIRST, _REDUCED, _recovery_horizon, _recovery_routes
from .engine.reserving import _reserve_valuation_inputs
from .reserves import ReserveInputs, _discount_factors, _monthly_forward_rates, compute_reserves, get_reserve_method

ModelPointInput = Union[pd.DataFrame, pd.Series, dict, str, Path]

#: A check passes when its largest difference is no more than this.
_TOLERANCE = 1e-5

#: What each check compares, for the report.
_CHECKS = [
    ("Active lives", "active_lives_check",
     "Next month's active lives are this month's less deaths, lapses and new claims, plus the lives recovering from every earlier claim; none are "
     "left once the policy reaches its maturity age."),
    ("Premium", "premium_check", "Premium is active lives times the annual premium times the share of it due in the month."),
    ("Net cash flow", "net_cash_flow_check", "Net cash flow is premium less benefits and expenses."),
    ("Active-life reserve", "active_life_reserve_check",
     "The active-life reserve is the reserve per active life on the reserve basis times the run's active lives."),
    ("Claim reserve", "disabled_life_reserve_check",
     "The claim reserve is each open claim times the present value of its remaining payments, from a table of every month's claims by duration."),
    ("Total reserve", "total_reserve_check", "The total reserve is the active-life reserve plus the claim reserve."),
    ("Reserve increase", "reserve_increase_check", "The reserve increase is next month's reserve less this month's."),
    ("Investment income", "investment_income_check", "Investment income is the reserve times the month's valuation interest rate."),
]


def _single_model_point(model_point: ModelPointInput) -> pd.DataFrame:
    if isinstance(model_point, pd.DataFrame):
        model_points = coerce_model_points(model_point)
    elif isinstance(model_point, pd.Series):
        model_points = coerce_model_points(pd.DataFrame([model_point.to_dict()]))
    elif isinstance(model_point, dict):
        model_points = coerce_model_points(pd.DataFrame([model_point]))
    else:
        model_points = ProjectionEngine._load(model_point)
    if len(model_points) != 1:
        raise ValueError(f"explain_projection() expects exactly one model point, got {len(model_points)}.")
    return model_points.reset_index(drop=True)


def explain_projection(
    model_point: ModelPointInput,
    basis: Basis,
    horizon_months: int = 120,
    product: Optional[Product] = None,
) -> pd.DataFrame:
    """A month-by-month trace of one model point.

    The table starts with the engine's own output columns, then adds each month's timing
    (`attained_age`, `policy_year`), monthly and annual decrement rates, new claims, lives
    recovering, what the reserve is made of, statutory profit before tax, and the `*_check`
    columns: the engine's figure less the same figure worked out another way, zero but for
    rounding. Use it when one cell of a result looks surprising.
    """
    points = _single_model_point(model_point)
    product = product or ProjectionEngine._resolve_product(points)
    if product.policy_terms is not None or product.payout_terms is not None:
        raise ValueError(f"explain_projection() traces the long-term care and critical illness steps, and {product.name!r} runs "
                         "others: project the policy on its own and follow docs/formula-map.md, or use the workbooks of amw.audit.")
    trace = ProjectionEngine(horizon_months=horizon_months).project(points, basis, product=product).frame
    trace = trace.sort_values("month").reset_index(drop=True)
    n, reserve_basis = len(trace), basis.reserve_basis or basis
    months = _months_to_run_off(points, [basis, reserve_basis], n)
    grid = duration_grid(points, months)
    run = _morbidity_streams(points, basis, product, grid, months)
    decrements = _build_decrement_arrays(points, basis, product, months, grid)

    for position, name in enumerate(("policy_duration_months", "policy_year", "attained_age"), start=3):
        trace.insert(position, name, np.broadcast_to(grid[name], (1, months))[0, :n])
    for assumption, monthly in ((AssumptionType.MORTALITY, decrements.mortality), (AssumptionType.LAPSE, decrements.lapse),
                                (AssumptionType.INCIDENCE, decrements.incidence)):
        if assumption in product.active_decrements():
            trace[f"{assumption.value}_monthly_rate"] = monthly[0, :n]
            trace[f"{assumption.value}_annual_rate"] = 1.0 - (1.0 - monthly[0, :n]) ** MONTHS_PER_YEAR

    walked = _walk_claim_by_claim(points, basis, product, run.design, decrements, months)
    trace["new_claims"], trace["recovered_lives"] = walked["new_claims"][:n], walked["recovered"][:n]
    trace["recovered_active"] = walked["recovered_active"][:n]
    trace["active_lives_check"] = trace[Occupancy.ACTIVE.value] - walked["active"][:n]
    trace["premium_check"] = trace[CashFlow.PREMIUM.value] - (
        trace[Occupancy.ACTIVE.value] * float(points["annual_premium"].iloc[0]) * run.cashflows.premium_due[0, :n])
    trace["net_cash_flow_check"] = trace[CashFlow.NET_CASH_FLOW.value] - (
        trace[CashFlow.PREMIUM.value] - trace[CashFlow.BENEFIT.value] - trace[CashFlow.COMMISSION.value]
        - trace[CashFlow.MAINT_EXPENSE.value] - trace[CashFlow.CLAIM_EXPENSE.value])

    methods = ProjectionEngine._resolve_methods(points, reserve_basis)
    if get_reserve_method(methods[0]).holds_reserve:
        _add_reserve_working(trace, points, basis, product, grid, months, methods, run)
    return trace


def _add_reserve_working(trace: pd.DataFrame, points: pd.DataFrame, basis: Basis, product: Product, grid: Dict[str, np.ndarray],
                         months: int, methods: Sequence[ValuationMethod], run: MorbidityStreams) -> None:
    """What the reserve is made of, its checks and the month's statutory profit before tax."""
    n, reserve_basis = len(trace), basis.reserve_basis or basis
    inputs = _reserve_valuation_inputs(points, basis, product, grid, months, methods, run)
    held = compute_reserves(inputs, methods)
    premium = get_reserve_method(methods[0]).premium_stream(inputs, held.active_life_outgo_pv)[0]
    unit = inputs.unit_annuity[0]
    trace["reserve_basis"], trace["valuation_method"] = reserve_basis.name, ValuationMethod(methods[0]).value
    trace["valuation_active_lives"] = inputs.active[0, :n]
    trace["pv_future_claims"] = held.active_life_outgo_pv[0, :n]
    trace["pv_future_valuation_premium"] = held.valuation_premium_pv[0, :n]
    trace["valuation_premium_annual"] = np.divide(premium, unit, out=np.full(months, np.nan), where=unit > 0.0)[:n]
    trace["reserve_per_active_life"] = held.alr_per_active[0, :n]

    total = trace[ReserveItem.TOTAL.value]
    has_active = inputs.active[0, :n] > 0.0
    trace["active_life_reserve_check"] = np.where(
        has_active, trace[ReserveItem.ALR.value] - held.alr_per_active[0, :n] * trace[Occupancy.ACTIVE.value], 0.0)
    trace["disabled_life_reserve_check"] = trace[ReserveItem.DLR.value] - _claim_reserve_by_table(inputs)[:n]
    trace["total_reserve_check"] = total - trace[ReserveItem.ALR.value] - trace[ReserveItem.DLR.value]
    trace["reserve_increase_check"] = trace[CashFlow.RESERVE_INCREASE.value] - total.shift(-1) + total       # not known in the last month shown
    trace["investment_income_check"] = trace[CashFlow.INVESTMENT_INCOME.value] - total * _monthly_forward_rates(reserve_basis.discount, n)
    trace["statutory_profit_before_tax"] = (trace[CashFlow.NET_CASH_FLOW.value] + trace[CashFlow.INVESTMENT_INCOME.value]
                                            - trace[CashFlow.RESERVE_INCREASE.value])


def _claim_reserve_by_table(inputs: ReserveInputs) -> np.ndarray:
    """One policy's claim reserve at each month from a table with a row for each month's new
    claims and a column for each claim duration: claims open times the value of each."""
    N = inputs.shape[1]
    if not inputs.continuance_benefit:
        return np.zeros(N)
    lives = inputs.held if inputs.held is not None else inputs
    claims = inputs.held.new_claims if inputs.held is not None else inputs.inc
    v = _discount_factors(inputs.discount, N)
    elimination, window_end = float(inputs.elimination[0]), float(inputs.elimination[0] + inputs.benefit_period[0])
    durations = np.arange(min(N, inputs.claim_curves.durations))
    month = np.arange(N)[:, None] + durations[None, :]                                      # month in which month s's claims reach duration d
    inside = month < N
    at = np.minimum(month, N - 1)

    def open_share(curves: ClaimCurves) -> np.ndarray:
        return np.where(inside, curves.continuance[curves.cell[0]][curves.band[0], : len(durations)], 0.0)

    valued, own = open_share(inputs.claim_curves), open_share(lives.claim_curves)
    groups = [(claims[0], ((durations >= elimination) & (durations < window_end)).astype(float))]
    for adjustment in lives.window_adjustments:
        weights = np.zeros(max(len(durations), int(adjustment.durations.max()) + 1))
        weights[adjustment.durations] = adjustment.paying[0]
        groups.append((adjustment.new_claims[0], weights[: len(durations)]))
    reserve = np.zeros(N)
    for new_claims, pays in groups:
        payment = np.where(inside, valued * pays * inputs.benefit_monthly[0] * inputs.infl_factor[0][at] * v[at], 0.0)
        still_to_come = np.cumsum(payment[:, ::-1], axis=1)[:, ::-1]                       # per claim incurred, discounted to the valuation date
        value = np.divide(still_to_come, valued * v[at], out=np.zeros_like(payment), where=(valued > 0.0) & inside)
        held = new_claims[:, None] * own * value
        np.add.at(reserve, month[:, 1:][inside[:, 1:]], held[:, 1:][inside[:, 1:]])
    if inputs.open_claim_benefit is not None:
        paid = inputs.open_claim_benefit[0] * v
        lives_open = inputs.open_claim_lives[0]
        run_open = inputs.held.open_claims[0] if inputs.held is not None else lives_open
        per_life = np.divide(np.cumsum(paid[::-1])[::-1], lives_open * v, out=np.zeros(N), where=lives_open > 0.0)
        reserve = reserve + run_open * per_life
    return reserve


def _walk_claim_by_claim(points: pd.DataFrame, basis: Basis, product: Product, design: _BenefitDesign, decrements: _DecrementArrays,
                         n: int) -> Dict[str, np.ndarray]:
    """Active lives, new claims and lives recovering each month, worked out claim by claim.

    A claim incurred in month `s` in disabled-age band `b` recovers `density[b, t - s]` of a
    life during month `t`, and joins the group its recovery leads to (Step 4b): back to the
    lives who have never claimed when it recovers before benefits begin, otherwise to the
    lives who claim again under the benefit-pool terms (at the `RECLAIM` incidence multiple).
    So the lives recovering into each group during month `t` are::

        recovered[g][t] = sum over s <= t and groups h of  claims[h][s] * density[h -> g][band(s), t - s]

    added up here over the earlier claims, where the engine carries each month's future
    recoveries forward. Lives restored to the full benefit period after `R` claim-free
    months are `recovered[REDUCED][t - R]` times their survival over those `R` months. Claims
    open at the valuation date add their own recoveries (Step 3c).
    """
    q, w, i = decrements.mortality[0], decrements.lapse[0], decrements.incidence[0]
    mature = np.zeros(n) if decrements.maturity is None else decrements.maturity[0]
    f = float(basis.overlays.get(AssumptionType.RECLAIM, 1.0))
    routes = _recovery_routes(points, decrements, design, _recovery_horizon(design, n), f) if product.pays_while_on_claim else None
    groups = routes.groups if routes is not None else (_FIRST,)
    band = design.claim_curves.band[0, :n]
    keep_first = np.clip(1.0 - q - w - i, 0.0, 1.0)
    keep_again = np.clip(1.0 - q - w - f * i, 0.0, 1.0)
    lives = {g: 0.0 for g in groups}
    lives[_FIRST] = float(_active_at_start(points)[0])
    claims = {g: np.zeros(n) for g in groups}
    joined = {g: np.zeros(n) for g in groups}
    active, again = np.zeros(n), np.zeros(n)
    restore = routes is not None and routes.restore_rows.size > 0
    R = int(routes.restore_months[0]) if restore else 0
    for t in range(n):
        if mature[t]:
            lives = {g: 0.0 for g in groups}                  # every active life matures (Step 2)
        active[t] = sum(lives.values())
        again[t] = sum(lives[g] for g in groups if g != _FIRST)
        for g in groups:
            claims[g][t] = lives[g] * i[t] * (1.0 if g == _FIRST else f)
        if routes is not None and not mature[t]:              # claims end at the maturity age too, so nobody recovers (Step 3)
            for src, dst, density, m in routes.routes:
                s = np.arange(max(0, t - m + 1), t + 1)
                joined[dst][t] += float(np.sum(claims[src][s] * density[0, band[s], t - s]))
            for g, recoveries in routes.open_to.items():
                joined[g][t] += recoveries[0, t]
        for g in groups:
            lives[g] = lives[g] * (keep_first[t] if g == _FIRST else keep_again[t]) + joined[g][t]
        if restore and t >= R:
            moved = joined[_REDUCED][t - R] * float(np.prod(keep_again[t - R + 1:t + 1])) * (1.0 - mature[t])
            lives[_REDUCED] -= moved
            lives[int(routes.restore_to[0])] += moved
    return {"active": active, "new_claims": sum(claims.values()), "recovered": sum(joined.values()), "recovered_active": again}


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

_MONTHLY_VIEW = ["month", "attained_age", "policy_year", Occupancy.ACTIVE.value, "new_claims", "recovered_lives", Occupancy.CLAIM.value,
                 CashFlow.PREMIUM.value, CashFlow.BENEFIT.value, CashFlow.COMMISSION.value, CashFlow.MAINT_EXPENSE.value,
                 CashFlow.CLAIM_EXPENSE.value,
                 CashFlow.NET_CASH_FLOW.value, ReserveItem.ALR.value, ReserveItem.DLR.value, ReserveItem.TOTAL.value,
                 CashFlow.RESERVE_INCREASE.value, CashFlow.INVESTMENT_INCOME.value, "statutory_profit_before_tax"]
_RESERVE_VIEW = ["month", "reserve_basis", "valuation_method", "valuation_active_lives", "pv_future_claims", "pv_future_valuation_premium",
                 "valuation_premium_annual", "reserve_per_active_life", Occupancy.ACTIVE.value, ReserveItem.ALR.value, ReserveItem.DLR.value,
                 ReserveItem.TOTAL.value, "active_life_reserve_check", "disabled_life_reserve_check", "total_reserve_check"]


def _calculation_guide() -> pd.DataFrame:
    return pd.DataFrame([
        ("1. Rates", "Each month's rates are found by age, policy year and the policy's own attributes.",
         "monthly rate = 1 - (1 - annual rate)^(1/12), times any stress"),
        ("2. Active lives",
         "Active lives fall with deaths, lapses and new claims, and rise with recoveries; any left at the maturity age leave as maturities.",
         "next month = active x (1 - mortality - lapse - incidence) + lives recovering"),
        ("3. New claims", "The expected number of active lives who begin a claim.", "new claims = active x incidence"),
        ("4. Benefits", "Each month's new claims run off along the continuance curve; every claim ends at the maturity age.",
         "benefit = sum over earlier months of new claims x share still on claim x monthly benefit"),
        ("5. Premium", "Active lives pay premium when a modal premium falls due; it is waived on claim.",
         "premium = active x annual premium x share of the year's premium due"),
        ("6. Reserve", "What the reserve basis holds for each active life and each open claim, times how many of each the run has.",
         "total = active-life reserve + claim reserve"),
        ("7. Profit", "Cash flow plus interest on the reserve, less what is added to the reserve.",
         "statutory profit before tax = net cash flow + investment income - reserve increase"),
    ], columns=["step", "in_words", "formula"])


def _summary(points: pd.DataFrame, basis: Basis, trace: pd.DataFrame) -> pd.DataFrame:
    rows = [(label, points[name].iloc[0]) for label, name in (
        ("Model point", "model_point_id"), ("Product", "product"), ("Issue age", "issue_age"), ("Gender", "gender"), ("Policies", "count"))]
    rows += [("Basis", basis.name), ("Months shown", len(trace))]
    rows += [(f"Total {name.replace('_', ' ')}", float(trace[name].sum())) for name in
             (CashFlow.PREMIUM.value, CashFlow.BENEFIT.value, CashFlow.NET_CASH_FLOW.value, "statutory_profit_before_tax") if name in trace]
    if ReserveItem.TOTAL.value in trace:
        total = trace[ReserveItem.TOTAL.value]
        rows += [("Largest total reserve", float(total.max())), ("in month", int(trace.loc[total.idxmax(), "month"]))]
    return pd.DataFrame(rows, columns=["item", "value"])


def _check_table(trace: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, column, meaning in _CHECKS:
        if column in trace:
            largest = float(np.nan_to_num(np.abs(trace[column].to_numpy(dtype=float))).max())
            rows.append((label, largest, "pass" if largest <= _TOLERANCE else "review", meaning))
    return pd.DataFrame(rows, columns=["check", "max_absolute_difference", "status", "what_it_means"])


@dataclass
class ProjectionExplanation:
    """One policy's explanation, as tables: `summary`, `calculation_guide` (the steps in
    words), `monthly_view`, `reserve_view`, `checks` and the full `trace`."""

    summary: pd.DataFrame
    calculation_guide: pd.DataFrame
    monthly_view: pd.DataFrame
    reserve_view: pd.DataFrame
    checks: pd.DataFrame
    trace: pd.DataFrame

    def tables(self) -> Dict[str, pd.DataFrame]:
        return dict(vars(self))

    def to_excel(self, path: Union[str, Path]) -> Path:
        """Write the tables to a workbook, one sheet each."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path) as writer:
            for sheet, frame in self.tables().items():
                frame.to_excel(writer, sheet_name=sheet, index=False)
        return path


def explain_projection_report(
    model_point: ModelPointInput,
    basis: Basis,
    horizon_months: int = 120,
    product: Optional[Product] = None,
) -> ProjectionExplanation:
    """`explain_projection`, split into tables for review (`ProjectionExplanation`)."""
    points = _single_model_point(model_point)
    trace = explain_projection(points, basis, horizon_months, product)
    has_reserve = "reserve_per_active_life" in trace
    return ProjectionExplanation(
        summary=_summary(points, basis, trace),
        calculation_guide=_calculation_guide(),
        monthly_view=trace[[c for c in _MONTHLY_VIEW if c in trace]].copy(),
        reserve_view=trace[_RESERVE_VIEW].copy() if has_reserve else pd.DataFrame(),
        checks=_check_table(trace),
        trace=trace,
    )


__all__ = ["ProjectionExplanation", "explain_projection", "explain_projection_report"]
