"""
amw.runner.bscr_liability
=========================
**Steps B2-B5 — the liability side of the Bermuda capital requirement, policy by policy.**

Inputs : the block (`LiabilityBlock`: model points, best estimate basis, product, engine); the
         interest rates of an ALM run up to each date and the forward rates from there; the
         spreads that give today's SBA best estimate; the Bermuda Monetary Authority's factors.
Calc   : Step B2: each policy's best estimate at a date is its remaining cash flows (benefits
         and expenses less premiums) discounted on the risk-free curve plus one spread.
         Step B4: what mortality, longevity, morbidity and other insurance risk are charged on,
         at the date and each year after it until the block has run off.
         Step B5: the block projected again with lapses 40% higher, 40% lower and with a mass
         lapse, and its expenses 6% higher and growing 1 point faster.
Outputs: `PolicyFlows` and `PolicyValues`, and a table by year ahead that `amw.runner.bscr`
         adds up over blocks and puts through the formula.

Upstream  : `amw.projection` (the block projected again under each shock), `amw.assumptions.bscr` (factors and shocks).
Downstream: `bscr`, which adds the tables up over blocks and puts them through the formula.
Back-trace: `docs/formula-map.md` Steps B2-B5.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.assets import EconomicScenario, forward_curve_path
from amw.assumptions.bscr import BscrFactors, RateShocks
from amw.core import (
    MONTHS_PER_YEAR, AssumptionType, Basis, CashFlow, LapseStress, Occupancy, PolicyValue, ReserveItem, ValuationMethod, coerce_model_points,
    policies_in_force,
)
from amw.projection import Product, ProjectionEngine, youngest_annuitant_ages
from amw.runner.liability_scenarios import market_rates

#: A fixed deferred annuity is in lapse category A when it credits this much less than the
#: 10-year Treasury rate, or lower still.
UNDERPAID_BY, UNDERPAID_TENOR_MONTHS = 0.02, 120
#: The lapse category of every other contract.
LAPSE_CATEGORY = {"deferred_annuity": "B", "life": "B", "specified_disease": "B", "long_term_care": "D"}
#: The reserve item, by line of business, in the BMA's list for other insurance risk.
OTHER_INSURANCE = {"life": "life", "deferred_annuity": "deferred_annuity", "payout_annuity": "payout_annuity",
                   "specified_disease": "critical_illness"}
#: A disability benefit period up to this long has the lower premium factors.
SHORT_BENEFIT_MONTHS = 24


@dataclass(frozen=True)
class LiabilityBlock:
    """A block of business and how to project it: its model points, its **best estimate**
    basis with expenses (`PolicyExpense`), the product, and an engine that reaches run-off
    (by default one that projects to the last maturity). It holds the policies in force:
    lapsed and dead ones are left out."""

    model_points: pd.DataFrame
    basis: Basis
    product: Product
    engine: ProjectionEngine = field(default_factory=ProjectionEngine)

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_points", policies_in_force(coerce_model_points(self.model_points)))

    @property
    def rate_sensitive(self) -> bool:
        """Whether its cash flows move with interest rates: credited rates and lapses do, and
        so do the lump sums a pension plan's members may take."""
        terms = self.product.policy_terms
        if terms is not None and terms.rate_sensitive:
            return True
        lump_sums = self.model_points.get("lump_sum_share")
        return self.product.payout_terms is not None and lump_sums is not None and bool((lump_sums.fillna(0.0) > 0).any())

    @property
    def can_lapse(self) -> bool:
        return AssumptionType.LAPSE in self.product.active_decrements()

    def amounts(self, column: str) -> np.ndarray:
        """A column of its policies in dollars, 0 where it is blank or missing."""
        points = self.model_points
        return points[column].fillna(0.0).to_numpy(dtype=float) if column in points else np.zeros(len(points))


@dataclass(frozen=True)
class PolicyFlows:
    """One projection by policy and month, `(policies, months)`."""

    outgo: np.ndarray            # benefits and expenses less premiums
    lives: np.ndarray            # in force, a claim or a payout annuity counted once
    expense: np.ndarray          # (months,): the block's expenses, commissions apart
    premium: np.ndarray
    claim_reserve: np.ndarray    # held on claims in payment
    deferred: np.ndarray         # payout annuities: True until payments begin
    credited_rate: np.ndarray    # deferred annuities: a year, in each month


def _cash_flow_basis(basis: Basis, keep_reserves: bool) -> Basis:
    """`basis` without the statutory, tax and capital items a cash flow run has no use for,
    which halves its time."""
    out = replace(basis, tax_reserves=None, rbc_exposures=False)
    if keep_reserves:
        return out
    locked = basis.reserve_basis
    none = dict(valuation_method=ValuationMethod.NONE, claim_cost_reserve=False, vm20_from_issue_year=None, vm22_from_issue_year=None)
    return replace(out, valuation_method=ValuationMethod.NONE, reserve_basis=None if locked is None else replace(locked, **none))


def project_flows(block: LiabilityBlock, rates: Optional[EconomicScenario] = None, stress: Optional[LapseStress] = None,
                  floors: Optional[np.ndarray] = None) -> PolicyFlows:
    """The block's best estimate cash flows by policy, on `rates` when they move with interest
    rates, with a stress on lapses (`floors`: each policy's least mass lapse rate). The reserve
    on claims, which long-term care is charged on, is left out of a run with a stress."""
    reserves = block.product.rbc_class == "long_term_care" and stress is None
    points, basis = block.model_points, _cash_flow_basis(block.basis, keep_reserves=reserves)
    if not reserves:
        points = points.drop(columns="valuation_method", errors="ignore")
    if rates is not None:
        basis = replace(basis, market=market_rates(rates))
    if stress is not None:
        basis = replace(basis, lapse_stress=stress)
    if floors is not None:
        points = points.assign(mass_lapse_floor=floors)
    frame = block.engine.project(points, basis, product=block.product).frame
    count = len(points)
    months = len(frame) // max(count, 1)
    if not np.array_equal(frame["model_point_id"].to_numpy()[::months], points["model_point_id"].to_numpy()):
        raise ValueError("The projection's policies are not in the order of the model points.")

    def grid(column: str) -> np.ndarray:
        return frame[column].to_numpy(dtype=float).reshape(count, months) if column in frame else np.zeros((count, months))
    value, interest = grid(PolicyValue.ACCOUNT_VALUE.value), grid(PolicyValue.INTEREST_CREDITED.value)
    return PolicyFlows(
        outgo=-grid(CashFlow.NET_CASH_FLOW.value), lives=grid(Occupancy.ACTIVE.value) + grid(Occupancy.CLAIM.value),
        expense=(grid(CashFlow.MAINT_EXPENSE.value) + grid(CashFlow.CLAIM_EXPENSE.value)).sum(axis=0),
        premium=grid(CashFlow.PREMIUM.value), claim_reserve=grid(ReserveItem.DLR.value),
        deferred=grid(Occupancy.DEFERRED.value) > 0.0,
        credited_rate=np.where(value > 0, (1.0 + interest / np.where(value > 0, value, 1.0)) ** MONTHS_PER_YEAR - 1.0, 0.0))


# ---------------------------------------------------------------------------
# Step B2: discounting from a date in the run
# ---------------------------------------------------------------------------

def outlook(scenario: EconomicScenario, month: int, rows: int, shocks: Optional[np.ndarray] = None,
            terms: Optional[np.ndarray] = None) -> EconomicScenario:
    """The interest rates seen from `month` of an ALM scenario: what happened before it, then
    the forward rates of that month's curve, with `shocks` added to the curve at `terms`
    (months) first. `rows` months in all."""
    tenors, curve = scenario.tenor_months, scenario.spot_rates[min(month, len(scenario.spot_rates) - 1)]
    if shocks is not None:
        grid = np.union1d(tenors, terms[terms > tenors[0]])
        curve = np.interp(grid, tenors, curve) + np.interp(grid, terms, shocks)
        history = np.array([np.interp(grid, tenors, row) for row in scenario.spot_rates[:month]]).reshape(-1, len(grid))
        tenors = grid
    else:
        history = scenario.spot_rates[:month]
    if len(history) < month:                                       # a scenario holds its last curve
        history = np.vstack([history, np.repeat(history[-1:], month - len(history), axis=0)])
    ahead = forward_curve_path(tenors, curve, max(rows - month, 1))
    return replace(scenario, tenor_months=tenors, spot_rates=np.vstack([history, ahead]))


def discount_factors(scenario: EconomicScenario, month: int, count: int, spread: float = 0.0,
                     shocks: Optional[np.ndarray] = None, terms: Optional[np.ndarray] = None) -> np.ndarray:
    """What $1 paid `0, 1, ... count - 1` months after `month` is worth at `month`."""
    t = np.arange(count, dtype=float)
    rate = scenario.spot(month, t) + spread
    if shocks is not None:
        rate = rate + np.interp(t, terms, shocks)
    # FORMULA-MAP: Step B2 — discount factor for t months = (1 + risk-free spot rate for t + spread)^(-t/12).
    return (1.0 + rate) ** (-t / MONTHS_PER_YEAR)


def policy_values(flows: PolicyFlows, month: int, discount: np.ndarray) -> np.ndarray:
    """Each policy's best estimate at `month`, by year ahead: `(policies, years)`."""
    # FORMULA-MAP: Step B2 — a policy's value = sum of its later outgo x discount factor; k years on, over the factor for k years.
    worth = flows.outgo[:, month:] * discount
    later = np.cumsum(worth[:, ::-1], axis=1)[:, ::-1]
    return later[:, ::MONTHS_PER_YEAR] / discount[::MONTHS_PER_YEAR]


def shock_terms(shocks: RateShocks) -> np.ndarray:
    """The shocks' terms in months."""
    return shocks.term_years * MONTHS_PER_YEAR


# ---------------------------------------------------------------------------
# Step B4: insurance risk by year ahead
# ---------------------------------------------------------------------------

def _longevity(block: LiabilityBlock, flows: PolicyFlows, month: int, years: np.ndarray, values: np.ndarray,
               factors: BscrFactors) -> np.ndarray:
    """The longevity charge: pensions in payment by age now, those to come by the age they start."""
    at = month + years * MONTHS_PER_YEAR
    age = youngest_annuitant_ages(block.model_points, block.product.payout_terms)[:, None]
    for_life = ~np.isnan(age)
    age = np.nan_to_num(age)
    waiting = flows.deferred[:, at]
    start = np.argmin(flows.deferred, axis=1)[:, None]                                # the first month in payment
    in_payment = factors.band("longevity", (age + at) // MONTHS_PER_YEAR, "in_payment")
    to_come = factors.band("longevity", np.broadcast_to((age + start) // MONTHS_PER_YEAR, waiting.shape), "deferred")
    # FORMULA-MAP: Step B4 — longevity = best estimate x factor for the youngest life's age: now if in payment, else when it starts.
    return (np.maximum(values, 0.0) * for_life * np.where(waiting, to_come, in_payment)).sum(axis=0)


def _long_term_care(block: LiabilityBlock, flows: PolicyFlows, at: np.ndarray, premium_guarantee_years: float,
                    factors: BscrFactors) -> Dict[str, np.ndarray]:
    """The morbidity charge on claims in payment and on the coming year's premium, and the
    reserve on claims."""
    months = flows.premium.shape[1]
    paid = np.concatenate([np.zeros((len(flows.premium), 1)), np.cumsum(flows.premium, axis=1)], axis=1)
    premium = paid[:, np.minimum(at + MONTHS_PER_YEAR, months)] - paid[:, at]
    short = block.model_points["benefit_period_months"].to_numpy(dtype=float) <= SHORT_BENEFIT_MONTHS       # blank: for life
    # a guarantee of just the length a band starts at belongs to the band before it
    guarantee = np.nextafter(premium_guarantee_years, 0.0)
    rate = np.where(short, factors.band("disability_premium", guarantee, "benefits_to_2_years"),
                    factors.band("disability_premium", guarantee, "benefits_over_2_years"))
    claims = flows.claim_reserve[:, at].sum(axis=0)
    # FORMULA-MAP: Step B4 — long-term care = 7% of the reserve on claims + 12%, 20% or 30% of premium (9%, 15% or 22.5% for benefits up to 2 years).
    charge = factors.factor("disability_claims", "long_term_care") * claims + (rate[:, None] * premium).sum(axis=0)
    return {"morbidity": charge, "claims": claims}


def insurance_by_year(block: LiabilityBlock, flows: PolicyFlows, month: int, discount: np.ndarray, adjustable: bool,
                      premium_guarantee_years: float, factors: BscrFactors) -> pd.DataFrame:
    """What the block is charged on at `month` and each year after until it has run off
    (`ahead` 0, 1, ...), before any factor that depends on the company's size."""
    kind = block.product.rbc_class
    values = policy_values(flows, month, discount)
    years = np.arange(values.shape[1])
    at = month + years * MONTHS_PER_YEAR
    held, total = np.maximum(values, 0.0), np.maximum(values.sum(axis=0), 0.0)
    out = pd.DataFrame({"ahead": years, "best_estimate": values.sum(axis=0), "lives": flows.lives[:, at].sum(axis=0)})
    zero = np.zeros(len(years))
    risk = {"amount_at_risk": zero, "illness_at_risk": zero, "morbidity": zero, "longevity": zero}
    if kind != "long_term_care":
        other = factors.factor("other_insurance", OTHER_INSURANCE[kind]) * total
    if kind in ("life", "specified_disease"):
        column = "face_amount" if kind == "life" else "benefit_lump_sum"
        sum_insured = block.amounts(column)[:, None] * flows.lives[:, at]
        # FORMULA-MAP: Step B4 — net amount at risk = benefit x policies in force - best estimate, at least 0 a policy.
        risk["amount_at_risk" if kind == "life" else "illness_at_risk"] = np.maximum(sum_insured - held, 0.0).sum(axis=0)
    elif kind == "payout_annuity":
        risk["longevity"] = _longevity(block, flows, month, years, values, factors)
    elif kind == "long_term_care":
        care = _long_term_care(block, flows, at, premium_guarantee_years, factors)
        risk["morbidity"] = care["morbidity"]
        active = np.maximum(values.sum(axis=0) - care["claims"], 0.0)
        other = (factors.factor("other_insurance", "disability_active") * active
                 + factors.factor("other_insurance", "disability_claims") * care["claims"])
    for name in ("amount_at_risk", "illness_at_risk"):
        out[f"{name}_adjustable"], out[f"{name}_not_adjustable"] = risk[name] * adjustable, risk[name] * (not adjustable)
    out["morbidity"], out["longevity"] = risk["morbidity"], risk["longevity"]
    # FORMULA-MAP: Step B4 — other insurance risk = 2% of the best estimate of life and health contracts, 0.5% of annuities and claims.
    out["other"] = other
    out["expense"] = _expense_stress(block, flows, month, discount, factors)
    return out


# ---------------------------------------------------------------------------
# Step B5: expenses and lapses
# ---------------------------------------------------------------------------

def _expense_inflation(basis: Basis) -> float:
    return 0.0 if basis.policy_expense is None else basis.policy_expense.inflation


def _expense_stress(block: LiabilityBlock, flows: PolicyFlows, month: int, discount: np.ndarray, factors: BscrFactors) -> np.ndarray:
    """What expenses 6% higher and growing a point faster would add to the best estimate, if
    the stress began in each year ahead. All of the expense is taken to grow with inflation."""
    expense, months = flows.expense[month:], np.arange(len(flows.expense) - month)
    inflation = _expense_inflation(block.basis)
    faster = (1.0 + inflation + factors.factor("expense", "inflation")) / (1.0 + inflation)
    worth = expense * discount
    out = []
    for start in months[::MONTHS_PER_YEAR]:
        growth = faster ** ((months[start:] - start) // MONTHS_PER_YEAR)
        # FORMULA-MAP: Step B5 — expense stress = sum of expense x (1.06 x ((1 + inflation + 1%) / (1 + inflation))^years - 1) x discount factor.
        out.append(np.sum(worth[start:] * ((1.0 + factors.factor("expense", "increase")) * growth - 1.0)) / discount[start])
    return np.array(out)


def lapse_stresses(month: int, factors: BscrFactors) -> Dict[str, LapseStress]:
    """The BMA's three stresses on lapses, starting in `month`."""
    return {"up": LapseStress(1.0 + factors.factor("lapse", "up"), from_month=month),
            "down": LapseStress(1.0 + factors.factor("lapse", "down"), from_month=month),
            "mass": LapseStress(mass_multiple=factors.factor("mass_lapse_multiple"), from_month=month)}


def mass_lapse_floors(block: LiabilityBlock, flows: PolicyFlows, month: int, treasury: float, retail: bool,
                      factors: BscrFactors) -> np.ndarray:
    """The least share of each policy that a mass lapse takes in a year, by its category."""
    count, kind = len(block.model_points), block.product.rbc_class
    category = np.full(count, LAPSE_CATEGORY[kind], dtype=object)
    if kind == "deferred_annuity":
        # FORMULA-MAP: Step B5 — category A (floor 20%) when the credited rate is under the 10-year Treasury - 2%, else B (15%).
        category[flows.credited_rate[:, month] < treasury - UNDERPAID_BY] = "A"
    floors = np.zeros(count)
    for name in set(category):
        floors[category == name] = factors.factor("mass_lapse_floor", f"{name}.{'R' if retail else 'NR'}")
    given = block.model_points.get("mass_lapse_floor")
    return floors if given is None else given.fillna(pd.Series(floors, index=given.index)).to_numpy(dtype=float)


def lapse_losses(base: np.ndarray, stressed: Dict[str, np.ndarray]) -> Dict[str, float]:
    """What each stress adds to the best estimate, from every policy's value without and with it."""
    change = {name: values - base for name, values in stressed.items()}
    # FORMULA-MAP: Step B5 — a stress's loss = sum over policies of max(stressed - base value, 0); a mass lapse's also with the gains netted.
    return {"lapse_up": float(np.maximum(change["up"], 0.0).sum()), "lapse_down": float(np.maximum(change["down"], 0.0).sum()),
            "mass_lapse": float(np.maximum(change["mass"], 0.0).sum()), "mass_lapse_netted": float(change["mass"].sum())}


__all__ = ["LiabilityBlock", "PolicyFlows", "discount_factors", "insurance_by_year", "lapse_losses", "lapse_stresses",
           "mass_lapse_floors", "outlook", "policy_values", "project_flows", "shock_terms"]
