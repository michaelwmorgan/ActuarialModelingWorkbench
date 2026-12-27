"""
amw.runner.bscr
===============
**Steps B2-B8 — the Bermuda solvency capital requirement of a long-term block and its assets.**

Inputs : a finished ALM run (`AlmResult`, Steps S1-S3 and T1-T8); the block's SBA best estimate
         liability (Step S6); the block itself (`LiabilityBlock`), to project it again; the
         Bermuda Monetary Authority's factors and shocks (`amw.assumptions.bscr`).
Calc   : Step B1: each asset is charged on its market value (`amw.assets.bscr`).
         Step B2: two spreads over today's risk-free curve are solved for: one gives the best
         estimate, the other what the base scenario alone needs. They are held for later dates.
         Step B3: interest rate risk is what assets lose, less what the best estimate falls, when
         the curve takes the BMA's shock up or down. The old formula has a factor instead.
         Steps B4 and B5: insurance, lapse and expense risk (`amw.runner.bscr_liability`).
         Step B6: the charges are combined with the BMA's correlations, and operational risk is
         added. Until 2028 the result is a weighted average of the old and the new formula.
         Step B7: the risk margin is 6% a year of the capital that insurance and operational
         risk will need until the block has run off.
         Step B8: capital is the market value of the assets less the best estimate, the risk
         margin and tax. The charge is relieved of the tax its loss would save, and

             BSCR ratio = capital / enhanced capital requirement (the larger of the BSCR and
                          the minimum margin of solvency)

Outputs: `BscrResult`, one row per scenario and date.

**The first date is exact, later ones are an estimate.** At the valuation date the best
estimate is the SBA's own. At a later year-end it is the block's cash flows from there on at
today's spreads, so the SBA is not solved again. Everything else (assets, shocks, lapses,
expenses) is worked out in full at each date.

**What is left out**, because the model holds none of it: equity, currency and credit
(reinsurance) risk, variable annuities, stop loss and riders, the transitional measure on
technical provisions, capital add-ons, and the limits on tiers of capital (all of it is taken
as Tier 1). Nothing here feeds back into the ALM run.

Upstream  : `alm` (the run), `sba` (the best estimate, Step S6), `bscr_liability` (Steps B2-B5), `liability_spread` (the spread over the
            curve), `amw.assets.bscr` (Step B1), `amw.assumptions.bscr` (factors and shocks).
Downstream: `company` (Step C3), `distributable` (Step D2), `statements`, `diversification`, `amw.audit.bermuda_capital`.
Back-trace: `docs/formula-map.md` Steps B1-B8.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from amw.assets import AssetProjectionEngine, AssetShock, EconomicScenario, default_strategy, opening_market_values
from amw.assets.bscr import BscrAssets, bscr_assets
from amw.assets.ratings import check_ratings
from amw.assumptions.bscr import FULLY_PHASED_IN, BscrFactors, PhaseIn, bscr_factors, interest_rate_shocks, phase_in
from amw.core import MONTHS_PER_YEAR, LapseStress, ReserveItem, Workers
from amw.core.limits import AMOUNT, AT_LEAST_ONE, TAX_RATE, Number, check_limits
from amw.runner.alm import AlmResult, operating_cash_flow
from amw.runner.bscr_liability import (
    UNDERPAID_TENOR_MONTHS,
    LiabilityBlock,
    PolicyFlows,
    discount_factors,
    insurance_by_year,
    lapse_losses,
    lapse_stresses,
    mass_lapse_floors,
    outlook,
    project_flows,
    shock_terms,
)
from amw.runner.income_tax import DateLike, first_projected_month
from amw.runner.liability_spread import solve_liability_spread
from amw.runner.rbc import year_end_months
from amw.runner.sba import SbaBelResult

#: How many counterparties the concentration charge falls on.
LARGEST_COUNTERPARTIES = 10
#: The shift the durations of the old interest rate charge are measured with.
DURATION_SHIFT = 0.0025
#: The most the old formula takes of the operational risk charge.
OLD_OPERATIONAL_CAP = 0.10
#: The liability cash flows of the ALM run and of the best estimate must agree with the block's
#: own: the differences may add up to this share of them. They are not always the same to the
#: cent: part of a payout annuity's expense goes by what is still to be paid, so it looks past
#: the date, where interest rates differ (0.002% on the sample block after ten years).
AGREES_WITHIN = 1e-4
MARKET_RISKS = ("fixed_income", "interest", "concentration")
INSURANCE_RISKS = ("mortality", "morbidity", "longevity", "other")
STRESSED_RISKS = ("mortality", "morbidity", "longevity", "lapse", "expense")
KEYS = ["scenario", "year", "month"]


@dataclass(frozen=True)
class BscrRules:
    """The choices in the Bermuda capital calculation.

    Parameters
    ----------
    year
        The year-end whose factors apply, for the whole projection. `None`: the valuation's.
        The phase-in weights go by each date's own year.
    fully_phased_in
        True: the new formula alone, with its lapse and expense charges in full, at every date.
    issuers
        How many issuers the bonds and loans come from, all of one size: the ten largest
        counterparties are then 10 out of that many. `None`: each `issuer` in the inventory is
        one, and so is each holding without one.
    cash_rating
        The credit rating of the bank that holds the cash.
    operational_risk
        The operational risk charge as a share of the rest, from the company's own assessment
        of its risk management: 1% to 20%. The old formula takes at most 10%.
    alm_credit
        What good asset and liability management takes off the old interest rate charge: up to
        50%.
    adjustable_premiums
        True when premiums or charges can be changed enough to matter, which halves the
        mortality and critical illness factors.
    premium_guarantee_years
        Long-term care: how long premiums are guaranteed for (up to 1, up to 5, or more).
    retail
        False for business sold to institutions, which has higher mass lapse floors.
    tax_rate
        The rate for deferred tax and for what the charge saves in tax. `None`: the ALM
        run's, so none when it pays no tax.
    deferred_tax_asset_supported
        True when future profits support a net deferred tax asset, which then counts as
        capital. False: only a net liability is held.
    minimum_margin
        The minimum margin of solvency. `None`: the BMA's dollar floor for a company of the
        block's size.
    """

    year: Optional[int] = None
    fully_phased_in: bool = False
    issuers: Optional[int] = None
    cash_rating: str = "A"
    operational_risk: float = 0.05
    alm_credit: float = 0.0
    adjustable_premiums: bool = False
    premium_guarantee_years: float = 1.0
    retail: bool = True
    tax_rate: Optional[float] = None
    deferred_tax_asset_supported: bool = False
    minimum_margin: Optional[float] = None

    def __post_init__(self) -> None:
        check_limits(self, {"issuers": AT_LEAST_ONE, "tax_rate": TAX_RATE, "minimum_margin": AMOUNT,
                            "operational_risk": Number(0.01, 0.20, "a share between 0.01 and 0.20, such as 0.05 for 5%"),
                            "alm_credit": Number(0.0, 0.5, "a share between 0 and 0.5, such as 0.1 for 10%"),
                            "premium_guarantee_years": Number(0.01, 130.0, "a number of years above 0")})
        check_ratings("cash_rating", (self.cash_rating,))

    def factors(self, valuation_date: DateLike) -> BscrFactors:
        """The BMA's factors these rules use."""
        return bscr_factors(self.year or pd.Timestamp(valuation_date).year)

    def weights(self, year: int) -> PhaseIn:
        """How far the new formula is phased in at the end of `year`."""
        return FULLY_PHASED_IN if self.fully_phased_in else phase_in(year)


@dataclass
class BscrResult:
    """The Bermuda capital requirement at each date of a run.

    `frame` has one row per scenario and date, in dollars: the balance sheet on the BMA's
    economic basis, every charge, the BSCR under the new and the old formula and phased in,
    the enhanced capital requirement and the ratio. `exposures` and `by_year` hold what they
    were worked out from, before any step that depends on the company as a whole, so blocks
    can be added together (`combine_bscr`): `exposures` by date, and `by_year` the insurance
    exposures of each year ahead (`ahead`), which the risk margin needs. `by_counterparty`
    has the opening holdings and cash by name. `spreads` are the spreads over the risk-free
    curve that give the best estimate and the base scenario's requirement."""

    frame: pd.DataFrame
    exposures: pd.DataFrame
    by_year: pd.DataFrame
    by_counterparty: pd.DataFrame
    rules: BscrRules
    factors: BscrFactors
    spreads: Dict[str, float] = field(default_factory=dict)

    def scenario(self, name: str) -> pd.DataFrame:
        """The dates of one scenario."""
        return self.frame[self.frame["scenario"] == name].reset_index(drop=True)

    @property
    def largest(self) -> pd.DataFrame:
        """The ten largest counterparties at each date, which are charged twice."""
        return _ten_largest(self.by_counterparty)


# ---------------------------------------------------------------------------
# The formula (Steps B6 to B8), from exposures that add up over blocks
# ---------------------------------------------------------------------------

def _root(charges: Sequence[np.ndarray], correlation: np.ndarray) -> np.ndarray:
    """The square root of the correlated sum of squares: `sqrt(c' R c)`, date by date."""
    c = np.column_stack(charges)
    return np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", c, correlation, c), 0.0))


def insurance_charges(x: pd.DataFrame, factors: BscrFactors) -> pd.DataFrame:
    """Each insurance charge, for every row of `by_year` (Steps B4 and B5)."""
    def at_risk(name: str) -> np.ndarray:
        adjustable, fixed = x[f"{name}_adjustable"].to_numpy(), x[f"{name}_not_adjustable"].to_numpy()
        size = adjustable + fixed
        # FORMULA-MAP: Step B4 — mortality = net amount at risk x average factor over the size bands of the whole company.
        return adjustable * factors.average(name, size, "adjustable") + fixed * factors.average(name, size, "not_adjustable")
    # FORMULA-MAP: Step B5 — lapse risk = the largest of the loss with lapses up, down, and the average of a mass lapse's with gains netted and not.
    mass = 0.5 * (x["mass_lapse"] + x["mass_lapse_netted"].clip(lower=0.0))
    return pd.DataFrame({
        "mortality": at_risk("amount_at_risk"), "morbidity": x["morbidity"].to_numpy() + at_risk("illness_at_risk"),
        "longevity": x["longevity"].to_numpy(), "other": x["other"].to_numpy(),
        "lapse": np.maximum.reduce([x["lapse_up"], x["lapse_down"], mass]), "expense": np.maximum(x["expense"].to_numpy(), 0.0)})


def _long_term_risk(charges: pd.DataFrame, lapse_weight: np.ndarray, factors: BscrFactors) -> np.ndarray:
    """The new formula's insurance module. The lapse and expense charges replace the one for
    other insurance risk, and are weighted with it while they are phased in."""
    def module(risks: Tuple[str, ...], group: str) -> np.ndarray:
        return _root([charges[name].to_numpy() for name in risks], factors.correlation(group, risks))
    # FORMULA-MAP: Step B6 — insurance risk = w x sqrt(c'R c) with lapse and expense risk + (1 - w) x sqrt(c'R c) with other insurance risk in their
    # place.
    return (lapse_weight * module(STRESSED_RISKS, "correlation_long_term_stressed")
            + (1.0 - lapse_weight) * module(INSURANCE_RISKS, "correlation_long_term"))


def _old_insurance_square(charges: pd.DataFrame, factors: BscrFactors) -> np.ndarray:
    """The insurance part under the old formula's square root."""
    # FORMULA-MAP: Step B6 — old formula: sqrt(fixed income^2 + interest^2 + concentration^2 + mortality^2 + morbidity^2 + longevity^2
    # - 0.5 x mortality x longevity + other^2).
    return _root([charges[name].to_numpy() for name in INSURANCE_RISKS], factors.correlation("correlation_old", INSURANCE_RISKS)) ** 2


def charges_by_module(charges: pd.DataFrame, rates_up: np.ndarray, lapse_weight: np.ndarray, factors: BscrFactors) -> Dict[str, np.ndarray]:
    """Step B6, first half: the charges of `charges` (one column each) put together into market
    and insurance risk, by the new and by the old formula. `rates_up` is True where the shock up
    is the worse."""
    market = [charges[name].to_numpy() for name in MARKET_RISKS]
    # FORMULA-MAP: Step B6 — market risk = sqrt(c'R c); fixed income and interest correlate 0 when the up shock is the worse, 25% otherwise.
    new_market = np.where(
        rates_up, _root(market, factors.correlation("correlation_market", MARKET_RISKS, over="correlation_market_rates_up")),
        _root(market, factors.correlation("correlation_market", MARKET_RISKS)))
    old_market = np.sqrt(charges["fixed_income"].to_numpy() ** 2 + charges["interest_old"].to_numpy() ** 2 + charges["concentration"].to_numpy() ** 2)
    return {"market_risk": new_market, "insurance_risk": _long_term_risk(charges, lapse_weight, factors),
            "old_market_risk": old_market, "old_insurance_risk": np.sqrt(_old_insurance_square(charges, factors))}


def requirement_before_relief(modules: Mapping[str, np.ndarray], new_weight: np.ndarray, rules: BscrRules,
                              factors: BscrFactors) -> Dict[str, np.ndarray]:
    """Step B6, second half: the BSCR before tax relief, from `charges_by_module`."""
    # FORMULA-MAP: Step B6 — basic BSCR = sqrt(market^2 + insurance^2 + 2 x 12.5% x market x insurance).
    basic = _root([modules["market_risk"], modules["insurance_risk"]], factors.correlation("correlation_basic", ("market", "long_term")))
    operational = rules.operational_risk * basic
    old = np.hypot(modules["old_market_risk"], modules["old_insurance_risk"]) * (1.0 + _old_operational(rules))
    # FORMULA-MAP: Step B6 — BSCR before tax relief = old formula + (new - old) x phase-in weight.
    return {"basic_bscr": basic, "operational_risk": operational, "new_formula": basic + operational, "old_formula": old,
            "before_relief": old + (basic + operational - old) * new_weight}


def risk_margin(by_year: pd.DataFrame, rules: BscrRules, factors: BscrFactors) -> pd.DataFrame:
    """Step B7: the risk margin at each scenario and date, from the insurance exposures of
    every year ahead."""
    charges = insurance_charges(by_year, factors)
    year = by_year["year"].to_numpy() + by_year["ahead"].to_numpy()
    weights = {y: rules.weights(int(y)) for y in np.unique(year)}
    new = np.array([weights[y].new_formula for y in year])
    lapse = np.array([weights[y].lapse_and_expense for y in year])
    after = (1.0 + rules.operational_risk) * _long_term_risk(charges, lapse, factors)
    before = (1.0 + _old_operational(rules)) * np.sqrt(_old_insurance_square(charges, factors))
    capital = before + (after - before) * new
    # FORMULA-MAP: Step B7 — risk margin = 6% x sum over years k of capital for insurance and operational risk in k years
    # x risk-free discount for k + 1 years.
    margin = factors.factor("cost_of_capital") * capital * by_year["risk_free_discount"].to_numpy()
    return by_year[KEYS].assign(risk_margin=margin).groupby(KEYS, sort=False, as_index=False)["risk_margin"].sum()


def _old_operational(rules: BscrRules) -> float:
    return min(rules.operational_risk, OLD_OPERATIONAL_CAP)


def _ten_largest(exposures: pd.DataFrame) -> pd.DataFrame:
    """The ten largest counterparties of each scenario and date, by market value."""
    ordered = exposures.sort_values(["scenario", "month", "value"], ascending=[True, True, False], kind="stable")
    return ordered.groupby(["scenario", "month"], sort=False).head(LARGEST_COUNTERPARTIES).reset_index(drop=True)


def _concentration(x: pd.DataFrame, by_counterparty: pd.DataFrame, rules: BscrRules) -> np.ndarray:
    """The ten largest counterparties' charge, taken a second time."""
    if rules.issuers is not None:
        # FORMULA-MAP: Step B6 — concentration = the charge on the ten largest counterparties again (10 / issuers of it when only their number is
        # known).
        return x["named_charge"].to_numpy() * min(LARGEST_COUNTERPARTIES / rules.issuers, 1.0)
    charge = _ten_largest(by_counterparty).groupby(["scenario", "month"])["charge"].sum()
    return charge.reindex(pd.MultiIndex.from_frame(x[["scenario", "month"]])).fillna(0.0).to_numpy(dtype=float)


def _interest(x: pd.DataFrame, rules: BscrRules, factors: BscrFactors) -> Dict[str, np.ndarray]:
    """Step B3: interest rate risk by the shocks, and by the old formula's factor."""
    up, down = (x[f"asset_loss_{way}"].to_numpy() - x[f"liability_fall_{way}"].to_numpy() for way in ("up", "down"))
    # FORMULA-MAP: Step B3 — loss = fall in the assets - fall in the best estimate; charge = the larger of the two shocks', less the SBA offset.
    before = np.maximum(np.maximum(up, down), 0.0)
    gap = np.maximum(x["best_estimate"].to_numpy() - x["base_requirement"].to_numpy(), 0.0)
    # FORMULA-MAP: Step B3 — SBA offset = the smaller of 50% of (best estimate - base scenario's requirement) and 75% of the charge.
    offset = np.minimum(factors.factor("sba_offset", "share") * gap, factors.factor("sba_offset", "limit") * before)
    value = x["rate_exposed_value"].to_numpy()
    mismatch = np.abs(x["asset_dollar_duration"].to_numpy() - x["liability_dollar_duration"].to_numpy())
    years = np.maximum(np.divide(mismatch, value, out=np.zeros(len(x)), where=value > 0), 1.0)
    # FORMULA-MAP: Step B3 — old charge = 2% x max(duration mismatch in years of the assets, 1) x bonds and mortgages x (1 - ALM credit).
    old = factors.factor("interest_duration_shock") * years * value * (1.0 - rules.alm_credit)
    return {"interest": before - offset, "loss_rates_up": up, "loss_rates_down": down, "sba_offset": offset, "duration_mismatch": years,
            "interest_old": old}


def _capital_requirement(x: pd.DataFrame, by_year: pd.DataFrame, by_counterparty: pd.DataFrame, rules: BscrRules,
                         factors: BscrFactors) -> pd.DataFrame:
    """Steps B6 to B8, from exposures by date and by year ahead."""
    now = by_year[by_year["ahead"] == 0].reset_index(drop=True)
    if not now[KEYS].equals(x[KEYS]):
        raise ValueError("The exposures by date and by year ahead are not for the same dates.")
    out = x[[*KEYS, "market_value", "best_estimate"]].copy()
    margin = risk_margin(by_year, rules, factors)
    out["risk_margin"] = margin["risk_margin"].to_numpy()
    weights = [rules.weights(int(y)) for y in x["year"]]
    new_weight = np.array([w.new_formula for w in weights])
    lapse_weight = np.array([w.lapse_and_expense for w in weights])

    charges = insurance_charges(now, factors)
    out["fixed_income"], out["concentration"] = x["fixed_income"], _concentration(x, by_counterparty, rules)
    out = out.assign(**_interest(x, rules, factors), **{name: charges[name].to_numpy() for name in charges})
    rates_up = out["loss_rates_up"].to_numpy() >= out["loss_rates_down"].to_numpy()
    modules = charges_by_module(out, rates_up, lapse_weight, factors)
    out = out.assign(**modules, **requirement_before_relief(modules, new_weight, rules, factors))
    out["new_formula_weight"], out["lapse_weight"] = new_weight, lapse_weight
    return _with_capital(out, x, rules, factors)


def _with_capital(out: pd.DataFrame, x: pd.DataFrame, rules: BscrRules, factors: BscrFactors) -> pd.DataFrame:
    """Step B8: deferred tax, capital, the requirement after tax relief, and the ratio."""
    rate = x["tax_rate"].to_numpy(dtype=float)
    margin = out["risk_margin"].to_numpy()
    # FORMULA-MAP: Step B8 — deferred tax = rate x (what the economic balance sheet holds over the tax return in net liabilities + risk margin); a net
    # asset counts only if supported.
    deferred = rate * (x["temporary_difference"].to_numpy() + margin)
    out["deferred_tax"] = deferred if rules.deferred_tax_asset_supported else np.minimum(deferred, 0.0)
    out["current_tax_payable"] = x["current_tax_payable"].to_numpy()
    # FORMULA-MAP: Step B8 — capital = market value of assets - best estimate - risk margin - tax owed + deferred tax.
    out["capital"] = (out["market_value"] - out["best_estimate"] - margin - out["current_tax_payable"] + out["deferred_tax"])
    charge = out["new_formula"].to_numpy()
    support = np.maximum(-out["deferred_tax"].to_numpy() + rate * margin, 0.0)
    # FORMULA-MAP: Step B8 — tax relief = the smallest of rate x charge, deferred tax liability + rate x risk margin, and 20% of the charge.
    out["tax_relief"] = np.minimum.reduce([rate * charge, support, factors.factor("deferred_tax_limit") * charge])
    # FORMULA-MAP: Step B8 — BSCR = BSCR before tax relief - tax relief.
    out["bscr"] = out["before_relief"] - out["tax_relief"]
    floor = factors.band("minimum_margin", out["market_value"].to_numpy()) if rules.minimum_margin is None else rules.minimum_margin
    out["minimum_margin"] = floor
    # FORMULA-MAP: Step B8 — enhanced capital requirement = max(BSCR, minimum margin); target = 120% of it; ratio = capital / requirement.
    out["enhanced_capital_requirement"] = np.maximum(out["bscr"], out["minimum_margin"])
    out["target_capital"] = factors.factor("target_capital_level") * out["enhanced_capital_requirement"]
    out["bscr_ratio"] = out["capital"] / out["enhanced_capital_requirement"]
    out["excess_capital"] = out["capital"] - out["target_capital"]
    return out


# ---------------------------------------------------------------------------
# Along an ALM run (Steps B2, B3 and B5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Valuation:
    """One set of policy values to work out: the block projected again as `rates`, `stress`
    and `floors` say, and discounted from `month` with each row of `discounts`."""

    block: LiabilityBlock
    month: int
    discounts: np.ndarray
    rates: Optional[EconomicScenario] = None
    stress: Optional[LapseStress] = None
    floors: Optional[np.ndarray] = None

    def run(self, memory: Dict) -> np.ndarray:
        flows = project_flows(self.block, self.rates, self.stress, self.floors)
        return flows.outgo[:, self.month:] @ self.discounts.T                       # (policies, discounts)


@dataclass(frozen=True)
class _Revaluation:
    """The assets' market value at `month` of an ALM scenario, on that month's curve with
    `shocks` added at `terms` (months). What happened before it is the run's own.

    `outside` is all the cash from outside the assets, `operating` the part of it that comes
    after the balance sheet of `month`: the block's cash flow, but not a dividend. `repeated`
    names a piece of work that comes back with other dividends: what $1 of each purchase does
    is then kept in the worker's memory for the next time."""

    engine: AssetProjectionEngine
    inputs: Dict[str, Any]
    scenario: EconomicScenario
    inventory: pd.DataFrame
    outside: np.ndarray
    operating: np.ndarray
    tax_feed: Any
    month: int
    shocks: np.ndarray
    terms: np.ndarray
    repeated: Optional[Tuple] = None

    def run(self, memory: Dict) -> float:
        path, strategy, purchases = self.path(), self.inputs["strategy"] or default_strategy(), None
        if self.repeated is not None:                                   # what is kept belongs to one path and strategy: keep them with it
            path, strategy, purchases = memory.setdefault(self.repeated, (path, strategy, {}))
        if self.month == 0:
            return float(opening_market_values(self.inventory, path, self.engine.prepayment).sum() + self.outside[0] - self.operating[0])
        n, tax = self.month + 1, self.tax_feed
        if tax is not None:
            tax = replace(tax, tax_year=tax.tax_year[:n], other_income=tax.other_income[:n])
        run = replace(self.engine, horizon_months=n).project(
            self.inventory, path, strategy, external_cashflows=self.outside[:n], income_tax=tax,
            imr_entry=self.inputs["imr_entry"], purchase_cache=purchases)
        last = run.frame[run.frame["month"] == self.month]
        return float(last["market_value"].sum() - self.operating[self.month])

    def path(self) -> EconomicScenario:
        """The scenario's interest rates to the month before, then the shifted curve."""
        rows, tenors = self.scenario.spot_rates, self.scenario.tenor_months
        shift = AssetShock("shift", term_shift=tuple(zip(self.terms.tolist(), self.shocks.tolist())))
        moved = shift.apply(self.scenario)
        if self.month == 0:
            return moved
        grid = moved.tenor_months
        at = min(self.month, len(rows) - 1)
        before = [np.interp(grid, tenors, rows[min(t, len(rows) - 1)]) for t in range(self.month)]
        return replace(moved, spot_rates=np.vstack([*before, moved.spot_rates[at]]))


@dataclass(frozen=True)
class _Seen:
    """What the unstressed cash flows show at one date of a scenario."""

    by_year: pd.DataFrame        # insurance exposures of each year ahead (Steps B4 and B5)
    values: np.ndarray           # each policy's best estimate
    floors: np.ndarray           # the least share of each policy a mass lapse takes


@dataclass(frozen=True)
class _BaseRun:
    """The unstressed cash flows on one path of interest rates, summed up in the worker: by
    policy and month they are too large to keep for every date of a long run. Gives the
    block's outgo by month, and `_Seen` for each of `views`, `{(scenario, month): (discount
    factors, 10-year Treasury rate)}`."""

    block: LiabilityBlock
    rates: Optional[EconomicScenario]
    rules: BscrRules
    factors: BscrFactors
    views: Dict[Tuple[str, int], Tuple[np.ndarray, float]] = field(default_factory=dict)

    def run(self, memory: Dict) -> Tuple[np.ndarray, Dict[Tuple[str, int], _Seen]]:
        return self.summed_up(project_flows(self.block, self.rates))

    def summed_up(self, flows: PolicyFlows) -> Tuple[np.ndarray, Dict[Tuple[str, int], _Seen]]:
        return flows.outgo.sum(axis=0), {at: self.seen(flows, at[1], *view) for at, view in self.views.items()}

    def seen(self, flows: PolicyFlows, month: int, discount: np.ndarray, treasury: float) -> _Seen:
        rules = self.rules
        return _Seen(insurance_by_year(self.block, flows, month, discount, rules.adjustable_premiums, rules.premium_guarantee_years, self.factors),
                     flows.outgo[:, month:] @ discount,
                     mass_lapse_floors(self.block, flows, month, treasury, rules.retail, self.factors) if self.block.can_lapse else np.zeros(0))


def _check_agrees(ours: np.ndarray, theirs: np.ndarray, what: str) -> None:
    """Refuse a block that is not the one the ALM run or the best estimate was made on. The
    best estimate leaves out an immaterial last stretch, which its flows show as zeros."""
    count = min(len(ours), len(np.trim_zeros(theirs, "b")))
    gap = np.abs(ours[:count] - theirs[:count]).sum()
    if gap > AGREES_WITHIN * max(np.abs(theirs[:count]).sum(), 1.0):
        raise ValueError(f"The block's cash flows differ from the {what}'s by ${gap:,.0f} over {count} months. Project the block, "
                         "the best estimate and the ALM run on the same model points, best estimate basis and expenses.")


def bscr_dates(valuation_date: DateLike, horizon_months: int, years: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The ALM months of the dates asked for in a run of `horizon_months`, and the years they end. `None`: the valuation date
    and every December 31."""
    months = year_end_months(valuation_date, horizon_months)
    ends = (first_projected_month(valuation_date) + months - 1) // MONTHS_PER_YEAR
    if years is not None:
        missing = sorted(set(int(y) for y in years) - set(ends.tolist()))
        if missing:
            raise ValueError(f"The run has no year-end {missing}: it covers {ends[0]} to {ends[-1]}.")
        chosen = np.isin(ends, list(years))
        months, ends = months[chosen], ends[chosen]
    return months, ends


def project_bscr(alm: AlmResult, best_estimate: SbaBelResult, block: LiabilityBlock, valuation_date: DateLike,
                 rules: Optional[BscrRules] = None, years: Optional[Sequence[int]] = None,
                 scenarios: Optional[Sequence[str]] = None, workers: int = 1) -> BscrResult:
    """The Bermuda capital requirement along an ALM run (Steps B1 to B8).

    Parameters
    ----------
    alm
        The finished run (`project_alm`), whose liability is `block` on the same basis. With
        income tax in it, the balance sheet here is after tax.
    best_estimate
        The block's SBA best estimate at the valuation date (`sba_best_estimate`).
    block
        The block of business, to project again under the stresses.
    valuation_date
        The date month 0 starts from, which sets the year-ends.
    rules
        The choices (`BscrRules`).
    years
        The year-ends to work out, such as `(2026, 2027, 2031)`. `None`: the valuation date and
        every December 31 of the run.
    scenarios
        The ALM scenarios to work out. `None`: all of them.
    workers
        Worker processes for the stressed projections (`-1` = every core; on Windows call it
        under `if __name__ == "__main__":`).
    """
    rules = rules or BscrRules()
    factors = rules.factors(valuation_date)
    names = list(scenarios) if scenarios is not None else list(alm.assets)
    months, ends = bscr_dates(valuation_date, int(alm.meta["horizon_months"]), years)
    if block.model_points.empty:
        raise ValueError("The block has no policies.")
    with Workers(workers) as pool:
        return _project(alm, best_estimate, block, rules, factors, names, months, ends, pool)


def repeat_bscr(alm: AlmResult, best_estimate: SbaBelResult, block: LiabilityBlock, valuation_date: DateLike, rules: BscrRules,
                scenario: str, kept: Dict[str, Any], pool: Workers) -> BscrResult:
    """The capital requirement of one scenario of a run that is repeated with other dividends
    (Step D3), at every year-end.

    `kept` starts empty and holds what does not change with the dividends: pass the same one for
    every repeat of the same block, scenario and rules, and the liability is worked out once.
    `pool` is the same one for every repeat too: its workers remember the bonds they have valued."""
    months, ends = bscr_dates(valuation_date, int(alm.meta["horizon_months"]))
    return _project(alm, best_estimate, block, rules, rules.factors(valuation_date), [scenario], months, ends, pool, kept)


@dataclass
class _BlockRun:
    """What every date of the calculation works from: the run, the block, the ALM scenarios'
    interest rates, what the unstressed cash flows show and the two spreads.

    A block whose cash flows move with interest rates has its own for each scenario and date;
    any other has one set, kept under the empty key."""

    alm: AlmResult
    block: LiabilityBlock
    rules: BscrRules
    factors: BscrFactors
    paths: Dict[str, EconomicScenario]
    dates: List[Tuple[str, int, int]]                       # scenario, ALM month, year ended
    rows: int                                               # months of interest rates the best estimate was solved on
    outgo: Dict[Tuple, np.ndarray] = field(default_factory=dict)              # the block's, by month
    seen: Dict[Tuple[str, int], _Seen] = field(default_factory=dict)          # by scenario and month
    spreads: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shocks = interest_rate_shocks()
        self.terms = shock_terms(shocks)
        level = np.full(len(self.terms), DURATION_SHIFT)
        self.moves = {"up": shocks.up, "down": shocks.down}
        self.duration_moves = {"up_25bp": level, "down_25bp": -level}

    def shifts(self, year: int) -> Dict[str, np.ndarray]:
        """The curve shifts a date needs. Only the old formula needs the durations."""
        return {**self.moves, **(self.duration_moves if self.rules.weights(year).new_formula < 1.0 else {})}

    def key(self, name: str, month: int) -> Tuple:
        return (name, month) if self.block.rate_sensitive else ()

    def rates(self, name: str, month: int, shift: Optional[np.ndarray] = None) -> Optional[EconomicScenario]:
        """The interest rates the block's cash flows follow, if they follow any."""
        if not self.block.rate_sensitive:
            return None
        return outlook(self.paths[name], month, self.rows, shift, None if shift is None else self.terms)

    def discount(self, name: str, month: int, spread: str, shift: Optional[np.ndarray] = None) -> np.ndarray:
        return discount_factors(self.paths[name], month, self.months - month, self.spreads[spread], shift, self.terms)

    def solve_spreads(self, outgo: np.ndarray, best_estimate: SbaBelResult) -> None:
        """Step B2: today's two spreads, from the cash flows seen at the valuation date."""
        self.months = len(outgo)
        _check_agrees(-outgo, best_estimate.feed, "best estimate")
        base = best_estimate.base_scenario
        # FORMULA-MAP: Step B2 — spreads over the risk-free curve: one that gives the SBA best estimate, one the base scenario's requirement.
        self.spreads = {"best_estimate": solve_liability_spread(-outgo, base, best_estimate.bel),
                        "base_requirement": solve_liability_spread(-outgo, base, best_estimate.base_requirement)}

    def base_tasks(self) -> Dict[Tuple, _BaseRun]:
        """The unstressed projections, each with the dates it is looked at from."""
        views: Dict[Tuple, Dict[Tuple[str, int], Tuple[np.ndarray, float]]] = {}
        for name, month, _ in self.dates:
            treasury = float(self.paths[name].spot(month, float(UNDERPAID_TENOR_MONTHS)))
            views.setdefault(self.key(name, month), {})[(name, month)] = (self.discount(name, month, "best_estimate"), treasury)
        return {key: _BaseRun(self.block, self.rates(*key) if key else None, self.rules, self.factors, own) for key, own in views.items()}

    def asset_tasks(self, repeated: Optional[int]) -> Dict[Tuple, _Revaluation]:
        """The assets to value again, date by date, on the shifted curves. `repeated` numbers a
        run that comes back with other dividends."""
        inputs = self.alm.inputs
        tasks: Dict[Tuple, _Revaluation] = {}
        for name, month, year in self.dates:
            feed, dividends = self.feed(name), inputs.get("dividends", {}).get(name)
            for way, shift in self.shifts(year).items():
                tasks[(name, month, way)] = _Revaluation(
                    inputs["asset_engine"], {k: inputs[k] for k in ("strategy", "imr_entry")}, self.paths[name], self.alm.asset_inventory,
                    feed if dividends is None else feed - dividends, feed, inputs["tax_feeds"].get(name), month, shift, self.terms,
                    None if repeated is None else (repeated, name, month, way))
        return tasks

    def stress_tasks(self) -> Dict[Tuple, _Valuation]:
        """The liability to project again, date by date: on shifted curves when its cash flows
        move with interest rates, and with lapses stressed."""
        tasks: Dict[Tuple, _Valuation] = {}
        for name, month, year in self.dates:
            _check_agrees(-self.outgo[self.key(name, month)][:month], self.feed(name)[:month], f"ALM run ({name})")
            if self.block.rate_sensitive:
                for way, shift in self.shifts(year).items():
                    tasks[("rates", name, month, way)] = _Valuation(
                        self.block, month, self.discount(name, month, self.spread_for(way), shift)[None, :], self.rates(name, month, shift))
            tasks.update(self.lapse_tasks(name, month))
        return tasks

    def lapse_tasks(self, name: str, month: int) -> Dict[Tuple, _Valuation]:
        """Step B5's three projections at a date. One set does for every scenario when the cash
        flows do not move with interest rates."""
        if not self.block.can_lapse or (not self.block.rate_sensitive and name != self.dates[0][0]):
            return {}
        across = [name] if self.block.rate_sensitive else list(self.paths)
        discounts = np.array([self.discount(s, month, "best_estimate") for s in across])
        floors = self.seen[(name, month)].floors
        return {("lapse", name, month, how): _Valuation(self.block, month, discounts, self.rates(name, month), stress,
                                                        floors if how == "mass" else None)
                for how, stress in lapse_stresses(month, self.factors).items()}

    def spread_for(self, way: str) -> str:
        """The shocks are taken as if the base scenario applied; the durations are the best estimate's."""
        return "base_requirement" if way in self.moves else "best_estimate"

    def feed(self, name: str) -> np.ndarray:
        """The liability cash flow the ALM run paid into the assets."""
        return self.alm.liability_of(name)["operating_cash_flow"].to_numpy(dtype=float)

    def exposures_at(self, name: str, month: int, year: int, charges: Dict[str, float], done: Dict[Tuple, Any],
                     shocked: Dict[Tuple, float]) -> Dict[str, Any]:
        """One row of `BscrResult.exposures`: assets, best estimate, what both lose, and tax.
        `shocked` are the assets' values on the shifted curves."""
        outgo = self.outgo[self.key(name, month)][month:]
        row: Dict[str, Any] = {"scenario": name, "year": year, "month": month, **charges}
        row.update({spread: float(outgo @ self.discount(name, month, spread)) for spread in ("best_estimate", "base_requirement")})
        loss, fall = {}, {}
        for way, shift in self.shifts(year).items():
            spread = self.spread_for(way)
            after = (float(done[("rates", name, month, way)].sum()) if self.block.rate_sensitive
                     else float(outgo @ self.discount(name, month, spread, shift)))
            fall[way] = row[spread] - after
            loss[way] = row["market_value"] - shocked[(name, month, way)]
        for way in self.moves:
            row[f"asset_loss_{way}"], row[f"liability_fall_{way}"] = loss[way], fall[way]
        for side, change in (("asset", loss), ("liability", fall)):
            # FORMULA-MAP: Step B3 — dollar duration = (value with rates down 25bp - value with rates up 25bp) / 0.5%.
            row[f"{side}_dollar_duration"] = (change.get("up_25bp", 0.0) - change.get("down_25bp", 0.0)) / (2.0 * DURATION_SHIFT)
        balance = self.alm.scenario(name).set_index("month").loc[month]
        return {**row, **_tax_position(self.alm, balance, row, self.rules, name)}

    def years_from(self, name: str, month: int, year: int, done: Dict[Tuple, Any]) -> pd.DataFrame:
        """The rows of `BscrResult.by_year` for a date: Steps B4 and B5 at the date and each year after."""
        seen = self.seen[(name, month)]
        out = seen.by_year
        losses = dict.fromkeys(("lapse_up", "lapse_down", "mass_lapse", "mass_lapse_netted"), 0.0)
        if self.block.can_lapse:
            source, column = (name, 0) if self.block.rate_sensitive else (self.dates[0][0], list(self.paths).index(name))
            stressed = {how: done[("lapse", source, month, how)][:, column] for how in ("up", "down", "mass")}
            losses = lapse_losses(seen.values, stressed)
        lives, ahead = out["lives"].to_numpy(), out["ahead"].to_numpy()
        # FORMULA-MAP: Step B7 — lapse losses in later years = the date's own x policies still in force / policies in force.
        share = lives / lives[0] if lives[0] > 0 else np.zeros(len(lives))
        free = self.paths[name].spot(month, MONTHS_PER_YEAR * (ahead + 1.0))
        out = out.assign(**{k: v * share for k, v in losses.items()}, risk_free_discount=(1.0 + free) ** -(ahead + 1.0))
        out.insert(0, "scenario", name)
        out.insert(1, "year", year)
        out.insert(2, "month", month)
        return out


def _project(alm: AlmResult, best_estimate: SbaBelResult, block: LiabilityBlock, rules: BscrRules, factors: BscrFactors,
             names: List[str], months: np.ndarray, ends: np.ndarray, pool: Workers,
             kept: Optional[Dict[str, Any]] = None) -> BscrResult:
    """Steps B1 to B5 at every date, then the formula. `kept` is `repeat_bscr`'s."""
    paths = {name: alm.inputs["scenarios"][name] for name in names}
    base = best_estimate.base_scenario
    for name, path in paths.items():
        if not np.allclose(path.spot(0, base.tenor_months), base.spot_rates[0], atol=1e-10):
            raise ValueError(f"Scenario {name!r} does not start from the curve the best estimate was solved on.")
    run = _BlockRun(alm, block, rules, factors, paths, [(name, int(m), int(y)) for name in names for m, y in zip(months, ends)], len(base.spot_rates))
    repeated = None if kept is None else id(kept)
    kept = {} if kept is None else kept
    # what is seen at the valuation date gives the spreads, and is the first of the unstressed projections
    opening = None if "opening" in kept else project_flows(block, run.rates(names[0], 0))
    if opening is not None:
        kept["opening"] = opening.outgo.sum(axis=0)
    run.solve_spreads(kept["opening"], best_estimate)
    if opening is not None:
        tasks = run.base_tasks()
        first = {key: tasks.pop(key).summed_up(opening) for key in [run.key(names[0], 0)] if key in tasks}
        kept["base"] = {**first, **pool.run(tasks)}
    run.outgo = {key: outgo for key, (outgo, _) in kept["base"].items()}
    run.seen = {at: seen for _, views in kept["base"].values() for at, seen in views.items()}
    if "stress" not in kept:
        kept["stress"] = pool.run(run.stress_tasks())
    done = kept["stress"]

    sides = {name: _asset_side(alm, name, months, factors, rules) for name in names}
    charges = {(name, int(row["month"])): row.drop("month").to_dict() for name, side in sides.items() for _, row in side.charges.iterrows()}
    shocked = pool.run(run.asset_tasks(repeated))
    x = pd.DataFrame([run.exposures_at(name, month, year, charges[(name, month)], done, shocked) for name, month, year in run.dates])
    by_year = pd.concat([run.years_from(name, month, year, done) for name, month, year in run.dates], ignore_index=True)
    by_counterparty = pd.concat([side.exposures.assign(scenario=name) for name, side in sides.items()], ignore_index=True)
    return BscrResult(frame=_capital_requirement(x, by_year, by_counterparty, rules, factors), exposures=x, by_year=by_year,
                      by_counterparty=by_counterparty, rules=rules, factors=factors, spreads=run.spreads)


def _asset_side(alm: AlmResult, name: str, months: np.ndarray, factors: BscrFactors, rules: BscrRules) -> BscrAssets:
    """Step B1 for one scenario of the run."""
    result = alm.assets[name]
    paid_in = operating_cash_flow(result, alm.inputs.get("dividends", {}).get(name))[months]
    templates = (alm.inputs["strategy"] or default_strategy()).templates
    return bscr_assets(result, alm.asset_inventory, templates, months, factors, paid_in, rules.cash_rating)


def _tax_position(alm: AlmResult, row: pd.Series, exposure: Dict[str, Any], rules: BscrRules, name: str) -> Dict[str, float]:
    """What the economic balance sheet holds in net liabilities over the tax return, before
    the risk margin. The run's own deferred tax gives the statutory balance sheet's; without
    a tax return, statutory values stand in for tax values."""
    feed = alm.inputs["tax_feeds"].get(name)
    paid = 0.0 if feed is None else feed.rules.rate
    statutory = float(row["deferred_tax_asset"]) / paid if paid > 0 else 0.0
    # FORMULA-MAP: Step B8 — difference = statutory's + (best estimate - statutory reserve) - (market - book value of assets).
    difference = (statutory + exposure["best_estimate"] - float(row[ReserveItem.TOTAL.value])
                  - (float(row["asset_market_value"]) - float(row["asset_book_value"])))
    return {"temporary_difference": difference, "tax_rate": paid if rules.tax_rate is None else rules.tax_rate,
            "current_tax_payable": float(row.get("current_tax_payable", 0.0))}


# ---------------------------------------------------------------------------
# Several blocks in one company
# ---------------------------------------------------------------------------

def combine_bscr(blocks: Sequence[BscrResult], rules: Optional[BscrRules] = None) -> BscrResult:
    """The capital requirement of several blocks held in one company.

    Their exposures and balance sheets are added up and the formula applied to the total, so
    risks offset between blocks: assets against liabilities, longevity against mortality. The
    blocks need the same scenarios, dates, factors and tax rate. `rules` sets what depends on
    the company (issuers, operational risk, ALM credit, phase-in, minimum margin); by default
    the first block's, with the issuers of all the blocks added up."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError("combine_bscr needs at least one block.")
    first = blocks[0]
    for other in blocks[1:]:
        if other.factors.year != first.factors.year or not other.exposures[[*KEYS, "tax_rate"]].equals(first.exposures[[*KEYS, "tax_rate"]]):
            raise ValueError("Blocks can be combined only with the same scenarios, dates, factor year and tax rate.")
    if rules is None:
        known = [b.rules.issuers for b in blocks]
        rules = replace(first.rules, issuers=None if None in known else sum(known))
    x = first.exposures.copy()
    added = [c for c in x.columns if c not in (*KEYS, "tax_rate")]
    x[added] = sum(b.exposures[added] for b in blocks)
    together = pd.concat([b.by_year for b in blocks], ignore_index=True)
    totals = [c for c in together.columns if c not in (*KEYS, "ahead", "risk_free_discount")]
    # a block that has run off adds nothing to the years after
    by_year = together.groupby([*KEYS, "ahead"], sort=False, as_index=False).agg({**{c: "sum" for c in totals}, "risk_free_discount": "first"})
    order = {key: i for i, key in enumerate(x[KEYS].itertuples(index=False, name=None))}
    place = [order[key] for key in by_year[KEYS].itertuples(index=False, name=None)]
    by_year = by_year.assign(_place=place).sort_values(["_place", "ahead"], kind="stable").drop(columns="_place").reset_index(drop=True)
    named = pd.concat([b.by_counterparty for b in blocks], ignore_index=True).groupby(
        ["scenario", "month", "counterparty"], as_index=False, sort=False)[["value", "charge"]].sum()
    return BscrResult(frame=_capital_requirement(x, by_year, named, rules, first.factors), exposures=x, by_year=by_year,
                      by_counterparty=named, rules=rules, factors=first.factors)


def scale_bscr(block: BscrResult, size: float) -> BscrResult:
    """The same block at `size` times its size (0: none of it): what it is charged on and its
    balance sheet grow in proportion, and the formula is applied again."""
    exposures, by_year = block.exposures.copy(), block.by_year.copy()
    amounts, ahead = exposures.columns.drop([*KEYS, "tax_rate"]), by_year.columns.drop([*KEYS, "ahead", "risk_free_discount"])
    # FORMULA-MAP: Step C3 — a block at another size: every exposure x size, then the formula.
    exposures[amounts], by_year[ahead] = exposures[amounts] * size, by_year[ahead] * size
    named = block.by_counterparty.assign(**{name: block.by_counterparty[name] * size for name in ("value", "charge")})
    return replace(combine_bscr([replace(block, exposures=exposures, by_year=by_year, by_counterparty=named)]), spreads=block.spreads)


__all__ = ["BscrResult", "BscrRules", "charges_by_module", "combine_bscr", "insurance_charges", "project_bscr", "repeat_bscr",
           "requirement_before_relief", "risk_margin", "scale_bscr"]
