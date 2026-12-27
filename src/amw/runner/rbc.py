"""
amw.runner.rbc
==============
**Steps R3-R7 — US life risk-based capital along a run of a block and its assets.**

Inputs : the asset charges at each year-end (`amw.assets.rbc`, Step R1); the liability's net
         amount at risk, reserves by interest rate risk, premiums and claims (Step R2); the
         surplus of the ALM run (Steps S3 and T8); the NAIC's factors for the year.
Calc   : Step R3: insurance risk (C-2). Mortality on the net amount at risk and longevity on
         payout annuity reserves, which partly offset, plus long-term care and specified
         disease on premiums, claims and claim reserves.
         Step R4: interest rate risk (C-3a) on reserves by class, and business risk (C-4a) on
         the year's premium.
         Step R5: asset risk (C-1o): the asset charges, the charge for a short list of
         issuers, and the ten largest exposures again. Every charge is taken after the tax
         its loss would save. Then

             RBC = C-4a + square root of [(C-1o + C-3a)^2 + C-2^2]
             authorized control level = half of (RBC + operational risk)

         Step R6: total adjusted capital is statutory surplus. Its ratio to the authorized
         control level sets the level of action, with the trend test below 300%, and the NAIC's
         test of whether interest rate risk must be measured by cash flow testing instead.
         Step R7: how much deferred tax and negative IMR count in surplus depends on the ratio
         before them (`amw.runner.admitted_assets`): for a block's run on the block, and in
         `combine_rbc` on the company's totals.
Outputs: `RbcResult`, one row per scenario and year-end.

**What is left out**, because the model holds none of it: affiliates (C-0), common stock (C-1cs),
health credit and administration risk (C-3b, C-4b), market risk of variable annuities (C-3c),
reinsurance and policy loans. The asset valuation reserve is not held apart from surplus. It
counts as capital, so the ratio is the same either way.

**A closed block pays nothing out** in the run, so its surplus and its ratio grow. `required_capital`
is what the block would have to keep at the target ratio.

Upstream  : `amw.assets.rbc` (Step R1), `amw.projection` (Step R2), `alm` (surplus),
            `amw.assumptions.rbc` (the NAIC's factors).
Downstream: `alm` (the ratio), `distributable`, `company`, `statements`, `diversification`, `amw.audit.us_capital`.
Back-trace: `docs/formula-map.md` Steps R1-R7 and C3.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from amw.assets import AssetBalance
from amw.assets.rbc import CHARGE_COLUMNS, LARGEST_EXPOSURES, AssetRisk
from amw.assumptions.rbc import RBC_YEARS, RbcFactors, rbc_factors
from amw.core import MONTHS_PER_YEAR, CashFlow, ProjectionResult, RbcItem, ReserveItem, run_details
from amw.core.limits import AMOUNT, AT_LEAST_ONE, TAX_RATE, check_limits
from amw.reporting import monthly_totals
from amw.runner.admitted_assets import CONTROL_LEVELS, AdmissionRules
from amw.runner.income_tax import DEFERRED_TAX, REVERSING_COLUMNS, DateLike, first_projected_month

#: The levels of action (LR034): total adjusted capital up to each multiple of the authorized
#: control level, from the weakest.
ACTION_LEVELS = ((0.7, "mandatory control"), (1.0, "authorized control"), (1.5, "regulatory action"), (2.0, "company action"))
#: The trend test (LR035): it applies below 3.0, and calls for company action when capital less
#: another year's fall in the margin would be under 1.9.
TREND_TEST_BELOW, TREND_TEST_FLOOR = 3.0, 1.9
#: The test for cash flow testing of annuities (LR049): interest rate risk above 40% of the
#: charges added up, or capital short of the RBC with 6.5 times the annuities' charge added.
INTEREST_SHARE_LIMIT, INTEREST_STRESS = 0.40, 6.5


@dataclass(frozen=True)
class RbcRules:
    """The choices in the risk-based capital calculation.

    Parameters
    ----------
    prior_year_premium
        The premium the block took in over the 12 months before the valuation date, which
        business risk is charged on. `None`: the projection's estimate, what the policies in
        force paid.
    prior_year_claims
        Long-term care: the claims incurred in the same 12 months. `None`: as many as in the
        first 12 months projected.
    year
        The year-end whose factors apply, for the whole projection. `None`: the valuation's.
    issuers
        How many issuers the bonds come from, for the whole projection. `None`: counted from
        the inventory's `issuer` column, or without one the NAIC's highest factor (2.40).
    pricing_flexibility
        Life insurance: True when premiums or charges can be changed enough within five years
        to matter, which lowers the mortality factors.
    asset_adequacy_opinion
        True when the actuarial opinion on asset adequacy is unqualified, which takes a third
        off the interest rate risk factors.
    company_amount_at_risk, company_longevity_reserve
        The whole company's net amount at risk and payout annuity reserves. The factors fall as
        these grow. `None`: the block is all the company has.
    target_ratio
        The multiple of the authorized control level that `required_capital` holds: 8 is 400%
        of company action level.
    tax_rate
        The enacted corporate rate, which comes off the charges whether or not the run itself
        pays tax.
    """

    prior_year_premium: Optional[float] = None
    prior_year_claims: Optional[float] = None
    year: Optional[int] = None
    issuers: Optional[int] = None
    pricing_flexibility: bool = False
    asset_adequacy_opinion: bool = True
    company_amount_at_risk: Optional[float] = None
    company_longevity_reserve: Optional[float] = None
    target_ratio: float = 8.0
    tax_rate: float = 0.21

    def __post_init__(self) -> None:
        amounts = ("prior_year_premium", "prior_year_claims", "company_amount_at_risk", "company_longevity_reserve")
        check_limits(self, {**dict.fromkeys(amounts, AMOUNT), "issuers": AT_LEAST_ONE, "target_ratio": CONTROL_LEVELS, "tax_rate": TAX_RATE})

    def factors(self, valuation_date: DateLike) -> RbcFactors:
        """The NAIC's factors these rules use."""
        return rbc_factors(self.year or pd.Timestamp(valuation_date).year)


@dataclass
class RbcResult:
    """Risk-based capital at each year-end of a run.

    `frame` has one row per scenario and year-end, in dollars after tax: the four risks, the
    authorized control level, total adjusted capital, the ratios, the level of action and the
    capital needed at the target ratio. `exposures` holds what they were worked out from, before
    any factor or limit that depends on the company as a whole, so blocks can be added together
    (`combine_rbc`), and `by_issuer` each issuer's part, where the issuers are known (`largest`
    has the ten largest). `admission` says how much deferred tax and negative IMR may count.
    """

    frame: pd.DataFrame
    exposures: pd.DataFrame
    by_issuer: pd.DataFrame
    rules: RbcRules
    factors: RbcFactors
    admission: AdmissionRules = AdmissionRules()

    def scenario(self, name: str) -> pd.DataFrame:
        """The year-ends of one scenario."""
        return self.frame[self.frame["scenario"] == name].reset_index(drop=True)

    @property
    def largest(self) -> pd.DataFrame:
        """The ten largest exposures at each date, which are charged twice."""
        return _ten_largest(self.by_issuer)

    def can_leave(self, wanted: np.ndarray, past: float) -> np.ndarray:
        """The dollars that can leave the assets at each year-end with `wanted` of total adjusted capital left; negative when it is
        short. `past`: the dollars to stay above an RBC ratio that much of the capital depends on (`AdmissionRules.needed_before`)."""
        x = self.exposures
        # FORMULA-MAP: Step D2 — what can leave = surplus before limits - the least of it with which what is wanted still counts.
        needed = self.admission.needed_before(wanted, x, self.frame["authorized_control_level"].to_numpy(), past)
        return x["surplus_before_limits"].to_numpy() - needed


# ---------------------------------------------------------------------------
# The dates, and what the liability side is charged on (Steps R3 and R4)
# ---------------------------------------------------------------------------

def year_end_months(valuation_date: DateLike, n: int) -> np.ndarray:
    """The ALM months RBC is worked out at: the valuation date, then each December 31 up to
    month `n`."""
    to_january = -first_projected_month(valuation_date) % MONTHS_PER_YEAR
    ends = np.arange(to_january, n + 1, MONTHS_PER_YEAR)
    return ends if to_january == 0 else np.concatenate([[0], ends])


def _year_before(monthly: np.ndarray, months: np.ndarray, prior: float) -> np.ndarray:
    """The total of a monthly flow over the 12 months before each date. Where that reaches back
    before the valuation date, those months take their share of last year's total, `prior`."""
    running = np.concatenate([[0.0], np.cumsum(monthly)])
    before = np.maximum(MONTHS_PER_YEAR - months, 0)
    return running[months] - running[np.maximum(months - MONTHS_PER_YEAR, 0)] + prior * before / MONTHS_PER_YEAR


def liability_exposures(liability: Any, months: np.ndarray, rules: RbcRules) -> pd.DataFrame:
    """What a block's liability is charged on at each of `months` (Steps R3 and R4)."""
    details = run_details(liability)
    kind = details.get("rbc_class")
    if kind is None:
        raise ValueError("Risk-based capital needs to know what the liability is: project a product that names its rbc_class on a "
                         "basis with rbc_exposures=True and a statutory reserve, or leave the capital out (rbc=None).")
    prior_premium = details.get("premium_in_prior_year") if rules.prior_year_premium is None else rules.prior_year_premium
    if prior_premium is None:
        raise ValueError("Business risk is charged on the premium of the 12 months before the valuation date, which this liability "
                         "does not say: give RbcRules(prior_year_premium=...).")
    totals = liability.total_by_month() if isinstance(liability, ProjectionResult) else monthly_totals(liability)
    totals = totals.set_index("month").sort_index()

    def stock(column: str) -> np.ndarray:
        return totals[column].to_numpy(dtype=float)[months] if column in totals else np.zeros(len(months))

    annuity = kind in ("deferred_annuity", "payout_annuity")
    if (kind == "life" or annuity) and RbcItem.LOW_RISK.value not in totals:
        raise ValueError("Risk-based capital is charged on reserves, and the liability holds none.")
    premium = _year_before(totals[CashFlow.PREMIUM.value].to_numpy(dtype=float), months, prior_premium)
    at_risk = stock(RbcItem.AMOUNT_AT_RISK.value)
    low = stock(RbcItem.LOW_RISK.value)
    out = pd.DataFrame({
        "month": months,
        "amount_at_risk_flexible": at_risk * rules.pricing_flexibility,
        "amount_at_risk_not_flexible": at_risk * (not rules.pricing_flexibility),
        "longevity_reserve": low * (kind == "payout_annuity"),
        "annuity_low_risk": low * annuity,
        "annuity_medium_risk": stock(RbcItem.MEDIUM_RISK.value),
        "annuity_high_risk": stock(RbcItem.HIGH_RISK.value),
        "life_low_risk": low * (kind == "life"),
        "life_premium": premium * (kind == "life" or annuity),
        "health_premium": premium * (kind in ("long_term_care", "specified_disease")),
    })
    claim_reserve = stock(ReserveItem.DLR.value)
    ltc = kind == "long_term_care"
    reserves = totals[ReserveItem.DLR.value].to_numpy(dtype=float) if ReserveItem.DLR.value in totals else np.zeros(len(totals))
    # FORMULA-MAP: Step R3 — claims incurred in a month = benefits paid + increase in the claim reserve.
    incurred = totals[CashFlow.BENEFIT.value].to_numpy(dtype=float) + np.diff(reserves, append=0.0)
    out["ltc_premium"] = premium * ltc
    prior_claims = incurred[:MONTHS_PER_YEAR].sum() if rules.prior_year_claims is None else rules.prior_year_claims
    out["ltc_claims"] = _year_before(incurred, months, prior_claims) * ltc
    out["ltc_claim_reserve"] = claim_reserve * ltc
    out["disease_premium"] = premium * (kind == "specified_disease")
    out["disease_claim_reserve"] = claim_reserve * (kind == "specified_disease")
    return out


# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------

def _insurance_risk(x: pd.DataFrame, rules: RbcRules, factors: RbcFactors) -> Dict[str, np.ndarray]:
    """Step R3: C-2, after tax."""
    after = 1.0 - rules.tax_rate
    flexible, fixed = x["amount_at_risk_flexible"].to_numpy(), x["amount_at_risk_not_flexible"].to_numpy()
    size = np.maximum(flexible + fixed, rules.company_amount_at_risk or 0.0)
    # FORMULA-MAP: Step R3 — mortality = net amount at risk x average factor over the size bands of the whole company.
    mortality = after * (flexible * factors.average("life_flexible", size) + fixed * factors.average("life_not_flexible", size))
    reserve = x["longevity_reserve"].to_numpy()
    longevity = after * reserve * factors.average("longevity", np.maximum(reserve, rules.company_longevity_reserve or 0.0))
    health = _health_risk(x, rules, factors)
    return {"mortality_risk": mortality, "longevity_risk": longevity, "health_risk": health,
            "insurance_risk": insurance_total(mortality, longevity, health, factors)}


def insurance_total(mortality: np.ndarray, longevity: np.ndarray, health: np.ndarray, factors: RbcFactors) -> np.ndarray:
    """Step R3: C-2 from its three charges, after tax."""
    # FORMULA-MAP: Step R3 — insurance risk = square root of (M^2 + L^2 - 2 x 25% x M x L) + health.
    return np.sqrt(mortality ** 2 + longevity ** 2 + 2.0 * factors.factor("longevity_correlation") * mortality * longevity) + health


def _health_risk(x: pd.DataFrame, rules: RbcRules, factors: RbcFactors) -> np.ndarray:
    """Step R3: long-term care and specified disease. Only long-term care is relieved of tax."""
    premium, claims = x["ltc_premium"].to_numpy(), x["ltc_claims"].to_numpy()
    earlier = x[["scenario", "ltc_premium", "ltc_claims"]].groupby("scenario", sort=False).shift(1)
    usable = (premium > 0) & (claims >= 0)
    both = usable & (earlier["ltc_premium"].to_numpy() > 0) & (earlier["ltc_claims"].to_numpy() >= 0)
    ratio = np.divide(claims, premium, out=np.zeros(len(x)), where=usable)
    before = np.divide(earlier["ltc_claims"].to_numpy(), earlier["ltc_premium"].to_numpy(), out=np.zeros(len(x)), where=both)
    # FORMULA-MAP: Step R3 — LTC claims charged = premium x average loss ratio of this year and last (this year's claims without both).
    charged = np.maximum(np.where(both, premium * (ratio + before) / 2.0, claims), 0.0)
    by_claims = np.where(premium > 0, factors.average("ltc_claims", charged), factors.average("ltc_claims_no_premium", charged))
    # FORMULA-MAP: Step R3 — LTC = 12.67% of premium + 31.68% of claims + 6.3% of the claim reserve (lower above $50m and $35m).
    care = (premium * factors.average("ltc_premium", premium) + charged * by_claims
            + x["ltc_claim_reserve"].to_numpy() * factors.factor("ltc_claim_reserve"))
    disease = x["disease_premium"].to_numpy()
    disease = (disease * factors.factor("disease_premium") + factors.factor("disease_flat") * (disease > 0)
               + x["disease_claim_reserve"].to_numpy() * factors.factor("disease_claim_reserve"))
    return (1.0 - rules.tax_rate) * care + disease


def _interest_and_business_risk(x: pd.DataFrame, rules: RbcRules, factors: RbcFactors) -> Dict[str, np.ndarray]:
    """Step R4: C-3a (annuities and life insurance apart, then with callable assets) and
    C-4a, after tax."""
    after = 1.0 - rules.tax_rate
    group = "interest_with_opinion" if rules.asset_adequacy_opinion else "interest"
    # FORMULA-MAP: Step R4 — interest rate risk = 0.63% of low, 1.27% of medium, 2.53% of high risk reserves (half as much again without the opinion).
    annuities = after * sum(x[f"annuity_{risk}_risk"].to_numpy() * factors.factor(group, risk) for risk in ("low", "medium", "high"))
    life = after * x["life_low_risk"].to_numpy() * factors.factor(group, "low")
    # FORMULA-MAP: Step R4 — business risk = 2.53% of life and annuity premium + 0.63% of health premium.
    business = after * (x["life_premium"].to_numpy() * factors.factor("business_life")
                        + x["health_premium"].to_numpy() * factors.factor("business_health"))
    return {"annuity_interest_risk": annuities, "interest_rate_risk": annuities + life + x["callable_excess"].to_numpy(),
            "business_risk": business}


def _asset_risk(x: pd.DataFrame, by_issuer: pd.DataFrame, rules: RbcRules, factors: RbcFactors) -> Dict[str, np.ndarray]:
    """Step R5: C-1o, after tax."""
    after = 1.0 - rules.tax_rate
    charges = x[list(CHARGE_COLUMNS)].sum(axis=1).to_numpy()
    issuers = x["issuers"].to_numpy(dtype=float)
    size = np.where(np.isnan(issuers), factors.factor("issuer_size"), factors.average("issuer_size", np.nan_to_num(issuers)))
    # FORMULA-MAP: Step R5 — for the number of issuers: bond charge x (average factor over the issuers - 1).
    for_issuers = after * (size - 1.0) * x["bond_charge"].to_numpy()
    twice = np.zeros(len(x))
    if len(by_issuer):
        charge = _ten_largest(by_issuer).groupby(["scenario", "month"])["charge"].sum()
        twice = after * charge.reindex(pd.MultiIndex.from_frame(x[["scenario", "month"]])).fillna(0.0).to_numpy(dtype=float)
    # FORMULA-MAP: Step R5 — asset risk = charges x (1 - tax share x rate) + issuers + ten largest.
    return {"issuer_risk": for_issuers, "concentration_risk": twice,
            "asset_risk": charges - rules.tax_rate * x["tax_base"].to_numpy() + for_issuers + twice}


def _ten_largest(exposures: pd.DataFrame) -> pd.DataFrame:
    """The ten largest exposures of each scenario and date, by book value outside the best class."""
    ordered = exposures.sort_values(["scenario", "month", "ranked"], ascending=[True, True, False], kind="stable")
    return ordered.groupby(["scenario", "month"], sort=False).head(LARGEST_EXPOSURES).reset_index(drop=True)


def control_level(assets_and_interest: np.ndarray, insurance: np.ndarray, business: np.ndarray, factors: RbcFactors) -> Dict[str, np.ndarray]:
    """Step R5: the authorized control level from C-1o + C-3a, C-2 and C-4a."""
    # FORMULA-MAP: Step R5 — RBC after covariance = C-4a + square root of ((C-1o + C-3a)^2 + C-2^2).
    after = business + np.hypot(assets_and_interest, insurance)
    # FORMULA-MAP: Step R5 — operational risk = 3% of RBC less C-4a, at least 0; authorized control level = half of RBC + operational risk.
    operational = np.maximum(factors.factor("operational") * after - business, 0.0)
    return {"rbc_after_covariance": after, "operational_risk": operational, "authorized_control_level": 0.5 * (after + operational)}


def _authorized_control_level(x: pd.DataFrame, by_issuer: pd.DataFrame, rules: RbcRules, factors: RbcFactors) -> pd.DataFrame:
    """Steps R3 to R5: the four risks and the authorized control level, from the exposures."""
    out = x[["scenario", "year", "month"]].copy()
    out = out.assign(**_asset_risk(x, by_issuer, rules, factors), **_insurance_risk(x, rules, factors),
                     **_interest_and_business_risk(x, rules, factors))
    risk = {name: out[f"{name}_risk"].to_numpy() for name in ("asset", "interest_rate", "insurance", "business")}
    return out.assign(**control_level(risk["asset"] + risk["interest_rate"], risk["insurance"], risk["business"], factors))


def _share(value: np.ndarray, level: np.ndarray) -> np.ndarray:
    """`value / level`, without a limit when nothing is required."""
    value, level = np.asarray(value, dtype=float), np.asarray(level, dtype=float)
    return np.divide(value, level, out=np.where(value > 0, np.inf, 0.0), where=level > 0)


def _with_capital(out: pd.DataFrame, x: pd.DataFrame, rules: RbcRules, admission: AdmissionRules) -> pd.DataFrame:
    """Step R6: capital against the authorized control level, the tests and the target."""
    level = out["authorized_control_level"].to_numpy()
    counted = admission.apply(x.rename(columns={"surplus_before_limits": "surplus"}), lambda capital: _share(capital, level))
    # FORMULA-MAP: Step R6 — total adjusted capital = surplus: assets - IMR - reserve - tax owed, with the negative IMR and deferred tax that count.
    capital = counted["surplus"].to_numpy()
    nothing = np.zeros(len(out))
    out = out.assign(total_adjusted_capital=capital, **{
        name: counted[name].to_numpy() if name in counted else nothing for name in ("admitted_deferred_tax", "nonadmitted_imr")})
    # FORMULA-MAP: Step R6 — RBC ratio = total adjusted capital / authorized control level.
    out["rbc_ratio"] = _share(capital, level)
    out["rbc_ratio_before_deferred_tax"] = _share(capital - np.maximum(out["admitted_deferred_tax"].to_numpy(), 0.0), level)
    margin = pd.Series(capital - level).groupby(x["scenario"].to_numpy(), sort=False)
    # FORMULA-MAP: Step R6 — trend: capital less the larger of the margin's fall in the year and a third of its fall in three.
    fall = np.maximum((-margin.diff(1)).fillna(0.0), (-margin.diff(3)).fillna(0.0) / 3.0).clip(lower=0.0).to_numpy()
    out["capital_after_trend"] = capital - fall
    action = np.full(len(out), "none", dtype=object)
    action[(capital < TREND_TEST_BELOW * level) & (capital - fall < TREND_TEST_FLOOR * level)] = "company action (trend)"
    for multiple, name in reversed(ACTION_LEVELS):
        action[capital <= multiple * level] = name
    out["action_level"] = action
    added = out["asset_risk"] + out["insurance_risk"] + out["interest_rate_risk"] + out["business_risk"]
    # FORMULA-MAP: Step R6 — cash flow testing is needed with C-3a over 40% of the risks added up, or capital under the stressed RBC.
    out["interest_share"] = _share(out["interest_rate_risk"], added)
    stressed = out["business_risk"] + np.hypot(
        out["asset_risk"] + out["interest_rate_risk"] + INTEREST_STRESS * out["annuity_interest_risk"], out["insurance_risk"])
    out["interest_stress_ratio"] = _share(capital, stressed)
    out["cash_flow_testing_needed"] = (out["annuity_interest_risk"] > 0) & (
        (out["interest_share"] > INTEREST_SHARE_LIMIT) | (out["interest_stress_ratio"] < 1.0))
    # FORMULA-MAP: Step R6 — required capital = target ratio x authorized control level.
    out["required_capital"] = rules.target_ratio * level
    out["excess_capital"] = capital - out["required_capital"]
    return out


# ---------------------------------------------------------------------------
# Along an ALM run
# ---------------------------------------------------------------------------

@dataclass
class BlockRbc:
    """One scenario of a run, before its capital is known: what it is charged on, and the
    authorized control level."""

    exposures: pd.DataFrame
    by_issuer: pd.DataFrame
    levels: pd.DataFrame

    def ratio_by_month(self, capital: np.ndarray) -> np.ndarray:
        """`capital`, by ALM month, over the authorized control level at the latest year-end,
        held until the next (Step R7)."""
        months = self.levels["month"].to_numpy()
        # FORMULA-MAP: Step R7 — the ratio that decides what counts = capital / authorized control level at the last year-end.
        ratio = _share(np.asarray(capital, dtype=float)[months], self.levels["authorized_control_level"].to_numpy())
        return ratio[np.searchsorted(months, np.arange(len(capital)), side="right") - 1]


def block_rbc(scenario: str, liability: Any, assets: AssetRisk, months: np.ndarray, valuation_date: DateLike, rules: RbcRules,
              factors: RbcFactors) -> BlockRbc:
    """Steps R3 to R5 for one scenario of a run."""
    x = liability_exposures(liability, months, rules).merge(assets.charges, on="month")
    first = first_projected_month(valuation_date)
    x.insert(0, "scenario", scenario)
    x.insert(1, "year", (first + months - 1) // MONTHS_PER_YEAR)
    counted = rules.issuers if rules.issuers is not None else assets.issuers
    x["issuers"] = np.nan if counted is None else float(counted)
    by_issuer = assets.exposures.assign(scenario=scenario)
    return BlockRbc(exposures=x, by_issuer=by_issuer, levels=_authorized_control_level(x, by_issuer, rules, factors))


def rbc_result(blocks: Dict[str, BlockRbc], rows: Dict[str, pd.DataFrame], rules: RbcRules, factors: RbcFactors,
               admission: AdmissionRules) -> RbcResult:
    """Step R6 for a finished run: `rows` are each scenario's ALM rows, with the final surplus."""
    pieces: List[pd.DataFrame] = []
    for name, block in blocks.items():
        at = rows[name].iloc[block.exposures["month"].to_numpy()].reset_index(drop=True)
        nothing = pd.Series(np.zeros(len(at)))
        pieces.append(block.exposures.assign(
            surplus_before_limits=at["surplus"] + at.get("nonadmitted_imr", nothing) - at.get("admitted_deferred_tax", nothing),
            **{column: at.get(column, nothing) for column in (AssetBalance.IMR.value, DEFERRED_TAX, *REVERSING_COLUMNS)}))
    x = pd.concat(pieces, ignore_index=True)
    levels = pd.concat([b.levels for b in blocks.values()], ignore_index=True)
    return RbcResult(frame=_with_capital(levels, x, rules, admission), exposures=x, rules=rules, factors=factors, admission=admission,
                     by_issuer=pd.concat([b.by_issuer for b in blocks.values()], ignore_index=True))


def combine_rbc(blocks: Sequence[RbcResult], rules: Optional[RbcRules] = None) -> RbcResult:
    """The risk-based capital of several blocks held in one company.

    Their exposures and balance sheets are added up and the formula applied to the total, so the
    risks offset between blocks and the larger amounts take lower factors. The limits on deferred
    tax and a negative IMR apply to the total too, so more of them may count than block by block.
    The blocks need the same scenarios, dates and factors. `rules` sets what depends on the company (issuers,
    the actuarial opinion, company totals, target); by default the first block's, with the issuers of
    all the blocks added up, which counts a name held by two blocks twice."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError("combine_rbc needs at least one block.")
    keys = ["scenario", "year", "month"]
    first = blocks[0]
    for other in blocks[1:]:
        if (other.factors.year != first.factors.year or other.admission != first.admission
                or not other.exposures[keys].equals(first.exposures[keys])):
            raise ValueError("Blocks can be combined only with the same scenarios, year-ends, factor year and limits on deferred tax and the IMR.")
    added = [c for c in first.exposures.columns if c not in (*keys, "issuers")]
    x = first.exposures.copy()
    x[added] = sum(b.exposures[added] for b in blocks)
    if rules is not None and rules.issuers is not None:
        x["issuers"] = float(rules.issuers)
    else:
        x["issuers"] = sum(b.exposures["issuers"] for b in blocks)                # not known if any block's is not
    # last year's premium and claims are in the exposures already
    rules = rules or replace(first.rules, prior_year_premium=None, prior_year_claims=None)
    by_issuer = pd.concat([b.by_issuer for b in blocks], ignore_index=True).groupby(
        ["scenario", "month", "issuer"], as_index=False, sort=False)[["ranked", "charge"]].sum()
    levels = _authorized_control_level(x, by_issuer, rules, first.factors)
    return RbcResult(frame=_with_capital(levels, x, rules, first.admission), exposures=x, by_issuer=by_issuer, rules=rules,
                     factors=first.factors, admission=first.admission)


def scale_rbc(block: RbcResult, size: float) -> RbcResult:
    """The same block at `size` times its size (0: none of it): what it is charged on and its
    balance sheet grow in proportion, and the formula, whose factors fall with size, is applied again."""
    keys = ["scenario", "year", "month", "issuers"]
    exposures = block.exposures.copy()
    amounts = exposures.columns.drop(keys)
    # FORMULA-MAP: Step C3 — a block at another size: every exposure x size, then the formula.
    exposures[amounts] = exposures[amounts] * size
    if size == 0:
        exposures["issuers"] = 0.0                                                # none of the block brings no issuers
    by_issuer = block.by_issuer.assign(**{name: block.by_issuer[name] * size for name in ("ranked", "charge")})
    return combine_rbc([replace(block, exposures=exposures, by_issuer=by_issuer)])


__all__ = ["ACTION_LEVELS", "BlockRbc", "RBC_YEARS", "RbcResult", "RbcRules", "block_rbc", "combine_rbc", "control_level",
           "insurance_total", "liability_exposures", "rbc_result", "scale_rbc", "year_end_months"]
