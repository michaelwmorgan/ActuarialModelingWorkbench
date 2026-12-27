"""
amw.projection.products
=======================
**The products: what each one's policies pay, and which decrements they have.**

Inputs : nothing. A product is a set of terms, with settings that a run may change.
Calc   : none. Each `Product` says what the engine needs to know:

           - `ltc`: long-term care, which pays a monthly benefit for as long as a claim lasts;
           - `ci`: critical illness, which pays a lump sum when a claim begins;
           - `whole_life`: a level face amount on death or at the maturity age, premiums for life or some years, and the Model #808
             minimum cash value on a lapse;
           - `myga`: a multi-year guaranteed annuity, a single premium credited a rate guaranteed for some years, then renewed;
           - `prt`: pension risk transfer, a group annuity that takes over a plan's pensions, one row a certificate.
Outputs: the products, in `PRODUCT_REGISTRY` under those names.

Upstream  : `engine.terms` and `engine.base` (what a product may say).
Downstream: `ProjectionEngine`, which reads a policy's `product` column.
Back-trace: `docs/methods.md` (products); to add one see `docs/methods.md`.
"""

from __future__ import annotations

from typing import Dict, Sequence

from amw.core import PRODUCT_REGISTRY, AssumptionType, State

from .engine import Product
from .engine.terms import (
    MarketValueAdjustment,
    PayoutAnnuityTerms,
    PolicyValueTerms,
    RenewalCrediting,
    StandardProjectionLapse,
)

#: Illustrative surrender charges by guarantee period (years): replace them with your contract's.
MYGA_SURRENDER_CHARGES = {
    3: (0.09, 0.08, 0.07),
    5: (0.09, 0.08, 0.07, 0.06, 0.05),
    7: (0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03),
    10: (0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01),
}

# What each column of a policy file is taken as where it is blank or missing (`Product.policy_columns`).
_IN_FORCE: Dict[str, str] = {
    "count": "1", "issue_date": "the valuation date less duration_months", "valuation_date": "the folder's", "duration_months": "0",
    "status": "active", "maturity_age": "a year past the last age of the mortality table", "valuation_method": "the reserve basis's",
    "mass_lapse_floor": "the Bermuda rules', by kind of contract",
}
_PREMIUMS: Dict[str, str] = {"annual_premium": "0", "premium_mode": "12 payments a year", "premium_paying_years": "as long as the policy lasts"}
_LIFE_VALUATION: Dict[str, str] = {
    "valuation_interest_rate": "the set's rate for the year of issue", "nonforfeiture_rate": "the set's rate for the year of issue",
}


class LTCProduct(Product):
    """Long-Term Care: active life decremented by mortality, lapse and incidence;
    a duration-indexed continuance benefit while on claim."""

    name = "ltc"
    rbc_class = "long_term_care"
    states = (State.ACTIVE, State.CLAIM, State.LAPSED, State.DEAD)
    benefit_kind = "continuance"
    amount_column = "benefit_monthly"
    policy_columns = {
        **_IN_FORCE, **_PREMIUMS, "gender": "not known, which a table by sex refuses", "underwriting_class": "standard", "benefit_monthly": "0",
        "benefit_period_months": "a lifetime benefit period", "elimination_period_months": "0", "inflation_rider": "0",
        "elimination_once_per_lifetime": "0: every claim serves it", "benefit_restoration_months": "the benefit pool is never restored",
        "claim_duration_months": "0: a claim open at the valuation date began that month",
    }

    def active_decrements(self) -> Sequence[AssumptionType]:
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE, AssumptionType.INCIDENCE)


class CIProduct(Product):
    """Critical Illness: a lump sum paid once at incidence, no continued payments —
    the pay-once-at-duration-0 special case of the same engine."""

    name = "ci"
    rbc_class = "specified_disease"
    states = (State.ACTIVE, State.LAPSED, State.DEAD)
    benefit_kind = "lump_sum"
    amount_column = "benefit_lump_sum"
    policy_columns = {**_IN_FORCE, **_PREMIUMS, "gender": "not known, which a table by sex refuses", "underwriting_class": "standard",
                      "benefit_lump_sum": "0", "inflation_rider": "0"}

    def active_decrements(self) -> Sequence[AssumptionType]:
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE, AssumptionType.INCIDENCE)


class WholeLifeProduct(Product):
    """Whole life insurance: the face amount paid on death in the month after it
    happens, or at the maturity age; premiums payable for life or for
    `premium_paying_years` (`premium_mode` times a year); on a lapse, the
    minimum cash value of the Standard Nonforfeiture Law (Model #808), figured on
    the statutory basis. Policies already reduced paid-up come in with `status`
    `paid_up`. Reserves: CRVM with a deficiency reserve, or VM-20's net premium
    reserve for issues from the basis's `vm20_from_issue_year` (Steps 6d-6i)."""

    name = "whole_life"
    rbc_class = "life"
    states = (State.ACTIVE, State.LAPSED, State.DEAD)
    benefit_kind = "none"
    policy_terms = PolicyValueTerms(death_benefit="face_amount", surrender_value="nonforfeiture_minimum",
                                    maturity_benefit="face_amount")
    amount_column = "face_amount"
    policy_columns = {**_IN_FORCE, **_PREMIUMS, **_LIFE_VALUATION, "gender": "not known, which a table by sex refuses",
                      "smoker_status": "not known, which a table by smoking refuses", "face_amount": "0"}

    def active_decrements(self) -> Sequence[AssumptionType]:
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE)


class MygaProduct(Product):
    """Multi-year guaranteed annuity: a `single_premium` credited a rate
    guaranteed for `guarantee_period_years` (3, 5, 7 or 10). The account value is
    paid on death and at the maturity age; a surrender pays it less the charge for
    the guarantee period, with a market value adjustment unless `has_mva` is 0,
    never below the Model #805 minimum. 10% a year may be withdrawn free, and a
    `tax_qualified` contract pays its required minimum distributions. For the month
    after a guarantee expires the contract can be surrendered for its account
    value; then it renews a year at a time, or for the same term, by `renewal`.
    Lapses follow VM-22's standard projection, and reserves are CARVM. The basis
    needs a `market` path.

    The charges (`MYGA_SURRENDER_CHARGES`), the 0.25% in the adjustment and the
    renewal spread of 1% are illustrative; subclass this with your contract's."""

    name = "myga"
    states = (State.ACTIVE, State.LAPSED, State.DEAD)
    benefit_kind = "none"
    acquisition_expense_class = "annuity"
    rbc_class = "deferred_annuity"
    policy_terms = PolicyValueTerms(
        death_benefit="account_value", surrender_value="account_value", maturity_benefit="account_value",
        surrender_charges=MYGA_SURRENDER_CHARGES, expiry_window=True, free_withdrawal=0.10, nonforfeiture_minimum=True,
        renewal_crediting=RenewalCrediting(tenor_years=5.0, spread=0.01),
        market_value_adjustment=MarketValueAdjustment(spread=0.0025), dynamic_lapse=StandardProjectionLapse(),
    )
    amount_column = "account_value"
    policy_columns = {
        **_IN_FORCE, **_PREMIUMS, **_LIFE_VALUATION, "gender": "not known, which a table by sex refuses", "single_premium": "0",
        "account_value": "0, for a contract issued on the valuation date only", "credited_rate": "0", "guarantee_period_years": "0",
        "minimum_credited_rate": "the Model #805 rate", "nonforfeiture_rate": "the Model #805 rate",
        "nonforfeiture_amount": "estimated from the single premium", "renewal": "annual", "has_mva": "1: it has a market value adjustment",
        "market_rate_at_issue": "needed with a market value adjustment", "tax_qualified": "0", "date_of_birth": "from the issue age",
        "valuation_plan_type": "B with a market value adjustment, else C",
    }

    def active_decrements(self) -> Sequence[AssumptionType]:
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE)


class PrtProduct(Product):
    """Pension risk transfer: a group annuity bought with a single premium that pays
    the pensions of a plan's members, one model point a certificate. A member's
    pension is for life only, with a certain period, or joint and survivor at any
    share, level or rising each year. A member not yet retired starts at the age the
    PBGC's tables expect, or takes a lump sum (`lump_sum_share`); if they die before
    that, the spouse is paid half the pension. There is no account value and nothing to
    surrender. Reserves: the present value of future guaranteed benefits on the 1994
    GAR, at the rate for the date of purchase (Steps P1-P9)."""

    name = "prt"
    states = (State.ACTIVE, State.DEAD)
    benefit_kind = "none"
    acquisition_expense_class = "pension_plan"
    rbc_class = "payout_annuity"
    payout_terms = PayoutAnnuityTerms()
    amount_column = "benefit_monthly"
    policy_columns = {
        **{name: blank for name, blank in _IN_FORCE.items() if name not in ("maturity_age", "mass_lapse_floor")},
        "member_status": "needed", "gender": "needed", "date_of_birth": "from the issue age", "collar": "all members together",
        "benefit_monthly": "0",
        "benefit_increase_rate": "0", "benefit_start_date": "in payment, or at the retirement age", "certain_period_years": "0",
        "survivor_percentage": "0", "joint_gender": "the other sex", "joint_date_of_birth": "a husband 3 years older than his wife",
        "married": "0.8 of deferred members", "preretirement_survivor_percentage": "0.5", "normal_retirement_age": "65",
        "unreduced_retirement_age": "the normal age", "earliest_retirement_age": "the unreduced age",
        "expected_retirement_age": "the PBGC's tables", "early_retirement_reduction": "actuarially equivalent", "lump_sum_share": "0",
        "premium_date": "the issue date", "single_premium": "0", "contract_premium": "0",
        "valuation_interest_rate": "the NAIC's published rate, from 2018",
    }

    def active_decrements(self) -> Sequence[AssumptionType]:
        return (AssumptionType.MORTALITY,)


def register_products() -> None:
    """Register the built-in product configs (safe to call more than once)."""
    for cls in (LTCProduct, CIProduct, WholeLifeProduct, MygaProduct, PrtProduct):
        if cls.name not in PRODUCT_REGISTRY:
            PRODUCT_REGISTRY.register(cls.name, cls())


register_products()

__all__ = ["LTCProduct", "CIProduct", "WholeLifeProduct", "MygaProduct", "PrtProduct", "register_products"]
