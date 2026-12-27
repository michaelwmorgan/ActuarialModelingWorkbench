"""
amw.projection.engine.terms
===========================
**What the contract of a life, annuity or pension product may say.**

Inputs : nothing.
Calc   : none.
Outputs: `PolicyValueTerms`, for a product with an account or cash value: what is paid on each exit, how the account builds up, and how
         the credited rate, lapses and surrender value respond to market interest rates (`RenewalCrediting`, `DynamicLapse`,
         `StandardProjectionLapse`, `MarketValueAdjustment`). `PayoutAnnuityTerms`, for one that pays an income.

A `Product` carries one or the other (`Product.policy_terms`, `Product.payout_terms`). Long-term care and critical illness have neither.

Upstream  : nothing.
Downstream: `amw.projection.products`, which fills them in; `life` and the modules it uses (Steps 1c-2d); `payout_census` (Step P1).
Back-trace: `docs/formula-map.md` Steps 1c, 1e, 1f, 2b, 2c, 2d and P1; `docs/methods.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Union

DEATH_BENEFITS = ("none", "face_amount", "account_value", "greater_of")
SURRENDER_VALUES = ("none", "cash_value_table", "nonforfeiture_minimum", "account_value")
MATURITY_BENEFITS = ("none", "face_amount", "account_value")


@dataclass(frozen=True)
class RenewalCrediting:
    """How the credited rate renews once the guarantee period ends (Step 1c).

    A contract that renews annually has its credited rate reset at each policy
    anniversary after its `guarantee_period_years` to the market rate at
    `tenor_years` (the basis's `market` path) less `spread`, never below the
    policy's `minimum_credited_rate`, and held for the policy year. One that
    renews for the same term (`renewal` of `same_term`, Step 1e) is reset when
    each new guarantee starts, to the market rate at the guarantee's length less
    `spread`, and held for the guarantee."""

    tenor_years: float = 5.0
    spread: float = 0.01


@dataclass(frozen=True)
class DynamicLapse:
    """Lapses that respond to the gap between a competitor's rate and the credited
    rate (Step 1c).

    The competitor rate is the market rate at `tenor_years` plus
    `competitor_spread`. The base lapse rate is multiplied by a factor read off
    the straight lines through the points (`gaps[k]`, `factors[k]`) (held flat
    beyond the first and last), kept between `floor` and `cap`. With
    `only_after_surrender_charges`, the factor applies only once the surrender
    charges have run off."""

    gaps: Tuple[float, ...] = (-0.01, 0.0, 0.01, 0.03)
    factors: Tuple[float, ...] = (0.8, 1.0, 1.5, 3.0)
    floor: float = 0.5
    cap: float = 3.0
    tenor_years: float = 5.0
    competitor_spread: float = 0.0
    only_after_surrender_charges: bool = False

    def __post_init__(self) -> None:
        if len(self.gaps) != len(self.factors) or not self.gaps:
            raise ValueError("DynamicLapse: give one factor per gap.")
        if any(b <= a for a, b in zip(self.gaps, self.gaps[1:])):
            raise ValueError("DynamicLapse: gaps must be increasing.")


@dataclass(frozen=True)
class StandardProjectionLapse:
    """Full surrenders by the formula of VM-22's standard projection for fixed
    deferred annuities without living benefits (Section 6.C.5, Table 6.5; Step 1f):

        surrender rate = base x GMIR factor + rate factor x MVA factor

    The base rate is the assumption set's `lapse` table, by years from the end of
    the surrender charges and whether a guarantee is running or has just expired.
    The rate factor compares the credited rate with a competitor's: the Treasury
    rate at the tenor for the guarantee's length plus `competitor_spread` (half
    the A and half the AA corporate spread), less a `buffer` before the
    policyholder reacts. It shrinks with the loss on surrender and is nil while a
    market value adjustment applies. The total is kept between `lowest` and
    `highest`. The rate of a year that follows a guarantee's expiry is taken
    whole in its first month, when the contract's window is open."""

    competitor_spread: float = 0.0065
    buffer: float = 0.005
    lowest: float = 0.005
    highest: float = 0.90


@dataclass(frozen=True)
class MarketValueAdjustment:
    """A market value adjustment on surrender during the guarantee period
    (Step 1c): `MVA = ((1 + I) / (1 + J + spread))^n - 1`, with `I` the index rate
    when the guarantee started (the model point's `market_rate_at_issue`), `J` the
    market rate now at the guarantee's remaining term (or at `tenor_years` when
    given) and `n` the years left in the guarantee. None once the guarantee has
    ended, and none on a contract whose `has_mva` is 0."""

    spread: float = 0.0025
    tenor_years: Optional[float] = None


@dataclass(frozen=True)
class PolicyValueTerms:
    """What a life or annuity policy pays on each exit, and its account value.

    Parameters
    ----------
    death_benefit
        Paid on a death: `"face_amount"` (the model point's `face_amount`),
        `"account_value"`, `"greater_of"` the two, or `"none"`.
    surrender_value
        Paid on a lapse: `"cash_value_table"` (`cash_values` per 1 of face),
        `"nonforfeiture_minimum"` (the Model #808 minimum cash value, computed on
        the statutory nonforfeiture basis, Step 6g), `"account_value"` (the
        account value less the surrender charge, Step 2c), or `"none"`.
    maturity_benefit
        Paid to the lives still in force at the maturity age: `"face_amount"`
        (an endowment), `"account_value"`, or `"none"`.
    cash_values
        For `"cash_value_table"`: the cash value per 1 of face at the end of each
        policy year, a table with `issue_age` and `policy_year` axes (and any
        model-point columns, such as `gender`). It is 0 at issue and runs in a
        straight line between policy anniversaries.
    surrender_charges
        The surrender charge as a share of the account value in policy years
        1, 2, 3, ...; none after the last one given. A product sold with several
        guarantee periods gives one schedule for each, `{years: charges}`, read at
        the policy's `guarantee_period_years`. On a contract that renews for the
        same term the schedule starts again with each guarantee (Step 1e).
    expiry_window
        Whether a contract can be surrendered with no charge and no market value
        adjustment in the month after a guarantee expires (Step 1e).
    free_withdrawal
        The share of the account value that may be withdrawn each year with no
        surrender charge. Partial withdrawals (the basis's `partial_withdrawal`
        rates) are capped at it, except a required minimum distribution (Step 2d).
    nonforfeiture_minimum
        Floor the cash surrender value at the Model #805 minimum nonforfeiture
        amount: 87.5% of premiums less a $50 yearly charge and withdrawals,
        accumulated at the policy's nonforfeiture rate (Step 6j).
    renewal_crediting, dynamic_lapse, market_value_adjustment
        Terms that read market interest rates (Steps 1c and 1f): the projection's
        basis then needs a `market` path. `dynamic_lapse` is either a
        `DynamicLapse` (a factor on the base lapse rate) or a
        `StandardProjectionLapse` (VM-22's formula).
    """

    death_benefit: str = "none"
    surrender_value: str = "none"
    maturity_benefit: str = "none"
    cash_values: Optional[object] = None
    surrender_charges: Union[Tuple[float, ...], Mapping[int, Tuple[float, ...]]] = ()
    expiry_window: bool = False
    free_withdrawal: float = 0.0
    nonforfeiture_minimum: bool = False
    renewal_crediting: Optional[RenewalCrediting] = None
    dynamic_lapse: Union[DynamicLapse, StandardProjectionLapse, None] = None
    market_value_adjustment: Optional[MarketValueAdjustment] = None

    def __post_init__(self) -> None:
        for value, allowed, name in ((self.death_benefit, DEATH_BENEFITS, "death_benefit"),
                                     (self.surrender_value, SURRENDER_VALUES, "surrender_value"),
                                     (self.maturity_benefit, MATURITY_BENEFITS, "maturity_benefit")):
            if value not in allowed:
                raise ValueError(f"PolicyValueTerms.{name} must be one of {allowed}, not {value!r}.")
        if self.surrender_value == "cash_value_table" and self.cash_values is None:
            raise ValueError("PolicyValueTerms: a cash_value_table surrender value needs `cash_values`.")
        charges = self.surrender_charges
        if isinstance(charges, Mapping):
            charges = {int(years): tuple(float(c) for c in schedule) for years, schedule in charges.items()}
        else:
            charges = tuple(float(c) for c in charges)
        object.__setattr__(self, "surrender_charges", charges)

    @property
    def rate_sensitive(self) -> bool:
        """Whether any term reads market interest rates (Step 1c)."""
        return any(t is not None for t in (self.renewal_crediting, self.dynamic_lapse, self.market_value_adjustment))

    @property
    def uses_account_value(self) -> bool:
        """Whether the policy carries an account value (Step 2c)."""
        return (self.surrender_value == "account_value" or self.maturity_benefit == "account_value"
                or self.death_benefit in ("account_value", "greater_of"))


@dataclass(frozen=True)
class PayoutAnnuityTerms:
    """What a payout annuity assumes where a certificate's census record is blank
    (Step P1).

    Parameters
    ----------
    married_share
        The share of members not yet in payment who have a spouse, when the record
        does not say (`married`) and names no joint annuitant.
    spouse_age_gap_years
        How many years older a husband is than his wife, when the spouse's date of
        birth is not given.
    preretirement_survivor_share
        The share of the member's pension paid to a spouse when the member dies
        before retiring. 50% is the least a US plan may give (Internal Revenue Code
        Section 417(c)); the record's `preretirement_survivor_percentage` overrides it.
    """

    married_share: float = 0.80
    spouse_age_gap_years: float = 3.0
    preretirement_survivor_share: float = 0.50


__all__ = [
    "DEATH_BENEFITS",
    "MATURITY_BENEFITS",
    "SURRENDER_VALUES",
    "DynamicLapse",
    "MarketValueAdjustment",
    "PayoutAnnuityTerms",
    "PolicyValueTerms",
    "RenewalCrediting",
    "StandardProjectionLapse",
]
