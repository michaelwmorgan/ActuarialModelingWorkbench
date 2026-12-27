"""
amw.core.basis
==============
**A `Basis`: the assumptions, reserve method and discount curve that a projection runs on.**

Inputs : a `RateProvider`, which answers what the rate is for these policies in these months; a `DiscountCurve`; and options such as
         multiples of an assumption, expenses, a basis for reserves, tax reserves and the market's interest rates.
Calc   : none. The engine reads everything it needs from this one object, so the same code gives every view of a block:
           - *best estimate*: current assumptions, with reserves held on a statutory basis (`Basis.reserve_basis`);
           - *statutory*: prescribed tables, the highest valuation interest rate and a preliminary term method;
           - *a stress*: the best estimate with `overlays` (`{"incidence": 1.10}` is 10% more claims) or another curve.
Outputs: `Basis`, and the parts it is made of: `PolicyExpense`, `TaxReserveRules`, `LapseStress`, `AssumptionType`, `ValuationMethod`.

`ConstantRateProvider` gives one rate for every policy and month: for checks by hand, and in the tests.

Upstream  : `amw.assumptions.build_basis`, which makes one from an assumption set.
Downstream: every step of `amw.projection`; `amw.runner`, which changes one for shocks and what-ifs.
Back-trace: `docs/methods.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, Mapping, Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .claim_tables import CLAIM_DURATION, ClaimTables
from .discount import DiscountCurve
from .limits import AMOUNT, MULTIPLE, RATE, SHARE, Number, check_limits, check_number
from .market import MarketRates
from .rate_table import RateTable


class BasisKind(str, Enum):
    STATUTORY = "statutory"
    BEST_ESTIMATE = "best_estimate"


class ValuationMethod(str, Enum):
    NONE = "none"                                   # no contract reserve (e.g. pure cash-flow run)
    NET_LEVEL_PREMIUM = "net_level_premium"
    ONE_YEAR_PRELIM_TERM = "one_year_full_preliminary_term"
    TWO_YEAR_PRELIM_TERM = "two_year_preliminary_term"
    GROSS_PREMIUM = "gross_premium_valuation"
    # Life and annuity statutory methods (Standard Valuation Law, Model #820 Sections 5 and 5a)
    CRVM = "commissioners_reserve_valuation_method"
    CARVM = "commissioners_annuity_reserve_valuation_method"
    # VM-20's net premium reserve for life insurance issued under the Valuation Manual
    # (Section 3: CRVM on the 2017 CSO, immediate payment of claims, a cash value floor)
    VM20_NPR = "vm20_net_premium_reserve"


#: How a reserve valued a year at a time (the curtate life and annuity reserves)
#: is held between policy anniversaries: the mean reserve, the mid-terminal
#: reserve, or the terminal reserve interpolated to the exact month.
RESERVE_TIMINGS = ("mean", "mid_terminal", "interpolated")

#: When the statutory reserve on a pension not yet in payment takes it to start
#: (Step P7): at the age that gives the greatest present value, at the normal
#: retirement age, or at the age the member is expected to retire.
DEFERRED_RETIREMENT_AGES = ("greatest", "normal", "expected")


class AssumptionType(str, Enum):
    """The assumptions a basis is made of, by the name an assumption set's manifest gives
    them. A stress (`Basis.overlays`) multiplies any of them but the claim costs, which are
    the statutory reserve's."""

    MORTALITY = "mortality"           # active -> dead, a year
    LAPSE = "lapse"                   # active -> lapsed, a year
    INCIDENCE = "incidence"           # active -> claim, a year
    CLAIM_RECOVERY = "claim_recovery"    # claim -> active, a month, by claim duration
    CLAIM_MORTALITY = "claim_mortality"  # claim -> dead, a month, by claim duration
    CONTINUANCE = "continuance"       # instead of those two: share of claims still open; as a stress, a multiple of claim payments
    RECOVERY = "recovery"             # with a continuance table: share of claim terminations that recover
    RECLAIM = "reclaim"               # a stress only: incidence multiple for lives who recovered after benefits began
    CLAIM_COST = "claim_cost"         # expected claims a month per active life (the tabular claim-cost reserve)
    PARTIAL_WITHDRAWAL = "partial_withdrawal"  # share of the account value withdrawn a year


def assumption_multiples(given: Mapping[str, float]) -> Dict[AssumptionType, float]:
    """Multiples of best estimate assumptions by name (`{"mortality": 1.1}`: 10% more deaths), as
    `Basis.overlays` takes them. A name that no projection reads is refused, since the multiple
    would be ignored, and so is one that looks like a percentage."""
    known = [a.value for a in AssumptionType if a is not AssumptionType.CLAIM_COST]
    unknown = [str(name) for name in given if name not in known]
    if unknown:
        raise ValueError(f"no projection reads the assumption {unknown}. A multiple can be of {known}.")
    for name, multiple in given.items():
        check_number(AssumptionType(name).value, multiple, MULTIPLE)
    return {AssumptionType(name): float(multiple) for name, multiple in given.items()}


@runtime_checkable
class RateProvider(Protocol):
    """Anything that can supply assumption rates for a batch of model points.

    The table-backed providers are in `amw.assumptions`. The engine never touches a table
    itself: it asks the provider, so every rate comes through one door.
    """

    def rate_grid(
        self,
        assumption: AssumptionType,
        model_points: pd.DataFrame,
        grid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """The **monthly** rates of an active-life decrement (mortality, lapse, incidence),
        `(policies x months)`, on the timing grid of `amw.core.duration_grid`."""
        ...

    def claim_tables(self) -> ClaimTables:
        """How claims run off, by claim duration (`amw.core.claim_tables`)."""
        ...


@dataclass
class ConstantRateProvider:
    """The simplest possible assumption source: one flat monthly rate per assumption.

    For checking a calculation by hand without the real assumption tables. `continuance` is
    the share of claims still open by claim duration (default: a claim pays once, at
    duration 0) and `recovery_share` the share of claim terminations that recover (default:
    none)."""

    rates: Dict[AssumptionType, float] = field(default_factory=dict)
    continuance: Optional[np.ndarray] = None
    recovery_share: Optional[np.ndarray] = None

    def rate_grid(
        self,
        assumption: AssumptionType,
        model_points: pd.DataFrame,
        grid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """The same flat rate for every policy and month."""
        return np.full((len(model_points), np.asarray(grid["attained_age"]).shape[1]), float(self.rates.get(assumption, 0.0)))

    def claim_tables(self) -> ClaimTables:
        """The curves given, as tables by claim duration only."""
        def table(name: str, values) -> RateTable:
            values = np.asarray(values, dtype=float).ravel()
            return RateTable(name, values, {CLAIM_DURATION: np.arange(len(values))})
        return ClaimTables(table("continuance", np.ones(1) if self.continuance is None else self.continuance),
                           None if self.recovery_share is None else table("recovery", self.recovery_share))


@dataclass(frozen=True)
class PolicyExpense:
    """What it costs to look after a policy (Step 5; payout annuities, Step P9).

    - `per_policy`: dollars a year for each policy or certificate in force, on claim or
      not, growing with `inflation` each projection year. They are dollars of `base_year`,
      grown to the valuation year first, or of the valuation date when it is `None`.
    - `share_of_premium`: renewal commissions and premium taxes, as a share of premium.
    - `share_of_claims`: settling long-term care and critical illness claims, as a share of
      the benefits paid.
    - `share_of_account_value`: a share a year of a deferred annuity's account value.
    - `share_of_future_benefits`: a share a year of the present value of a payout annuity's
      payments still to come.
    """

    per_policy: float
    inflation: float = 0.025
    base_year: Optional[int] = None
    share_of_premium: float = 0.0
    share_of_claims: float = 0.0
    share_of_account_value: float = 0.0
    share_of_future_benefits: float = 0.0

    def __post_init__(self) -> None:
        check_limits(self, {"per_policy": AMOUNT, "inflation": Number(-0.10, 0.25, "a rate a year as a fraction, such as 0.025 for 2.5%"),
                            "base_year": Number(1900, 2200, "a year such as 2015"), "share_of_premium": SHARE, "share_of_claims": SHARE,
                            "share_of_account_value": RATE, "share_of_future_benefits": RATE})


@dataclass(frozen=True)
class LapseStress:
    """A stress on the best estimate lapse rates from projection month `from_month` on (Step
    1g), as the Bermuda Monetary Authority's lapse charge has them.

    `multiple` scales the annual rates, withdrawals of part of an account value included, for
    good. With `mass_multiple`, the policies in force lapse for 12 months at that many times
    their annual rate instead, or at the model point's `mass_lapse_floor` when that is higher,
    and then go back to their own rates. The base rates are stressed: a formula that moves
    them with interest rates works on the stressed rate."""

    multiple: float = 1.0
    mass_multiple: Optional[float] = None
    from_month: int = 0

    def __post_init__(self) -> None:
        if self.multiple < 0 or (self.mass_multiple is not None and self.mass_multiple < 0) or self.from_month < 0:
            raise ValueError("LapseStress: the multiples and from_month cannot be negative.")


@dataclass(frozen=True)
class TaxReserveRules:
    """How a contract's federal income tax reserve comes from its statutory reserve
    (Step T1; Internal Revenue Code Sections 807(d) and 811(d))."""

    # The share of the statutory reserve a company may deduct, when it is more than the
    # contract's surrender value (Section 807(d)(1)(A)).
    statutory_share: float = 0.9281
    # The same for the reserve on claims in payment (long-term care). The law does not
    # settle whether a claim reserve takes the 92.81%; 1.0 deducts it in full.
    claim_reserve_share: float = 0.9281
    # Interest guaranteed above the contract's valuation rate counts only to the end of
    # the tax year (Section 811(d)).
    limit_guaranteed_interest: bool = True

    def __post_init__(self) -> None:
        for name in ("statutory_share", "claim_reserve_share"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"TaxReserveRules.{name} must be more than 0 and at most 1.")


@dataclass
class Basis:
    """A complete projection/valuation basis."""

    name: str
    kind: BasisKind = BasisKind.BEST_ESTIMATE
    provider: RateProvider = field(default_factory=ConstantRateProvider)
    valuation_method: ValuationMethod = ValuationMethod.GROSS_PREMIUM
    discount: DiscountCurve = field(default_factory=DiscountCurve)
    # Optional locked-in valuation basis used for held reserves. When set, the
    # projection cash flows still use this basis's provider, but ALR/DLR/held
    # reserve balances are computed with `reserve_basis` assumptions and method.
    reserve_basis: Optional["Basis"] = None
    # Multiplicative stress overlays applied to best-estimate assumptions, by name.
    overlays: Dict[AssumptionType, float] = field(default_factory=dict)
    # When True, this basis holds its contract reserve on **tabular claim costs**, the
    # usual statutory method: the benefit is active lives x a claim cost by age. When
    # False, it is built up from incidence and how long claims last. The cash-flow
    # projection is the same either way.
    claim_cost_reserve: bool = False
    # How the life and annuity products' curtate statutory reserves are held
    # between anniversaries: one of `RESERVE_TIMINGS` ("mean" by default).
    reserve_timing: str = "mean"
    # The market interest rates that rate-sensitive policyholder behaviour and
    # crediting read (a deferred annuity's renewal credited rate, dynamic lapse,
    # market value adjustment; Step 1c). `amw.runner.market_rates` builds one
    # from an economic scenario. `None`: no market path, and a product with
    # rate-sensitive terms cannot be projected.
    market: Optional[MarketRates] = None
    # Life insurance reserves value death claims as paid when they happen (deaths
    # spread evenly through the year: the death benefit present values times
    # i / delta), not at the end of the policy year. VM-20 Section 3.C.4 requires
    # it in the net premium reserve, which holds it whatever this says.
    immediate_payment_of_claims: bool = True
    # Life policies issued in or after this year are valued under VM-20 (its net
    # premium reserve) instead of the basis's method (CRVM), unless the company
    # files the Life PBR Exemption (`life_pbr_exempt`, Valuation Manual Section II,
    # Subsection 1.G). `None`: VM-20 applies to no policy.
    vm20_from_issue_year: Optional[int] = None
    life_pbr_exempt: bool = False
    # Annuities issued in or after this year are valued under VM-22 (principle-based
    # reserves). VM-22 is in force for issues from 2026, and a company may elect the
    # old standard (CARVM) for the first three years, so the annuity set says 2029
    # (Valuation Manual VM-22 Section 2.B). CARVM still values an annuity issued
    # after it when the company has the annuity PBR exemption (`annuity_pbr_exempt`,
    # Valuation Manual Section II, Subsection 2.D), or its group passes VM-22's
    # stochastic exclusion test (`vm22_exclusion_test_passed`, Section 7). `None`:
    # VM-22 applies to no contract.
    vm22_from_issue_year: Optional[int] = None
    annuity_pbr_exempt: bool = False
    vm22_exclusion_test_passed: bool = False
    # A longevity stress: deaths fall by this much more each year from the valuation
    # date than the mortality table's own improvement scale has them (0.01: every
    # rate 1% lower after a year, 2% after two). It applies with the overlays (Step 1).
    mortality_improvement: float = 0.0
    # When the statutory reserve takes a deferred pension to start (`DEFERRED_RETIREMENT_AGES`).
    deferred_retirement_age: str = "greatest"
    # What it costs to look after a policy (Step 5). `None`: no expenses.
    policy_expense: Optional[PolicyExpense] = None
    # A stress on the lapse rates from a given month on. `None`: none.
    lapse_stress: Optional[LapseStress] = None
    # Report each contract's federal income tax reserve beside its statutory one, and the
    # acquisition expenses the tax law spreads over 15 years (Steps T1 and T2). `None`:
    # neither. The reserve held must be statutory.
    tax_reserves: Optional[TaxReserveRules] = None
    # Report what the risk-based capital formula charges on beside each contract's reserve
    # (Step R2): a life policy's net amount at risk, and an annuity's reserve by its
    # interest rate risk.
    rbc_exposures: bool = False

    def __post_init__(self) -> None:
        if self.reserve_timing not in RESERVE_TIMINGS:
            raise ValueError(f"reserve_timing must be one of {RESERVE_TIMINGS}, not {self.reserve_timing!r}.")
        if self.deferred_retirement_age not in DEFERRED_RETIREMENT_AGES:
            raise ValueError(f"deferred_retirement_age must be one of {DEFERRED_RETIREMENT_AGES}, "
                             f"not {self.deferred_retirement_age!r}.")

    def stressed(self, name: str, overlays: Dict[AssumptionType, float]) -> "Basis":
        """A copy of this basis with its assumptions multiplied by `overlays`, on top of the
        multiples it already has: 0.9 on a basis at 1.05 gives 0.945."""
        # FORMULA-MAP: Step 1 — a stress on an assumption multiplies the multiple the basis already has.
        return replace(self, name=name, overlays={**self.overlays, **{k: v * self.overlays.get(k, 1.0) for k, v in overlays.items()}})
