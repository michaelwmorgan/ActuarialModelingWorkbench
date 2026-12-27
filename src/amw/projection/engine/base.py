"""
amw.projection.engine.base
==========================
**What every step of the liability projection shares: the `Product`, and the arrays that the steps hand each other.**

Inputs : nothing.
Calc   : none.
Outputs: `Product`, which each product fills in; and containers of `(policies x months)` arrays: decrement rates, active lives,
         benefit design, claims and cash flows.

Upstream  : `terms` (the terms of life, annuity and pension products), `amw.projection.claim_curves`.
Downstream: every module of this package; `amw.projection.products`.
Back-trace: `docs/methods.md` (adding a product).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from amw.core import (
    AssumptionType,
    State,
)
from amw.projection.claim_curves import ClaimCurves, ClaimWindowAdjustment

from .terms import PayoutAnnuityTerms, PolicyValueTerms


class Product(ABC):
    """What the engine needs to know about a product: the states a policy can be in, what makes it
    leave them, and what it pays. The products themselves are in `amw.projection.products`."""

    name: str
    states: Tuple[State, ...] = (State.ACTIVE, State.CLAIM, State.LAPSED, State.DEAD)
    #: What a claim pays: "continuance", a benefit each month it lasts (LTC); "lump_sum", once when it
    #: begins (CI); "both"; or "none" (life and annuity products).
    benefit_kind: str = "continuance"
    #: What a life or annuity product pays on each exit and how its account value
    #: builds up (Steps 2b and 2c). `None` (LTC, CI): no such benefits.
    policy_terms: Optional[PolicyValueTerms] = None
    #: For a payout annuity, an income to a member and a survivor (Steps P1-P9):
    #: what it assumes where the census record is blank. `None`: any other product.
    payout_terms: Optional[PayoutAnnuityTerms] = None
    #: The class of contract that sets the share of premium the tax law has a company
    #: deduct over 15 years (Step T2): `annuity`, `group_life`, `other` (other life
    #: insurance and guaranteed renewable health, long-term care included) or
    #: `pension_plan` (exempt).
    acquisition_expense_class: str = "other"
    #: The line of business in the risk-based capital formula (Step R2): one of `RBC_CLASSES`.
    #: Needed only on a basis with `rbc_exposures`.
    rbc_class: str = ""
    #: The columns of a policy file the product reads (beside `model_point_id`, `product` and
    #: `issue_age`), each with what a blank or a missing one is taken as, and the column with the
    #: amount a policy is for. `amw.runner.review` checks a company's files against them.
    policy_columns: Mapping[str, str] = {}
    amount_column: str = ""

    @abstractmethod
    def active_decrements(self) -> Sequence[AssumptionType]:
        """Assumption types that decrement ACTIVE (e.g. mortality, lapse, incidence)."""

    @property
    def pays_while_on_claim(self) -> bool:
        """A monthly benefit for as long as a claim lasts, within the elimination and benefit periods."""
        return self.benefit_kind in ("continuance", "both")

    @property
    def pays_when_claim_begins(self) -> bool:
        """A lump sum in the month a claim begins."""
        return self.benefit_kind in ("lump_sum", "both")


@dataclass
class _DecrementArrays:
    mortality: np.ndarray
    lapse: np.ndarray
    incidence: np.ndarray
    # Each policy's own projection length, when it ends before the batch's grid
    # does: the from-issue reserve projection runs each in-force policy from issue
    # to the valuation horizon (Step 6b). Every monthly stream depends only on
    # earlier months, so only the averages taken over the whole projection (the
    # recovery walk's average months used, Step 4b) need it. `None`: the grid.
    months_projected: Optional[np.ndarray] = None
    # 1.0 from the month each policy reaches its maturity age (Step 2): active
    # lives in force then leave as maturities. `None`: no policy has a maturity age.
    maturity: Optional[np.ndarray] = None


@dataclass
class _ActiveLifeArrays:
    active: np.ndarray
    new_claims: np.ndarray
    dead: np.ndarray
    lapsed: np.ndarray
    # Cumulative maturities by each month, including those at its start (Step 2).
    # `None`: no maturities.
    matured: Optional[np.ndarray] = None


@dataclass
class _OpenClaimArrays:
    """Claims already open at the valuation date (Step 3c), by policy and month.

    `lives` is the count on claim at the start and `duration` their months since
    disablement then. `on_claim` and `benefit` are those claims' own lives on
    claim and payments each month; `recoveries` the lives among them returning
    to active at the end of each month (zero without a recovery assumption)."""

    lives: np.ndarray
    duration: np.ndarray
    on_claim: np.ndarray
    benefit: np.ndarray
    recoveries: np.ndarray


@dataclass
class _BenefitDesign:
    elimination: np.ndarray
    benefit_period: np.ndarray
    benefit_monthly: np.ndarray
    benefit_lump_sum: np.ndarray
    # The factor on the monthly benefit at each payment month: benefit inflation,
    # and 0 from the maturity age on, when no claim pays (Step 3).
    inflation_factor: np.ndarray
    claim_curves: ClaimCurves            # the curves claims run off along (Step 3a)
    open_claims: Optional[_OpenClaimArrays] = None  # claims open at the valuation date, if any
    # Benefit-pool terms for a claim made again after a recovery (Step 4b):
    elimination_once: Optional[np.ndarray] = None    # by policy, True: elimination period served once per lifetime
    restoration_months: Optional[np.ndarray] = None  # by policy, months claim-free before the pool is restored (inf = never)
    # 1.0 from the month each policy reaches its maturity age (Step 2), when every
    # claim ends too (Step 3). `None`: no policy reaches it within the projection.
    maturity: Optional[np.ndarray] = None


@dataclass
class _ClaimArrays:
    benefit: np.ndarray
    on_claim: np.ndarray
    # Re-claims whose payment window differs from the first claim's (Step 4b);
    # empty without recovery. The reserves value the same difference.
    window_adjustments: Tuple[ClaimWindowAdjustment, ...] = ()


@dataclass
class _CashflowArrays:
    premium: np.ndarray
    commission: np.ndarray
    maintenance_expense: np.ndarray
    claim_expense: np.ndarray
    net_cash_flow: np.ndarray
    premium_due: np.ndarray  # the share of a year's premium one active life pays each month (Step 5b)
