"""
amw.core.result
===============
**`ProjectionResult`: what the liability projection gives, one row for each model point and month.**

Inputs : the engine's columns: cash flows, reserves, policy values, lives in each state, and items for tax and capital.
Calc   : amounts are already for all `count` policies of a cell, so any total is a sum of rows. `aggregate` and
         `total_by_month` add up by product, by region or over the whole block.
Outputs: the table, and the names of its columns in `CashFlow`, `ReserveItem`, `Occupancy`, `PolicyValue`, `TaxItem` and
         `RbcItem`, so that every package means the same by each. `net_cash_flow` is the signed total.

Upstream  : `amw.projection.engine.frame`, which fills it.
Downstream: `amw.reporting` (summaries, saved results, Excel) and `amw.runner` (the liability side of an asset-liability run).
Back-trace: `docs/data-dictionary.md` (every column).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

INDEX_COLUMNS = ("model_point_id", "month")


class CashFlow(str, Enum):
    PREMIUM = "premium"                     # + income
    BENEFIT = "benefit"                     # - outgo (claim/benefit payments)
    # Life and annuity exit benefits (Step 2b); only life and annuity products have them.
    DEATH_BENEFIT = "death_benefit"         # - outgo, paid at the end of the month of death
    SURRENDER_BENEFIT = "surrender_benefit" # - outgo, cash surrender value at the end of the month of lapse
    MATURITY_BENEFIT = "maturity_benefit"   # - outgo, paid to the lives in force at the maturity age
    PARTIAL_WITHDRAWAL = "partial_withdrawal"  # - outgo, withdrawn from the account value
    # Payout annuities (Steps P5 and P6); only they have them.
    ANNUITY_PAYMENT = "annuity_payment"     # - outgo, income to members, survivors and beneficiaries
    LUMP_SUM = "lump_sum"                   # - outgo, paid at retirement instead of the income
    COMMISSION = "commission"               # - outgo (renewal commissions and premium taxes)
    MAINT_EXPENSE = "maint_expense"         # - outgo (looking after the policies in force)
    CLAIM_EXPENSE = "claim_expense"         # - outgo (settling claims)
    INVESTMENT_INCOME = "investment_income" # + income on assets/reserves
    RESERVE_INCREASE = "reserve_increase"   # - increase in held reserve
    NET_CASH_FLOW = "net_cash_flow"         # signed total


class ReserveItem(str, Enum):
    ALR = "active_life_reserve"             # active-life / contract reserve
    DLR = "disabled_life_reserve"           # claim reserve
    TOTAL = "total_reserve"                 # ALR + DLR (+ the deficiency reserve)
    # Life insurance only:
    DEFICIENCY = "deficiency_reserve"       # Model #820 Section 8: gross premium below the valuation net premium
    DEFERRED_PREMIUM = "deferred_premium_asset"  # net premiums of the policy year not yet due (an asset)


class Occupancy(str, Enum):
    ACTIVE = "inforce_active"
    CLAIM = "inforce_claim"
    LAPSED = "decrement_lapsed"
    DEAD = "decrement_dead"
    MATURED = "decrement_matured"           # active lives that reached the maturity age
    # Payout annuities: `inforce_active` split by who is paid (Step P4)
    DEFERRED = "inforce_deferred"           # payments have not begun
    IN_PAYMENT = "inforce_in_payment"       # paying the member
    SURVIVOR = "inforce_survivor"           # paying a survivor, or a beneficiary in the certain period


class PolicyValue(str, Enum):
    """Account values and cash values of the policies in force (Step 2c); only
    life and annuity products have them. Balances are at the start of the month,
    before that month's premium, like the reserves."""

    ACCOUNT_VALUE = "account_value"                 # stock: account value of the policies in force
    CASH_SURRENDER_VALUE = "cash_surrender_value"   # stock: what they would be paid on surrender
    INTEREST_CREDITED = "interest_credited"         # flow: interest credited to the account value in the month


class TaxItem(str, Enum):
    """What the federal income tax return needs from each contract (Steps T1 and T2);
    only on a basis with `tax_reserves`."""

    TAX_RESERVE = "tax_reserve"                                  # stock: the reserve deductible for tax
    ACQUISITION_CAPITALIZED = "acquisition_expense_capitalized"  # flow: expenses deducted over 15 years, not now


class RbcItem(str, Enum):
    """What the risk-based capital formula charges on in a life or annuity contract (Step
    R2); only on a basis with `rbc_exposures`. All are balances at the start of the month."""

    AMOUNT_AT_RISK = "net_amount_at_risk"          # life insurance: face amount in force less the reserve
    LOW_RISK = "low_interest_risk_reserve"         # reserve that cannot be surrendered, or at a market value adjusted amount
    MEDIUM_RISK = "medium_interest_risk_reserve"   # ... at book value less a charge of 5% or more
    HIGH_RISK = "high_interest_risk_reserve"       # ... at book value less a smaller charge, or none


CASHFLOW_COLUMNS = tuple(c.value for c in CashFlow)
#: What is paid to policyholders, members and their beneficiaries; a product has only some of these.
BENEFIT_COLUMNS = tuple(c.value for c in (
    CashFlow.BENEFIT, CashFlow.DEATH_BENEFIT, CashFlow.SURRENDER_BENEFIT, CashFlow.MATURITY_BENEFIT,
    CashFlow.PARTIAL_WITHDRAWAL, CashFlow.ANNUITY_PAYMENT, CashFlow.LUMP_SUM))
RESERVE_COLUMNS = tuple(r.value for r in ReserveItem)
OCCUPANCY_COLUMNS = tuple(o.value for o in Occupancy)
POLICY_VALUE_COLUMNS = tuple(v.value for v in PolicyValue)
TAX_COLUMNS = tuple(i.value for i in TaxItem)
RBC_COLUMNS = tuple(i.value for i in RbcItem)
#: The policy-value balances (summed across policies, not over months).
POLICY_VALUE_STOCKS = (PolicyValue.ACCOUNT_VALUE.value, PolicyValue.CASH_SURRENDER_VALUE.value)
VALUE_COLUMNS = (CASHFLOW_COLUMNS + RESERVE_COLUMNS + OCCUPANCY_COLUMNS + POLICY_VALUE_COLUMNS + TAX_COLUMNS
                 + RBC_COLUMNS)


#: What a run records about its block for the balance sheet, tax and capital steps: the date
#: it was valued at (when every policy has the same one), the acquisition expenses capitalized
#: in past tax years, its line of business and last year's premium.
BLOCK_DETAILS = ("valuation_date", "acquisition_expense_by_year", "rbc_class", "premium_in_prior_year")


def run_details(projection: Any) -> Dict[str, Any]:
    """What a projection recorded about itself: a `ProjectionResult`'s `meta`, or the `attrs` of
    a run that kept only totals (`ProjectionEngine.project_segments`). Empty for a table from elsewhere."""
    return dict(getattr(projection, "meta", None) or getattr(projection, "attrs", None) or {})


@dataclass
class ProjectionResult:
    """Projection output for one basis/scenario.

    Parameters
    ----------
    frame
        The results table: `model_point_id` and `month` plus any subset of the
        standard value columns. Each value column is already scaled by
        model-point `count`, so rows sum cleanly across model points.
    basis, scenario
        Identify the run; carried onto aggregations and into the results store.
    meta
        Free-form run metadata (horizon, product mix, assumption-set name, ...).
    """

    frame: pd.DataFrame
    basis: str
    scenario: str = "base"
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [c for c in INDEX_COLUMNS if c not in self.frame.columns]
        if missing:
            raise ValueError(f"ProjectionResult.frame missing index columns: {missing}")

    # ------------------------------------------------------------------
    @property
    def value_columns(self) -> List[str]:
        return [c for c in self.frame.columns if c in VALUE_COLUMNS]

    def aggregate(
        self,
        by: Optional[Sequence[str]] = None,
        items: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Sum value columns over model points, grouped by `by` and `month`.

        `by` is a list of segment columns present in `frame` (e.g.
        `["product", "region"]`). With `by=None` this collapses to portfolio
        totals by month — the headline projection. `items` optionally restricts
        which value columns are returned.
        """
        cols = list(items) if items else self.value_columns
        group_keys = (list(by) if by else []) + ["month"]
        missing = [k for k in group_keys if k not in self.frame.columns]
        if missing:
            raise KeyError(f"aggregate(): grouping columns not in frame: {missing}")
        return (
            self.frame.groupby(group_keys, observed=True)[cols]
            .sum()
            .reset_index()
            .sort_values(group_keys)
            .reset_index(drop=True)
        )

    def total_by_month(self, items: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Portfolio totals by month (shorthand for `aggregate(by=None)`)."""
        return self.aggregate(by=None, items=items)

    @classmethod
    def concat(cls, results: Iterable["ProjectionResult"]) -> "ProjectionResult":
        """Stack results that share a basis/scenario into one (used when a large
        run is projected in batches of policies)."""
        results = list(results)
        if not results:
            raise ValueError("concat() requires at least one ProjectionResult.")
        basis = results[0].basis
        scenario = results[0].scenario
        if any(r.basis != basis or r.scenario != scenario for r in results):
            raise ValueError("concat() requires matching basis/scenario across results.")
        frame = pd.concat([r.frame for r in results], ignore_index=True)
        meta = {"chunks": len(results), **results[0].meta}
        return cls(frame=frame, basis=basis, scenario=scenario, meta=meta)

    def __repr__(self) -> str:
        n_mp = self.frame["model_point_id"].nunique()
        months = self.frame["month"].max() if len(self.frame) else 0
        return (
            f"ProjectionResult(basis={self.basis!r}, scenario={self.scenario!r}, "
            f"model_points={n_mp}, horizon_months={months})"
        )
