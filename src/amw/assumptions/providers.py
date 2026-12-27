"""
amw.assumptions.providers
=========================
**From an assumption set to the `Basis` a projection runs on.**

Inputs : an assumption set's tables and settings (`BaseTableLibrary`).
Calc   : a decrement's annual rate is its base table times its modifier tables (select, benefit period, sex, underwriting class
         and so on, capped at 1 after each), turned into a monthly rate.
Outputs: `StatutoryProvider` (prescribed tables) and `BestEstimateProvider` (current experience), and `build_basis`, which puts a
         provider together with the valuation method, interest, expenses, tax rules and locked statutory reserve basis.

Upstream  : `tables` (the set's files), `soa` (published mortality), `valuation_interest`, `treasury`, `income_annuity`,
            `pension`, `required_distributions`.
Downstream: `amw.projection`, which reads every rate through the basis's provider, and everything in `amw.runner`.
Back-trace: `docs/data-dictionary.md` (assumption inputs) and `docs/formula-map.md` Step 1; to add an assumption, table or
            modifier see `docs/methods.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from amw.core import (
    AssumptionType,
    Basis,
    BasisKind,
    ClaimTables,
    DiscountCurve,
    PolicyExpense,
    TaxReserveRules,
    ValuationMethod,
    annual_to_monthly_rate,
    claim_tables_from_rates,
    duration_grid,
    issue_years,
    policy_labels,
)

from .income_annuity import income_annuity_valuation_rate
from .pension import PlanBasis, expected_retirement_age, irs_unisex_mortality
from .required_distributions import required_distribution_share
from .tables import BaseTableLibrary, resolve_coords_grid
from .treasury import treasury_rate
from .valuation_interest import rate_by_issue_year


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

@dataclass
class _TableProvider:
    """What the statutory and best estimate providers share: every rate from the tables of
    one basis (`basis_kind`) of an assumption set."""

    library: BaseTableLibrary
    basis_kind: str
    #: The modifier tables that were left out of a run, and the column each one needs.
    left_out: Dict[str, str] = field(default_factory=dict, init=False, compare=False)

    def rate(self, assumption: AssumptionType, model_points: pd.DataFrame, month: int = 0) -> np.ndarray:
        """One month's monthly rates, one per policy: for checking an assumption by hand."""
        return self.rate_grid(assumption, model_points, duration_grid(model_points, month + 1))[:, -1]

    def rate_grid(
        self,
        assumption: AssumptionType,
        model_points: pd.DataFrame,
        grid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Monthly rates for every policy and projection month, `(policies x months)`, on
        the timing grid of `amw.core.duration_grid`."""
        # FORMULA-MAP: Step 1 — monthly rate = 1 - (1 - annual rate)^(1/12).
        monthly = annual_to_monthly_rate(self.annual_rate_grid(assumption, model_points, grid))
        return np.ascontiguousarray(monthly, dtype=float)

    def annual_rate_grid(
        self,
        assumption: AssumptionType,
        model_points: pd.DataFrame,
        grid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """The annual table rates, base table times modifier tables, on `grid`: before the
        conversion to monthly rates. A valuation that steps a year at a
        time reads them on an annual grid (`amw.core.policy_year_grid`)."""
        if assumption in (AssumptionType.CONTINUANCE, AssumptionType.RECOVERY, AssumptionType.CLAIM_RECOVERY, AssumptionType.CLAIM_MORTALITY):
            raise ValueError(f"{assumption.value} is by claim duration, not projection month: use claim_tables().")
        shape = (len(model_points), int(np.asarray(grid["attained_age"]).shape[1]))
        table = self.library.table(self.basis_kind, assumption.value)
        annual = np.broadcast_to(table.lookup(**resolve_coords_grid(table, model_points, grid)), shape)
        for modifier in self.library.modifiers(self.basis_kind, assumption.value):
            try:
                coords = resolve_coords_grid(modifier, model_points, grid)
            except KeyError:
                # the policies do not have what this modifier is by: it does not apply
                self.left_out[modifier.name] = ", ".join(a for a in modifier.axis_names if a not in grid and a not in model_points)
                continue
            annual = np.minimum(annual * np.broadcast_to(modifier.lookup(**coords), shape), 1.0)
        return annual

    def claim_tables(self) -> ClaimTables:
        """How long-term care claims run off on this basis (Step 3a): from the set's monthly
        `claim_recovery` and `claim_mortality` rates, or else from its `continuance` table and
        the `recovery` share of terminations that goes with it."""
        given = set(self.library.assumptions(self.basis_kind))
        rates = {AssumptionType.CLAIM_RECOVERY.value, AssumptionType.CLAIM_MORTALITY.value}
        if given & rates:
            curves = {AssumptionType.CONTINUANCE.value, AssumptionType.RECOVERY.value}
            if not rates <= given or given & curves:
                raise ValueError(
                    f"The '{self.basis_kind}' tables of {self.library.dir} give {sorted(given & (rates | curves))}: a set "
                    "needs both claim_recovery and claim_mortality, or a continuance table (with a recovery share), not a mix.")
            recovery, mortality = (self.library.table(self.basis_kind, a.value)
                                   for a in (AssumptionType.CLAIM_RECOVERY, AssumptionType.CLAIM_MORTALITY))
            return claim_tables_from_rates(recovery, mortality)
        share = self.library.table(self.basis_kind, AssumptionType.RECOVERY.value) if AssumptionType.RECOVERY.value in given else None
        return ClaimTables(self.library.table(self.basis_kind, AssumptionType.CONTINUANCE.value), share)

    def interest_by_issue_year(self, model_points: pd.DataFrame, guarantee_years: np.ndarray,
                               column: str = "valuation_rate",
                               plan_type: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Each policy's valuation (or, with `column="nonforfeiture_rate"`,
        nonforfeiture) interest rate from the set's table by year of issue,
        guarantee duration and, for annuities, `plan_type` (Steps 1d and 6g);
        NaN where the table has no row for the policy, `None` when the set has no
        such table or the issue years are not known."""
        table = self.library.interest_by_issue_year(self.basis_kind)
        years = issue_years(model_points)
        if table is None or years is None:
            return None
        return rate_by_issue_year(table, years, guarantee_years, column, plan_type)

    def past_treasury_rate(self, months: np.ndarray, tenor_years: float) -> np.ndarray:
        """The Treasury yield at `tenor_years` in each past month (`12 x year + month
        - 1`), NaN where not known: what a contract's Model #805 nonforfeiture rate
        was set from (Step 6j)."""
        return treasury_rate(months, tenor_years)

    def required_distribution_share(self, attained_age: np.ndarray, birth_year: np.ndarray) -> Optional[np.ndarray]:
        """The share of the account value a tax-qualified contract must pay out in
        the year, by policy and month (Step 2d); `None` when the set names no
        Uniform Lifetime Table."""
        table = self.library.uniform_lifetime(self.basis_kind)
        return None if table is None else required_distribution_share(table, attained_age, birth_year)

    def income_annuity_valuation_rate(self, premium_date: pd.Series, initial_age: np.ndarray,
                                      reference_years: np.ndarray, contract_premium: np.ndarray,
                                      life_contingent: np.ndarray = True) -> np.ndarray:
        """Each payout annuity's maximum valuation interest rate from the date it was
        bought, the annuitant's age then, its reference period, the contract's size
        and whether any payment depends on a life (VM-V Section 1, Step P8); NaN for
        one bought before 2018."""
        return income_annuity_valuation_rate(premium_date, initial_age, reference_years, contract_premium, life_contingent)

    def expected_retirement_age(self, age: np.ndarray, earliest_age: np.ndarray, unreduced_age: np.ndarray,
                                monthly_pension: np.ndarray, unreduced_year: np.ndarray) -> np.ndarray:
        """The age each member with a deferred pension is expected to start it, by
        the PBGC's tables (Step P2)."""
        return expected_retirement_age(age, earliest_age, unreduced_age, monthly_pension, unreduced_year)

    def plan_basis(self) -> Optional[PlanBasis]:
        """What the pension plans behind a group annuity convert their benefits on
        (the manifest's `"plan_basis"`; Steps P3 and P6), or `None` when the set
        does not say."""
        given = self.library.manifest.get("plan_basis")
        if not given:
            return None
        first, second, third = (float(rate) for rate in given["segment_rates"])
        return PlanBasis(equivalence_interest=float(given["equivalence_interest"]),
                         segment_rates=(first, second, third), mortality=irs_unisex_mortality())

    def has_rates(self, assumption: AssumptionType) -> bool:
        """Whether the assumption set has a table for `assumption` on this basis
        (an optional assumption, such as `partial_withdrawal`, is zero without one)."""
        return assumption.value in self.library.assumptions(self.basis_kind)

    def claim_cost_grid(
        self,
        model_points: pd.DataFrame,
        grid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Expected claim cost a month per active life and unit of monthly benefit, `(policies
        x months)`: what the tabular claim-cost reserve charges. The table is already
        monthly, so nothing is converted. An elimination or benefit period it lacks takes the
        nearest one it has, as on the claim tables."""
        table = self.library.table(self.basis_kind, AssumptionType.CLAIM_COST.value)
        coords = resolve_coords_grid(table, model_points, grid)
        for axis in {"elimination_period_months", "benefit_period_months"} & set(coords):
            coords[axis] = policy_labels(axis, model_points, table)[:, None]
        cost = table.lookup(**coords)
        return np.array(np.broadcast_to(cost, np.asarray(grid["attained_age"]).shape), dtype=float)

    def last_table_age(self, assumption: AssumptionType = AssumptionType.MORTALITY) -> Optional[int]:
        """The highest attained age on the `assumption` base table (120 for the shipped
        mortality tables), or `None` when the table has no attained-age axis. Coverage ends
        one year after it: active lives mature then (FORMULA-MAP Step 2)."""
        return _last_age(self.library.table(self.basis_kind, assumption.value))


def _last_age(table) -> Optional[int]:
    """The highest attained age a table has a rate for: a select-and-ultimate or
    generational table's last ultimate age, else the last label on its
    `attained_age` axis (for a product of tables without one, the first
    component that has a last age)."""
    last = getattr(table, "last_age", None)
    if last is not None:
        return int(last)
    ages = table.axes.get("attained_age")
    if ages is not None and len(ages):
        return int(np.max(np.asarray(ages, dtype=float)))
    for component in getattr(table, "components", ()):
        last = _last_age(component)
        if last is not None:
            return last
    return None


class StatutoryProvider(_TableProvider):
    """The prescribed valuation tables."""

    def __init__(self, library: BaseTableLibrary):
        super().__init__(library=library, basis_kind=BasisKind.STATUTORY.value)


class BestEstimateProvider(_TableProvider):
    """The best estimate tables."""

    def __init__(self, library: BaseTableLibrary):
        super().__init__(library=library, basis_kind=BasisKind.BEST_ESTIMATE.value)


# ---------------------------------------------------------------------------
# Basis builder
# ---------------------------------------------------------------------------

def build_basis(
    kind: str,
    library: Optional[BaseTableLibrary] = None,
    stress: Optional[Dict[AssumptionType, float]] = None,
    tables_dir=None,
    assumption_set: Optional[str] = None,
    reserve_basis: Optional[Basis] = None,
    reserve_library: Optional[BaseTableLibrary] = None,
    reserve_assumption_set: Optional[str] = None,
    locked_statutory_reserves: bool = True,
    claim_cost_reserve: Optional[bool] = None,
    tax_reserves: Optional[TaxReserveRules] = TaxReserveRules(),
    rbc_exposures: bool = True,
) -> Basis:
    """Assemble a ready-to-run `Basis` from an assumption set.

    A **best estimate** basis projects cash flows on the set's best estimate tables, with
    its expenses, and holds statutory reserves: the set's statutory basis is attached as
    `reserve_basis`, so a stress or a change of best estimate does not revalue what is held.
    It reports each contract's tax reserve and what risk-based capital is charged on, which
    the balance sheet, tax and capital steps of `amw.runner` read. A **statutory** basis
    projects and reserves on the statutory tables.

    Parameters
    ----------
    kind
        `"best_estimate"` or `"statutory"`.
    assumption_set, library, tables_dir
        Where the tables come from: a set's name (`"illustrative"`, `"life"`, a set of your
        own), a loaded library, or a folder. Default: the set `assumptions/registry.json` names.
    stress
        Multiples of the assumptions, such as `{AssumptionType.INCIDENCE: 1.10}`. They are
        the basis's `overlays`, so `Basis.stressed` adds to them.
    reserve_basis, reserve_library, reserve_assumption_set
        Another basis, or another set's statutory basis, to hold reserves on.
    locked_statutory_reserves
        `False` holds no statutory reserve: a best estimate run then holds its own gross
        premium reserve, and reports neither tax reserves nor capital exposures, which are
        both worked out from the statutory reserve.
    claim_cost_reserve
        Whether the statutory active-life reserve on long-term care is worked out from a
        table of claim costs (`claim_cost`) instead of incidence times continuance, for a product
        that pays while a claim lasts. The
        default is to use the claim cost table when the set has one. Claims incurred during
        the projection are reserved from their own continuance either way.
    tax_reserves, rbc_exposures
        `None` and `False` leave out the tax reserve and capital columns, for a faster run
        when neither is wanted.

    The set's manifest may also give, for each kind of basis: the valuation method and the
    timing of curtate reserves (`valuation_method`, `reserve_timing`), the first issue year
    under VM-20 and VM-22 and the exemptions from them (`vm20_from_issue_year`,
    `life_pbr_exempt`, `vm22_from_issue_year`, `annuity_pbr_exempt`,
    `vm22_exclusion_test_passed`), when claims are paid (`immediate_payment_of_claims`),
    expenses (`policy_expense`) and when the statutory reserve takes a deferred pension to
    start (`deferred_retirement_age`).
    """
    if library is None:
        library = BaseTableLibrary.for_set(assumption_set) if assumption_set else BaseTableLibrary(tables_dir)
    if kind == BasisKind.STATUTORY.value:
        provider, method = StatutoryProvider(library), ValuationMethod.ONE_YEAR_PRELIM_TERM
    elif kind == BasisKind.BEST_ESTIMATE.value:
        provider, method = BestEstimateProvider(library), ValuationMethod.GROSS_PREMIUM
        if reserve_basis is None and locked_statutory_reserves:
            if reserve_library is None:
                reserve_library = BaseTableLibrary.for_set(reserve_assumption_set) if reserve_assumption_set else library
            reserve_basis = build_basis(BasisKind.STATUTORY.value, library=reserve_library, claim_cost_reserve=claim_cost_reserve,
                                        tax_reserves=None, rbc_exposures=False)
    else:
        raise ValueError(f"Unknown basis kind '{kind}'. Expected 'statutory' or 'best_estimate'.")

    # The reserve a claim cost table, the tax law and the capital formula work from is the one held.
    holds_own_statutory = kind == BasisKind.STATUTORY.value and reserve_basis is None
    holds_statutory = BasisKind(kind if reserve_basis is None else reserve_basis.kind) is BasisKind.STATUTORY
    if claim_cost_reserve is None:
        claim_cost_reserve = provider.has_rates(AssumptionType.CLAIM_COST)

    def setting(name: str, default=None):
        return library.setting(name, kind, default)

    return Basis(
        name=kind,
        kind=BasisKind(kind),
        provider=provider,
        valuation_method=ValuationMethod(setting("valuation_method", method)),
        discount=DiscountCurve(annual_rate=library.interest(kind)),
        reserve_basis=reserve_basis,
        overlays=dict(stress or {}),
        claim_cost_reserve=bool(claim_cost_reserve) and holds_own_statutory,
        reserve_timing=str(setting("reserve_timing", "mean")),
        immediate_payment_of_claims=bool(setting("immediate_payment_of_claims", True)),
        vm20_from_issue_year=_optional_int(setting("vm20_from_issue_year")),
        life_pbr_exempt=bool(setting("life_pbr_exempt", False)),
        vm22_from_issue_year=_optional_int(setting("vm22_from_issue_year")),
        annuity_pbr_exempt=bool(setting("annuity_pbr_exempt", False)),
        vm22_exclusion_test_passed=bool(setting("vm22_exclusion_test_passed", False)),
        deferred_retirement_age=str(setting("deferred_retirement_age", "greatest")),
        policy_expense=PolicyExpense(**given) if (given := setting("policy_expense")) else None,
        tax_reserves=tax_reserves if holds_statutory else None,
        rbc_exposures=rbc_exposures and holds_statutory,
    )


def _optional_int(value) -> Optional[int]:
    return None if value is None else int(value)
