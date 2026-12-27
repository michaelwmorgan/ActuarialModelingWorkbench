"""
amw.projection.engine.payout_census
===================================
**Steps P1-P3 — the census of a payout annuity**: who is paid how much, from when
and in what form, read from one model-point row a certificate.

Inputs : the census columns (docs/data-dictionary.md, "Pension risk transfer"), the
         product's `PayoutAnnuityTerms` for what a record leaves blank, and the
         basis's tables of expected retirement ages and plan conversion factors.
Calc   : Step P1, ages in months and the months payments can start and are certain
         to; Step P2, the month a member not yet in payment is expected to retire;
         Step P3, the pension payable at each retirement age and its increases.
Outputs: `_Certificates`, arrays by certificate (and by month where they vary).

**Timing.** Month 0 is the valuation date and month `t` is `t` whole months later,
as for every product. A month's payment is made at its start, on the first of the
month: at a December 31 valuation, month 0 holds the payment of January 1.

Upstream  : `terms`; `amw.assumptions.pension` (retirement ages, plan conversion factors), through the basis.
Downstream: `payout_streams`, `payout_reserves`; `amw.runner.bscr_liability` (the longevity charge goes by age).
Back-trace: `docs/formula-map.md` Steps P1-P3.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, Basis, calendar_year_grid, months_in_force, whole_months_between

from .active import _col
from .terms import PayoutAnnuityTerms

#: `member_status`: retired; not retired yet; the survivor of a member who has died; or whoever is
#: paid the rest of a certain period once no life is left.
MEMBER_STATUSES = ("retired", "deferred", "beneficiary", "certain_only")
#: `collar`: hourly paid or union, salaried and not union, or not known.
COLLARS = ("blue", "white", "all")
_GENDERS = {"F": "Female", "FEMALE": "Female", "M": "Male", "MALE": "Male"}


@dataclass
class _Certificates:
    """The certificates of a batch, one entry each; `(months, certificates)` arrays
    where a value changes by month. Months count from the valuation date, and money
    is one month's pension on one certificate."""

    count: np.ndarray                # certificates the row stands for
    status: np.ndarray               # one of `MEMBER_STATUSES`
    in_payment: np.ndarray           # True: payments began at or before month 0
    gender: np.ndarray               # "Female" or "Male"
    joint_gender: np.ndarray
    collar: np.ndarray               # "blue", "white" or "all"
    age: np.ndarray                  # age in months at month 0
    joint_age: np.ndarray            # the joint annuitant's, or the spouse's
    with_joint: np.ndarray           # share of the certificates with a joint annuitant or spouse living at month 0
    benefit: np.ndarray              # the pension on the valuation date, or what a deferred one pays with no reduction
    survivor_share: np.ndarray       # share of the pension that goes on to the joint annuitant
    certain_months: np.ndarray       # months of payments, from the first, that do not depend on a life
    preretirement_share: np.ndarray  # share paid to a spouse when the member dies before the first payment
    lump_sum_share: np.ndarray       # share of retiring members who take a lump sum instead
    first_month: np.ndarray          # month of the first payment (expected, when deferred; negative when past)
    earliest: np.ndarray             # the first month a deferred pension can start
    latest: np.ndarray               # the last one: the normal retirement age
    early_factor: np.ndarray         # (months to the last `latest`, certificates): share payable if it starts then
    calendar_year: np.ndarray        # (months, certificates)
    increase: np.ndarray             # (months + 1, certificates): yearly increases since the valuation date

    @property
    def months(self) -> int:
        """Months from the valuation date until no life or certain payment is left."""
        return len(self.calendar_year)

    @property
    def certain_end(self) -> np.ndarray:
        """The first month whose payment depends on a life."""
        return np.maximum(self.first_month + self.certain_months, 0)

    def pension(self) -> np.ndarray:
        """`(months, certificates)`: the pension in each month, for one that starts in
        `first_month`."""
        start, columns = np.clip(self.first_month, 0, None), np.arange(len(self.count))
        # FORMULA-MAP: Step P3 — pension[t] = benefit x increases to date; if yet to start, x early factor / increase[start].
        factor = self.early_factor[np.minimum(start, len(self.early_factor) - 1), columns]
        at_start = factor / self.increase[start, columns]
        return self.benefit * np.where(self.in_payment, 1.0, at_start) * self.increase[:-1]


def _for_rows(batch, rows: np.ndarray):
    """The same arrays for some of the certificates (the last axis of every array)."""
    return type(batch)(**{f.name: _for_rows(getattr(batch, f.name), rows) if is_dataclass(getattr(batch, f.name))
                          else getattr(batch, f.name)[..., rows] for f in fields(batch)})


def _refuse(model_points: pd.DataFrame, bad: np.ndarray, reason: str) -> None:
    """Raise with the ids of the records marked in `bad`."""
    if bad.any():
        ids = model_points["model_point_id"].astype(str).to_numpy()[bad]
        raise ValueError(f"{int(bad.sum()):,} certificates ({list(ids[:5])}): {reason}")


def _given(model_points: pd.DataFrame, name: str, otherwise) -> np.ndarray:
    """A numeric column, with `otherwise` (a number, or one a record) where blank or absent."""
    value = _col(model_points, name, np.nan)
    return np.where(np.isnan(value), otherwise, value)


def _text(model_points: pd.DataFrame, name: str) -> np.ndarray:
    """A text column in lower case, `""` where blank or absent."""
    if name not in model_points.columns:
        return np.full(len(model_points), "", dtype=object)
    return model_points[name].astype("string").str.strip().str.lower().fillna("").to_numpy(dtype=object)


def _dates(model_points: pd.DataFrame, name: str) -> pd.Series:
    """A date column, `NaT` where blank or absent."""
    given = model_points[name] if name in model_points.columns else pd.Series(pd.NaT, index=model_points.index)
    return pd.to_datetime(given, errors="coerce")


def _months_between(start: pd.Series, end: pd.Series, otherwise: np.ndarray) -> np.ndarray:
    """Whole months from `start` to `end` where both dates are known, else `otherwise`."""
    known = (start.notna() & end.notna()).to_numpy()
    out = np.array(np.broadcast_to(otherwise, len(known)), dtype=np.int64)
    if known.any():
        out[known] = whole_months_between(start[known], end[known])
    return out


def _genders(model_points: pd.DataFrame, name: str, otherwise: Optional[np.ndarray] = None) -> np.ndarray:
    """`Female` or `Male` for each record (`F` and `M` are read too)."""
    given = pd.Series(_text(model_points, name)).str.upper()
    labels = given.map(_GENDERS)
    if otherwise is not None:
        labels = labels.where(given != "", pd.Series(otherwise))
    _refuse(model_points, labels.isna().to_numpy(), f"`{name}` must be Female or Male.")
    return labels.to_numpy(dtype=object)


def _ages_at(model_points: pd.DataFrame, terms: PayoutAnnuityTerms, gender: np.ndarray, when: pd.Series,
             otherwise: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The member's and the joint annuitant's ages in months on the dates `when`: from
    their dates of birth, else `otherwise` for the member and the usual age gap for a
    spouse."""
    # FORMULA-MAP: Step P1 — age in months = whole months from the date of birth.
    age = _months_between(_dates(model_points, "date_of_birth"), when, otherwise)
    gap = np.where(gender == "Female", 1.0, -1.0) * terms.spouse_age_gap_years * MONTHS_PER_YEAR
    joint = _months_between(_dates(model_points, "joint_date_of_birth"), when, np.rint(age + gap))
    return age, joint


def youngest_annuitant_ages(model_points: pd.DataFrame, terms: PayoutAnnuityTerms) -> np.ndarray:
    """The age, in months at the valuation date, of the youngest person each certificate pays
    for life: the member, or a joint annuitant with a share of the pension. NaN when what is
    left does not depend on a life."""
    status = _text(model_points, "member_status")
    gender = _genders(model_points, "gender", np.where(status == "certain_only", "Female", None))
    issue_age = MONTHS_PER_YEAR * _col(model_points, "issue_age", 0.0) + months_in_force(model_points)
    age, joint_age = _ages_at(model_points, terms, gender, _dates(model_points, "valuation_date"), issue_age)
    joint = np.isin(status, ("retired", "deferred")) & (_col(model_points, "survivor_percentage", 0.0) > 0.0)
    return np.where(status == "certain_only", np.nan, np.where(joint, np.minimum(age, joint_age), age))


def _plan_basis(model_points: pd.DataFrame, basis: Basis, needed: np.ndarray, reason: str):
    """What the pension plans convert their benefits on (the assumption set's
    `plan_basis`), which the records marked in `needed` cannot do without."""
    plan = basis.provider.plan_basis() if hasattr(basis.provider, "plan_basis") else None
    if plan is None:
        _refuse(model_points, needed, reason)
    return plan


def _annuity_values_by_age(mortality: np.ndarray, interest: float) -> np.ndarray:
    """The value of 1 a month for life from each age in months, on annual death rates
    by age from 0: what a plan's conversion factors are worked out from."""
    monthly = np.repeat(1.0 - (1.0 - np.minimum(mortality, 1.0)) ** (1.0 / MONTHS_PER_YEAR), MONTHS_PER_YEAR)
    v = (1.0 + interest) ** (-1.0 / MONTHS_PER_YEAR)
    values = np.ones(len(monthly) + 1)
    for month in reversed(range(len(monthly))):
        values[month] = 1.0 + v * (1.0 - monthly[month]) * values[month + 1]
    return values


def _early_factors(model_points: pd.DataFrame, basis: Basis, age: np.ndarray, unreduced: np.ndarray,
                   months: int) -> np.ndarray:
    """The share of the unreduced pension payable if it starts in each month, `(months,
    certificates)`: less `early_retirement_reduction` for each year before the
    unreduced age (reached in month `unreduced`), taken by month; or, where that is
    blank, the actuarially equivalent amount on the plan basis (interest to the
    unreduced age, and the longer payment). 1 for a pension whose start is settled."""
    reduction = _col(model_points, "early_retirement_reduction", np.nan)
    start = np.arange(months)[:, None]
    early = np.maximum(np.nan_to_num(unreduced) - start, 0.0)
    # FORMULA-MAP: Step P3 — early factor = 1 - reduction x years early, or v^(years early) x a[unreduced] / a[age].
    factor = np.maximum(1.0 - np.nan_to_num(reduction) * early / MONTHS_PER_YEAR, 0.0)
    equivalent = np.isnan(reduction) & (early > 0).any(axis=0)
    if equivalent.any():
        plan = _plan_basis(model_points, basis, equivalent, "give `early_retirement_reduction`; the assumption set "
                                                            "has no plan_basis for an actuarially equivalent one.")
        value = _annuity_values_by_age(plan.mortality, plan.equivalence_interest)
        before = early[:, equivalent]
        now = (age[equivalent] + start).astype(np.int64)
        then = np.minimum(now + before.astype(np.int64), len(value) - 1)
        factor[:, equivalent] = ((1.0 + plan.equivalence_interest) ** (-before / MONTHS_PER_YEAR)
                                 * value[then] / value[np.minimum(now, len(value) - 1)])
    return factor


def _expected_ages(model_points: pd.DataFrame, basis: Basis, age: np.ndarray, benefit: np.ndarray,
                   earliest_age: np.ndarray, unreduced_age: np.ndarray, valuation_month: np.ndarray,
                   needed: np.ndarray) -> np.ndarray:
    """The age each member with a deferred pension is expected to start it: the
    record's `expected_retirement_age`, else the PBGC's tables (Step P2). 0 where not
    `needed`."""
    expected = np.where(needed, _col(model_points, "expected_retirement_age", np.nan), 0.0)
    blank = np.isnan(expected)
    if blank.any():
        if not hasattr(basis.provider, "expected_retirement_age"):
            _refuse(model_points, blank, "give `expected_retirement_age`; the basis has no table of them.")
        # FORMULA-MAP: Step P2 — expected age by the pension's size, the earliest and unreduced ages and the latter's year.
        reached = (valuation_month + MONTHS_PER_YEAR * unreduced_age - age) // MONTHS_PER_YEAR
        expected[blank] = basis.provider.expected_retirement_age(
            age[blank] / MONTHS_PER_YEAR, earliest_age[blank], unreduced_age[blank], benefit[blank], reached[blank])
    return expected


def _start_months(model_points: pd.DataFrame, basis: Basis, status: np.ndarray, age: np.ndarray, benefit: np.ndarray,
                  valuation: pd.Series, valuation_month: np.ndarray) -> Tuple[np.ndarray, ...]:
    """The month of each certificate's first payment (negative when past), the first
    and last months it could be in, and the month the unreduced age is reached (`NaN`
    when there is no choice left).

    A `benefit_start_date` settles it. Without one, a deferred pension starts between
    the earliest and the normal retirement ages, when the member is expected to
    retire (Step P2), and any other has already begun."""
    dated = _dates(model_points, "benefit_start_date")
    first = _months_between(valuation, dated, np.zeros(len(age)))
    deferred = status == "deferred"
    _refuse(model_points, deferred & (first < 0),
            "`member_status` is deferred, but the `benefit_start_date` is before the valuation date.")
    choice = deferred & dated.isna().to_numpy()
    if not choice.any():
        return first, first, first, np.full(len(age), np.nan)
    normal_age = _col(model_points, "normal_retirement_age", 65.0)
    unreduced_age = _given(model_points, "unreduced_retirement_age", normal_age)
    earliest_age = _given(model_points, "earliest_retirement_age", unreduced_age)
    _refuse(model_points, choice & ~((earliest_age <= unreduced_age) & (unreduced_age <= normal_age)),
            "the earliest, unreduced and normal retirement ages must be in that order.")
    expected_age = _expected_ages(model_points, basis, age, benefit, earliest_age, unreduced_age, valuation_month, choice)

    def reached(years: np.ndarray) -> np.ndarray:
        return np.rint(MONTHS_PER_YEAR * years).astype(np.int64) - age

    earliest, latest = np.maximum(reached(earliest_age), 0), np.maximum(reached(normal_age), 0)
    # FORMULA-MAP: Step P2 — a deferred pension starts in the month the member reaches the expected age (or at once).
    expected = np.clip(reached(expected_age), earliest, latest)
    return (np.where(choice, expected, first), np.where(choice, earliest, first), np.where(choice, latest, first),
            np.where(choice, reached(unreduced_age), np.nan))


def _increases_to_date(model_points: pd.DataFrame, months: int) -> np.ndarray:
    """`(months, certificates)`: what 1 of a pension has risen to by each month's payment, with the increases of every January 1 since the
    valuation date."""
    valuation = _dates(model_points, "valuation_date")
    valuation_month = MONTHS_PER_YEAR * valuation.dt.year.to_numpy() + valuation.dt.month.to_numpy() - 1
    # FORMULA-MAP: Step P1 — month t's payment is due on the 1st of the month on or after the valuation date + t months.
    due = valuation_month + (valuation.dt.day.to_numpy() > 1) + np.arange(months)[:, None]
    # FORMULA-MAP: Step P3 — increases every January 1: (1 + g)^(year the payment is due - valuation year).
    return (1.0 + _col(model_points, "benefit_increase_rate", 0.0)) ** (due // MONTHS_PER_YEAR - valuation_month // MONTHS_PER_YEAR)


def _certificates(model_points: pd.DataFrame, terms: PayoutAnnuityTerms, basis: Basis, last_age: int) -> _Certificates:
    """Read the census (Steps P1-P3). `last_age` is the last age on the mortality
    tables: nobody lives past the month after reaching the next one."""
    valuation = _dates(model_points, "valuation_date")
    _refuse(model_points, valuation.isna().to_numpy(), "a payout annuity needs a `valuation_date`.")
    status = _text(model_points, "member_status")
    _refuse(model_points, ~np.isin(status, MEMBER_STATUSES), f"`member_status` must be one of {MEMBER_STATUSES}.")
    deferred, certain_only = status == "deferred", status == "certain_only"
    collar = _text(model_points, "collar")
    collar = np.where(np.isin(collar, ("", "unknown")), "all", collar)
    _refuse(model_points, ~np.isin(collar, COLLARS), f"`collar` must be one of {COLLARS}, or blank.")
    gender = _genders(model_points, "gender", np.where(certain_only, "Female", None))   # not used when no life is left
    joint_gender = _genders(model_points, "joint_gender", np.where(gender == "Female", "Male", "Female"))

    shares = {name: _col(model_points, name, default) for name, default in (
        ("survivor_percentage", 0.0), ("lump_sum_share", 0.0), ("married", terms.married_share),
        ("preretirement_survivor_percentage", terms.preretirement_survivor_share), ("early_retirement_reduction", 0.0))}
    for name, share in shares.items():
        _refuse(model_points, (share < 0.0) | (share > 1.0), f"`{name}` is a share between 0 and 1 (0.5 for 50%).")
    survivor_share = np.where(np.isin(status, ("retired", "deferred")), shares["survivor_percentage"], 0.0)

    age, joint_age = _ages_at(model_points, terms, gender, valuation,
                              MONTHS_PER_YEAR * _col(model_points, "issue_age", 0.0) + months_in_force(model_points))
    benefit = _col(model_points, "benefit_monthly", 0.0)
    valuation_month = MONTHS_PER_YEAR * valuation.dt.year.to_numpy() + valuation.dt.month.to_numpy() - 1
    first, earliest, latest, unreduced = _start_months(model_points, basis, status, age, benefit, valuation,
                                                       valuation_month)
    in_payment = ~deferred & (first <= 0)
    certain = np.rint(MONTHS_PER_YEAR * _col(model_points, "certain_period_years", 0.0)).astype(np.int64)
    _refuse(model_points, in_payment & (certain > 0) & _dates(model_points, "benefit_start_date").isna().to_numpy(),
            "a pension in payment with a `certain_period_years` needs its `benefit_start_date`.")
    _refuse(model_points, certain_only & ~(in_payment & (first + certain > 0)),
            "a `certain_only` record needs a past `benefit_start_date` and a `certain_period_years` still running.")

    # Another life matters under a joint form, and before retirement, when a spouse is paid if the member dies.
    named = _dates(model_points, "joint_date_of_birth").notna().to_numpy() | (survivor_share > 0)
    with_joint = np.where(deferred, np.where(named, 1.0, shares["married"]), survivor_share > 0).astype(float)

    youngest = min(age.min(), joint_age[with_joint > 0].min(initial=age.min()))
    months = int(max(MONTHS_PER_YEAR * (last_age + 1) - youngest, (latest + certain).max(), 0)) + 1
    waiting = np.where(in_payment, 0, latest)
    return _Certificates(
        count=_col(model_points, "count", 1.0), status=status, in_payment=in_payment, gender=gender,
        joint_gender=joint_gender, collar=collar, age=age, joint_age=joint_age, with_joint=with_joint, benefit=benefit,
        survivor_share=survivor_share, certain_months=certain,
        # A retired member's form is settled, so it applies from now even if the first payment is still to come.
        preretirement_share=np.where(deferred, shares["preretirement_survivor_percentage"], survivor_share),
        lump_sum_share=np.where(deferred, shares["lump_sum_share"], 0.0),
        first_month=first, earliest=np.where(in_payment, 0, earliest), latest=waiting,
        early_factor=_early_factors(model_points, basis, age, unreduced, int(waiting.max()) + 1),
        calendar_year=calendar_year_grid(model_points, months).T,
        increase=_increases_to_date(model_points, months + 1),
    )
