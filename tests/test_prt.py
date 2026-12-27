"""
What these tests prove: a pension risk transfer block's lives, payments and reserves
follow their rules and tie to published values.

  - Published values: Pri-2012 with MP-2021 gives the 16 annuity values the SOA printed
    with the scale, to four decimals.
  - Every form of payment, in payment and deferred, equals an independent sum over every
    month the member and the spouse could die in.
  - The forms relate as they should: joint and survivor values are linear in the
    survivor's share, a joint annuity to both is a[x] + a[y] - a[xy], and a certain period
    is an annuity-certain and then a deferred life annuity.
  - Reserves: the opening one is the present value of the payments projected; it rolls
    forward with interest less payments; the greatest value is the best month to retire,
    found by trying them all; a certificate bought today gains its premium less its reserve.
  - Dates: birthdays and start dates on the 1st and the 29th to 31st, yearly increases with
    the January 1 payment, and certain payments already made.
  - Published inputs: the NAIC's valuation rates, the PBGC's retirement ages and the
    IRS's lump sum basis.
  - What the engine refuses, and the sample census.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw import ProjectionEngine, build_basis
from amw.assets import AssetProjectionEngine, default_strategy, load_economic_scenarios
from amw.assumptions import (
    expected_retirement_age,
    income_annuity_valuation_rate,
    irs_unisex_mortality,
    valuation_rate_bucket,
)
from amw.core import (
    AssumptionType,
    Basis,
    ConstantRateProvider,
    DiscountCurve,
    MarketRates,
    PolicyExpense,
    ValuationMethod,
    read_valuation_run,
    whole_months_between,
)
from amw.projection import PrtProduct
from amw.projection.engine import payout
from amw.projection.explain import explain_projection
from amw.runner import project_alm

from run_options import BEFORE_TAX
from small_pension_set import write_small_pension_set

VALUED = pd.Timestamp("2026-12-31")
DATES = ("date_of_birth", "joint_date_of_birth", "benefit_start_date", "premium_date", "issue_date", "valuation_date")


class SimpleMortality:
    """Death rates that rise 10% with each year of age and depend on the kind of life:
    simple enough to work out again in `by_hand`."""

    LEVEL = {"employee": 2e-5, "retiree": 4e-5, "survivor": 5e-5}
    LAST = 110

    def monthly(self, kind: str, gender: str, months_old: np.ndarray) -> np.ndarray:
        age = months_old // 12
        annual = np.where(age > self.LAST, 1.0, self.LEVEL[kind] * (1.3 if gender == "Male" else 1.0) * 1.1 ** age)
        return 1.0 - (1.0 - np.minimum(annual, 1.0)) ** (1 / 12)

    def rate_grid(self, assumption, model_points, grid) -> np.ndarray:
        assert assumption is AssumptionType.MORTALITY
        rows = zip(model_points["annuitant_type"], model_points["gender"], np.asarray(grid["attained_age"]))
        return np.vstack([self.monthly(kind, gender, 12 * age) for kind, gender, age in rows])

    def last_table_age(self, assumption=None) -> int:
        return self.LAST


def basis(method=ValuationMethod.GROSS_PREMIUM, provider=None, rate=0.05, **changes) -> Basis:
    return Basis(name="simple", provider=provider or SimpleMortality(), discount=DiscountCurve(annual_rate=rate),
                 valuation_method=method, **changes)


def census(*rows: dict, **common) -> pd.DataFrame:
    """Certificates valued on December 31, 2026, each paying $1,000 a month unless it says otherwise."""
    base = {"product": "prt", "issue_age": 60, "gender": "Male", "issue_date": "2024-06-30", "valuation_date": VALUED,
            "member_status": "retired", "benefit_monthly": 1_000.0, "count": 1.0, "valuation_interest_rate": 0.05,
            "early_retirement_reduction": 0.05, "date_of_birth": "1961-12-31"}
    out = pd.DataFrame([{**base, **common, **row, "model_point_id": f"c{i}"} for i, row in enumerate(rows or ({},))])
    return out.assign(**{c: pd.to_datetime(out[c]) for c in DATES if c in out})


def project(points: pd.DataFrame, on: Basis, months: int = 900) -> pd.DataFrame:
    return ProjectionEngine(horizon_months=months).project(points, on, product=PrtProduct()).frame


def by_month(frame: pd.DataFrame, column: str) -> np.ndarray:
    """`(months, certificates)`, the certificates in census order."""
    ids = frame["model_point_id"].drop_duplicates()
    return frame.pivot(index="month", columns="model_point_id", values=column)[ids].to_numpy()


def opening_reserve(points: pd.DataFrame, on: Basis) -> np.ndarray:
    return by_month(project(points, on, 1), "total_reserve")[0]


def set_basis(kind: str, **changes) -> Basis:
    """The shipped `group_annuity` set."""
    return dataclasses.replace(build_basis(kind, assumption_set="group_annuity"), reserve_basis=None, **changes)


def sample_points() -> pd.DataFrame:
    return read_valuation_run("examples/prt/2026-12-31").model_points


# --- Published values -------------------------------------------------------

SOA_TABLE_4_1 = {  # Mortality Improvement Scale MP-2021 Report: annuity-due deferred to 62, 4%, January 1, 2021
    "Female": {25: 3.7396, 35: 5.4447, 45: 7.9383, 55: 11.6099, 65: 14.2572, 75: 10.2580, 85: 6.1979, 95: 3.3605},
    "Male": {25: 3.5054, 35: 5.1011, 45: 7.4405, 55: 10.8960, 65: 13.3798, 75: 9.4558, 85: 5.4867, 95: 2.8883},
}


def test_the_soas_published_annuity_values():
    """The SOA values a yearly annuity-due and takes 11/24 off for monthly payments; here with the engine's lives."""
    cases = [(gender, age, value) for gender, values in SOA_TABLE_4_1.items() for age, value in values.items()]
    points = census(*[{"gender": g, "date_of_birth": f"{2021 - a}-01-01",
                       "member_status": "deferred" if a < 62 else "retired"} for g, a, _ in cases],
                    normal_retirement_age=62, expected_retirement_age=62, married=0.0, valuation_date="2021-01-01",
                    issue_date="2020-06-30")
    lives = by_month(project(points, set_basis("best_estimate"), 1_200), "inforce_in_payment")[::12]
    v = 1.04 ** -np.arange(len(lives))[:, None]
    start = np.array([max(62 - a, 0) for _, a, _ in cases])
    first = (v * lives)[start, np.arange(len(cases))]
    np.testing.assert_allclose((v * lives).sum(axis=0) - 11 / 24 * first, [value for *_, value in cases], atol=5.1e-5)


# --- An independent calculation ----------------------------------------------

def by_hand(member, spouse=None, start=0, certain=0, share=0.0, growth=0.0, earliest=0, factor=lambda month: 1.0,
            rate=0.05, benefit=1_000.0) -> float:
    """The present value of one certificate's payments: over every month the member could
    die in, what is paid until then and what follows. `member` and `spouse` are
    `(gender, age in months)`; payments are on the first of the month from January 1, 2027."""
    table, end = SimpleMortality(), 12 * (SimpleMortality.LAST + 1) + 1 - min(member[1], (spouse or member)[1])
    t = np.arange(max(end, start + certain) + 1)
    year = (12 + t) // 12                                                       # 1 in 2027
    first_year = year[start] if start > 0 else 0
    pension = np.where(t >= start, benefit * factor(start) * (1 + growth) ** (year - first_year), 0.0)
    q = np.where(t < start, table.monthly("employee", member[0], member[1] + t),
                 table.monthly("retiree", member[0], member[1] + t))
    alive = np.concatenate([[1.0], np.cumprod(1 - q)])
    v = (1 + rate) ** (-t / 12)
    total = (alive[:-1] * pension * v).sum()
    both = after = np.zeros(len(t) + 1)
    if spouse:
        both = np.concatenate([[1.0], np.cumprod(1 - table.monthly("retiree", spouse[0], spouse[1] + t))])
        after = np.concatenate([[1.0], np.cumprod(1 - table.monthly("survivor", spouse[0], spouse[1] + t))])
    for month in range(len(t) - 1):
        died, later = alive[month] * q[month], t > month
        spouse_lives = both[month + 1] * after[:-1] / max(after[month + 1], 1e-300) if spouse else 0.0
        if month < start:                                                       # the spouse's own pension
            begins = max(month + 1, earliest)
            paid = np.where(t >= begins, 0.5 * benefit * factor(begins) * (1 + growth) ** (year - year[begins]), 0.0)
            total += died * (spouse_lives * paid * v * later).sum()
        else:
            total += died * (np.where(t < start + certain, 1.0, spouse_lives * share) * pension * v * later).sum()
    return float(total)


M65, F62, M50, F53 = ("Male", 780), ("Female", 744), ("Male", 600), ("Female", 636)
IN_PAYMENT = {
    "life only": ({}, {}),
    "2% a year": ({"benefit_increase_rate": 0.02}, {"growth": 0.02}),
    "10 certain, 3 paid": ({"certain_period_years": 10, "benefit_start_date": "2024-01-01"}, {"certain": 84}),
    "joint and 75%": ({"survivor_percentage": 0.75, "joint_date_of_birth": "1964-12-31"}, {"spouse": F62, "share": 0.75}),
    "joint and 50%, 10 certain, 2% a year": (
        {"survivor_percentage": 0.5, "joint_date_of_birth": "1964-12-31", "certain_period_years": 10,
         "benefit_start_date": "2027-01-01", "benefit_increase_rate": 0.02},
        {"spouse": F62, "share": 0.5, "certain": 120, "growth": 0.02}),
}


@pytest.mark.parametrize("record, form", IN_PAYMENT.values(), ids=IN_PAYMENT.keys())
def test_pensions_in_payment_by_hand(record, form):
    expected = by_hand(M65, **form)
    for method in (ValuationMethod.GROSS_PREMIUM, ValuationMethod.CRVM):
        assert opening_reserve(census(record), basis(method))[0] == pytest.approx(expected, rel=1e-12)


def five_percent_a_year(month):
    """The early factor in each month for a member aged 50 with an unreduced pension at 65."""
    return 1 - 0.05 * max(180 - month, 0) / 12


DEFERRED = {"member_status": "deferred", "date_of_birth": "1976-12-31", "earliest_retirement_age": 55}
JOINT_LATER = {**DEFERRED, "joint_date_of_birth": "1973-12-31", "survivor_percentage": 0.75, "certain_period_years": 5,
               "benefit_increase_rate": 0.01}
JOINT_FORM = {"spouse": F53, "share": 0.75, "certain": 60, "growth": 0.01, "earliest": 60, "factor": five_percent_a_year}


@pytest.mark.parametrize("age", [55, 60.5, 65])
def test_deferred_pensions_by_hand(age):
    """The member retires at `age`, or the spouse is paid from the member's 55th birthday, or the month after the
    death if later."""
    points = census(JOINT_LATER, {**DEFERRED, "married": 0.0}, expected_retirement_age=age)
    month = int(12 * (age - 50))
    expected = [by_hand(M50, start=month, **JOINT_FORM), by_hand(M50, start=month, factor=five_percent_a_year)]
    np.testing.assert_allclose(opening_reserve(points, basis()), expected, rtol=1e-12)
    named = basis(ValuationMethod.CRVM, deferred_retirement_age="expected")
    np.testing.assert_allclose(opening_reserve(points, named), expected, rtol=1e-12)


def test_the_statutory_reserve_takes_the_best_month_to_retire():
    points = census({**DEFERRED, "married": 0.0}, JOINT_LATER, expected_retirement_age=65)
    greatest = opening_reserve(points, basis(ValuationMethod.CRVM))
    by_start = [by_hand(M50, start=m, factor=five_percent_a_year) for m in range(60, 181)]
    assert greatest[0] == pytest.approx(max(by_start), rel=1e-12)
    assert 60 < 60 + int(np.argmax(by_start)) < 180                             # neither the first month nor the last
    # Married: the best month can change once the spouse has died, so a little more than any one month gives.
    by_start = max(by_hand(M50, start=m, **JOINT_FORM) for m in range(60, 181))
    assert by_start <= greatest[1] <= 1.001 * by_start
    normal = opening_reserve(points, basis(ValuationMethod.CRVM, deferred_retirement_age="normal"))
    np.testing.assert_allclose(normal, [by_hand(M50, start=180, factor=five_percent_a_year),
                                        by_hand(M50, start=180, **JOINT_FORM)], rtol=1e-12)


# --- How the forms relate ------------------------------------------------------

def test_joint_and_survivor_identities():
    class OneTable(SimpleMortality):
        LEVEL = {"employee": 4e-5, "retiree": 4e-5, "survivor": 4e-5}

    on = basis(ValuationMethod.CRVM, OneTable())
    joint = {"joint_date_of_birth": "1964-12-31"}
    none, half, full, spouse = opening_reserve(
        census(joint, {**joint, "survivor_percentage": 0.5}, {**joint, "survivor_percentage": 1.0},
               {"member_status": "beneficiary", "gender": "Female", "date_of_birth": "1964-12-31"}), on)
    assert half == pytest.approx((none + full) / 2, rel=1e-12)
    # a joint annuity paid in full to the last of them: a[x] + a[y] - a[xy]
    t = np.arange(12 * 111 - 744 + 1)
    p = [np.concatenate([[1.0], np.cumprod(1 - OneTable().monthly("retiree", g, a + t))])[:-1] for g, a in (M65, F62)]
    both_living = 1_000.0 * (p[0] * p[1] * 1.05 ** (-t / 12)).sum()
    assert full == pytest.approx(none + spouse - both_living, rel=1e-12)


def test_a_certain_period_is_an_annuity_certain_then_a_deferred_life_annuity():
    start = {"benefit_start_date": "2027-01-01"}
    life, ten, longer_than_life, rest = opening_reserve(census(
        start, {**start, "certain_period_years": 10}, {**start, "certain_period_years": 60},
        {"member_status": "certain_only", "certain_period_years": 10, "benefit_start_date": "2024-01-01", "gender": None}),
        basis(ValuationMethod.CRVM))
    t = np.arange(12 * 111 - 780 + 1)
    alive = np.concatenate([[1.0], np.cumprod(1 - SimpleMortality().monthly("retiree", M65[0], M65[1] + t))])[:-1]
    paid = alive * 1.05 ** (-t / 12)
    certain = lambda n: (1 - 1.05 ** (-n / 12)) / (1 - 1.05 ** (-1 / 12))  # noqa: E731
    assert life == pytest.approx(1_000 * paid.sum(), rel=1e-12)
    assert ten == pytest.approx(1_000 * (certain(120) + paid[120:].sum()), rel=1e-12)
    assert longer_than_life == pytest.approx(1_000 * certain(720), rel=1e-12)
    assert rest == pytest.approx(1_000 * certain(84), rel=1e-12)                 # no life left: 84 payments to come


# --- Reserves over time ----------------------------------------------------------

EVERYONE = [
    {}, {"survivor_percentage": 0.5},
    {"certain_period_years": 10, "benefit_start_date": "2020-01-01", "benefit_increase_rate": 0.02},
    {"member_status": "beneficiary", "gender": "Female", "date_of_birth": "1948-02-29"},
    {"member_status": "certain_only", "certain_period_years": 10, "benefit_start_date": "2023-05-01"},
    {**JOINT_LATER, "expected_retirement_age": 61}, {**DEFERRED, "expected_retirement_age": 58, "count": 3.0},
    {"date_of_birth": "1970-10-31", "benefit_start_date": "2028-04-01", "survivor_percentage": 1.0},    # retired, not yet paid
]


@pytest.mark.parametrize("method", [ValuationMethod.CRVM, ValuationMethod.GROSS_PREMIUM])
def test_reserves_roll_forward(method):
    """Lives, payments and reserves on one basis: reserve[t+1] = (reserve[t] - payments[t]) x (1 + i)^(1/12), so nothing
    is left over in any month; and the opening reserve is the present value of the payments."""
    f = project(census(*EVERYONE), basis(method, deferred_retirement_age="expected"))
    reserve, paid = by_month(f, "total_reserve"), by_month(f, "annuity_payment")
    np.testing.assert_allclose(reserve[1:], (reserve[:-1] - paid[:-1]) * 1.05 ** (1 / 12), atol=1e-8)
    np.testing.assert_allclose(f["net_cash_flow"] + f["investment_income"] - f["reserve_increase"], 0.0, atol=1e-8)
    np.testing.assert_allclose(reserve[0], (paid * 1.05 ** (-np.arange(900) / 12)[:, None]).sum(axis=0), rtol=1e-12)


def test_a_gross_premium_reserve_is_on_the_runs_own_basis():
    """The formula reserve can be held on another basis; a gross premium one would count that basis's lives."""
    other = basis(ValuationMethod.CRVM, rate=0.03)
    held = project(census(), basis(ValuationMethod.GROSS_PREMIUM, reserve_basis=other))
    assert held["total_reserve"].iloc[0] > 0.0
    with pytest.raises(ValueError, match="cannot be held on another basis"):
        project(census(), basis(ValuationMethod.CRVM, reserve_basis=basis(ValuationMethod.GROSS_PREMIUM, rate=0.03)))


def test_holding_the_greatest_value_only_releases_reserve():
    """A member who retires in another month than the best one gives up value, which the block gains."""
    f = project(census({**JOINT_LATER, "expected_retirement_age": 64}), basis(ValuationMethod.CRVM))
    gain = (f["net_cash_flow"] + f["investment_income"] - f["reserve_increase"]).to_numpy()
    assert gain.min() > -1e-8 and gain[: 14 * 12 + 1].max() > 100.0


def test_certificates_stay_accounted_for():
    f = project(census(*EVERYONE, lump_sum_share=0.25), set_basis("best_estimate"))
    count = np.array([row.get("count", 1.0) for row in EVERYONE])
    gone = by_month(f, "decrement_dead") + by_month(f, "decrement_lapsed")
    np.testing.assert_allclose(by_month(f, "inforce_active") + gone, np.broadcast_to(count, gone.shape), atol=1e-12)
    states = f[["inforce_deferred", "inforce_in_payment", "inforce_survivor"]].sum(axis=1)
    np.testing.assert_allclose(states, f["inforce_active"], atol=1e-12)
    assert by_month(f, "decrement_lapsed")[-1, 5:7].min() > 0.2                   # lump sums, by the deferred members only
    assert by_month(f, "decrement_lapsed")[-1, :5].max() == 0.0


def test_a_short_projection_and_small_blocks_give_the_same_numbers(monkeypatch):
    points = census(*EVERYONE, lump_sum_share=0.25)
    on = set_basis("statutory")
    whole = project(points, on)
    pd.testing.assert_frame_equal(project(points, on, 30), whole[whole["month"] < 30].reset_index(drop=True), rtol=1e-12)
    monkeypatch.setattr(payout, "BLOCK", 3)
    pd.testing.assert_frame_equal(project(points, on), whole, rtol=1e-12)


def test_a_certificate_bought_today_gains_its_premium_less_its_reserve():
    in_force = census({"valuation_interest_rate": 0.04})
    bought = in_force.assign(issue_date=VALUED, single_premium=200_000.0)
    on = basis(ValuationMethod.CRVM)
    f = project(bought, on, 24)
    assert f["total_reserve"].iloc[0] == 0.0 and f["premium"].tolist()[:2] == [200_000.0, 0.0]
    gain = (f["net_cash_flow"] + f["investment_income"] - f["reserve_increase"]).to_numpy()
    assert gain[0] == pytest.approx(200_000.0 - opening_reserve(in_force, on)[0], rel=1e-12)
    np.testing.assert_allclose(gain[1:], 0.0, atol=1e-8)


# --- Dates -----------------------------------------------------------------------

def test_months_between_dates_count_both_ways():
    months = lambda start, end: int(whole_months_between(pd.Series([start]), pd.Series([end]))[0])  # noqa: E731
    assert months("2026-12-31", "2027-01-01") == 0 and months("2026-12-31", "2027-02-01") == 1
    assert months("2026-12-31", "2020-01-01") == -84 and months("2027-01-01", "2020-01-01") == -84
    assert months("1961-12-31", "2026-12-31") == 780 and months("1962-01-31", "2026-12-31") == 779


@pytest.mark.parametrize("valued, first_raise",
                         [("2026-12-31", 0), ("2026-06-30", 6), ("2026-02-28", 10), ("2027-01-01", 12)])
def test_increases_come_with_the_january_payment(valued, first_raise):
    """A payment is due on the first of the month, so a December 31 valuation's first one is January 1's."""
    points = census({"benefit_increase_rate": 0.03, "certain_period_years": 60, "benefit_start_date": "2020-01-01"},
                    {**DEFERRED, "certain_period_years": 60, "benefit_increase_rate": 0.03, "married": 0.0,
                     "expected_retirement_age": 55}, valuation_date=valued, issue_date="2020-01-01")
    f = project(points, basis(), 200)
    paid = by_month(f, "annuity_payment")
    t = np.arange(200)
    np.testing.assert_allclose(paid[:, 0], 1_000 * 1.03 ** ((t + 12 - first_raise) // 12), rtol=1e-12)
    # A pension yet to begin starts at its own amount, and rises the next January 1.
    begins = int(np.argmax(paid[:, 1] > 0))
    raised = paid[begins:, 1] / paid[begins, 1]
    until = (first_raise - begins) % 12 or 12
    np.testing.assert_allclose(raised, 1.03 ** ((np.arange(len(raised)) + 12 - until) // 12), rtol=1e-12)


@pytest.mark.parametrize("valued, months",
                         [("2026-02-28", [54] * 5), ("2026-06-30", [50] * 5), ("2026-02-15", [54, 54, 55, 55, 55])])
def test_a_pension_starts_on_the_first_of_the_month_after_the_birthday(valued, months):
    """Born in August 1970 and retiring at 60. At a month-end valuation the day of birth makes no difference, on the
    29th to the 31st too."""
    points = census(*[{"date_of_birth": f"1970-08-{day}"} for day in ("01", "15", "29", "30", "31")], valuation_date=valued,
                    member_status="deferred", earliest_retirement_age=55, expected_retirement_age=60, married=0.0)
    in_payment = by_month(project(points, basis(), 80), "inforce_in_payment")
    np.testing.assert_array_equal(np.argmax(in_payment > 0, axis=0), months)


def test_certain_payments_already_made_are_counted_from_the_start_date():
    points = census({"date_of_birth": "1920-01-31", "certain_period_years": 10, "benefit_start_date": "2020-01-01"})
    paid = by_month(project(points, basis(), 60), "annuity_payment")[:, 0]
    np.testing.assert_allclose(paid[:36], 1_000.0)                                # 84 of 120 made by December 1, 2026
    assert paid[36] < 500.0


# --- Retirement ages, early retirement and lump sums ---------------------------------

def test_expected_retirement_ages_from_the_pbgc_tables():
    ages = lambda pension, now=50.0, earliest=55.0, unreduced=65.0, **kw: expected_retirement_age(  # noqa: E731
        *(np.atleast_1d(np.asarray(x, dtype=float)) for x in (now, earliest, unreduced, pension)), np.array([2041]), **kw)
    assert [ages(p)[0] for p in (500, 2_000, 6_000)] == [61, 60, 58]               # Tables II-A, II-B and II-C
    assert ages(500, category=np.array(["high"]))[0] == 58
    assert ages(500, now=63.0)[0] >= 63 and ages(500, now=68.0)[0] == 68           # never before today
    assert ages(500, unreduced=58.0)[0] <= 58                                       # nor after the unreduced age


def test_the_engine_retires_members_at_the_expected_age():
    points = census({"benefit_monthly": 500.0}, {"benefit_monthly": 6_000.0}, {"expected_retirement_age": 63},
                    {"date_of_birth": "1956-01-01"}, member_status="deferred", date_of_birth="1976-12-31",
                    earliest_retirement_age=55)
    paid = by_month(project(points, set_basis("best_estimate"), 200), "inforce_in_payment") > 0
    assert (np.argmax(paid, axis=0) / 12 + 50).tolist()[:3] == [61, 58, 63]
    assert paid[0, 3]                                                                # past the normal age: at once


def test_an_equivalent_early_pension_is_worth_the_same_on_the_plan_basis():
    """With no reduction stated, a pension from 55 and one from 65 have one value at 65 on 5% and the IRS table."""
    class PlanTable(SimpleMortality):
        """Nobody dies before retiring, and then at the plan's rates."""

        def rate_grid(self, assumption, model_points, grid):
            q = irs_unisex_mortality()[np.minimum(np.asarray(grid["attained_age"]), 120)]
            waiting = (model_points["annuitant_type"] == "employee").to_numpy()[:, None]
            return np.where(waiting, 0.0, 1 - (1 - q) ** (1 / 12))

        def last_table_age(self, assumption=None):
            return 120

        def plan_basis(self):
            return set_basis("best_estimate").provider.plan_basis()

    points = census(*[{"expected_retirement_age": age} for age in (55, 58.25, 65)], **DEFERRED, married=0.0,
                    early_retirement_reduction=np.nan)
    values = opening_reserve(points, basis(provider=PlanTable()))
    np.testing.assert_allclose(values, values[-1], rtol=1e-12)


@pytest.mark.parametrize("later", [0.05, 0.03])
def test_a_lump_sum_is_the_irs_minimum(later):
    """Added up month by month on the IRS unisex table and segment rates, which move with market rates by the
    retirement date."""
    points = census({"married": 0.0, "lump_sum_share": 0.4},
                    {"joint_date_of_birth": "1963-12-31", "survivor_percentage": 0.5, "certain_period_years": 10,
                     "lump_sum_share": 1.0},
                    **{**DEFERRED, "date_of_birth": "1966-12-31", "expected_retirement_age": 62})
    moves = MarketRates(np.array([1.0, 30.0]), np.vstack([np.full((1, 2), 0.05), np.full((1, 2), later)]))
    f = project(points, set_basis("best_estimate", market=moves), 60)
    q = 1 - (1 - np.repeat(irs_unisex_mortality(), 12)) ** (1 / 12)

    def value(member, spouse=None, share=0.0, certain=0):
        total, px, py = 0.0, 1.0, 1.0
        for month in range(len(q) - member):
            segment = 0.0517 if month < 60 else 0.0603 if month < 240 else 0.0681
            total += (1.0 if month < certain else px + share * (1 - px) * py) * (1 + segment + later - 0.05) ** (-month / 12)
            px *= 1 - q[member + month]
            if spouse:
                py *= 1 - (q[spouse + month] if spouse + month < len(q) else 1.0)
        return 1_000 * (1 - 0.05 * 3) * total

    paid, taken = by_month(f, "lump_sum"), by_month(f, "decrement_lapsed")
    assert (np.flatnonzero(paid.sum(axis=1)) == [24]).all()                          # aged 60 now, 62 in month 24
    assert paid[24, 0] / taken[24, 0] == pytest.approx(value(744), rel=1e-10)
    # The second member's spouse may have died by then: between the two values, and nearer the joint one.
    joint, alone = value(744, 780, 0.5, 120), value(744, certain=120)
    assert alone < 0.9 * joint + 0.1 * alone < paid[24, 1] / taken[24, 1] < joint


def test_a_lump_sum_counts_increases_to_the_end_of_its_own_table(tmp_path):
    """The run's mortality table ends at 66 and the IRS's at 120: the pension given up would have risen every January 1 until then."""
    points = census({"married": 0.0, "lump_sum_share": 1.0, "benefit_increase_rate": 0.03},
                    **{**DEFERRED, "date_of_birth": "1966-12-31", "expected_retirement_age": 62})
    f = project(points, build_basis("best_estimate", library=write_small_pension_set(tmp_path, segment_rates=(0.05, 0.05, 0.05))), 60)
    q = 1 - (1 - np.repeat(irs_unisex_mortality(), 12)) ** (1 / 12)
    alive = np.concatenate([[1.0], np.cumprod(1 - q[744:])])                          # aged 60 now, 62 in month 24
    increases = np.arange(len(alive)) // 12                                           # payments start in a January
    paid, taken = by_month(f, "lump_sum"), by_month(f, "decrement_lapsed")
    expected = 1_000 * (1 - 0.05 * 3) * (alive * 1.03 ** increases * 1.05 ** (-np.arange(len(alive)) / 12)).sum()
    assert paid[24, 0] / taken[24, 0] == pytest.approx(expected, rel=1e-10)


def test_months_certain_count_in_full_from_the_latest_start(tmp_path):
    """Valued as starting at 64, whenever the member is expected to retire: its 60 months certain run past the end of the mortality table."""
    basis = build_basis("best_estimate", library=write_small_pension_set(tmp_path))
    at_64 = dataclasses.replace(basis, reserve_basis=dataclasses.replace(basis.reserve_basis, deferred_retirement_age="normal"))
    given = {**DEFERRED, "gender": "Female", "date_of_birth": "1966-12-31", "earliest_retirement_age": 60, "normal_retirement_age": 64,
             "certain_period_years": 5}
    early, late = (project(census({"expected_retirement_age": age}, **given), at_64, 1)["active_life_reserve"].iloc[0] for age in (60.5, 64))
    assert late > 0 and early == pytest.approx(late, rel=1e-12)


# --- The valuation interest rate ------------------------------------------------------

def test_valuation_rate_buckets():
    """VM-V Table 1.C-1, by age at purchase and years deferred or certain."""
    ages, years = np.array([95, 85, 75, 60]), np.array([0, 5.4, 5.6, 12, 16])
    grid = np.array([valuation_rate_bucket(ages, np.full(4, y)) for y in years]).T
    assert ["".join(row) for row in grid] == ["AABCD", "BBBCD", "CCCCD", "DDDDD"]
    assert "".join(valuation_rate_bucket(np.full(5, 60), years, False)) == "AABCD"      # no life contingency


def test_the_naics_published_rates():
    rate = lambda day, age, years=0.0, premium=1e6: float(income_annuity_valuation_rate(  # noqa: E731
        pd.Series([day]), np.array([age]), np.array([years]), np.array([premium]))[0])
    assert [rate("2026-11-15", a) for a in (92, 85, 75, 60)] == [0.0475, 0.05, 0.0525, 0.055]
    assert rate("2026-11-15", 92, 20.0) == 0.055
    assert rate("2026-11-13", 85, premium=250e6) != rate("2026-11-13", 85, premium=249e6)   # jumbo: the day's rate
    assert np.isnan(rate("2017-12-31", 70)) and np.isnan(rate("2030-01-01", 70))


def test_each_certificate_locks_the_rate_of_its_purchase():
    """The reserve on the published rate equals the reserve with that rate typed in."""
    rows = [{"date_of_birth": "1945-06-15", "issue_date": "2022-01-05"},                 # aged 76: bucket C
            {"date_of_birth": "1945-06-15", "issue_date": "2025-03-01", "premium_date": "2022-01-05"},
            {"date_of_birth": "1976-12-31", "issue_date": "2023-02-15", "member_status": "deferred"},      # D
            {"member_status": "certain_only", "issue_date": "2026-10-15", "certain_period_years": 10,
             "benefit_start_date": "2024-01-01"},                                       # 7.25 years left: B
            {"date_of_birth": "1935-01-01", "issue_date": "2026-10-15", "survivor_percentage": 0.5,
             "joint_date_of_birth": "1960-01-01"}]                                      # the younger life's age: D
    points = census(*rows, valuation_interest_rate=np.nan)
    stat = set_basis("statutory")
    typed = points.assign(valuation_interest_rate=[0.02, 0.02, 0.05, 0.05, 0.055])
    np.testing.assert_allclose(opening_reserve(points, stat), opening_reserve(typed, stat), rtol=1e-12)
    with pytest.raises(ValueError, match="valuation_interest_rate"):
        opening_reserve(census(issue_date="2015-06-30", valuation_interest_rate=np.nan), stat)


# --- Expenses, longevity and the runs above the engine ----------------------------------

def test_expenses_are_the_valuation_manuals():
    """VM-22 Section 6.C.2: $50 a certificate in 2015 dollars, and 0.07% of the present value of future payments."""
    points = census({"count": 2.0})
    on = basis(policy_expense=PolicyExpense(50.0, base_year=2015, share_of_future_benefits=0.0007))
    f, plain = project(points, on), project(points, basis())
    value = plain["total_reserve"].to_numpy()                                         # the payments' present value
    lives, t = f["inforce_active"].to_numpy(), f["month"].to_numpy()
    each = 50 * 1.025 ** (2026 - 2015 + t // 12)
    np.testing.assert_allclose(f["maint_expense"], (lives * each + 0.0007 * value) / 12, rtol=1e-10)
    assert each[0] == pytest.approx(65.60, abs=0.005)
    assert f["total_reserve"].iloc[0] > value[0]


def test_mortality_improvement():
    """Improvement of 1% a year: each month's death rate x 0.99^(t/12), so more is paid."""
    points = census({}, {"survivor_percentage": 0.5})
    plain, improved = project(points, basis()), project(points, basis(mortality_improvement=0.01))
    dying = [1 - alive[1:] / alive[:-1] for alive in (by_month(f, "inforce_active")[:401, 0] for f in (plain, improved))]
    np.testing.assert_allclose(dying[1], dying[0] * 0.99 ** (np.arange(400) / 12), rtol=1e-9)
    assert improved["annuity_payment"].sum() > plain["annuity_payment"].sum()


def test_the_assets_pay_the_pensions():
    """The ALM's operating cash flow is every payment and expense, and surplus rolls forward with earnings."""
    points = census({"count": 50.0}, {**DEFERRED, "date_of_birth": "1966-12-31", "expected_retirement_age": 61, "count": 20.0,
                                      "lump_sum_share": 0.5})
    best = build_basis("best_estimate", assumption_set="group_annuity")
    result = ProjectionEngine(horizon_months=900).project(points, best, product=PrtProduct())
    bond = {"asset_id": "b", "asset_class": "bond", "par": 1e6, "coupon_rate": 0.055, "maturity_months": 240, "rating": "A"}
    alm = project_alm(result, pd.DataFrame([bond]), load_economic_scenarios("illustrative")["base"], default_strategy(),
                      AssetProjectionEngine(horizon_months=25), size_to_reserve=1.02, **BEFORE_TAX).frame
    monthly = result.total_by_month().iloc[:24]
    paid = monthly[["annuity_payment", "lump_sum", "maint_expense"]].sum(axis=1).to_numpy()
    assert monthly["lump_sum"].sum() > 0
    np.testing.assert_allclose(alm["operating_cash_flow"].iloc[:24], -paid, rtol=1e-12)
    np.testing.assert_allclose(alm["surplus"].diff().iloc[1:], alm["statutory_earnings"].iloc[:24], atol=1e-6)


# --- What is refused ------------------------------------------------------------------------

def test_vm22_purchases_are_refused_unless_the_formula_reserve_still_applies():
    points = census(issue_date="2029-03-31", valuation_date="2029-12-31")
    stat = set_basis("statutory")
    with pytest.raises(ValueError, match="ratio or the demonstration test"):
        opening_reserve(points, stat)
    for allowed in ({"annuity_pbr_exempt": True}, {"vm22_exclusion_test_passed": True}, {"vm22_from_issue_year": None}):
        assert opening_reserve(points, dataclasses.replace(stat, **allowed))[0] > 0
    assert opening_reserve(points.assign(valuation_method=ValuationMethod.CRVM.value), stat)[0] > 0      # named on the row


@pytest.mark.parametrize("record, message", [
    ({"member_status": "active"}, "member_status"),
    ({"collar": "grey"}, "collar"),
    ({"gender": "X"}, "gender"),
    ({"survivor_percentage": 50.0}, "share between 0 and 1"),
    ({"certain_period_years": 10}, "benefit_start_date"),
    ({"member_status": "certain_only"}, "certain_only"),
    ({"member_status": "certain_only", "certain_period_years": 5, "benefit_start_date": "2020-01-01"}, "still running"),
    ({**DEFERRED, "benefit_start_date": "2020-01-01"}, "before the valuation date"),
    ({**DEFERRED, "earliest_retirement_age": 66}, "in that order"),
    ({**DEFERRED, "expected_retirement_age": np.nan}, "expected_retirement_age"),
    ({**DEFERRED, "expected_retirement_age": 60, "early_retirement_reduction": np.nan}, "early_retirement_reduction"),
    ({**DEFERRED, "expected_retirement_age": 60, "lump_sum_share": 0.5}, "plan_basis"),
    ({"valuation_interest_rate": np.nan}, "valuation_interest_rate"),
])
def test_records_that_cannot_be_valued_are_named(record, message):
    bare = basis(ValuationMethod.CRVM, ConstantRateProvider({AssumptionType.MORTALITY: 0.002}))
    with pytest.raises(ValueError, match=message) as error:
        opening_reserve(census({}, record), bare)
    assert "c1" in str(error.value) and "c0" not in str(error.value)


def test_other_methods_and_the_policy_trace_are_refused():
    with pytest.raises(ValueError, match="not a reserve method for payout annuities"):
        opening_reserve(census(), basis(ValuationMethod.CARVM))
    with pytest.raises(ValueError, match="long-term care and critical illness"):
        explain_projection(census(), basis(), product=PrtProduct())
    with pytest.raises(ValueError, match="deferred_retirement_age"):
        basis(deferred_retirement_age="earliest")
    assert "total_reserve" not in project(census(), basis(ValuationMethod.NONE), 12)


# --- The shipped set and the sample census -----------------------------------------------------

@pytest.mark.parametrize("kind", ["statutory", "best_estimate"])
def test_the_shipped_tables_cover_every_adult_age(kind):
    """The collar tables stop short of the ages the total tables have, which fill them in."""
    table = build_basis(kind, assumption_set="group_annuity").provider.library.table(kind, "mortality")
    ages = np.arange(18, 121)
    for gender in ("Female", "Male"):
        for who in ("employee", "retiree", "survivor"):
            for collar in ("all", "blue", "white"):
                q = table.lookup(**{k: x for k, x in dict(gender=gender, annuitant_type=who, collar=collar, attained_age=ages,
                                                          calendar_year=2026).items() if k in table.axis_names})
                assert (np.asarray(q) > 0).all() and (np.asarray(q) <= 1).all()


def test_the_sample_census():
    run = read_valuation_run("examples/prt/2026-12-31")
    points = run.model_points
    assert len(points) == run.manifest["n_model_points"] and points["contract_number"].nunique() == 10
    assert points["member_status"].value_counts().to_dict() == run.manifest["by_member_status"]
    assert points["benefit_monthly"].sum() == pytest.approx(run.manifest["total_benefit_monthly"], abs=0.01)
    held = opening_reserve(points, set_basis("statutory"))
    estimate = opening_reserve(points, set_basis("best_estimate"))
    assert (held > 0).all() and 1.05 < held.sum() / estimate.sum() < 1.25


def test_a_retired_members_rate_is_the_one_set_when_deferred():
    """The sample keeps the rate of a member who has retired since the purchase: the bucket for a payment at 65."""
    points = sample_points()
    since = points[points["valuation_interest_rate"].notna()]
    assert len(since) > 50 and (since["member_status"] == "retired").all()
    years = 65 - (pd.to_datetime(since["issue_date"]) - pd.to_datetime(since["date_of_birth"])).dt.days / 365.25
    published = income_annuity_valuation_rate(since["issue_date"], since["issue_age"].to_numpy(), np.maximum(years, 0),
                                              since["contract_premium"].to_numpy())
    np.testing.assert_allclose(since["valuation_interest_rate"], published)
