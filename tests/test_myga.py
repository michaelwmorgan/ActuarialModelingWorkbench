"""
What these tests prove: a multi-year guaranteed annuity's guarantees, lapses,
withdrawals, valuation rates and CARVM reserve follow their rules.

  - Guarantee periods: a contract renews a year at a time, or for the same term
    with its charges, index rate and credited rate starting again; a surrender in
    the month after an expiry pays the whole account value.
  - Lapses: Table 6.5 gives the base rates of VM-22's own examples, each piece
    of the Section 6.C.5 formula matches a hand calculation, and the year after
    an expiry has its whole rate in its first month.
  - Withdrawals: the free share caps them while a charge applies; a
    tax-qualified contract pays at least its required minimum distribution.
  - Valuation rates: the New York DFS table equals the Model #820 Section 4b
    formula on the published Moody's averages for every year since 1982 (two
    cells of 2022 aside); the plan type follows the contract.
  - The Model #805 rate rounds, caps and floors the 5-year Treasury yield, and is
    set again with a new guarantee.
  - CARVM with free withdrawals is the greatest present value over every blend
    of withdrawals and a surrender, found by brute force; it is never below the
    cash surrender value.
  - An annuity issued under VM-22 is refused unless the basis says CARVM applies.
  - The sample block's account value rolls forward to the cent.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.assumptions import default_treasury_file, treasury_market, treasury_rate
from amw.assumptions.required_distributions import required_distribution_age
from amw.assumptions.tables import default_assumptions_root
from amw.core import MarketRates, duration_grid, read_valuation_run
from amw.projection import MygaProduct, ProjectionEngine
from amw.projection.engine.guarantee_periods import _guarantee_periods, _surrender_charge_grid
from amw.projection.engine.life import _guarantee_duration, _valuation_rate
from amw.projection.engine.policy_values import _withdrawal_share_grid
from amw.projection.engine.rate_sensitive import _lapse_table_axes, standard_projection_surrender_rate
from amw.projection.engine.terms import PolicyValueTerms, StandardProjectionLapse
from amw.projection.statutory import annuity_nonforfeiture_rate, carvm_reserve

from small_annuity_set import annuity_policies, write_small_annuity_set
from test_rate_sensitive import credited_by_month

ANNUITY = default_assumptions_root() / "annuity"
TERMS = MygaProduct.policy_terms


def _points(**overrides) -> pd.DataFrame:
    row = {"model_point_id": ["a"], "product": ["myga"], "issue_age": [60], "gender": ["Female"],
           "issue_date": pd.to_datetime(["2026-12-01"]), "valuation_date": pd.to_datetime(["2026-12-31"]),
           "duration_months": [0], "count": [1.0], "tax_qualified": [0], "single_premium": [100_000.0],
           "guarantee_period_years": [3], "renewal": ["same_term"], "credited_rate": [0.05],
           "minimum_credited_rate": [0.01], "has_mva": [1], "market_rate_at_issue": [0.04], "maturity_age": [100]}
    row.update(overrides)
    n = max(len(v) for v in row.values())
    frame = pd.DataFrame({k: (list(v) * n if len(v) == 1 else list(v)) for k, v in row.items()})
    frame["model_point_id"] = [f"a{i}" for i in range(n)]
    return frame


def _basis(kind="statutory", market=None, **changes):
    return dataclasses.replace(build_basis(kind, assumption_set="annuity"), market=market or MarketRates.flat(0.04),
                               **changes)


def _project(points, basis=None, months=120, product=None) -> pd.DataFrame:
    return ProjectionEngine(horizon_months=months).project(points, basis or _basis(), product=product or MygaProduct()).frame


def _with_terms(**changes) -> MygaProduct:
    product = MygaProduct()
    product.policy_terms = dataclasses.replace(TERMS, **changes)
    return product


# --- Step 1e: guarantee periods ---------------------------------------------

def test_guarantees_renew_by_design():
    points = _points(renewal=["same_term", "annual"])
    p = _guarantee_periods(points, TERMS, 8)
    np.testing.assert_array_equal(p.number[0], [0, 0, 0, 1, 1, 1, 2, 2])
    np.testing.assert_array_equal(p.end_year[0], [3, 3, 3, 6, 6, 6, 9, 9])
    np.testing.assert_allclose(p.surrender_charge[0], [0.09, 0.08, 0.07, 0.09, 0.08, 0.07, 0.09, 0.08])
    np.testing.assert_array_equal(p.window[0], [False, False, False, True, False, False, True, False])
    np.testing.assert_array_equal(p.number[1], [0, 0, 0, 1, 2, 3, 4, 5])
    np.testing.assert_allclose(p.surrender_charge[1], [0.09, 0.08, 0.07, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(p.window[1], [False, False, False, True, False, False, False, False])


def test_the_window_pays_the_whole_account_value():
    points = _points()
    charge = _surrender_charge_grid(_guarantee_periods(points, TERMS, 6), duration_grid(points, 60))[0]
    np.testing.assert_allclose(charge[[35, 36, 37, 38, 47, 48]], [0.07, 0.0, 0.0, 0.09, 0.09, 0.08])
    f = _project(points, _basis(market=MarketRates.flat(0.06)), months=60)
    share = (f["cash_surrender_value"] / f["account_value"]).to_numpy()
    np.testing.assert_allclose(share[[36, 37]], 1.0)
    # Out of the window: the charge, and an adjustment from the 6% index of the new guarantee (34 months left).
    assert share[38] == pytest.approx(0.91 * (1.06 / 1.0625) ** (34 / 12), rel=1e-9)
    assert share[35] == pytest.approx(0.93 * (1.04 / 1.0625) ** (1 / 12), rel=1e-9)


def test_renewals_take_the_market_rate_when_they_start():
    path = np.where(np.arange(121)[:, None] >= 36, 0.06, 0.04)
    points = _points(renewal=["same_term", "annual"])
    market = MarketRates([1.0, 30.0], np.repeat(path, 2, axis=1))
    credited = credited_by_month(points, TERMS, market, 120)
    np.testing.assert_allclose(credited[:, [0, 35, 36, 71]], [[0.05, 0.05, 0.05, 0.05]] * 2)     # 6% less 1%
    falling = MarketRates([1.0, 30.0], np.repeat(np.where(np.arange(121)[:, None] >= 37, 0.02, 0.05), 2, axis=1))
    credited = credited_by_month(points, TERMS, falling, 120)
    np.testing.assert_allclose(credited[0, [36, 71, 72]], [0.04, 0.04, 0.01])                    # locked 3 years
    np.testing.assert_allclose(credited[1, [36, 47, 48]], [0.04, 0.04, 0.01])                    # locked 1 year


def test_guarantee_period_errors():
    with pytest.raises(ValueError, match="No surrender charge schedule"):
        _guarantee_periods(_points(guarantee_period_years=[4]), TERMS, 5)
    with pytest.raises(ValueError, match="renewal must be one of"):
        _guarantee_periods(_points(renewal=["monthly"]), TERMS, 5)
    with pytest.raises(ValueError, match="whole years"):
        _guarantee_periods(_points(guarantee_period_years=[0]), PolicyValueTerms(
            death_benefit="account_value", surrender_value="account_value", maturity_benefit="account_value"), 5)


# --- Step 1f: VM-22's standard projection lapses ----------------------------

@pytest.mark.parametrize("renewal, expected", [
    ("annual", [0.01, 0.01, 0.01, 0.75, 0.10, 0.075, 0.03]),       # Table 6.5's Example 1
    ("same_term", [0.01, 0.01, 0.01, 0.75, 0.01, 0.01, 0.75]),     # Example 2
])
def test_base_lapses_match_the_valuation_manuals_examples(renewal, expected):
    periods = _guarantee_periods(_points(renewal=[renewal]), TERMS, 7)
    axes = _lapse_table_axes(periods, np.arange(7)[None, :])
    table = pd.read_csv(ANNUITY / "lapse.csv").set_index(["years_from_charge_expiry", "guarantee_status"])["rate"]
    base = [table[(row, col)] for row, col in zip(axes["years_from_charge_expiry"][0], axes["guarantee_status"][0])]
    np.testing.assert_allclose(base, expected)


def test_standard_projection_formula_by_hand():
    rule = StandardProjectionLapse()

    def rate(base=0.02, gmir=0.02, cr=0.04, mr=0.04, share=1.0, mva=False, charges=False):
        return float(standard_projection_surrender_rate(rule, *map(np.array, (base, gmir, cr, mr, share, mva, charges))))

    assert [rate(gmir=g) for g in (0.01, 0.0101, 0.025, 0.0251)] == pytest.approx([0.025, 0.02, 0.02, 0.014])
    assert rate(cr=0.036) == pytest.approx(0.02)                                     # inside the 50 bp buffer
    assert rate(cr=0.025) == pytest.approx(0.02 + 0.0125)                            # 1 point below the buffer
    assert rate(cr=0.015) == pytest.approx(0.02 + 0.0125 * 2 ** 2.5)
    assert rate(cr=0.015, charges=True) == pytest.approx(0.02 + 0.0125 * 2 ** 2.0)
    assert rate(cr=0.015, charges=True, share=0.93) == pytest.approx(0.02 + 0.05 * 0.65)
    assert rate(cr=0.015, share=0.80) == pytest.approx(0.02)                         # a fifth lost: no response
    assert rate(cr=0.015, mva=True) == pytest.approx(0.02)
    assert rate(cr=0.05) == pytest.approx(0.02 - 0.0125)
    assert rate(cr=0.07) == pytest.approx(0.005) and rate(cr=0.0, mr=0.10) == pytest.approx(0.90)


def test_the_expiry_year_lapses_in_its_first_month():
    basis = _basis("best_estimate", MarketRates.flat(0.04))
    f = _project(_points(), basis, months=60)
    lapsed = np.diff(f["decrement_lapsed"], prepend=0.0)[1:]                        # in each month 0, 1, ...
    lives = f["inforce_active"].to_numpy()
    share = lapsed / lives[:-1]
    assert share[36] > 0.5 and np.allclose(share[37:48], 0.0, atol=1e-12) and (share[:36] > 0).all()
    # 1% base x 1.25 at a 1% minimum rate, and no response to rates while a market value adjustment applies (deaths
    # in the month take a little of it).
    np.testing.assert_allclose(share[:36], 1 - (1 - 0.0125) ** (1 / 12), rtol=2e-3)


@pytest.mark.parametrize("issued, valued", [("2025-01-31", "2026-06-30"), ("2025-01-29", "2027-02-28")])
def test_an_expiry_is_not_missed_on_a_month_end_issue_date(issued, valued):
    points = _points(issue_date=pd.to_datetime([issued]), valuation_date=pd.to_datetime([valued]),
                     account_value=[108_000.0], renewal=["same_term", "annual"]).drop(columns="duration_months")
    f = _project(points, _basis("best_estimate"), months=48)
    lives = f.pivot(index="month", columns="model_point_id", values="inforce_active")
    leaving = 1 - lives.shift(-1) / lives
    assert ((leaving > 0.5).sum() == 1).all()                                       # one shock each, at the expiry
    expiry = (pd.Period(issued, "M") + 36 - pd.Period(valued, "M")).n
    assert (leaving.idxmax() == expiry).all()


# --- Step 2d: withdrawals and required distributions ------------------------

def test_withdrawals_are_capped_while_a_charge_applies_and_floored_at_the_rmd():
    points = _points(issue_age=[74], tax_qualified=[1, 0], has_mva=[0])
    f = _project(points, _basis(), months=60)
    for i, a in enumerate(["a0", "a1"]):
        rows = f[f["model_point_id"] == a].reset_index(drop=True)
        paid = (rows["partial_withdrawal"] / (rows["account_value"] + rows["premium"])).to_numpy()
        if i:
            np.testing.assert_allclose(1 - (1 - paid) ** 12, 0.016, rtol=1e-9)
        else:                                                                       # Table: 3.95% to 74, 4.8% from 75
            np.testing.assert_allclose(1 - (1 - paid[:12]) ** 12, max(0.0395, 1 / 25.5), rtol=1e-9)
            np.testing.assert_allclose(1 - (1 - paid[12:24]) ** 12, 0.048, rtol=1e-9)
    tight = _project(points, _basis(), months=40, product=_with_terms(free_withdrawal=0.03))
    rows = tight[tight["model_point_id"] == "a0"].reset_index(drop=True)
    paid = 1 - (1 - (rows["partial_withdrawal"] / (rows["account_value"] + rows["premium"])).to_numpy()) ** 12
    np.testing.assert_allclose(paid[[0, 12, 24]], [1 / 25.5, 1 / 24.6, 1 / 23.7], rtol=1e-9)     # RMD above the free 3%


def test_required_distributions_start_by_year_of_birth():
    np.testing.assert_array_equal(required_distribution_age(np.array([1950, 1951, 1959, 1960, 1975])), [72, 73, 73, 75, 75])
    provider = _basis().provider
    share = provider.required_distribution_share(np.array([[72, 73, 75, 120, 125]] * 2), np.array([1952.0, 1965.0]))
    np.testing.assert_allclose(share, [[0, 1 / 26.5, 1 / 24.6, 0.5, 0.5], [0, 0, 1 / 24.6, 0.5, 0.5]])


def test_a_qualified_contract_needs_a_birth_year():
    points = _points(tax_qualified=[1]).drop(columns=["issue_date", "valuation_date"])
    grid = {**duration_grid(points, 12), "tax_qualified": np.ones((1, 1), dtype=int)}
    charged = np.ones((1, 12), dtype=bool)
    with pytest.raises(ValueError, match="date_of_birth"):
        _withdrawal_share_grid(points, TERMS, _basis(), grid, charged)
    share = _withdrawal_share_grid(points.assign(date_of_birth="1966-05-01"), TERMS, _basis(), grid, charged)
    np.testing.assert_allclose(1 - (1 - share) ** 12, 0.021)


# --- Step 1d: valuation rates -----------------------------------------------

def test_plan_type_and_guarantee_set_the_valuation_rate():
    points = _points(has_mva=[1, 0, 1], issue_date=pd.to_datetime(["2023-07-01"] * 3))
    np.testing.assert_allclose(_valuation_rate(points, _basis(), *_guarantee_duration(points, _basis(), MygaProduct())),
                               [0.0425, 0.04, 0.0425])
    points["valuation_plan_type"] = [None, "", "a"]
    _, plan = _guarantee_duration(points, _basis(), MygaProduct())
    assert list(plan) == ["B", "C", "A"]


# --- Step 6j: the Model #805 rate -------------------------------------------

def test_nonforfeiture_rate_rounds_caps_and_floors():
    rate = annuity_nonforfeiture_rate(np.array([0.0372, 0.0377, 0.0500, 0.0050, 0.0050, np.nan]),
                                      np.array([2024, 2024, 2024, 2021, 2020, 2024]))
    np.testing.assert_allclose(rate, [0.0245, 0.0250, 0.03, 0.0015, 0.01, np.nan])


def test_nonforfeiture_rate_and_minimum_come_from_the_year_of_issue():
    points = _points(issue_date=pd.to_datetime(["2021-07-01"]), duration_months=[65], account_value=[120_000.0],
                     renewal=["same_term", "annual"], minimum_credited_rate=[np.nan], credited_rate=[0.0])
    at_issue = annuity_nonforfeiture_rate(treasury_rate(np.array([2021 * 12 + 5]), 5.0), np.array([2021]))[0]
    at_renewal = annuity_nonforfeiture_rate(treasury_rate(np.array([2024 * 12 + 5]), 5.0), np.array([2024]))[0]
    assert at_issue == pytest.approx(0.0015) and at_renewal == pytest.approx(0.03)
    f = _project(points, _basis(market=MarketRates.flat(0.03)), months=36)
    first = f[f["month"] == 0].set_index("model_point_id")
    credited = (1 + first["interest_credited"] / (first["account_value"] - first["partial_withdrawal"])) ** 12 - 1
    np.testing.assert_allclose(credited, at_issue, rtol=1e-6)                       # the default minimum credited rate


def test_treasury_yields_past_the_file():
    last = pd.read_csv(default_treasury_file()).iloc[-1]
    month = pd.Period(last["month"], "M").year * 12 + pd.Period(last["month"], "M").month - 1
    got = treasury_rate(np.array([month, month + 15, month + 16, 1950 * 12]), 5.0)
    assert got[0] == got[1] == last["5y"] and np.isnan(got[2:]).all()
    assert treasury_market("2026-11").rate(5.0, 100) == pytest.approx(0.0477)


# --- Step 6e: CARVM with free withdrawals -----------------------------------

def _every_blend(q, i, av0, g, sc, mva, f, n, nf0, nf_rate):
    """The greatest present value of the benefits over every choice, each year, of
    keeping the contract or taking the free share first, then a surrender or
    maturity."""
    v = 1 / (1 + i)
    best = -np.inf
    for stop in range(n + 1):
        for takes in itertools.product((False, True), repeat=stop):
            for free_at_end in (False, True):
                av, nf, full, alive, value = av0, nf0, 1.0, 1.0, 0.0
                for s in range(stop):
                    if takes[s]:
                        value += alive * v ** s * f * full * av
                        full *= 1 - f
                    av_next = av * (1 + g[s])
                    value += alive * q[s] * v ** (s + 1) * full * av_next
                    alive, av, nf = alive * (1 - q[s]), av_next, (nf - 50.0) * (1 + nf_rate[s])
                paid = (1 - sc[stop]) * (1 + mva[stop]) if stop < n else 1.0
                share = f + (1 - f) * paid if free_at_end else paid
                best = max(best, value + alive * v ** stop * full * max(av * share, nf if stop < n else 0.0, 0.0))
    return best


@pytest.mark.parametrize("rate, free", [(0.045, 0.10), (0.02, 0.10), (0.07, 0.25), (0.045, 0.0)])
def test_carvm_is_the_greatest_value_over_every_blend(rate, free):
    n = 6
    rng = np.random.default_rng(5)
    q = np.r_[rng.uniform(0.005, 0.03, n)]
    g = np.array([0.05, 0.05, 0.05, 0.0015, 0.0015, 0.0015])
    sc = np.array([0.09, 0.08, 0.07, 0.0, 0.08, 0.07])
    mva = np.array([-0.03, -0.02, -0.01, 0.0, 0.0, 0.0])
    nf_rate = np.array([0.03, 0.03, 0.03, 0.0015, 0.0015, 0.0015])
    got = carvm_reserve(q[None], np.array([rate]), 0, np.array([100_000.0]), g[None], sc[None], np.array([n]),
                        nonforfeiture=np.array([87_500.0]), nonforfeiture_rate=nf_rate[None],
                        market_value_adjustment=mva[None], free_withdrawal=free)
    assert got[0] == pytest.approx(_every_blend(q, rate, 100_000.0, g, sc, mva, free, n, 87_500.0, nf_rate), rel=1e-10)


@pytest.mark.parametrize("market", [0.01, 0.04, 0.08])
def test_reserve_is_never_below_the_cash_value(market):
    points = _points(renewal=["same_term", "annual", "same_term", "annual"], has_mva=[1, 1, 0, 0],
                     guarantee_period_years=[3, 5, 7, 10])
    f = _project(points, _basis(market=MarketRates.flat(market)), months=200)
    after = f[f["month"] > 0]                                                       # the premium is paid in month 0
    assert (after["active_life_reserve"] >= after["cash_surrender_value"] * (1 - 1e-12)).all()
    assert (after["cash_surrender_value"] > 0).all()


def test_a_contract_past_the_reserve_table_needs_a_maturity_age(tmp_path):
    """The reserve's mortality table ends at 74 and the run's at 78: without a maturity age the contract would have no reserve from 75 on."""
    basis = dataclasses.replace(build_basis("best_estimate", library=write_small_annuity_set(tmp_path, statutory_last_age=74)),
                                market=MarketRates.flat(0.04))
    points = annuity_policies({"maturity_age": np.nan}, {"maturity_age": np.nan, "issue_age": 62})
    with pytest.raises(ValueError, match=r"1 policies \(\['p0'\]\) are still in force past the last age"):
        ProjectionEngine(horizon_months=40).project(points, basis)
    held = ProjectionEngine(horizon_months=40).project(points.assign(maturity_age=[75, 75]), basis).frame.query("month == 0")
    assert (held["active_life_reserve"] > 0.0).all()


# --- VM-22 -------------------------------------------------------------------

def test_vm22_issues_are_refused_unless_carvm_still_applies():
    points = _points(issue_date=pd.to_datetime(["2029-03-01"]), valuation_date=pd.to_datetime(["2029-12-31"]),
                     duration_months=[9], account_value=[103_000.0], valuation_interest_rate=[0.045])
    with pytest.raises(ValueError, match="VM-22"):
        _project(points, months=12)
    held = [_project(points, _basis(**{flag: True}), months=12)["active_life_reserve"]
            for flag in ("annuity_pbr_exempt", "vm22_exclusion_test_passed")]
    np.testing.assert_allclose(held[0], held[1])
    assert (held[0] > 0).all()
    with pytest.raises(ValueError, match="VM-22"):                                  # adopted early
        _project(_points(), _basis(vm22_from_issue_year=2026), months=12)
    named = points.assign(valuation_method="gross_premium_valuation")
    assert len(_project(named, months=12)) == 12


# --- The sample block --------------------------------------------------------

def test_the_sample_blocks_account_value_rolls_forward():
    points = read_valuation_run("examples/myga/2026-12-31").model_points
    assert len(points) == 1000 and points["model_point_id"].is_unique
    f = _project(points, _basis("best_estimate", treasury_market("2026-11")), months=240)
    by_contract = {c: f.pivot(index="month", columns="model_point_id", values=c).to_numpy() for c in (
        "inforce_active", "account_value", "cash_surrender_value", "interest_credited", "partial_withdrawal",
        "death_benefit", "surrender_benefit")}
    lives, av, csv, interest, withdrawn, death, surrender = by_contract.values()
    # A surrender releases the account value; the charge and adjustment on it are the difference from what is paid.
    with np.errstate(divide="ignore", invalid="ignore"):
        released = death[1:] + surrender[1:] * av[1:] / csv[1:]
    rolled = av[:-1] + interest[:-1] - withdrawn[:-1] - released
    stays = lives[1:] > 0                                                           # not matured by the next month
    assert stays.any(axis=1).all() and (~stays).any()
    np.testing.assert_allclose(av[1:][stays], rolled[stays], atol=0.01, rtol=0)
    t = f.groupby("month").sum(numeric_only=True)
    assert t["net_cash_flow"].iloc[1:].lt(0).all()
