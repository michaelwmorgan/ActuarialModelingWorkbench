"""
What these tests prove: a dividend of zero changes nothing in an ALM run, and any other leaves the
assets just before the year-end balance sheet and no sooner; after the dividends, capital is the
target at every year-end, on the US and the Bermuda basis, when the run and its requirement are
worked out afresh with those dividends, or above it where what counts as surplus jumps; the year's account adds up to the change in surplus;
the values agree with ones worked by hand, and the value of the business is its profit less the cost
of capital; what blocks pay adds up to what their company pays; the dividend that needs no approval
is the one the law's formula gives.

Back-trace: `docs/formula-map.md` Steps D1-D7.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from test_bscr import SCENARIOS, VALUATION, _assets, _strategy, annuity, life  # noqa: F401  (two blocks to share)

from amw.assets import AssetProjectionEngine
from amw.runner import (
    BscrRules,
    DividendRules,
    ImrLimits,
    IncomeTax,
    RbcRules,
    capital_table,
    combine_distributable,
    distributable_values,
    project_alm,
    project_bscr,
    project_distributable_earnings,
    project_liability_scenarios,
)
from amw.runner.distributable import RESERVE_LEFT, ReserveLeft, _with_ordinary_limit

MONTHS = 37
YEAR_ENDS = [0, 12, 24, 36]
CAPITAL = RbcRules(prior_year_premium=2e6, issuers=200)


def _us_run(block, **more):
    basis = dataclasses.replace(block.basis, rbc_exposures=True)
    liability = project_liability_scenarios(block.model_points, basis, SCENARIOS, engine=block.engine, product=block.product)
    given = dict(size_to_reserve=1.10, valuation_date=VALUATION, income_tax=IncomeTax(), imr_limits=ImrLimits(), rbc=CAPITAL)
    return project_alm(liability, _assets(), SCENARIOS, _strategy(), AssetProjectionEngine(horizon_months=MONTHS), **{**given, **more})


def _again(run, dividends):
    """The run once more from its own arguments, with dividends."""
    return project_alm(**run.inputs["run"], assets=run.asset_inventory, scenarios=SCENARIOS, asset_engine=run.inputs["asset_engine"],
                       dividends=dividends)


def _by_month(result):
    """The dividends of a result as `project_alm` takes them."""
    out = {}
    for name in SCENARIOS:
        out[name] = np.zeros(MONTHS)
        out[name][YEAR_ENDS] = result.scenario(name)["distributable_earnings"]
    return out


def _allowed(rules, *runs):
    return rules.tolerance * sum(run.meta["opening_reserve"] for run in runs)


@pytest.fixture(scope="module")
def runs(annuity, life):  # noqa: F811
    return {"annuity": _us_run(annuity[0]), "life": _us_run(life[0])}


@pytest.fixture(scope="module")
def us(runs):
    return {name: project_distributable_earnings(run) for name, run in runs.items()}


@pytest.fixture(scope="module")
def bermuda(annuity, life):  # noqa: F811
    return {name: project_distributable_earnings(alm, DividendRules(basis="bermuda"), bel, block, BscrRules(issuers=200))
            for name, (block, bel, alm) in (("annuity", annuity), ("life", life))}


# ---------------------------------------------------------------------------
# Step D1: a dividend in the ALM run
# ---------------------------------------------------------------------------

def test_dividends_of_zero_change_nothing(runs):
    for run in runs.values():
        same = _again(run, {name: np.zeros(MONTHS) for name in SCENARIOS})
        pd.testing.assert_frame_equal(same.frame.drop(columns="dividend_paid"), run.frame, check_exact=True)
        pd.testing.assert_frame_equal(same.rbc.frame, run.rbc.frame, check_exact=True)
        pd.testing.assert_frame_equal(same.tax_returns, run.tax_returns, check_exact=True)


def test_a_dividend_leaves_just_before_the_balance_sheet(annuity):  # noqa: F811
    """Before tax, where nothing but the dividend and what it would have earned can move surplus."""
    run = _us_run(annuity[0], income_tax=None, imr_limits=None, rbc=None)
    paid = np.zeros(MONTHS)
    paid[[0, 12, 24]] = [50_000.0, 100_000.0, -30_000.0]                              # the last is added by the owner
    after = _again(run, {name: paid for name in SCENARIOS})
    for name in SCENARIOS:
        old, new = run.scenario(name), after.scenario(name)
        np.testing.assert_allclose(new["surplus"].iloc[0], old["surplus"].iloc[0] - 50_000.0)
        one = _again(run, {n: np.where(np.arange(MONTHS) == 12, paid, 0.0) for n in SCENARIOS}).scenario(name)
        np.testing.assert_allclose(one["surplus"].iloc[:12], old["surplus"].iloc[:12], rtol=1e-12)
        np.testing.assert_allclose(one["surplus"].iloc[12], old["surplus"].iloc[12] - 100_000.0, rtol=1e-10)
        assert one["surplus"].iloc[24] < old["surplus"].iloc[24] - 100_000.0                                  # and what it would have earned
        for rows in (new, one):
            moved = rows["statutory_earnings"].iloc[:-1] - rows["dividend_paid"].iloc[:-1]
            np.testing.assert_allclose(np.diff(rows["surplus"]), moved, atol=1e-5)
        np.testing.assert_array_equal(new["operating_cash_flow"].iloc[:-1], old["operating_cash_flow"].iloc[:-1])
        assert new["dividend_paid"].iloc[[11, 23]].tolist() == [100_000.0, -30_000.0]


def test_dividends_are_given_for_every_month_and_scenario(runs):
    with pytest.raises(KeyError, match="No dividends for scenario 'step up'"):
        _again(runs["annuity"], {"flat": np.zeros(MONTHS)})
    with pytest.raises(ValueError, match="an amount for each month 0..36"):
        _again(runs["annuity"], {name: np.zeros(3) for name in SCENARIOS})


# ---------------------------------------------------------------------------
# Steps D2 and D3: what can be paid
# ---------------------------------------------------------------------------

def test_what_is_left_is_the_us_target_at_every_year_end(runs, us):
    for name, result in us.items():
        fresh = _again(runs[name], _by_month(result))
        allowed = _allowed(result.rules, runs[name])
        for scenario in SCENARIOS:
            own, rows, rbc = result.scenario(scenario), fresh.scenario(scenario).iloc[YEAR_ENDS], fresh.rbc.frame.query("scenario == @scenario")
            assert own["year"].tolist() == [2026, 2027, 2028, 2029]
            np.testing.assert_allclose(rows["surplus"], 8.0 * rbc["authorized_control_level"], atol=allowed)
            np.testing.assert_allclose(rows["surplus"], own["surplus_held"], rtol=1e-9)
            np.testing.assert_allclose(rbc["rbc_ratio"], 8.0, atol=0.01)
            np.testing.assert_allclose((own["surplus_before"] - own["distributable_earnings"]).iloc[1:], own["surplus_held"].iloc[1:], rtol=1e-12)
        assert all(1 <= n <= 6 for n in result.passes.values())


def test_the_target_ratio_is_the_rbc_rules(annuity, us):  # noqa: F811
    more = project_distributable_earnings(_us_run(annuity[0], rbc=dataclasses.replace(CAPITAL, target_ratio=10.0)))
    np.testing.assert_allclose(more.capital.frame["rbc_ratio"], 10.0, atol=0.01)
    assert (more.values["cost_of_capital"] > us["annuity"].values["cost_of_capital"]).all()


def test_when_the_owner_adds_nothing_capital_recovers_first(annuity):  # noqa: F811
    run = _us_run(annuity[0], size_to_reserve=1.05)
    adds, waits = (project_distributable_earnings(run, DividendRules(owner_adds_capital=x)) for x in (True, False))
    assert adds.frame["distributable_earnings"].min() < 0 and waits.frame["distributable_earnings"].min() == pytest.approx(0.0, abs=1e-6)
    allowed = _allowed(waits.rules, run)
    room = waits.frame["capital"] - waits.frame["required_capital"]
    paid = waits.frame["distributable_earnings"] > allowed
    assert (room <= allowed).all() and (room < -allowed).any() and paid.any()
    np.testing.assert_allclose(room[paid], 0.0, atol=allowed)                                         # a dividend only once the target is met


def test_where_what_counts_jumps_the_most_is_paid_that_meets_the_target(annuity):  # noqa: F811
    """Above an RBC ratio of 300% three years of deferred tax counts and not one, and a negative IMR counts, each by the ratio before it.
    The target is between what surplus is just under one of these ratios and just over it, so capital stays above the target, and with a
    little more paid it is under it."""
    run = _us_run(annuity[0], rbc=dataclasses.replace(CAPITAL, target_ratio=3.4))
    result = project_distributable_earnings(run)
    allowed, frame = _allowed(result.rules, run), result.frame
    assert (frame["capital"] - frame["required_capital"] > 20 * allowed).all() and max(result.passes.values()) <= 5
    x, level = result.capital.exposures, result.capital.frame["authorized_control_level"]
    before_imr = (x["surplus_before_limits"] - (-x["imr_balance"]).clip(lower=0.0)) / level
    just_past = np.minimum((before_imr - 3.0).abs(), (result.capital.frame["rbc_ratio_before_deferred_tax"] - 3.0).abs())
    np.testing.assert_allclose(just_past, 0.0, atol=0.003)
    paid = _by_month(result)
    more = _again(run, {name: np.where(np.arange(MONTHS) == 36, x + 3 * allowed, x) for name, x in paid.items()}).rbc.frame
    short = more["total_adjusted_capital"] < more["required_capital"]
    assert short.tolist() == [False, False, False, True] * 2


def test_what_is_left_meets_both_bermuda_limits_and_one_exactly(annuity, life, bermuda):  # noqa: F811
    for name, (block, bel, alm) in (("annuity", annuity), ("life", life)):
        result, allowed = bermuda[name], _allowed(bermuda[name].rules, alm)
        fresh = project_bscr(_again(alm, _by_month(result)), bel, block, VALUATION, BscrRules(issuers=200))        # every step afresh
        np.testing.assert_allclose(result.frame["capital"], fresh.frame["capital"], rtol=1e-6)
        np.testing.assert_allclose(result.frame["required_capital"], 1.2 * fresh.frame["enhanced_capital_requirement"], rtol=1e-6)
        room = np.minimum(fresh.frame["capital"] - 1.2 * fresh.frame["enhanced_capital_requirement"], result.frame["surplus_held"])
        np.testing.assert_allclose(room, 0.0, atol=1.01 * allowed)


def test_without_a_floor_only_the_economic_capital_counts(life):  # noqa: F811
    block, bel, alm = life
    rules = DividendRules(basis="bermuda", bermuda_target=1.5, statutory_floor=None)
    result = project_distributable_earnings(alm, rules, bel, block, BscrRules(issuers=200))
    np.testing.assert_allclose(result.frame["capital"], result.frame["required_capital"], atol=_allowed(rules, alm))
    np.testing.assert_allclose(result.capital.frame["bscr_ratio"], 1.5, atol=0.01)
    assert (result.frame["surplus_held"] < 0).all()                                  # future profit counts as capital there


# ---------------------------------------------------------------------------
# Steps D4 and D5: the account and the values
# ---------------------------------------------------------------------------

def test_the_account_adds_up_and_its_parts_are_the_runs_own(runs, us):
    for name, result in us.items():
        for scenario in SCENARIOS:
            f, rows = result.scenario(scenario), result.alm.scenario(scenario)
            years = [slice(a, b) for a, b in zip(YEAR_ENDS[:-1], YEAR_ENDS[1:])]
            np.testing.assert_allclose(f["net_income"].iloc[1:], [rows["net_income"].iloc[y].sum() for y in years], rtol=1e-12)
            total = f["net_income"] + f["other_surplus_changes"] - f["surplus_held"].diff()
            np.testing.assert_allclose(f["distributable_earnings"].iloc[1:], total.iloc[1:], atol=1e-6)
            made = f["income_on_surplus"] + f["profit_on_business"]
            np.testing.assert_allclose(made.iloc[1:], (f["net_income"] + f["other_surplus_changes"]).iloc[1:], atol=1e-6)
            assert made.iloc[0] == 0.0
            # what else moves surplus: the deferred tax that counts, and the negative IMR that does not
            at = rows.iloc[YEAR_ENDS].reset_index(drop=True)
            other = (at["admitted_deferred_tax"] - at["nonadmitted_imr"]).diff()
            np.testing.assert_allclose(f["other_surplus_changes"].iloc[1:], other.iloc[1:], atol=1e-4)
            # the first day starts from the block's own surplus, and the payment moves the deferred tax that counts
            first = runs[name].scenario(scenario).iloc[0]
            assert f["surplus_before"].iloc[0] == first["surplus"]
            assert f["other_surplus_changes"].iloc[0] == pytest.approx(at["admitted_deferred_tax"].iloc[0] - first["admitted_deferred_tax"], abs=1e-6)
            assert f["surplus_held"].iloc[0] == pytest.approx(first["surplus"] + f["other_surplus_changes"].iloc[0]
                                                              - f["distributable_earnings"].iloc[0])
            earned = [np.prod(1 + 0.79 * rows["net_investment_income"].iloc[y] / rows["asset_book_value"].iloc[y]) - 1 for y in years]
            np.testing.assert_allclose(f["income_on_surplus"].iloc[1:], earned * f["surplus_held"].iloc[:-1].to_numpy(), rtol=1e-9)
            assert f["released_at_end"].tolist() == [0.0, 0.0, 0.0, f["surplus_held"].iloc[-1]]


def test_values_worked_by_hand():
    """100 held for two years, which earns 5% after tax, and a business that makes 7 a year: the owner gets 12 and 112, a return of 12%."""
    frame = pd.DataFrame({"scenario": "s", "month": [0, 12, 24], "surplus_before": [121.0, 112.0, 112.0], "surplus_held": [100.0, 100.0, 100.0],
                          "distributable_earnings": [20.0, 12.0, 12.0], "other_surplus_changes": [-1.0, 0.0, 0.0],
                          "released_at_end": [0.0, 0.0, 100.0], "income_on_surplus": [0.0, 5.0, 5.0], "profit_on_business": [0.0, 7.0, 7.0]})
    value = distributable_values(frame, (0.10, 0.12)).set_index("discount_rate").loc[0.10]
    present = 12 / 1.1 + 112 / 1.21
    by_hand = {"opening_surplus": 121.0, "day_one": 20.0, "day_one_deferred_tax": -1.0, "surplus_held": 100.0, "pv_distributable_earnings": present,
               "appraisal_value": 20 + present, "value_of_business": present - 100, "pv_profit_on_business": 7 / 1.1 + 7 / 1.21,
               "cost_of_capital": 5 / 1.1 + 5 / 1.21, "return_on_capital": 0.12}
    for column, amount in by_hand.items():
        assert value[column] == pytest.approx(amount), column
    # nothing is left at its own return
    assert distributable_values(frame, (0.12,))["value_of_business"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_the_value_of_the_business_is_its_profit_less_the_cost_of_capital(us, bermuda):
    for result in (*us.values(), *bermuda.values()):
        v = result.values
        assert v["discount_rate"].tolist() == [0.08, 0.10, 0.12] * 2
        np.testing.assert_allclose(v["value_of_business"], v["pv_profit_on_business"] - v["cost_of_capital"], atol=1e-5)
        np.testing.assert_allclose(v["appraisal_value"], v["opening_surplus"] + v["day_one_deferred_tax"] + v["value_of_business"], atol=1e-5)
        for scenario in SCENARIOS:                                                   # and by plain discounting
            f, own = result.scenario(scenario), v[v["scenario"] == scenario].set_index("discount_rate")
            flows = f["distributable_earnings"].to_numpy() + np.array([0, 0, 0, f["surplus_held"].iloc[-1]])
            assert own.loc[0.10, "appraisal_value"] == pytest.approx(flows @ 1.1 ** -np.arange(4.0))
            back = own["return_on_capital"].iloc[0]
            if np.isfinite(back):
                assert flows[1:] @ (1 + back) ** -np.arange(1.0, 4.0) == pytest.approx(f["surplus_held"].iloc[0])


# ---------------------------------------------------------------------------
# Step D6: the ordinary dividend limit; the end of the run
# ---------------------------------------------------------------------------

def test_the_dividend_that_needs_no_approval(us, bermuda):
    for result in us.values():
        f, rows = result.scenario("flat"), result.alm.scenario("flat")
        gain = [(rows["net_income"] + rows["default_loss"] - rows["realized_loss_in_income"]).iloc[a:a + 12].sum() for a in YEAR_ENDS[:3]]
        np.testing.assert_allclose(f["net_gain"].iloc[1:], gain, rtol=1e-9)
        limit = [max(0.10 * f["surplus_held"][k], f["net_gain"][k]) for k in (1, 2)]
        np.testing.assert_allclose(f["ordinary_dividend_limit"], [np.nan, np.nan, *limit])                  # 2027's needs 2026's gain
        assert f["over_ordinary_limit"].tolist() == [False, False, *(f["distributable_earnings"].iloc[2:].to_numpy() > limit)]
    f = bermuda["life"].scenario("flat")
    np.testing.assert_allclose(f["ordinary_dividend_limit"], [np.nan, *0.25 * f["surplus_held"].clip(lower=0).iloc[:-1]], atol=1e-6)


def test_a_part_year_gives_no_net_gain_for_the_limit():
    """Valued on June 30: the first December 31 closes only half of a year."""
    frame = pd.DataFrame({"scenario": "s", "month": [0, 6, 18, 30], "surplus_held": 100.0, "net_gain": [0.0, 4.0, 30.0, 9.0],
                          "distributable_earnings": 20.0})
    out = _with_ordinary_limit(frame, "us")
    np.testing.assert_array_equal(out["ordinary_dividend_limit"], [np.nan, np.nan, np.nan, 30.0])
    assert not out["over_ordinary_limit"].any()
    assert _with_ordinary_limit(frame, "bermuda")["ordinary_dividend_limit"].iloc[1:].tolist() == [25.0] * 3


def test_a_run_that_stops_early_says_so(runs):
    with pytest.warns(ReserveLeft, match="of the opening reserve still held"):
        result = project_distributable_earnings(runs["life"])
    reserve = result.scenario("flat")["total_reserve"]
    assert result.reserve_left >= reserve.iloc[-1] / reserve.iloc[0] > RESERVE_LEFT


# ---------------------------------------------------------------------------
# Step D7: one company
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def company(us):
    return combine_distributable(us, dataclasses.replace(CAPITAL, issuers=300))


def test_blocks_pay_what_their_company_pays(us, company):
    parts = [company.blocks[name].frame for name in us]
    for column in ("distributable_earnings", "surplus_held", "required_capital", "net_income", "profit_on_business", "total_reserve"):
        np.testing.assert_allclose(sum(p[column] for p in parts), company.frame[column], rtol=1e-12)
    np.testing.assert_allclose(company.capital.frame["rbc_ratio"], 8.0, atol=0.01)
    np.testing.assert_allclose(company.frame["required_capital"], company.capital.frame["required_capital"], rtol=1e-12)
    np.testing.assert_allclose(sum(p["capital"] for p in parts), company.capital.frame["total_adjusted_capital"], rtol=1e-12)
    # each block's share of the requirement is its own requirement's share of the blocks' added up
    alone = np.array([company.blocks[name].capital.frame["required_capital"] for name in us])
    np.testing.assert_allclose([p["required_capital"] / company.frame["required_capital"] for p in parts], alone / alone.sum(axis=0), rtol=1e-9)
    assert (company.frame["required_capital"] < alone.sum(axis=0)).all()                              # the risks offset
    np.testing.assert_allclose(company.values["value_of_business"], sum(company.blocks[n].values["value_of_business"] for n in us), atol=1e-5)


def test_a_company_short_of_capital_shares_the_shortfall(annuity, life):  # noqa: F811
    """The owner adds nothing. The company pays only once it is at its target, and until then every block is short by its share of
    the requirement: one that holds more lends it to the others. A block that never pays keeps its run as it was."""
    rules = DividendRules(owner_adds_capital=False)
    runs = {"annuity": _us_run(annuity[0], size_to_reserve=1.10), "life": _us_run(life[0], size_to_reserve=0.90)}
    each = {name: project_distributable_earnings(run, rules) for name, run in runs.items()}
    assert set(each["life"].passes.values()) == {0} and max(each["annuity"].passes.values()) > 0
    pd.testing.assert_frame_equal(each["life"].alm.frame.drop(columns="dividend_paid", errors="ignore"), runs["life"].frame)
    company = combine_distributable(each, CAPITAL)
    allowed, x = 2 * _allowed(rules, *runs.values()), company.frame
    short = x["required_capital"] - x["capital"]
    assert not x.duplicated(["scenario", "year"]).any() and (short > allowed).any() and (short <= allowed).any()
    assert x["distributable_earnings"].min() >= -1e-6
    np.testing.assert_allclose(np.where(short > allowed, x["distributable_earnings"], short), 0.0, atol=allowed)
    for name, part in company.blocks.items():
        share = part.frame["required_capital"] / x["required_capital"]
        np.testing.assert_allclose(part.frame["required_capital"] - part.frame["capital"], share * short, atol=allowed, err_msg=name)


def test_a_company_of_one_block_is_the_block(us, bermuda):
    for result, rules in ((us["annuity"], CAPITAL), (bermuda["life"], BscrRules(issuers=200))):
        one = combine_distributable({"only": result}, rules)
        np.testing.assert_allclose(one.frame["distributable_earnings"], result.frame["distributable_earnings"],
                                   atol=3 * _allowed(result.rules, result.alm))
        assert max(one.passes.values()) <= 1


def test_a_bermuda_company_meets_its_limits(bermuda):
    company = combine_distributable(bermuda, BscrRules(issuers=300))
    allowed = _allowed(company.rules, *(r.alm for r in bermuda.values()))
    room = np.minimum(company.frame["capital"] - company.frame["required_capital"], company.frame["surplus_held"])
    np.testing.assert_allclose(room, 0.0, atol=1.01 * allowed)
    np.testing.assert_allclose(company.frame["capital"], company.capital.frame["capital"], rtol=1e-9)
    np.testing.assert_allclose(company.frame["required_capital"], 1.2 * company.capital.frame["enhanced_capital_requirement"], rtol=1e-9)


@pytest.mark.parametrize("floor, owner_adds", [(0.9e6, True), (6.2e6, False)])
def test_the_bermuda_floor_is_the_companys(bermuda, floor, owner_adds):
    """A floor above what the target takes sets the company's statutory surplus, not each block's: every block holds its share of the
    company's capital, and so has its ratio. One above the opening surplus, with an owner who adds nothing, stops dividends until it
    is reached."""
    rules = DividendRules(basis="bermuda", statutory_floor=floor, owner_adds_capital=owner_adds)
    company = combine_distributable(bermuda, BscrRules(issuers=300), rules)
    allowed, x = 1.01 * _allowed(rules, *(r.alm for r in bermuda.values())), company.frame
    assert (x["capital"] > x["required_capital"] + allowed).all()                                      # the floor is the tighter limit
    under = floor - x["surplus_held"]
    assert (under > allowed).any() != owner_adds
    np.testing.assert_allclose(np.where(under > allowed, x["distributable_earnings"], under), 0.0, atol=allowed)
    for name, part in company.blocks.items():
        np.testing.assert_allclose(part.frame["capital"] / part.frame["required_capital"], x["capital"] / x["required_capital"], rtol=1e-3,
                                   err_msg=name)


def test_the_capital_table_puts_blocks_and_bases_side_by_side(us, bermuda):
    table = capital_table({name: [us[name], bermuda[name]] for name in us})
    assert len(table) == 2 * 2 * 2 * len(YEAR_ENDS)
    of = {basis: table.query("block == 'life' and basis == @basis").reset_index(drop=True) for basis in ("us", "bermuda")}
    pd.testing.assert_frame_equal(of["us"][us["life"].frame.columns], us["life"].frame)
    np.testing.assert_allclose(of["us"]["capital_ratio"], 4.0, atol=0.01)                             # over company action level
    np.testing.assert_allclose(of["bermuda"]["capital_ratio"], bermuda["life"].capital.frame["bscr_ratio"])
    rbc = us["life"].capital.frame
    after = rbc["business_risk"] + np.hypot(of["us"]["asset_charge"] + of["us"]["interest_charge"], of["us"]["insurance_charge"])
    np.testing.assert_allclose(after, rbc["rbc_after_covariance"], rtol=1e-12)                         # the charges are the formula's
    np.testing.assert_allclose(of["us"]["other_charge"], rbc["business_risk"] + rbc["operational_risk"])
    x = bermuda["life"].capital.frame
    np.testing.assert_allclose(of["bermuda"]["asset_charge"], x["fixed_income"] + x["concentration"])


def test_more_workers_give_the_same_answer(runs, us, annuity, bermuda):  # noqa: F811
    again = project_distributable_earnings(runs["annuity"], workers=2)
    pd.testing.assert_frame_equal(again.frame, us["annuity"].frame, check_exact=True)
    block, bel, alm = annuity
    again = project_distributable_earnings(alm, DividendRules(basis="bermuda"), bel, block, BscrRules(issuers=200), workers=3)
    pd.testing.assert_frame_equal(again.frame, bermuda["annuity"].frame, rtol=1e-9)


# ---------------------------------------------------------------------------
# What it needs
# ---------------------------------------------------------------------------

def test_what_the_calculation_needs(runs, us, bermuda, annuity):  # noqa: F811
    with pytest.raises(ValueError, match="needs risk-based capital"):
        project_distributable_earnings(annuity[2])
    with pytest.raises(ValueError, match="need the valuation_date"):
        project_distributable_earnings(dataclasses.replace(annuity[2],
                                                           inputs={**annuity[2].inputs, "run": {**annuity[2].inputs["run"], "valuation_date": None}}))
    with pytest.raises(ValueError, match="pays dividends already"):
        project_distributable_earnings(us["annuity"].alm)
    with pytest.raises(ValueError, match="needs the block's best_estimate"):
        project_distributable_earnings(annuity[2], DividendRules(basis="bermuda"))
    with pytest.raises(RuntimeError, match="did not settle in 1 passes"):
        project_distributable_earnings(runs["annuity"], DividendRules(max_passes=1))
    with pytest.raises(ValueError, match="only on one basis"):
        combine_distributable({"a": us["annuity"], "b": bermuda["life"]})
    with pytest.raises(ValueError, match="at least one block"):
        combine_distributable({})
    for wrong in (dict(basis="uk"), dict(discount_rates=()), dict(tolerance=0.0), dict(bermuda_target=-1.0)):
        with pytest.raises(ValueError, match=f"`{next(iter(wrong))}`"):
            DividendRules(**wrong)
