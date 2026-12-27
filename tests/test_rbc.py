"""
What these tests prove: the issuer factor matches the figures Milliman published and the
mortgage categories the NAIC's table; the charge on each asset, the ten largest exposures and
the callable excess come out as worked by hand; every contract's reserve lands in one interest
rate risk class, and changes class when its adjustment, charge or guarantee ends; long-term
care is charged on two years' loss ratios; the authorized control level of a run is the one a
separate calculation from the NAIC's printed factors gives; the action levels, trend test and
cash flow testing test fire where the forms say; working out RBC changes nothing else in a run,
and the calculated ratio changes only how much deferred tax and negative IMR count; blocks
added together give the formula on their sum.

Back-trace: `docs/formula-map.md` Steps R1-R7.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from amw import ProjectionEngine, build_basis
from amw.assets import (
    AssetProjectionEngine,
    AssetShock,
    PurchaseTemplate,
    ReinvestmentStrategy,
    commercial_mortgage_category,
    flat_economic_scenario,
)
from amw.assets.rbc import asset_risk
from amw.assumptions.rbc import rbc_factors
from amw.core import RBC_COLUMNS, MarketRates, ProjectionResult, TaxReserveRules, read_valuation_run
from amw.projection import CIProduct, LTCProduct, MygaProduct, PrtProduct, WholeLifeProduct
from amw.projection.engine.rbc_items import rbc_class
from amw.runner import ImrLimits, IncomeTax, RbcRules, combine_rbc, project_alm
from amw.runner.admitted_assets import AdmissionRules
from amw.runner.rbc import _with_capital, liability_exposures, scale_rbc, year_end_months

from run_options import BEFORE_TAX

FACTORS = rbc_factors(2026)
VALUATION = "2026-12-31"
AFTER_TAX = 0.79


# ---------------------------------------------------------------------------
# The factors
# ---------------------------------------------------------------------------

def test_the_issuer_factor_matches_millimans_figures():
    """Milliman, "Life RBC C-1 factors: 2021 update" (November 2021), Figure 7."""
    issuers = [30, 100, 250, 500, 1000, 2500, 5000]
    np.testing.assert_allclose(FACTORS.average("issuer_size", issuers), [2.400, 1.965, 1.296, 1.073, 0.947, 0.871, 0.845], atol=6e-4)
    assert FACTORS.average("issuer_size", 0) == 2.40


def test_a_factor_that_falls_with_size_is_charged_band_by_band():
    amount = 600e6                                          # net amount at risk: 500m at 0.40%, 100m at 0.175%
    assert amount * FACTORS.average("life_not_flexible", amount) == pytest.approx(500e6 * 0.0040 + 100e6 * 0.00175)
    assert 2e9 * FACTORS.average("longevity", 2e9) == pytest.approx(250e6 * (0.0171 + 0.0108) + 500e6 * 0.0095 + 1e9 * 0.0089)


def test_each_year_end_has_its_own_factors():
    assert FACTORS.has("clo") and not rbc_factors(2025).has("clo")                      # new for year-end 2026
    assert FACTORS.factor("clo", "1.A") < FACTORS.factor("bond", "1.A") and FACTORS.factor("clo", "2.B") > FACTORS.factor("bond", "2.B")
    with pytest.raises(ValueError, match="2023 to 2026"):
        rbc_factors(2027)
    with pytest.raises(KeyError, match="expected one of"):
        FACTORS.factor("bond", "7.A")


def test_mortgage_categories_follow_the_naics_table():
    """Life RBC instructions, LR004 Figure 3: each row's edges."""
    ltv = [0.84, 0.85, 0.99, 1.00, 0.84, 1.20, 0.99, 1.00, 0.74, 0.75, 0.99, 1.00, 0.84, 0.85, 1.04, 1.05]
    dsc = [1.50, 1.50, 1.74, 1.74, 1.75, 1.75, 1.15, 1.49, 0.95, 1.14, 0.95, 1.14, 0.94, 0.94, 0.50, 0.94]
    assert commercial_mortgage_category(ltv, dsc).tolist() == [
        "CM1", "CM2", "CM2", "CM3", "CM1", "CM2", "CM2", "CM3", "CM2", "CM3", "CM3", "CM4", "CM3", "CM4", "CM4", "CM5"]
    missing = np.nan
    assert commercial_mortgage_category([missing, 0.30, missing, 1.10], [missing, missing, 3.0, missing]).tolist() == [
        "CM2", "CM2", "CM2", "CM3"]                                                      # one measure alone is never CM1
    assert commercial_mortgage_category([0.854], [1.4999]).tolist() == ["CM2"]           # 85% and 1.49


# ---------------------------------------------------------------------------
# Step R1: the assets
# ---------------------------------------------------------------------------

def _bond(asset_id, par=100.0, rating="A", **more):
    return {"asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": 0.05, "maturity_months": 120, "rating": rating, **more}


def _cash_only():
    return ReinvestmentStrategy(name="cash", templates=(PurchaseTemplate("bond", rating="BBB", maturity_months=60),), target_cash=1e12)


def _risk(rows, months=(0,), factors=FACTORS, strategy=None, horizon=25, **more):
    inventory, strategy = pd.DataFrame(rows), strategy or _cash_only()
    result = AssetProjectionEngine(horizon_months=horizon).project(inventory, flat_economic_scenario(rate=0.05, name="flat"), strategy)
    return asset_risk(result, inventory, strategy.templates, months, factors, **more), result


MIXED = [
    _bond("treasury", 1000.0, "AAA", sector="government"), _bond("aa", 200.0, "AA"), _bond("bbb", 300.0, "BBB"),
    _bond("notched", 400.0, "A", naic_designation="1.G"), _bond("worst", 50.0, "B", naic_designation="6"),
    {"asset_id": "pool", "asset_class": "mbs", "par": 600.0, "coupon_rate": 0.05, "maturity_months": 300},
    {"asset_id": "gnma", "asset_class": "mbs", "par": 600.0, "coupon_rate": 0.05, "maturity_months": 300, "naic_designation": "exempt"},
    {"asset_id": "clo", "asset_class": "clo", "par": 500.0, "coupon_rate": 0.06, "maturity_months": 96, "amortization_months": 0, "rating": "BBB"},
    {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 700.0, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM3"},
    {"asset_id": "cash", "asset_class": "cash", "par": 80.0},
]


def test_each_asset_is_charged_its_factor():
    charges = _risk(MIXED)[0].charges.iloc[0]
    assert charges["bond_charge"] == pytest.approx(200 * 0.00419 + 300 * 0.01523 + 400 * 0.01016 + 50 * 0.30)
    assert charges["agency_charge"] == pytest.approx(600 * 0.00158)
    assert charges["clo_charge"] == pytest.approx(500 * 0.0324)
    assert charges["mortgage_charge"] == pytest.approx(700 * 0.03)
    assert charges["cash_charge"] == pytest.approx(80 * 0.0039)
    relieved = 0.8 * (charges["bond_charge"] - 15.0 + charges["agency_charge"] + charges["clo_charge"]) + 15.0 + 0.75 * (
        charges["mortgage_charge"] + charges["cash_charge"])
    assert charges["tax_base"] == pytest.approx(relieved)
    before = _risk(MIXED, factors=rbc_factors(2025))[0].charges.iloc[0]                  # until 2026 a CLO was charged as a bond
    assert before["clo_charge"] == 0.0 and before["bond_charge"] == pytest.approx(charges["bond_charge"] + 500 * 0.01523)


def test_purchases_are_charged_and_the_cash_flow_just_paid_in_is_not():
    buys = ReinvestmentStrategy(name="mix", templates=(PurchaseTemplate("bonds", rating="BBB", maturity_months=60, weight=0.5),
                                                       PurchaseTemplate("treasuries", rating="AAA", weight=0.3, terms={"sector": "government"}),
                                                       PurchaseTemplate("notched", rating="A", weight=0.2, terms={"naic_designation": "1.E"})))
    rows = [{"asset_id": "cash", "asset_class": "cash", "par": 1000.0}]
    risk, result = _risk(rows, months=(0, 12), strategy=buys)
    book = result.frame[result.frame["month"] == 12].set_index("asset_id")["book_value"]
    assert risk.charges["bond_charge"].tolist() == pytest.approx([0.0, 0.01523 * book["purchase_bonds"] + 0.00657 * book["purchase_notched"]])
    assert risk.charges["cash_charge"].iloc[0] == pytest.approx(3.9)
    assert _risk(rows, paid_in=[400.0])[0].charges["cash_charge"].iloc[0] == pytest.approx(600 * 0.0039)
    assert _risk(rows, paid_in=[2000.0])[0].charges["cash_charge"].iloc[0] == 0.0         # borrowed cash is not an asset


def test_the_ten_largest_exposures_are_charged_twice_up_to_45_percent():
    rows = [_bond(f"b{i}", 100.0 + i, "BBB", issuer=f"name {i}") for i in range(12)]
    rows += [_bond("top", 1000.0, "AAA", issuer="name 11"), _bond("alone", 5000.0, "AAA", issuer="best"),
             _bond("weak", 90.0, "B", naic_designation="5.C", issuer="name 10"), _bond("unnamed", 10.0, "BBB"),
             {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 500.0, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM4",
              "issuer": "name 0"},
             {"asset_id": "good loan", "asset_class": "mortgage_loan", "par": 900.0, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM1",
              "issuer": "someone"}]
    risk = _risk(rows)[0]
    assert risk.issuers == 14                                                             # 12 names, "best", and the bond with none given
    exposures = risk.exposures.set_index("issuer")[["ranked", "charge"]]
    assert "best" not in exposures.index and "mortgage: someone" not in exposures.index   # NAIC 1 and CM1 do not rank
    # name 11 ranks on its BBB bond, and then its AAA bond counts too; 30% is charged again only up to 45%
    assert exposures.loc["name 11"].tolist() == pytest.approx([111.0, 111 * 0.01523 + 1000 * 0.00158])
    assert exposures.loc["name 10"].tolist() == pytest.approx([110 + 90.0, 110 * 0.01523 + 90 * 0.15])
    assert exposures.loc["mortgage: name 0"].tolist() == pytest.approx([500.0, 25.0])     # apart from the same name's bond
    assert _risk([_bond("b")])[0].exposures.empty and _risk([_bond("b")])[0].issuers is None


def test_an_asset_above_its_call_price_adds_half_the_difference():
    callable_bond = _bond("callable", 100.0, book_value=110.0, call_type="fixed", first_call_months=12, call_price=1.04, par_call_months=24)
    rows = [callable_bond, _bond("not callable", 100.0, book_value=120.0),
            {"asset_id": "pool", "asset_class": "mbs", "par": 100.0, "book_value": 106.0, "coupon_rate": 0.05, "maturity_months": 300},
            {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 100.0, "book_value": 103.0, "coupon_rate": 0.06, "maturity_months": 96,
             "rating": "CM2", "lockout_months": 6, "yield_maintenance_months": 18}]
    risk, result = _risk(rows, months=(0, 12, 24))
    f = result.frame.set_index(["asset_id", "month"])[["book_value", "par_outstanding"]]
    def above(asset_id, month, price=1.0):
        book, par = f.loc[(asset_id, month)]
        return 0.5 * max(book - price * par, 0.0)
    assert risk.charges["callable_excess"].tolist() == pytest.approx([
        above("pool", 0), above("pool", 12) + above("callable", 12, 1.04), above("pool", 24) + above("callable", 24) + above("loan", 24)])
    assert risk.charges["callable_excess"].iloc[0] == pytest.approx(3.0)


def test_what_the_asset_step_refuses():
    with pytest.raises(ValueError, match="`naic_designation` must be one of .* Row b has '9.Z'"):
        _risk([_bond("b", naic_designation="9.Z")])
    with pytest.raises(ValueError, match="no 2026 RBC factor for a mortgage_loan with rating 'BBB' .* Give one of .*CM1"):
        _risk([{**_bond("b", rating="BBB"), "asset_class": "mortgage_loan"}])
    inventory, strategy = pd.DataFrame([_bond("b"), _bond("c")]), _cash_only()
    result = AssetProjectionEngine(horizon_months=5).project(inventory, flat_economic_scenario(rate=0.05, name="flat"), strategy, detail="rating")
    with pytest.raises(ValueError, match="detail='asset'"):
        asset_risk(result, inventory, strategy.templates, [0], FACTORS)


# ---------------------------------------------------------------------------
# Step R2: the contracts
# ---------------------------------------------------------------------------

def _sample(name, step):
    return read_valuation_run(f"examples/{name}/{VALUATION}").model_points.iloc[::step].reset_index(drop=True)


def _exposed(basis, **more):
    return dataclasses.replace(basis, rbc_exposures=True, **more)


def _annuity_basis(**more):
    return dataclasses.replace(build_basis("best_estimate", assumption_set="annuity"), market=MarketRates.flat(0.045), **more)


def test_every_reserve_is_in_one_class_and_nothing_else_moves():
    engine = ProjectionEngine(horizon_months=24)
    for name, step, basis, product in (("myga", 20, _annuity_basis(), MygaProduct()),
                                       ("prt", 100, build_basis("statutory", assumption_set="group_annuity"), PrtProduct()),
                                       ("whole_life", 40, build_basis("statutory", assumption_set="life"), WholeLifeProduct())):
        points = _sample(name, step)
        before, result = (engine.project(points, dataclasses.replace(basis, rbc_exposures=on), product=product) for on in (False, True))
        f = result.frame
        added = [c for c in f if c not in before.frame]
        assert set(added) <= set(RBC_COLUMNS) and result.meta["rbc_class"] == product.rbc_class and "rbc_class" not in before.meta
        pd.testing.assert_frame_equal(f.drop(columns=added), before.frame)
        classes = f[[c for c in added if c != "net_amount_at_risk"]]
        np.testing.assert_allclose(classes.sum(axis=1), f["active_life_reserve"], atol=1e-6)
        assert (classes.gt(0).sum(axis=1) <= 1).all()
        if name == "whole_life":
            face = f["model_point_id"].map(points.set_index("model_point_id")["face_amount"])
            np.testing.assert_allclose(f["net_amount_at_risk"], face * f["inforce_active"] - f["active_life_reserve"], atol=1e-6)
        if name == "myga":
            assert (classes.sum() > 0).all()


def test_an_annuity_changes_class_as_its_protection_ends():
    """A 5-year guarantee with charges of 9% to 5%, bought 58 months ago. With an adjustment it is
    low until the guarantee ends in month 2; without one medium. Then each renews: for a year
    at a time with no charge, high from then on; for the same term, high for the month when it
    can leave free, then protected again."""
    row = _sample("myga", 1).iloc[0].to_dict()
    row.update(duration_months=58, guarantee_period_years=5, issue_date=pd.Timestamp("2022-02-28"))
    points = pd.DataFrame([{**row, "model_point_id": f"{renewal} {mva}", "renewal": renewal, "has_mva": mva}
                           for renewal in ("annual", "same_term") for mva in (1, 0)])
    f = ProjectionEngine(horizon_months=8).project(points, _exposed(_annuity_basis()), product=MygaProduct()).frame
    names = {"low_interest_risk_reserve": "low", "medium_interest_risk_reserve": "medium", "high_interest_risk_reserve": "high"}
    where = f.set_index(["model_point_id", "month"])[list(names)].rename(columns=names).idxmax(axis=1).unstack("month")
    assert where.loc["annual 1"].tolist() == ["low"] * 2 + ["high"] * 6
    assert where.loc["annual 0"].tolist() == ["medium"] * 2 + ["high"] * 6
    renewed_with, renewed_without = where.loc["same_term 1"].tolist(), where.loc["same_term 0"].tolist()
    assert renewed_with[:3] == ["low", "low", "high"] and renewed_with[-1] == "low"
    assert renewed_without[:3] == ["medium", "medium", "high"] and renewed_without[-1] == "medium"


def test_a_product_must_say_its_line_of_business():
    class Nameless(LTCProduct):
        rbc_class = ""
    assert rbc_class(CIProduct()) == "specified_disease"
    with pytest.raises(ValueError, match="rbc_class must be one of"):
        rbc_class(Nameless())


# ---------------------------------------------------------------------------
# Steps R3 and R4: what the liability is charged on
# ---------------------------------------------------------------------------

def _liability(kind, months, **columns):
    """A liability by month, flat unless given: a stand-in for a projection."""
    zero = np.zeros(months + 1)
    frame = pd.DataFrame({"model_point_id": "block", "month": np.arange(months + 1), "premium": zero, "benefit": zero,
                          "disabled_life_reserve": zero, "total_reserve": zero, **columns})
    return ProjectionResult(frame=frame, basis="b", meta={"rbc_class": kind})


def test_year_ends_and_the_year_before_each():
    assert year_end_months("2026-12-31", 30).tolist() == [0, 12, 24]
    assert year_end_months("2027-06-30", 30).tolist() == [0, 6, 18, 30]
    premium = np.arange(31.0)                                          # month t pays t
    x = liability_exposures(_liability("specified_disease", 30, premium=premium), year_end_months("2027-06-30", 30),
                            RbcRules(prior_year_premium=1200.0))
    # the first December 31 is 6 months on: those, and half of the year before
    assert x["disease_premium"].tolist() == [1200.0, sum(range(6)) + 600.0, sum(range(6, 18)), sum(range(18, 30))]


def _alm_rbc(liability, rules, horizon, assets=None, **more):
    assets = pd.DataFrame([{"asset_id": "cash", "asset_class": "cash", "par": 1e9}]) if assets is None else assets
    return project_alm(liability, assets, flat_economic_scenario(rate=0.0, name="flat"), _cash_only(),
                       AssetProjectionEngine(horizon_months=horizon + 1),
                       valuation_date=VALUATION, **{**BEFORE_TAX, "rbc": rules, **more})


def test_long_term_care_is_charged_on_two_years_loss_ratios():
    """Premium of 60m and claims of 24m last year, then 72m and 36m, then claims only. In the
    last year there is no premium, so claims take the higher factors."""
    months = 36
    premium = np.concatenate([np.full(12, 6e6), np.zeros(25)])
    benefit = np.concatenate([np.full(12, 2.5e6), np.full(12, 3e6), np.zeros(13)])
    reserve = np.concatenate([5e5 * np.arange(13), np.full(24, 6e6)])   # claims incurred = 30m paid + 6m of reserve
    liability = _liability("long_term_care", months, premium=premium, benefit=benefit, disabled_life_reserve=reserve, total_reserve=reserve)
    f = _alm_rbc(liability, RbcRules(prior_year_premium=60e6, prior_year_claims=24e6), months).rbc.frame
    care = [50e6 * 0.1267 + 10e6 * 0.0378 + 24e6 * 0.3168,
            50e6 * 0.1267 + 22e6 * 0.0378 + 32.4e6 * 0.3168 + 6e6 * 0.063,          # 72m x (40% + 50%) / 2
            35e6 * 0.4682 + 1e6 * 0.1522 + 6e6 * 0.063]
    assert f["insurance_risk"].iloc[:3].tolist() == pytest.approx([AFTER_TAX * c for c in care])
    assert f["business_risk"].iloc[:3].tolist() == pytest.approx([AFTER_TAX * 0.0063 * p for p in (60e6, 72e6, 0.0)])
    assert (f["interest_rate_risk"] == 0.0).all() and not f["cash_flow_testing_needed"].any()


def test_critical_illness_is_charged_as_specified_disease():
    months = 12
    x = _alm_rbc(_liability("specified_disease", months, premium=np.full(13, 1e5), disabled_life_reserve=np.full(13, 2e6),
                            total_reserve=np.full(13, 2e6)), RbcRules(prior_year_premium=0.0), months).rbc.frame
    assert x["insurance_risk"].tolist() == pytest.approx([0.05 * 2e6, 0.035 * 1.2e6 + 50_000 + 0.05 * 2e6])     # no tax off


def test_mortality_and_longevity_offset_and_a_larger_company_pays_less():
    months, zero = 12, np.zeros(13)
    life = _liability("life", months, net_amount_at_risk=zero + 400e6, low_interest_risk_reserve=zero + 50e6, total_reserve=zero + 50e6)
    pension = _liability("payout_annuity", months, low_interest_risk_reserve=zero + 200e6, total_reserve=zero + 200e6)
    rules = RbcRules(prior_year_premium=0.0)
    a, b = (_alm_rbc(liability, rules, months).rbc for liability in (life, pension))
    mortality, longevity = AFTER_TAX * 400e6 * 0.0040, AFTER_TAX * 200e6 * 0.0171
    assert a.frame["insurance_risk"].iloc[0] == pytest.approx(mortality) and b.frame["insurance_risk"].iloc[0] == pytest.approx(longevity)
    together = combine_rbc([a, b])
    assert together.frame["insurance_risk"].iloc[0] == pytest.approx(np.sqrt(mortality ** 2 + longevity ** 2 - 0.5 * mortality * longevity))
    assert together.frame["total_adjusted_capital"].iloc[0] == pytest.approx(
        a.frame["total_adjusted_capital"].iloc[0] + b.frame["total_adjusted_capital"].iloc[0])
    needs = [result.frame["authorized_control_level"].iloc[0] for result in (together, a, b)]
    assert needs[0] < needs[1] + needs[2]
    big = RbcRules(prior_year_premium=0.0, company_amount_at_risk=1e9, company_longevity_reserve=5e9)
    assert _alm_rbc(life, big, months).rbc.frame["insurance_risk"].iloc[0] == pytest.approx(AFTER_TAX * 400e6 * (0.0040 + 0.00175) / 2)
    assert _alm_rbc(pension, big, months).rbc.frame["insurance_risk"].iloc[0] == pytest.approx(AFTER_TAX * 200e6 * FACTORS.average("longevity", 5e9))
    flexible = _alm_rbc(life, dataclasses.replace(rules, pricing_flexibility=True), months).rbc
    assert flexible.frame["insurance_risk"].iloc[0] == pytest.approx(AFTER_TAX * 400e6 * 0.0022)
    # added together, each block keeps its own factors
    assert combine_rbc([flexible, a]).frame["insurance_risk"].iloc[0] == pytest.approx(
        AFTER_TAX * 400e6 * (0.0022 * (500 + 300 * 0.00105 / 0.0022) / 800 + 0.0040 * (500 + 300 * 0.00175 / 0.0040) / 800))


# ---------------------------------------------------------------------------
# Steps R5 and R6 on a run
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def block():
    """A MYGA block and its assets over 6 years, with rates level and up, and the ways to run it."""
    points = _sample("myga", 10)
    points = points.assign(account_value=100.0 * points["account_value"], single_premium=100.0 * points["single_premium"])
    basis = _exposed(_annuity_basis(), tax_reserves=TaxReserveRules())
    liability = ProjectionEngine(horizon_months=400).project(points, basis, product=MygaProduct())
    flat = flat_economic_scenario(rate=0.045, annual_default_rate=0.002, recovery_rate=0.4, name="flat")
    up = dataclasses.replace(AssetShock("up", rate_shift=0.03).apply(flat), name="up")
    assets = pd.DataFrame([
        _bond("treasury", 20e6, "AAA", sector="government", issuer="US"), _bond("a", 40e6, "A", issuer="one"),
        _bond("bbb", 30e6, "BBB", issuer="two"), _bond("bbb more", 10e6, "BBB", issuer="two"),
        {"asset_id": "loan", "asset_class": "mortgage_loan", "par": 15e6, "coupon_rate": 0.06, "maturity_months": 96, "rating": "CM2",
         "issuer": "three"},
        {"asset_id": "cash", "asset_class": "cash", "par": 5e6}])
    strategy = ReinvestmentStrategy(name="mix", templates=(PurchaseTemplate("corporate", rating="A", maturity_months=84, weight=0.7),
                                                           PurchaseTemplate("loan", asset_class="mortgage_loan", rating="CM2", maturity_months=120,
                                                                            weight=0.3)))
    engine = AssetProjectionEngine(horizon_months=73)

    def run(cover=1.05, **more):
        return project_alm(liability, assets, {"flat": flat, "up": up}, strategy, engine, size_to_reserve=cover, valuation_date=VALUATION,
                           **{**BEFORE_TAX, **more})
    return run, liability


RULES = RbcRules(prior_year_premium=8e6)


@pytest.fixture(scope="module")
def taxed(block):
    return block[0](income_tax=IncomeTax(), imr_limits=ImrLimits(), rbc=RULES)


def test_the_authorized_control_level_is_the_one_worked_out_separately(block, taxed):
    liability = block[1].frame.groupby("month")[["premium", *(c for c in RBC_COLUMNS if c in block[1].frame)]].sum()
    for name in ("flat", "up"):
        rows, assets = taxed.scenario(name), taxed.assets[name].frame
        for year, got in taxed.rbc.scenario(name).iterrows():
            m = 12 * year
            assert (got["year"], got["month"]) == (2026 + year, m)
            book = assets[assets["month"] == m].set_index("asset_id")["book_value"]
            paid_in = assets.loc[assets["month"] == m, "external_cashflow"].sum()
            bonds = 0.00816 * (book["a"] + book["purchase_corporate"]) + 0.01523 * (book["bbb"] + book["bbb more"])
            mortgages = 0.0175 * (book["loan"] + book["purchase_loan"])
            cash = 0.0039 * max(book["cash"] - paid_in, 0.0)
            largest = 0.01523 * (book["bbb"] + book["bbb more"]) + 0.0175 * book["loan"]
            c1 = bonds * (1 - 0.8 * 0.21) + 0.79 * (2.40 - 1) * bonds + (mortgages + cash) * (1 - 0.75 * 0.21) + 0.79 * largest
            at = liability.loc[m]
            c3 = 0.79 * (0.0063 * at["low_interest_risk_reserve"] + 0.0127 * at["medium_interest_risk_reserve"]
                         + 0.0253 * at["high_interest_risk_reserve"])
            c4 = 0.79 * 0.0253 * (8e6 if m == 0 else liability["premium"].iloc[m - 12:m].sum())
            total = c4 + c1 + c3
            level = 0.5 * (total + max(0.03 * total - c4, 0.0))
            assert got["authorized_control_level"] == pytest.approx(level, rel=1e-9)
            assert got["total_adjusted_capital"] == pytest.approx(rows["surplus"].iloc[m], rel=1e-12)
            assert got["rbc_ratio"] == pytest.approx(rows["surplus"].iloc[m] / level, rel=1e-9)
            assert got["required_capital"] == pytest.approx(8 * level) and got["excess_capital"] == pytest.approx(rows["surplus"].iloc[m] - 8 * level)
            assert got["interest_share"] == pytest.approx(c3 / total)
            assert got["interest_stress_ratio"] == pytest.approx(rows["surplus"].iloc[m] / (total + 6.5 * c3))
    assert taxed.rbc.exposures["issuers"].eq(2).all()                                    # "one" and "two"
    assert set(taxed.rbc.largest["issuer"]) == {"two", "mortgage: three"}


def test_settings_that_change_the_level(block):
    run = block[0]
    base = run(rbc=RULES).rbc.frame
    many = run(rbc=dataclasses.replace(RULES, issuers=500)).rbc.frame
    assert (many["issuer_risk"] < base["issuer_risk"]).all()
    np.testing.assert_allclose(many["issuer_risk"] / base["issuer_risk"], 0.073 / 1.40)
    qualified = run(rbc=dataclasses.replace(RULES, asset_adequacy_opinion=False)).rbc.frame
    np.testing.assert_allclose(qualified["interest_rate_risk"] / base["interest_rate_risk"], 1.5, rtol=0.01)
    assert (run(rbc=dataclasses.replace(RULES, year=2024)).rbc.frame["authorized_control_level"] == base["authorized_control_level"]).all()


def test_action_levels_trend_and_target():
    level = np.full(8, 100.0)
    capital = np.array([290.0, 250.0, 235.0, 199.0, 149.0, 99.0, 69.0, 320.0])

    def with_capital(capital, rows=slice(None)):
        """Capital of which 5.0 is deferred tax."""
        x = pd.DataFrame({"scenario": "s", "surplus_before_limits": np.asarray(capital) - 5.0, "imr_balance": 0.0, "deferred_tax_asset": 5.0,
                          "deferred_tax_reversing_3_years": 5.0, "deferred_tax_reversing_1_year": 5.0})
        return _with_capital(out.iloc[rows], x, RbcRules(prior_year_premium=0.0), AdmissionRules(rbc_ratio=4.0))
    out = pd.DataFrame({"scenario": "s", "authorized_control_level": level, "asset_risk": 60.0, "insurance_risk": 0.0,
                        "interest_rate_risk": 40.0, "annuity_interest_risk": 40.0, "business_risk": 0.0})
    got = with_capital(capital)
    # 250 fell 40 in the year: 210 is above 190. 235 fell 15, 199 fell 36 and is under 200 anyway.
    assert got["action_level"].tolist() == ["none", "none", "none", "company action", "regulatory action", "authorized control",
                                            "mandatory control", "none"]
    assert got["capital_after_trend"].iloc[1:4].tolist() == pytest.approx([210.0, 220.0, 163.0])
    falling = with_capital([400.0, 300.0, 299.0, 225.0], slice(4))
    assert falling["action_level"].tolist() == ["none", "none", "none", "company action (trend)"]     # 225 - 74 = 151, under 190
    slow = with_capital([450.0, 260.0, 249.0, 240.0], slice(4))
    assert slow["capital_after_trend"].iloc[3] == pytest.approx(240.0 - 210.0 / 3)                    # a third of three years' fall
    assert got["rbc_ratio"].iloc[0] == 2.9 and got["rbc_ratio_before_deferred_tax"].iloc[0] == 2.85
    # interest rate risk is exactly 40%, which is not over it; the stress is 100 + 6.5 x 40 = 360
    assert got["interest_stress_ratio"].iloc[7] == pytest.approx(320 / 360) and got["cash_flow_testing_needed"].all()
    plenty = with_capital([361.0], slice(1))
    assert not plenty["cash_flow_testing_needed"].iloc[0]


def test_the_limits_on_deferred_tax_and_a_negative_imr_apply_to_the_company():
    """By hand. Alone, the first block counts 7 of its negative IMR of 30 (10% of the 70 without it)
    and 11.55 of its deferred tax (15% of 77). Together the IMR is only 10 below zero, and all of what
    reverses in three years fits in 15% of surplus."""
    rows = pd.DataFrame({"surplus": [100.0, 200.0, 300.0], "imr_balance": [-30.0, 20.0, -10.0], "deferred_tax_asset": [40.0, 10.0, 50.0],
                         "deferred_tax_reversing_3_years": [35.0, 10.0, 45.0], "deferred_tax_reversing_1_year": [12.0, 4.0, 16.0]})
    got = AdmissionRules(ImrLimits(), rbc_ratio=4.0).apply(rows, None)
    assert got["nonadmitted_imr"].tolist() == pytest.approx([23.0, 0.0, 0.0])
    assert got["admitted_deferred_tax"].tolist() == pytest.approx([0.15 * 77.0, 10.0, 45.0])
    assert got["surplus"].tolist() == pytest.approx([88.55, 210.0, 345.0])
    lower = AdmissionRules(ImrLimits(), rbc_ratio=2.5).apply(rows, None)                          # one year, 10%, and no negative IMR
    assert lower["nonadmitted_imr"].tolist() == [30.0, 0.0, 10.0]
    assert lower["admitted_deferred_tax"].tolist() == pytest.approx([7.0, 4.0, 16.0])


@pytest.mark.parametrize("limits, ratio", [(ImrLimits(), None), (None, None), (ImrLimits(), 2.5), (ImrLimits(), 4.0)])
def test_the_limits_backwards_give_the_least_surplus_with_which_an_amount_counts(limits, ratio):
    """2,000 balance sheets with every kind of deferred tax and IMR: with the surplus found, what is wanted counts, and with a hair less it
    does not. Where what counts jumps, at an RBC ratio of 200% or 300%, more than what is wanted counts."""
    rng = np.random.default_rng(1)
    level, imr, deferred = rng.uniform(5.0, 40.0, 2000), rng.uniform(-30.0, 30.0, 2000), rng.uniform(-30.0, 60.0, 2000)
    soon = deferred * rng.uniform(0.0, 1.2, 2000)
    rows = pd.DataFrame({"imr_balance": imr, "deferred_tax_asset": deferred, "deferred_tax_reversing_3_years": soon,
                         "deferred_tax_reversing_1_year": 0.4 * soon})
    rules, wanted = AdmissionRules(limits, ratio), rng.uniform(-1.0, 6.0, 2000) * level

    def counts(surplus):
        return rules.apply(rows.assign(surplus=surplus), lambda capital: capital / level)["surplus"].to_numpy()
    needed = rules.needed_before(wanted, rows, level, past=1e-6)
    over = counts(needed) - wanted
    assert over.min() > -1e-9 and (counts(needed - 2e-6) < wanted).all()
    assert (over > 1e-3).any() == (ratio is None)                                       # with a ratio given nothing jumps


def test_a_block_at_another_size(taxed):
    alm = taxed
    half, same = scale_rbc(alm.rbc, 0.5), scale_rbc(alm.rbc, 1.0)
    dollars = ["asset_risk", "insurance_risk", "interest_rate_risk", "business_risk", "authorized_control_level", "total_adjusted_capital"]
    np.testing.assert_allclose(same.frame[dollars], alm.rbc.frame[dollars], rtol=1e-12)
    np.testing.assert_allclose(half.frame[dollars], 0.5 * alm.rbc.frame[dollars], rtol=1e-12)     # an annuity's factors do not depend on its size
    np.testing.assert_allclose(combine_rbc([half, half], RULES).frame[dollars], alm.rbc.frame[dollars], rtol=1e-12)


# ---------------------------------------------------------------------------
# Step R7: what the ratio decides
# ---------------------------------------------------------------------------

def test_working_out_rbc_changes_nothing_else(block):
    run = block[0]
    plain, with_rbc = run(), run(rbc=RULES)
    pd.testing.assert_frame_equal(plain.frame, with_rbc.frame)
    assert plain.rbc is None and "rbc_ratio" not in plain.meta
    given = run(income_tax=IncomeTax(), imr_limits=ImrLimits(), rbc=RULES, rbc_ratio=4.0)          # a ratio given wins
    pd.testing.assert_frame_equal(given.frame, run(income_tax=IncomeTax(), imr_limits=ImrLimits()).frame)
    assert given.meta["rbc_ratio"] == 4.0 and len(given.rbc.frame) == 14


def test_the_calculated_ratio_decides_what_counts_year_by_year(block):
    run = block[0]
    tax = dict(income_tax=IncomeTax(), imr_limits=ImrLimits())
    got = run(cover=1.02, **tax, rbc=RULES)
    assert got.meta["rbc_ratio"] == "calculated"
    fixed = {r: run(cover=1.02, **tax, rbc_ratio=r) for r in (1.5, 2.5, 4.0)}
    seen = set()
    for name in ("flat", "up"):
        f, r = got.scenario(name), got.rbc.scenario(name)
        level = np.repeat(r["authorized_control_level"].to_numpy(), 12)[: len(f)]
        at_year_end = 12 * (np.arange(len(f)) // 12)
        before_imr = (f["surplus"] - f["admitted_deferred_tax"] + f["nonadmitted_imr"] - np.maximum(-f["imr_balance"], 0.0)).to_numpy()
        before_tax = (f["surplus"] - f["admitted_deferred_tax"]).to_numpy()
        for test, column in ((before_imr, "nonadmitted_imr"), (before_tax, "admitted_deferred_tax")):
            ratio = test[at_year_end] / level
            band = np.where(ratio > 3.0, 4.0, np.where(ratio > 2.0, 2.5, 1.5))
            if column == "nonadmitted_imr":
                expected = np.choose(np.searchsorted([1.5, 2.5, 4.0], band), [fixed[b].scenario(name)[column] for b in (1.5, 2.5, 4.0)])
                np.testing.assert_allclose(f[column], expected, atol=1e-6)
            seen |= set(band)
        moved = (f["net_income"] + f["admitted_deferred_tax"].shift(-1) - f["admitted_deferred_tax"]
                 - f["nonadmitted_imr"].shift(-1) + f["nonadmitted_imr"])[:-1]
        np.testing.assert_allclose(np.diff(f["surplus"]), moved, atol=1e-5)                      # Step T8's identity still holds
        same = [c for c in f if c not in ("surplus", "admitted_deferred_tax", "nonadmitted_imr")]
        pd.testing.assert_frame_equal(f[same], fixed[4.0].scenario(name)[same])                   # no cash flow moves
    assert len(seen) > 1                                                                          # the ratio crosses a limit
    # only what the ratio lets in counts: nothing at or under 200%
    low = run(cover=1.02, **tax, rbc=dataclasses.replace(RULES, prior_year_premium=5e9))
    opening = low.scenario("flat").iloc[0]
    assert low.rbc.frame["rbc_ratio"].iloc[0] < 2.0 and opening["admitted_deferred_tax"] == 0.0 < opening["deferred_tax_asset"]
    assert low.scenario("flat")["admitted_deferred_tax"].iloc[12] > 0.0


def test_combining_a_block_with_itself(taxed):
    one = taxed.rbc
    assert combine_rbc([one]).frame.equals(one.frame)
    known = dataclasses.replace(one.rules, issuers=2)
    two = combine_rbc([one, one], rules=known)
    for column in ("authorized_control_level", "total_adjusted_capital", "concentration_risk", "required_capital"):
        np.testing.assert_allclose(two.frame[column], 2 * one.frame[column], rtol=1e-12, err_msg=column)     # under the first bands
    np.testing.assert_allclose(two.frame["rbc_ratio"], one.frame["rbc_ratio"], rtol=1e-12)
    assert combine_rbc([one, one]).exposures["issuers"].eq(4).all()
    with pytest.raises(ValueError, match="same scenarios"):
        combine_rbc([one, dataclasses.replace(one, factors=rbc_factors(2025))])
    with pytest.raises(ValueError, match="at least one"):
        combine_rbc([])


def test_what_a_run_with_rbc_needs(block):
    run, liability = block
    with pytest.raises(ValueError, match="valuation_date.*rbc=None"):
        project_alm(liability.frame, pd.DataFrame([_bond("b", 1e8)]), flat_economic_scenario(rate=0.05, name="flat"), _cash_only(),
                    AssetProjectionEngine(horizon_months=13), **{**BEFORE_TAX, "rbc": RULES})
    with pytest.raises(ValueError, match="rbc_exposures=True"):
        liability_exposures(ProjectionResult(frame=liability.frame, basis="b"), np.array([0]), RULES)
    with pytest.raises(ValueError, match="holds none"):
        liability_exposures(_liability("life", 12), np.array([0]), RULES)
    with pytest.raises(ValueError, match="prior_year_premium"):                              # a table does not say last year's premium
        liability_exposures(_liability("life", 12, low_interest_risk_reserve=np.ones(13)), np.array([0]), RbcRules())
    for bad in (dict(issuers=0), dict(prior_year_claims=-1.0), dict(tax_rate=1.0), dict(target_ratio=400.0)):
        with pytest.raises(ValueError, match=f"`{next(iter(bad))}` must be"):
            RbcRules(prior_year_premium=0.0, **bad)


def test_a_run_that_keeps_only_totals_has_the_same_exposures():
    points, basis = _sample("whole_life", 40), _exposed(build_basis("statutory", assumption_set="life"))
    engine = ProjectionEngine(horizon_months=24)
    full = engine.project(points, basis, product=WholeLifeProduct())
    rolled = engine.project_segments(points, basis, by=[], product=WholeLifeProduct())
    assert rolled.attrs["rbc_class"] == "life"
    months = np.array([0, 12])
    pd.testing.assert_frame_equal(liability_exposures(rolled, months, RULES), liability_exposures(full, months, RULES))
    assert basis.stressed("s", {}).rbc_exposures
