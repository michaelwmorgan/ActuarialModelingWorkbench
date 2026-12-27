"""
What these tests prove: a holding or purchase marked unsellable is never sold
to meet a shortfall (the sellable ones are sold in its place), and once only
unsellable assets are left the cash account borrows instead; each holding gets
the BMA category its type and rating call for, with prior approval, overrides
and an insurer's missing approvals applied; limited-basis holdings above 10% of
the eligible portfolio are cut back to exactly 10%, and ones within it are left
alone; the opening market values are the asset engine's own month-0 values; the
purchase menu keeps only what may back the BEL, of types already held, with
the same sellable test; and an inventory's own `sellable = false` is kept.

Back-trace: `docs/formula-map.md` Step S4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.assets import (
    AssetProjectionEngine,
    PurchaseTemplate,
    ReinvestmentStrategy,
    SbaAssetRules,
    classify_sba_assets,
    coerce_assets,
    flat_economic_scenario,
    opening_market_values,
    sba_portfolio,
    sba_reinvestment_strategy,
)
from amw.assets.engine import PURCHASE_ROW_PREFIX

FLAT = flat_economic_scenario(rate=0.04, spread=0.01, ratings=("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "NR", "AGENCY", "CM1", "CM2", "CM3", "CM4",
                                                               "CM5"))


def _bond(asset_id, par=1_000_000.0, rating="A", maturity=120, coupon=0.05, **extra):
    return {"asset_id": asset_id, "asset_class": "bond", "par": par, "coupon_rate": coupon,
            "maturity_months": maturity, "rating": rating, **extra}


def _strategy(*templates, target_cash=0.0):
    templates = templates or (PurchaseTemplate("a_10y", rating="A", maturity_months=120),)
    return ReinvestmentStrategy(name="t", templates=tuple(templates), target_cash=target_cash, sale_order="pro_rata")


def _sales(frame, asset_id):
    return float(frame.loc[frame["asset_id"] == asset_id, "sale_proceeds"].sum())


# ---------------------------------------------------------------------------
# The engine's `sellable` flag
# ---------------------------------------------------------------------------

def test_an_unsellable_holding_is_never_sold_and_the_sellable_one_is_sold_instead():
    inv = pd.DataFrame([_bond("keep", sellable=False), _bond("sell", sellable=True)])
    feed = np.zeros(13)
    feed[3] = -600_000.0
    out = AssetProjectionEngine(horizon_months=13).project(inv, FLAT, _strategy(), external_cashflows=feed).frame
    assert _sales(out, "keep") == 0.0
    assert _sales(out, "sell") > 500_000.0
    cash = out[out["asset_id"] == "cash"]["cash_balance"]
    assert cash.min() >= -1e-6


def test_with_only_unsellable_assets_left_the_cash_account_borrows():
    inv = pd.DataFrame([_bond("keep1", sellable="no"), _bond("keep2", sellable=0)])
    feed = np.zeros(13)
    feed[3] = -600_000.0
    out = AssetProjectionEngine(horizon_months=13).project(inv, FLAT, _strategy(), external_cashflows=feed).frame
    assert out["sale_proceeds"].sum() == 0.0
    cash = out[out["asset_id"] == "cash"].set_index("month")["cash_balance"]
    assert cash.loc[3] < -500_000.0


def test_an_unsellable_purchase_template_is_never_sold():
    held = PurchaseTemplate("held", rating="A", maturity_months=120, sellable=False, weight=1.0)
    free = PurchaseTemplate("free", rating="A", maturity_months=120, weight=1.0)
    feed = np.zeros(25)
    feed[1] = 2_000_000.0                 # bought in month 1, half each
    feed[12] = -1_500_000.0               # then a shortfall
    out = AssetProjectionEngine(horizon_months=25).project(
        pd.DataFrame([{"asset_id": "cash", "asset_class": "cash", "par": 0.0}]), FLAT, _strategy(held, free),
        external_cashflows=feed).frame
    assert _sales(out, PURCHASE_ROW_PREFIX + "held") == 0.0
    assert _sales(out, PURCHASE_ROW_PREFIX + "free") > 900_000.0


def test_sellable_column_reads_yes_no_and_blank_and_refuses_anything_else():
    table = coerce_assets(pd.DataFrame([_bond("a", sellable="No"), _bond("b", sellable=""), _bond("c")]))
    assert table["sellable"].tolist() == [False, True, True]
    with pytest.raises(ValueError, match="sellable"):
        coerce_assets(pd.DataFrame([_bond("a", sellable="maybe")]))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _mixed_inventory():
    return pd.DataFrame([
        _bond("ust", rating="AAA", sector="government"),
        _bond("corp_bbb", rating="BBB-"),
        _bond("pp", rating="A", sector="private_placement"),
        _bond("hy", rating="BB+"),
        _bond("ccc", rating="CCC"),
        _bond("nr", rating="NR"),
        {"asset_id": "mbs", "asset_class": "mbs", "par": 1e6, "coupon_rate": 0.05, "maturity_months": 360,
         "rating": "AGENCY"},
        {"asset_id": "cml", "asset_class": "mortgage_loan", "par": 1e6, "coupon_rate": 0.06,
         "maturity_months": 120, "amortization_months": 300, "rating": "CM2"},
        {"asset_id": "cml_weak", "asset_class": "mortgage_loan", "par": 1e6, "coupon_rate": 0.07,
         "maturity_months": 120, "amortization_months": 300, "rating": "CM4"},
        {"asset_id": "cash", "asset_class": "cash", "par": 1e5},
    ])


def test_each_holding_gets_the_category_its_type_and_rating_call_for():
    c = classify_sba_assets(_mixed_inventory()).set_index("asset_id")
    expected = {
        "ust": ("public_bond", "acceptable", True, True),
        "corp_bbb": ("public_bond", "acceptable", True, True),
        "pp": ("private_placement", "acceptable_with_approval", True, False),
        "hy": ("public_bond", "limited_basis", True, False),
        "ccc": ("public_bond", "not_acceptable", False, False),
        "nr": ("public_bond", "not_acceptable", False, False),
        "mbs": ("agency_mbs", "acceptable_with_approval", True, False),
        "cml": ("commercial_mortgage", "acceptable_with_approval", True, False),
        "cml_weak": ("commercial_mortgage", "limited_basis", True, False),
        "cash": ("cash", "acceptable", True, True),
    }
    for asset_id, (kind, cat, eligible, sellable) in expected.items():
        row = c.loc[asset_id]
        assert (row["sba_type"], row["sba_category"], row["sba_eligible"], row["sba_sellable"]) == \
            (kind, cat, eligible, sellable), asset_id
    assert c.loc["pp", "sba_needs_approval"] and not c.loc["ust", "sba_needs_approval"]


def test_missing_approvals_and_overrides_change_the_outcome():
    inv = _mixed_inventory()
    inv["sba_category"] = np.where(inv["asset_id"] == "corp_bbb", "not_acceptable", "")
    inv["sba_sellable"] = np.where(inv["asset_id"] == "mbs", "true", "")
    rules = SbaAssetRules(approved_types=("agency_mbs",), limited_basis_approved=False)
    c = classify_sba_assets(inv, rules).set_index("asset_id")
    assert not c.loc["corp_bbb", "sba_eligible"]                 # flagged troubled in the inventory
    assert c.loc["mbs", "sba_eligible"] and c.loc["mbs", "sba_sellable"]   # approved, sale approved
    assert not c.loc["pp", "sba_eligible"] and "approval" in c.loc["pp", "sba_reason"]
    assert not c.loc["cml", "sba_eligible"]
    assert not c.loc["hy", "sba_eligible"] and not c.loc["cml_weak", "sba_eligible"]
    with pytest.raises(ValueError, match="sba_category"):
        classify_sba_assets(inv.assign(sba_category="junk"))
    with pytest.raises(ValueError, match="Unknown SBA types"):
        SbaAssetRules(sellable_types=("equity",))


def test_opening_market_values_are_the_engines_month_zero_values():
    inv = _mixed_inventory()
    mv = opening_market_values(inv, FLAT)
    out = AssetProjectionEngine(horizon_months=3).project(inv, FLAT, _strategy()).frame
    engine_mv = out[out["month"] == 0].set_index("asset_id")["market_value"]
    for asset_id in inv["asset_id"]:
        assert mv[asset_id] == pytest.approx(engine_mv[asset_id], rel=1e-12), asset_id


# ---------------------------------------------------------------------------
# The eligible portfolio and the 10% limit
# ---------------------------------------------------------------------------

def test_limited_basis_above_the_limit_is_cut_back_to_exactly_the_limit():
    inv = pd.DataFrame([_bond("ig", par=8e6), _bond("hy1", par=1.5e6, rating="BB"),
                        _bond("hy2", par=0.5e6, rating="B"), _bond("ccc", par=1e6, rating="CCC")])
    p = sba_portfolio(inv, FLAT)
    c = p.classification.set_index("asset_id")
    limited = c.loc[["hy1", "hy2"], "market_value_used"].sum()
    assert limited / p.market_value == pytest.approx(0.10, abs=1e-12)
    assert c.loc["hy1", "share_used"] == pytest.approx(c.loc["hy2", "share_used"])
    assert c.loc["hy1", "share_used"] < 1.0
    assert c.loc["ig", "share_used"] == 1.0 and c.loc["ccc", "share_used"] == 0.0
    kept = p.inventory.set_index("asset_id")
    assert "ccc" not in kept.index
    assert kept.loc["hy1", "par"] == pytest.approx(1.5e6 * c.loc["hy1", "share_used"])
    assert not kept.loc["hy1", "sellable"] and kept.loc["ig", "sellable"]
    checks = p.checks.set_index("check")
    assert checks.loc["limited_basis_share", "value"] == pytest.approx(0.10)
    assert not checks.loc["limited_basis_average_size", "passed"]          # two holdings of 5% each
    assert p.excluded_market_value == pytest.approx(
        c["opening_market_value"].sum() - c["market_value_used"].sum())


def test_limited_basis_within_the_limit_is_left_alone_and_sellable_false_is_kept():
    inv = pd.DataFrame([_bond("ig", par=9.5e6, sellable=False), _bond("hy", par=0.5e6, rating="BB")])
    p = sba_portfolio(inv, FLAT)
    assert p.classification["share_used"].tolist() == [1.0, 1.0]
    assert not p.inventory.set_index("asset_id").loc["ig", "sellable"]     # the inventory's own flag wins


def test_purchase_menu_keeps_what_may_back_the_bel_of_types_already_held():
    inv = pd.DataFrame([_bond("ig", par=8e6),
                        {"asset_id": "mbs", "asset_class": "mbs", "par": 1e6, "coupon_rate": 0.05,
                         "maturity_months": 360, "rating": "AGENCY"}])
    p = sba_portfolio(inv, FLAT)
    menu = (PurchaseTemplate("corp", rating="A", maturity_months=120, weight=0.5),
            PurchaseTemplate("hy", rating="BB", maturity_months=60, weight=0.1),
            PurchaseTemplate("mbs", asset_class="mbs", rating="AGENCY", maturity_months=360, weight=0.2),
            PurchaseTemplate("clo", asset_class="clo", rating="AAA", maturity_months=96, weight=0.2))
    strategy, table = sba_reinvestment_strategy(_strategy(*menu), p)
    table = table.set_index("template")
    assert [t.name for t in strategy.templates] == ["corp", "mbs"]
    assert table.loc["corp", "sellable"] and not table.loc["mbs", "sellable"]
    assert not strategy.templates[1].sellable
    assert "limited basis" in table.loc["hy", "reason"] and "not held" in table.loc["clo", "reason"]
    assert table["weight_used"].sum() == pytest.approx(1.0)
    assert table.loc["corp", "weight_used"] == pytest.approx(0.5 / 0.7)
    with pytest.raises(ValueError, match="No purchase template"):
        sba_reinvestment_strategy(_strategy(menu[3]), p)
