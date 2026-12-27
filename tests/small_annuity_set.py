"""
A deferred annuity assumption set with few rates, contracts near their maturity and two economic scenarios, for the tests of the Excel workbooks:
the library that evaluates their formulas is slow on large tables. It has what the `annuity` set has: generational mortality, VM-22's lapse
table, withdrawals by age and tax status, and valuation rates by year of issue, plan type and guarantee.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd

from amw.assumptions import BaseTableLibrary
from amw.core import MarketRates
from xtbml import write_xtbml

FIRST_AGE, LAST_AGE = 62, 78


def write_small_annuity_set(folder: Path, statutory_last_age: int = LAST_AGE) -> BaseTableLibrary:
    tables = folder / "tables"
    tables.mkdir()
    (tables / "catalog.json").write_text("{}", encoding="utf-8")

    def spec(first_identity: int, level: float, last_age: int, **more) -> Mapping:
        entries, ages = [], range(FIRST_AGE, last_age + 1)
        for k, gender in enumerate(("Female", "Male")):
            rates = np.array([level * (1.0 + 0.3 * k) * 0.011 * 1.09 ** (a - FIRST_AGE) for a in ages])
            write_xtbml(tables, first_identity + k, [({"Age": ages}, rates)])
            write_xtbml(tables, first_identity + 2 + k, [({"Age": ages}, np.array([0.015 - 0.0004 * (a - FIRST_AGE) - 0.002 * k for a in ages]))])
            entries.append({"gender": gender, "id": first_identity + k, "improvement_id": first_identity + 2 + k})
        return {"soa": "generational", "by": ["gender"], "base_year": 2012, "tables": entries, **more}
    lapse = {(-3, 1): 0.025, (-3, 2): 0.01, (-3, 3): 0.7, (-2, 1): 0.025, (-2, 2): 0.015, (-2, 3): 0.7, (-1, 1): 0.03, (-1, 2): 0.02, (-1, 3): 0.7,
             (0, 1): 0.4, (0, 2): 0.3, (0, 3): 0.75, (1, 1): 0.15, (1, 2): 0.1, (1, 3): 0.6, (2, 1): 0.1, (2, 2): 0.07, (2, 3): 0.5, (3, 1): 0.06,
             (3, 2): 0.05, (3, 3): 0.4}
    pd.DataFrame([(*at, rate) for at, rate in lapse.items()], columns=["years_from_charge_expiry", "guarantee_status", "rate"]).to_csv(
        folder / "lapse.csv", index=False)
    pd.DataFrame([(age, qualified, 0.016 + 0.004 * qualified + (0.09 if age >= 74 else 0.0))
                  for age, qualified in product(range(FIRST_AGE, LAST_AGE + 1), (0, 1))],
                 columns=["attained_age", "tax_qualified", "rate"]).to_csv(folder / "withdrawal.csv", index=False)
    pd.DataFrame([(age, 27.4 - 0.9 * (age - 72)) for age in range(72, LAST_AGE)], columns=["attained_age", "distribution_period"]).to_csv(
        folder / "lifetime.csv", index=False)
    interest = [(first, last, plan, limit, base - 0.0025 * "ABC".index(plan) - (0.0025 if limit is None else 0.0))
                for (first, last, base) in ((2015, 2020, 0.04), (2021, 2026, 0.0475)) for plan in "ABC" for limit in (5, None)]
    pd.DataFrame(interest, columns=["first_issue_year", "last_issue_year", "plan_type", "max_guarantee_years", "valuation_rate"]).to_csv(
        folder / "interest.csv", index=False)
    rates = {"lapse": "lapse.csv", "partial_withdrawal": "withdrawal.csv"}
    manifest = {"_note": "For the tests.", "soa_tables": "tables", "interest": {"best_estimate": 0.05, "statutory": 0.0425},
                "interest_by_issue_year": {"statutory": "interest.csv"}, "vm22_from_issue_year": {"statutory": 2029},
                "valuation_method": {"statutory": "commissioners_annuity_reserve_valuation_method"},
                "uniform_lifetime": {"statutory": "lifetime.csv", "best_estimate": "lifetime.csv"},
                "tables": {"best_estimate": {"mortality": spec(1, 1.0, LAST_AGE), **rates},
                           "statutory": {"mortality": spec(11, 0.8, statutory_last_age, round_per_thousand=3), **rates}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return BaseTableLibrary(folder)


def two_markets() -> Dict[str, MarketRates]:
    """Rates that stay as they are, and rates that rise for a year."""
    tenors, level = np.array([0.25, 1.0, 2.0, 5.0, 10.0, 30.0]), np.array([0.043, 0.0445, 0.0455, 0.047, 0.05, 0.054])
    return {"level": MarketRates(tenors, level[None, :]), "rates, up": MarketRates(tenors, level + 0.0025 * np.arange(13)[:, None])}


def annuity_policies(*changes: Mapping) -> pd.DataFrame:
    """A contract for each of `changes`, a few years from its maturity, so that a projection to the last one is short."""
    base = {"product": "myga", "issue_date": "2024-07-15", "valuation_date": "2026-12-31", "duration_months": 0, "issue_age": 70, "gender": "Male",
            "count": 2.0, "tax_qualified": 0, "single_premium": 100_000.0, "account_value": 112_000.0, "guarantee_period_years": 3,
            "renewal": "annual",
            "credited_rate": 0.049, "has_mva": 0, "market_rate_at_issue": 0.042, "maturity_age": 75, "status": "active"}
    return pd.DataFrame([{**base, "model_point_id": f"p{i}", **change} for i, change in enumerate(changes)])
