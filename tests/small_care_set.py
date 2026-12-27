"""
A long-term care assumption set with few rates, and policies near the end of their coverage, for the tests of the Excel workbooks: the
library that evaluates their formulas is slow on large tables. The statutory claim tables have age bands and a length of their own, so
that a workbook which reads the wrong basis does not tie; lapses are by three things at once.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pandas as pd

from amw.assumptions import BaseTableLibrary

SEXES, AGES, POLICY_YEARS = ("Female", "Male"), range(80, 88), (1, 2, 3)


def write_small_care_set(folder: Path) -> BaseTableLibrary:
    """Rates by everything the workbooks read, on a best estimate and a statutory basis."""
    def save(name: str, columns: list, rows: list) -> str:
        pd.DataFrame(rows, columns=columns).to_csv(folder / f"{name}.csv", index=False)
        return f"{name}.csv"

    def tables(suffix: str, claim_months: int, older: int, deaths: float, claims: float, lapses: float) -> dict:
        by_age = ["attained_age", "gender", "rate"]
        by_kind = ["claim_duration_months", "disabled_age", "elimination_period_months", "benefit_period_months", "rate"]
        kinds = list(product(range(claim_months), (0, older), (1, 3), (6, 9999)))
        out = {"mortality": save(f"mortality{suffix}", by_age,
                                 [(a, s, deaths * (0.05 + 0.01 * (a - 80) + 0.02 * (s == "Male"))) for a, s in product(AGES, SEXES)]),
               "incidence": save(f"incidence{suffix}", by_age,
                                 [(a, s, claims * (0.30 + 0.02 * (a - 80) - 0.05 * (s == "Male"))) for a, s in product(AGES, SEXES)]),
               "lapse": save(f"lapse{suffix}", ["policy_year", "gender", "premium_mode", "rate"], [
                   (y, s, m, lapses * r * (1.2 if s == "Male" else 1.0) * (1 + m / 20))
                   for (y, r), s, m in product(zip(POLICY_YEARS, (0.10, 0.06, 0.03)), SEXES, (1, 2, 4, 12))])}
        for name, level in (("claim_recovery", 0.09 * deaths), ("claim_mortality", 0.04 * deaths)):
            out[name] = save(f"{name}{suffix}", by_kind, [
                (*k, level / (1 + 0.1 * k[0]) * (0.7 if k[1] else 1.0) * (0.9 if k[2] == 3 else 1.0) * (1.2 if k[3] == 6 else 1.0)) for k in kinds])
        return out

    factor = [{"file": save("class", ["underwriting_class", "factor"], [("preferred", 0.8), ("standard", 1.1)]), "value_col": "factor"}]
    modifiers = {"modifiers": {"incidence": factor, "mortality": factor}}
    costs = [(a, s, e, b, (0.10 + 0.01 * (a - 80) + 0.01 * (s == "Male")) * (1.1 if e == 1 else 1.0) * (0.5 if b == 6 else 1.0))
             for a, s, e, b in product(AGES, SEXES, (1, 3), (6, 9999))]
    cost = {"claim_cost": save("claim_cost", ["attained_age", "gender", "elimination_period_months", "benefit_period_months", "rate"], costs)}
    manifest = {"_note": "For the tests.", "frequency": "annual", "interest": {"best_estimate": 0.05, "statutory": 0.035},
                "policy_expense": {"best_estimate": {"per_policy": 80.0, "inflation": 0.03, "share_of_premium": 0.07, "share_of_claims": 0.05,
                                                     "base_year": 2024}},
                "tables": {"best_estimate": {**tables("", 14, 83, 1.0, 1.0, 1.0), **modifiers},
                           "statutory": {**tables("_stat", 12, 84, 0.8, 1.1, 0.5), **cost, **modifiers}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return BaseTableLibrary(folder)


def care_policies(*changes: dict) -> pd.DataFrame:
    """A policy for each of `changes`, near the end of its coverage, so that a projection to the last maturity is short."""
    base = {"product": "ltc", "issue_date": None, "valuation_date": "2026-12-31", "duration_months": 19, "issue_age": 82, "gender": "Female",
            "underwriting_class": "standard", "count": 10.0, "premium_mode": 12, "annual_premium": 3000.0, "benefit_monthly": 4500.0,
            "elimination_period_months": 2, "benefit_period_months": 7.0, "inflation_rider": 0.05, "status": "active", "claim_duration_months": 0,
            "maturity_age": 85}
    return pd.DataFrame([{**base, "model_point_id": f"p{i}", **change} for i, change in enumerate(changes)])
