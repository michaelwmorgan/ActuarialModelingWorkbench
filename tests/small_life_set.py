"""
A life insurance assumption set with few rates, and policies near the end of their cover, for the tests of the Excel workbooks: the library
that evaluates their formulas is slow on large tables. It has what the published tables have: select years and then ultimate rates, a
statutory table and interest rates by year of issue, cells the table leaves blank, and classes that start at a later age than others.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from amw.assumptions import BaseTableLibrary
from xtbml import write_xtbml

ISSUE_AGES, SELECT_YEARS, FIRST_AGE, LAST_AGE = range(60, 69), 3, 60, 74
CLASSES = tuple(product(("Female", "Male"), ("nonsmoker", "smoker")))


def write_small_life_set(folder: Path, statutory_last_age: int = LAST_AGE) -> BaseTableLibrary:
    """Rates by class, issue age and policy year on a best estimate and two statutory tables, the first for issues to 2019."""
    tables = folder / "tables"
    tables.mkdir()

    def spec(first_identity: int, level: float, last_age: int, blank: bool) -> Mapping:
        entries = []
        for k, (gender, smoker) in enumerate(CLASSES):
            start = 63 if smoker == "smoker" else FIRST_AGE              # the smokers' tables start later
            ages, issue_ages = range(start, last_age + 1), range(start, max(ISSUE_AGES) + 1)
            ultimate = np.array([level * (0.012 + 0.005 * (a - 60)) * (1.5 if smoker == "smoker" else 1.0) * (1.2 if gender == "Male" else 1.0)
                                 for a in ages])
            select = np.array([[ultimate[x + y - start] * (0.6 + 0.12 * y) for y in range(SELECT_YEARS)] for x in issue_ages])
            if blank:
                select[-2, 1:] = np.nan
            write_xtbml(tables, first_identity + k, [({"Age": issue_ages, "Duration": range(1, SELECT_YEARS + 1)}, select),
                                                     ({"Age": ages}, ultimate)])
            entries.append({"gender": gender, "smoker_status": smoker, "id": first_identity + k})
        return {"soa": "select_ultimate", "by": ["gender", "smoker_status"], "tables": entries}
    (tables / "catalog.json").write_text("{}", encoding="utf-8")
    law = {"soa": "by_issue_year", "tables": [{"last_issue_year": 2019, "table": spec(11, 1.6, statutory_last_age, True)},
                                              {"first_issue_year": 2020, "table": spec(21, 1.3, statutory_last_age, False)}]}
    lapse = pd.DataFrame([(y, s, r * (1.3 if s == "smoker" else 1.0)) for (y, r), s in product(enumerate((0.09, 0.07, 0.05, 0.03), start=1),
                                                                                              ("nonsmoker", "smoker"))],
                         columns=["policy_year", "smoker_status", "rate"])
    lapse.to_csv(folder / "lapse.csv", index=False)
    pd.DataFrame({"underwriting_class": ["preferred", "standard"], "factor": [0.8, 1.1]}).to_csv(folder / "class.csv", index=False)
    interest = [(2010, 2016, 10, 0.045, 0.0575), (2010, 2016, None, 0.04, None), (2017, 2019, None, 0.035, 0.045), (2020, 2021, 8, 0.0325, None),
                (2020, 2021, None, 0.03, None)]
    pd.DataFrame(interest, columns=["first_issue_year", "last_issue_year", "max_guarantee_years", "valuation_rate",
                                    "nonforfeiture_rate"]).to_csv(folder / "interest.csv", index=False)
    factor = {"mortality": [{"file": "class.csv", "value_col": "factor"}]}
    manifest = {"_note": "For the tests.", "soa_tables": "tables", "interest": {"best_estimate": 0.045, "statutory": 0.0375},
                "interest_by_issue_year": {"statutory": "interest.csv"}, "vm20_from_issue_year": {"statutory": 2020},
                "valuation_method": {"statutory": "commissioners_reserve_valuation_method"},
                "tables": {"best_estimate": {"mortality": spec(1, 1.0, LAST_AGE, False), "lapse": "lapse.csv", "modifiers": factor},
                           "statutory": {"mortality": law, "lapse": "lapse.csv"}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return BaseTableLibrary(folder)


def life_policies(*changes: Mapping) -> pd.DataFrame:
    """A policy for each of `changes`, a few years from its maturity, so that a projection to the last one is short."""
    base = {"product": "whole_life", "issue_date": "2019-08-31", "valuation_date": "2026-12-31", "duration_months": 0, "issue_age": 64,
            "gender": "Male",
            "smoker_status": "nonsmoker", "underwriting_class": "standard", "count": 10.0, "face_amount": 50_000.0, "annual_premium": 5_000.0,
            "premium_mode": 12, "status": "active"}
    return pd.DataFrame([{**base, "model_point_id": f"p{i}", **change} for i, change in enumerate(changes)])
