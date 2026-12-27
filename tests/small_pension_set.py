"""
A group annuity assumption set with few rates, certificates near the end of their tables, short published tables and two economic scenarios, for the
tests of the Excel workbooks: the library that evaluates their formulas is slow on large tables. It has what the `group_annuity` set has: mortality
by gender, how a life is paid and collar, with improvement by age and calendar year; a statutory table by gender alone; and a plan's terms.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, income_annuity, pension, providers
from amw.audit import pension_reserve
from xtbml import write_xtbml

FIRST_AGE, LAST_AGE = 58, 66
PLAN_LAST_AGE = 72                        # so that a lump sum counts payments past the first five years
SEGMENT_RATES = (0.045, 0.052, 0.058)


def write_small_pension_set(folder: Path, plan_interest: float = 0.05, segment_rates: Sequence[float] = SEGMENT_RATES) -> BaseTableLibrary:
    """Rates by age from 58 to 66, the last."""
    tables, ages = folder / "tables", range(FIRST_AGE, LAST_AGE + 1)
    tables.mkdir()
    (tables / "catalog.json").write_text("{}", encoding="utf-8")
    curve = np.array([0.012 * 1.13 ** (age - FIRST_AGE) for age in ages])
    men = {"Female": 1.0, "Male": 1.35}
    entries, years = [], range(2013, 2031)
    for k, (gender, kind, collar) in enumerate(product(men, ("employee", "retiree", "survivor"), ("all", "blue"))):
        level = men[gender] * {"employee": 0.6, "retiree": 1.0, "survivor": 1.25}[kind] * (1.15 if collar == "blue" else 1.0)
        write_xtbml(tables, 100 + k, [({"Age": ages}, level * curve)])
        entries.append({"gender": gender, "annuitant_type": kind, "collar": collar, "id": 100 + k, "improvement_id": 200 + list(men).index(gender)})
    for k, gender in enumerate(men):
        scale = np.array([[0.012 - 0.0004 * (year - 2013) + 0.0002 * (age - FIRST_AGE) - 0.001 * k for year in years] for age in ages])
        write_xtbml(tables, 200 + k, [({"Age": ages, "Calendar Year": years}, scale)])
        write_xtbml(tables, 300 + k, [({"Age": ages}, 0.8 * men[gender] * curve)])
        write_xtbml(tables, 400 + k, [({"Age": ages}, np.array([0.014 - 0.0005 * (age - FIRST_AGE) - 0.002 * k for age in ages]))])
    law = [{"gender": gender, "id": 300 + k, "improvement_id": 400 + k} for k, gender in enumerate(men)]
    pd.DataFrame([(gender, kind, factor) for (gender, kind), factor in zip(product(men, ("employee", "retiree", "survivor")),
                                                                           (1.0, 0.95, 1.1, 1.05, 1.0, 0.9))],
                 columns=["gender", "annuitant_type", "rate"]).to_csv(folder / "experience.csv", index=False)
    manifest = {"_note": "For the tests.", "soa_tables": "tables", "interest": {"best_estimate": 0.05, "statutory": 0.05},
                "valuation_method": {"statutory": "commissioners_reserve_valuation_method"}, "vm22_from_issue_year": {"statutory": 2029},
                "deferred_retirement_age": {"statutory": "greatest"},
                "plan_basis": {"equivalence_interest": plan_interest, "segment_rates": list(segment_rates)},
                "tables": {"best_estimate": {"mortality": {"soa": "generational", "by": ["gender", "annuitant_type", "collar"], "base_year": 2012,
                                                           "tables": entries}, "modifiers": {"mortality": "experience.csv"}},
                           "statutory": {"mortality": {"soa": "generational", "by": ["gender"], "base_year": 1994, "tables": law}}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return BaseTableLibrary(folder)


@pytest.fixture(scope="module")
def short_published_tables() -> Iterator[None]:
    """The IRS's mortality cut off at 72, the plan's annuity values from no younger than anyone here, and the NAIC's rates by day for a few days."""
    mortality, by_day = pension.irs_unisex_mortality()[: PLAN_LAST_AGE + 1].copy(), income_annuity.published_valuation_rates("day")
    mortality[-1] = 1.0
    rates = {"quarter": income_annuity.published_valuation_rates("quarter"), "day": by_day.loc["2026-06-20":"2026-06-30"]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(providers, "irs_unisex_mortality", lambda: mortality)
        patch.setattr(pension_reserve, "PLAN_FROM_AGE", FIRST_AGE)
        for module in (income_annuity, pension_reserve):
            patch.setattr(module, "published_valuation_rates", rates.__getitem__)
        yield


def pension_certificates(*changes: Mapping) -> pd.DataFrame:
    """A certificate for each of `changes`, a few years from the end of the tables, so that a projection to the last life is short."""
    base = {"product": "prt", "issue_date": "2024-07-15", "valuation_date": "2026-06-30", "duration_months": 0, "issue_age": 64, "gender": "Male",
            "count": 1.0, "member_status": "retired", "benefit_monthly": 1_000.0, "benefit_start_date": "2023-05-01",
            "contract_premium": 45_000_000.0}
    dates = {column: pd.NaT for column in ("premium_date", "date_of_birth", "joint_date_of_birth")}
    return pd.DataFrame([{**base, **dates, "model_point_id": f"p{i}", **change} for i, change in enumerate(changes)])
