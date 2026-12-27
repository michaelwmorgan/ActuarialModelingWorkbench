"""
What these tests prove: the input map gives, for each input of the workbooks, a line of the engine that is there; and every setting of a
company's file is in the README that explains them, by the name the map has for it. That every input of a workbook has an entry is proved by
writing one: `amw.audit.sheets` refuses an input without.
"""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

import pytest

from amw.audit import input_map_company as company
from amw.audit import input_map_policies as policies
from amw.runner.company_files import RULES

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = (ROOT / "inputs/companies/README.md").read_text(encoding="utf-8")
#: A block's own, given with the block, and one that goes by the regime: no setting of the group.
NOT_SET_IN_THE_GROUP = {"income_tax.opening_acquisition_expense", "rbc.prior_year_premium", "rbc.prior_year_claims", "dividends.basis"}
WORKBOOKS = {
    "Long-term care projection": policies.LTC_PROJECTION, "Long-term care reserve": policies.LTC_RESERVE,
    "Whole life reserve": policies.WHOLE_LIFE_RESERVE, "Annuity reserve": policies.ANNUITY_RESERVE, "Pension reserve": policies.PENSION_RESERVE,
    "Bond values": company.BOND_VALUES, "US capital": company.US_CAPITAL, "Bermuda capital": company.BERMUDA_CAPITAL,
    "US statements": company.US_STATEMENTS, "Bermuda statements": company.BERMUDA_STATEMENTS, "US dividends": company.US_DIVIDENDS,
    "Bermuda dividends": company.BERMUDA_DIVIDENDS,
}
@pytest.mark.parametrize("title", WORKBOOKS)
def test_every_line_the_input_map_names_is_there(title):
    entries = WORKBOOKS[title]
    assert len({one.key for one in entries}) == len(entries)
    for one in entries:
        for place in (*one.places, *([one.set_at] if one.set_at else [])):
            assert place.text in place.code
        assert one.places or one.set_in.startswith(("Chosen in the workbook", "Worked out when")), one.key


def test_the_settings_and_files_it_names_exist():
    for entries in WORKBOOKS.values():
        for one in entries:
            names = re.findall(r"`([^`]+)`", one.set_in)
            for name in names:
                if name.startswith("inputs/"):
                    assert (ROOT / name).exists(), (one.key, name)
            if one.set_in.startswith("company.json"):
                assert f"`{names[0]}`" in SETTINGS, (one.key, names)


@pytest.mark.parametrize("group", RULES)
def test_every_choice_of_a_group_is_explained(group):
    every = {f"{group}.{field.name}" for field in fields(RULES[group])}
    assert {name for name in every if f"`{name}`" not in SETTINGS} == every & NOT_SET_IN_THE_GROUP
