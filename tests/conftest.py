"""
A small company that several test files share, run once: three blocks of the sample company with eight of its older policies
each, 125 of every one, over three years. Cover ends within about twenty years, so it is quick to run in both regimes. Its assets
name their issuers, and two issuers are in more than one block. Two blocks bring an interest maintenance reserve, one of them negative,
and one the acquisition expense its tax returns have capitalized.
"""

import dataclasses

import pandas as pd
import pytest

from amw.runner import WhatIf, read_company, run_company, run_what_ifs, write_company

ISSUERS = {
    "annuities": ["Acme", "Birch", "Cedar", "Acme", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Iris"],
    "pensions": ["Birch", "Juniper", "Kapok", "Acme", "Larch", "Maple", "Nutmeg", "Oak", "Palm", "Quince"],
    "whole life": ["Rowan", "Sorrel", "Teak", "Umber", "Vine", "Willow", "Yew", "Zinnia"],
}
OPENING = {
    "annuities": {"opening_imr": 600_000.0, "opening_imr_months": 30, "opening_acquisition_expense": {2024: 2.0e6, 2025: 0.9e6}},
    "whole life": {"opening_imr": -250_000.0},
}


@pytest.fixture(scope="session")
def small_company():
    company = read_company("sample")
    blocks = {}
    for name, issuers in ISSUERS.items():
        points, assets = company.blocks[name].model_points, company.blocks[name].assets
        born = (pd.to_datetime(points["date_of_birth"]).dt.year if "date_of_birth" in points
                else 2026 - points["issue_age"] - points["duration_months"] // 12)
        old = points[(2026 - born).between(*((84, 99) if name == "pensions" else (60, 75)))].head(8)
        ends = (2026 - born)[old.index] + (14 if name == "pensions" else 12)
        blocks[name] = dataclasses.replace(company.blocks[name], model_points=old.assign(maturity_age=ends, count=125.0).reset_index(drop=True),
                                           assets=assets.assign(issuer=issuers[: len(assets)]), **OPENING.get(name, {}))
    return dataclasses.replace(company, blocks=blocks, years=3, scenarios={name: company.scenarios[name] for name in ("level", "up 3%")},
                               rbc=dataclasses.replace(company.rbc, issuers=None), bscr=dataclasses.replace(company.bscr, issuers=None))


@pytest.fixture(scope="session")
def small_company_run(small_company):
    """It in both regimes."""
    return run_company(small_company, workers=6)


@pytest.fixture(scope="session")
def small_company_paying(small_company):
    """It under US rules, paying out what it holds above its target."""
    return run_company(small_company, ("us",), dividends=True, workers=3)


@pytest.fixture(scope="session")
def company_folders(tmp_path_factory, small_company_run, small_company_paying):
    """What `python -m amw.runner` writes: `both`, in both regimes, and `paying`, in the US with dividends and two what-ifs."""
    folder = tmp_path_factory.mktemp("companies")
    (folder / "both").mkdir()
    for name in ("about.json", "what_ifs.parquet", "notes.txt"):                             # an earlier run with what-ifs, and a file of the user's
        (folder / "both" / name).write_text("{}")
    write_company(small_company_run, folder=folder / "both", workers=3)
    what_ifs = run_what_ifs(small_company_paying, [WhatIf("mortality +10%", {"mortality": 1.1}), WhatIf("expenses +10%", expenses=1.1)], workers=3)
    write_company(small_company_paying, what_ifs, folder / "paying", workers=3)
    return folder
