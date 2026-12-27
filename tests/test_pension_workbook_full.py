"""
What these tests prove: the pension reserve workbook ties to the engine in Excel on the published tables: Pri-2012 with Scale MP-2021, the
1994 GAR, the PBGC's retirement ages, the IRS's lump sum basis and the NAIC's valuation rates.
"""

from __future__ import annotations

import pandas as pd
import pytest

from amw.audit import excel_is_installed, recalculate, write_pension_reserve
from amw.runner import market_rates, read_company


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_itself_ties_on_the_published_tables(tmp_path):
    """Certificates of every status and form in the sample's three scenarios; the file is saved with its results."""
    company = read_company("sample")
    block = company.blocks["pensions"]
    order = ["member_status", "certain_period_years", "survivor_percentage", "lump_sum_share"]
    points = block.model_points.sort_values(order, kind="stable").iloc[::125].reset_index(drop=True)
    takes_cash = block.model_points[block.model_points["lump_sum_share"] > 0].head(1)
    points = pd.concat([takes_cash, points], ignore_index=True)
    markets = {name: market_rates(scenario) for name, scenario in company.scenarios.items()}
    path = write_pension_reserve(tmp_path / "full.xlsx", points, block.basis, markets, month=30, product=block.product)
    trials = [{"Chosen_scenario": name} for name in list(markets)[1:]] + [{"Chosen_policy": one} for one in points["model_point_id"][1:]]
    done = recalculate(path, trials=trials)
    assert done.by == "Excel" and set(points["member_status"]) == {"retired", "deferred", "beneficiary", "certain_only"}
    assert done.ties, (done.check.to_string(), done.tried)
    assert pd.read_excel(path, sheet_name="Check", header=None).iloc[3, 4] == "ties"
