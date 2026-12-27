"""
What these tests prove: the SOA's published mortality tables are read exactly as
published and looked up the way the tables define.

  - The XTbML reader gives the same rates as the file's own text, for a select
    and ultimate table (2017 CSO) and a scale by age and year (MP-2021).
  - A select-and-ultimate lookup takes the select rate by issue age and policy
    year in the select period and the ultimate rate by attained age after it.
  - The 2012 IAR is the 2012 IAM Period table projected with Scale G2 and
    rounded the way VM-M Section 1.J prescribes, reproducing its worked example
    (male 30: 0.741, 0.734, 0.726 per 1,000, not 0.727).
  - A generational table built from a scale by age and year (Pri-2012 with
    MP-2021) equals the base rate times the product of `1 - MI` year by year.
  - The `life` and `annuity` assumption sets serve these tables to the engine,
    with the calendar year taken from each policy's valuation date.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from amw import build_basis
from amw.assumptions import SoaTableLibrary, read_xtbml
from amw.core import (
    AssumptionType,
    GenerationalTable,
    ImprovementScale,
    RateTable,
    SelectUltimateTable,
    calendar_year_grid,
    duration_grid,
    policy_year_grid,
)

SOA = SoaTableLibrary()


def _raw_rate(identity: int, outer: str, inner: str = None) -> float:
    """A rate read straight from the XTbML text: `<Axis t="outer"> ... <Y t="inner">`,
    or `<Y t="outer">` in a table by one axis (the last table in the file)."""
    text = SOA.root.joinpath(f"t{identity}.xml").read_text(encoding="utf-8-sig")
    if inner is None:
        last = text.rsplit("<Table>", 1)[1]
        return float(re.search(rf'<Y t="{outer}">([^<]+)</Y>', last).group(1))
    block = re.search(rf'<Axis t="{outer}">(.*?)</Axis>\s*</Axis>', text, re.S).group(1)
    return float(re.search(rf'<Y t="{inner}">([^<]+)</Y>', block).group(1))


def test_reader_matches_the_file_text():
    cso = read_xtbml(SOA.root / "t3291.xml")
    assert cso.age_basis == "ANB" and len(cso.values) == 2
    issue_ages = list(cso.axes[0][0].labels)
    assert cso.values[0][issue_ages.index(45), 0] == _raw_rate(3291, "45", "1")
    assert cso.values[0][issue_ages.index(60), 24] == _raw_rate(3291, "60", "25")
    ages = list(cso.axes[1][0].labels)
    assert cso.values[1][ages.index(85)] == _raw_rate(3291, "85")

    mp = read_xtbml(SOA.root / "t3612.xml")
    years = list(mp.axes[0][1].labels)
    assert years[0] == 1951 and years[-1] == 2037       # 2037: the ultimate rates, past the declared 2036
    assert mp.values[0][65 - 20, years.index(2030)] == _raw_rate(3612, "65", "2030")


def _cso_nonsmoker() -> SelectUltimateTable:
    return SOA.select_ultimate([{"id": 3291, "gender": "Male"}, {"id": 3292, "gender": "Female"}], ["gender"])


def test_select_then_ultimate():
    table = _cso_nonsmoker()
    raw = read_xtbml(SOA.root / "t3291.xml")
    issue_ages = list(raw.axes[0][0].labels)
    ages = list(raw.axes[1][0].labels)
    got = table.lookup(issue_age=np.array([45, 45, 45, 96]), policy_year=np.array([1, 25, 26, 3]), gender="Male")
    expected = [
        raw.values[0][issue_ages.index(45), 0],    # select, year 1
        raw.values[0][issue_ages.index(45), 24],   # select, last select year
        raw.values[1][ages.index(45 + 26 - 1)],    # ultimate after the select period
        raw.values[1][ages.index(96 + 3 - 1)],     # issue age the select block does not cover
    ]
    np.testing.assert_array_equal(got, expected)
    assert table.last_age == 120
    with pytest.raises(ValueError, match="gender"):
        table.lookup(issue_age=45, policy_year=1, gender="U")


def test_select_falls_back_to_ultimate_on_a_blank_cell():
    select = np.array([[0.001, np.nan], [0.002, 0.003]])
    table = SelectUltimateTable("t", select, [40, 41], np.linspace(0.01, 0.02, 3), [40, 41, 42])
    np.testing.assert_allclose(table.lookup(issue_age=np.array([40, 41]), policy_year=2), [0.015, 0.003])


def test_2012_iar_reproduces_the_vm_m_example():
    iar = SOA.generational([{"id": 2585, "improvement_id": 2583, "gender": "Male"},
                            {"id": 2586, "improvement_id": 2584, "gender": "Female"}],
                           ["gender"], base_year=2012, round_per_thousand=3)
    per_thousand = iar.lookup(attained_age=30, calendar_year=np.array([2012, 2013, 2014]), gender="Male") * 1000
    np.testing.assert_allclose(per_thousand, [0.741, 0.734, 0.726], atol=1e-12)


def test_generational_by_age_and_year():
    pri = SOA.generational([{"id": 3534, "improvement_id": 3612, "gender": "Male"},
                            {"id": 3533, "improvement_id": 3611, "gender": "Female"}], ["gender"], base_year=2012)
    base = _raw_rate(3534, "65")
    scale = read_xtbml(SOA.root / "t3612.xml")
    years = list(scale.axes[0][1].labels)
    mi = scale.values[0][65 - 20]
    by_hand_2026 = base * np.prod([1 - mi[years.index(y)] for y in range(2013, 2027)])
    by_hand_2045 = by_hand_2026 * np.prod([1 - mi[years.index(min(y, 2037))] for y in range(2027, 2046)])
    got = pri.lookup(attained_age=65, calendar_year=np.array([2012, 2026, 2045]), gender="Male")
    np.testing.assert_allclose(got, [base, by_hand_2026, by_hand_2045], rtol=1e-12)
    # Before the base year the improvement runs backwards.
    back = pri.lookup(attained_age=65, calendar_year=2010, gender="Male")
    np.testing.assert_allclose(back, base / ((1 - mi[years.index(2011)]) * (1 - mi[years.index(2012)])), rtol=1e-12)


def test_1994_gar_is_gam_static_with_scale_aa():
    gar = SOA.generational([{"id": 835, "improvement_id": 924, "gender": "Male"},
                            {"id": 834, "improvement_id": 923, "gender": "Female"}], ["gender"], base_year=1994)
    static, aa = _raw_rate(835, "70"), _raw_rate(924, "70")
    np.testing.assert_allclose(gar.lookup(attained_age=70, calendar_year=2026, gender="Male"),
                               static * (1 - aa) ** 32, rtol=1e-12)


def test_one_scale_for_every_class():
    base = RateTable("b", np.array([[0.01, 0.02], [0.012, 0.022]]),
                     {"gender": ["Female", "Male"], "attained_age": [60, 61]})
    scale = ImprovementScale("s", np.array([0.01, 0.02]), [60, 61])
    table = GenerationalTable("g", base, scale, base_year=2020)
    np.testing.assert_allclose(table.lookup(attained_age=61, calendar_year=2022, gender="Male"), 0.022 * 0.98 ** 2)


def test_calendar_year_and_policy_year_grids():
    mps = pd.DataFrame({"issue_age": [50, 60], "valuation_date": pd.to_datetime(["2026-11-30", "2026-01-31"]),
                        "issue_date": pd.to_datetime(["2020-03-15", "2026-01-31"]), "duration_months": [80, 0]})
    years = calendar_year_grid(mps, 15)
    assert list(years[0, [0, 1, 2, 14]]) == [2026, 2026, 2027, 2028]
    assert list(years[1, [0, 11, 12]]) == [2026, 2026, 2027]
    annual = policy_year_grid(mps, 3)
    assert annual["calendar_year"].tolist() == [[2020, 2021, 2022], [2026, 2027, 2028]]
    assert annual["attained_age"].tolist() == [[50, 51, 52], [60, 61, 62]]
    with pytest.raises(ValueError, match="valuation_date"):
        calendar_year_grid(mps.drop(columns="valuation_date"), 3)


def test_life_set_serves_the_2017_cso():
    basis = build_basis("statutory", assumption_set="life")
    mps = pd.DataFrame({"model_point_id": ["a", "b"], "product": ["x", "x"], "issue_age": [45, 45],
                        "gender": ["Male", "Female"], "smoker_status": ["nonsmoker", "smoker"],
                        "issue_date": pd.to_datetime(["2024-03-01", "2020-01-01"])})
    grid = duration_grid(mps, 30 * 12)
    annual = basis.provider.annual_rate_grid(AssumptionType.MORTALITY, mps, grid)
    cso = SOA.select_ultimate([{"id": i, "gender": g, "smoker_status": s} for i, g, s in (
        (3291, "Male", "nonsmoker"), (3292, "Female", "nonsmoker"),
        (3293, "Male", "smoker"), (3294, "Female", "smoker"))], ["gender", "smoker_status"])
    expected = cso.lookup(issue_age=45, policy_year=grid["policy_year"], gender=mps["gender"].to_numpy()[:, None],
                          smoker_status=mps["smoker_status"].to_numpy()[:, None])
    np.testing.assert_array_equal(annual, expected)
    monthly = basis.provider.rate_grid(AssumptionType.MORTALITY, mps, grid)
    np.testing.assert_allclose(monthly, 1 - (1 - expected) ** (1 / 12), rtol=1e-14)
    assert basis.provider.last_table_age() == 120


def test_annuity_set_steps_the_calendar_year():
    basis = build_basis("statutory", assumption_set="annuity")
    mps = pd.DataFrame({"model_point_id": ["a"], "product": ["x"], "issue_age": [65], "gender": ["Female"],
                        "valuation_date": pd.to_datetime(["2026-12-31"])})
    grid = duration_grid(mps, 24)
    annual = basis.provider.annual_rate_grid(AssumptionType.MORTALITY, mps, grid)
    iar = SOA.generational([{"id": 2585, "improvement_id": 2583, "gender": "Male"},
                            {"id": 2586, "improvement_id": 2584, "gender": "Female"}],
                           ["gender"], base_year=2012, round_per_thousand=3)
    assert annual[0, 0] == iar.lookup(attained_age=65, calendar_year=2026, gender="Female")
    assert annual[0, 1] == iar.lookup(attained_age=65, calendar_year=2027, gender="Female")
    assert annual[0, 12] == iar.lookup(attained_age=66, calendar_year=2027, gender="Female")
    with pytest.raises(ValueError, match="valuation_date"):
        basis.provider.rate_grid(AssumptionType.MORTALITY, mps.drop(columns="valuation_date"), duration_grid(mps, 3))
