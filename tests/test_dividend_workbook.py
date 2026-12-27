"""
What these tests prove: the distributable earnings workbook works out what each block and the company can pay their owner as the
engine does, in both regimes. Its formulas, evaluated by a program that knows nothing of the engine, tie to it for every block by
itself, in the company, and for the company; other discount rates and another last year give the engine's values; and another
capital target gives nearly what the engine gives when the company is run again with it, also where what counts as surplus jumps.

The company is the small one of `conftest.py`. The Bermuda one here has two of its blocks and one year, with a floor under statutory
surplus that sets some of the dividends while the capital target sets the others.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amw.audit import excel_is_installed, recalculate, write_dividends
from amw.runner.company import COMPANY, pay_dividends, run_companies, run_company
from amw.runner.distributable import distributable_values
from amw.runner.rbc import combine_rbc

from workbook_cells import column_cells, hard_to_follow

#: The columns of the `Values` sheet: the engine's measure, and the heading.
VALUES = {
    "opening_surplus": "Surplus before any dividend", "day_one": "Paid out at the valuation date",
    "day_one_deferred_tax": "Change in what counts when it is paid", "surplus_held": "Surplus held at the start",
    "pv_distributable_earnings": "Present value of what is paid later", "appraisal_value": "Appraisal value",
    "value_of_business": "Value of the business",
    "pv_profit_on_business": "Present value of its profit", "cost_of_capital": "Cost of holding capital", "return_on_capital": "Return on capital"}


def _part(company, blocks, years, **more):
    """Some of a company's blocks, for its first scenario and fewer years."""
    name = next(iter(company.scenarios))
    return replace(company, blocks={b: company.blocks[b] for b in blocks}, scenarios={name: company.scenarios[name]}, years=years, **more)


@pytest.fixture(scope="module")
def us(small_company):
    """Two blocks and two years with the usual target, 800% of the authorized control level, and the same run again with others: 600%,
    and 330%, which is between what the company's surplus is just under and just over the ratio that lets 3 years of deferred tax count."""
    first = run_company(_part(small_company, ("annuities", "pensions"), 2), ("us",), workers=2)
    lower = run_companies({target: replace(first.company, rbc=replace(first.company.rbc, target_ratio=target)) for target in (6.0, 3.3)}, ("us",),
                          workers=4)
    return {8.0: pay_dividends(first, workers=2), **{target: pay_dividends(result, workers=2) for target, result in lower.items()}}


@pytest.fixture(scope="module")
def bermuda(small_company):
    company = _part(small_company, ("annuities", "whole life"), 1, dividends=replace(small_company.dividends, statutory_floor=3.95e7))
    return run_company(company, ("bermuda",), dividends=True, workers=4)


def _businesses(result, regime):
    """The results in the order of the workbook: each block by itself, each in the company, the company."""
    view = result[regime].dividends
    return [*(view[name] for name in result.blocks), *view[COMPANY].blocks.values(), view[COMPANY]]


def _values(path, result, change):
    """The `Values` sheet after a change: a table for each discount rate, with a row for each business."""
    rates = len(result.company.dividends.discount_rates)
    cells = {measure: column_cells(path, "Values", heading, rates * (2 * len(result.blocks) + 1)) for measure, heading in VALUES.items()}
    done = recalculate(path, change=change, read=list(cells.values()), with_excel=False)
    table = pd.DataFrame({measure: pd.to_numeric(pd.Series(np.ravel(done.cells[at])), errors="coerce") for measure, at in cells.items()})
    return [table.iloc[j::rates].reset_index(drop=True) for j in range(rates)]


@pytest.mark.parametrize("target", [8.0, 3.3])
def test_the_formulas_tie_to_the_engine_in_the_us(us, tmp_path, target):
    done = recalculate(write_dividends(tmp_path / "us.xlsx", us[target], "us"), with_excel=False)
    assert done.errors == [] and done.ties, done.check.to_string()
    sizes = done.check.set_index("what")["size"]
    paid = us[target]["us"].dividends[COMPANY].frame
    assert sizes["Capital needed at the target"] == pytest.approx(paid["required_capital"].max())
    assert (sizes[["Distributable earnings", "Other changes in surplus", "Profit on the business", "Dividend that needs no approval",
                   "Cost of holding capital"]] > 1e4).all()
    assert (paid["capital"] - paid["required_capital"] > 1e5).all() == (target == 3.3)               # at 3.3 the target is within a jump


def test_the_formulas_tie_to_the_engine_in_bermuda(bermuda, tmp_path):
    """The floor sets what the annuities by themselves hold. It sets the others only a year later, and at first the target does. The
    company's own limits, not each block's, say how much deferred tax counts in the statutory surplus that has to stay above the floor."""
    every, company = _businesses(bermuda, "bermuda"), bermuda["bermuda"].dividends[COMPANY]
    at_target = [(r.frame["capital"] - r.frame["required_capital"] < 1e4).tolist() for r in every]
    assert at_target == [[False, False], *[[True, False]] * 4]
    assert company.frame["surplus_held"].iloc[1] == pytest.approx(3.95e7, abs=1e3)
    whole = combine_rbc([part.alm.rbc for part in company.blocks.values()], bermuda.company.rbc).frame
    np.testing.assert_allclose(company.frame["surplus_held"], whole["total_adjusted_capital"], rtol=1e-12)
    pd.testing.assert_frame_equal(company.statutory.frame, whole)
    apart = sum(part.alm.rbc.frame["total_adjusted_capital"] for part in company.blocks.values())
    assert (company.frame["surplus_held"] - apart).abs().max() > 1e5
    done = recalculate(write_dividends(tmp_path / "bermuda.xlsx", bermuda, "bermuda"), with_excel=False)
    assert not hard_to_follow(tmp_path / "bermuda.xlsx")
    assert done.errors == [] and done.ties, done.check.to_string()


def test_other_rates_and_another_last_year_give_the_engines_values(us, tmp_path):
    result, rates = us[8.0], (0.05, 0.09, 0.15)
    tables = _values(write_dividends(tmp_path / "us.xlsx", result, "us"), result,
                     {"Last_year_end": pd.Timestamp("2027-12-31"), **{f"Rate_{j + 1}": rate for j, rate in enumerate(rates)}})
    for e, one in enumerate(_businesses(result, "us")):
        frame = one.frame[one.frame["month"] <= 12].reset_index(drop=True)
        frame.loc[frame.index[-1], "released_at_end"] = frame["surplus_held"].iloc[-1]
        want = distributable_values(frame, rates)
        np.testing.assert_allclose([tables[j].loc[e, list(VALUES)].to_numpy(dtype=float) for j in range(3)], want[list(VALUES)].to_numpy(dtype=float),
                                   rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("target, close", [(6.0, 0.05), (3.3, 0.10)])
def test_another_target_is_close_to_running_the_company_again(us, tmp_path, target, close):
    """The workbook leaves out that the requirement itself, and what is lost on sales, move a little with the assets held."""
    base, lower = us[8.0], us[target]
    got = _values(write_dividends(tmp_path / "us.xlsx", base, "us"), base, {"Target": target})[1]
    old, new = (pd.concat([one.values.iloc[[1]] for one in _businesses(result, "us")], ignore_index=True) for result in (base, lower))
    for measure in ("surplus_held", "appraisal_value"):
        change = new[measure] - old[measure]
        assert (change.abs() > 1e5).all()
        np.testing.assert_allclose((got[measure] - new[measure]) / change, 0.0, atol=close, err_msg=measure)


def test_the_result_needs_dividends(us, tmp_path):
    with pytest.raises(ValueError, match="pays no dividends"):
        write_dividends(tmp_path / "none.xlsx", us[8.0].before_dividends, "us")


@pytest.mark.skipif(not excel_is_installed(), reason="needs Excel")
def test_excel_gives_the_same_for_the_whole_company(small_company_paying, bermuda, tmp_path):
    path = write_dividends(tmp_path / "us.xlsx", small_company_paying, "us")
    done = recalculate(path, trials=[{"Scenario": "up 3%", "Business": "whole life, in the company"}])
    assert done.errors == [] and done.ties and done.tried == ["ties"], done.check.to_string()
    done = recalculate(write_dividends(tmp_path / "bermuda.xlsx", bermuda, "bermuda"))
    assert done.errors == [] and done.ties, done.check.to_string()
