"""
What these tests prove: a year's figure is the sum of its flows and the last month of its balances, and a present value is the
flows times the discount factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amw.core import (
    AssumptionType,
    Basis,
    BasisKind,
    ConstantRateProvider,
    DiscountCurve,
    ReserveItem,
    ValuationMethod,
)
from amw.projection import ProjectionEngine
from amw.reporting import (
    annual_summary,
    monthly_totals,
    present_values,
)

def _basis(method=ValuationMethod.ONE_YEAR_PRELIM_TERM):
    prov = ConstantRateProvider(
        rates={AssumptionType.MORTALITY: 0.001, AssumptionType.LAPSE: 0.002, AssumptionType.INCIDENCE: 0.003},
        continuance=0.95 ** np.arange(40),
    )
    return Basis(name="stat", kind=BasisKind.STATUTORY, provider=prov,
                 valuation_method=method, discount=DiscountCurve(annual_rate=0.035))


def _model_points():
    base = {"product": "ltc", "issue_age": 60, "annual_premium": 1800.0, "benefit_monthly": 4000.0,
            "benefit_period_months": 36, "elimination_period_months": 3}
    return pd.DataFrame([
        {**base, "model_point_id": "a", "count": 500.0, "region": "East"},
        {**base, "model_point_id": "b", "count": 300.0, "region": "West"},
        {**base, "model_point_id": "c", "count": 200.0, "region": "East"},
    ])


@pytest.fixture(scope="module")
def result():
    return ProjectionEngine(horizon_months=120).project(_model_points(), _basis())


def test_annual_summary_sums_flows_and_keeps_eoy_stocks(result):
    annual = annual_summary(result)
    # lifetime flow total via annual == via monthly
    assert annual["premium"].sum() == pytest.approx(result.frame["premium"].sum(), abs=1e-3)
    # year-0 reserve balance == monthly balance at month 11 (end of policy year 0)
    monthly = monthly_totals(result)
    eoy0 = monthly.loc[monthly.month == 11, ReserveItem.TOTAL.value].iloc[0]
    assert annual.loc[annual.year == 0, ReserveItem.TOTAL.value].iloc[0] == pytest.approx(eoy0, abs=1e-3)


def test_present_values_are_the_flows_times_the_discount_factors(result):
    disc = DiscountCurve(annual_rate=0.04)
    pv = present_values(result, disc, items=["premium", "benefit"])
    monthly = monthly_totals(result)
    assert pv["premium"] == pytest.approx(disc.pv(monthly["premium"].to_numpy()), abs=1e-2)
