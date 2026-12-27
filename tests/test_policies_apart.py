"""
What these tests prove: a policy is projected the same whichever policies are beside it in the file. The engine works on batches of
policies, whose arrays are as long as the longest of them needs; none of that may reach a result.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from amw.projection import ProjectionEngine
from amw.runner import market_rates, read_company


@pytest.fixture(scope="module")
def sample():
    return read_company("sample")


@pytest.mark.parametrize("name", ["whole life", "annuities", "pensions", "long-term care"])
def test_a_policy_is_projected_the_same_alone_or_beside_others(sample, name):
    block = sample.blocks[name]
    basis = replace(block.basis, market=market_rates(sample.base_scenario)) if name == "annuities" else block.basis
    points = block.model_points.sort_values("issue_age", kind="stable")
    points = points.iloc[np.linspace(0, len(points) - 1, 7).astype(int)].reset_index(drop=True)
    if name != "pensions":                                    # the first three end long before the others, and within the projection
        points["maturity_age"] = np.where(points.index < 3, points["issue_age"] + 12, np.nan)
    engine = ProjectionEngine(horizon_months=200)

    def projected(some):
        return engine.project(some.reset_index(drop=True), basis, product=block.product).frame.set_index(["model_point_id", "month"])
    together = projected(points)
    figures = [column for column in together if together[column].dtype.kind == "f"]
    for i, policy in enumerate(points["model_point_id"]):
        alone = projected(points.iloc[[i]])
        np.testing.assert_allclose(alone[figures], together.loc[[policy], figures], rtol=1e-10, atol=1e-7, err_msg=str(policy))
