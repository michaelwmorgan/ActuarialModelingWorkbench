"""
amw.projection.engine.frame
===========================
**Step 9 — the result table: one row per model point per month.**

Inputs : the columns a product's steps worked out, each `(policies x months)`.
Calc   : none. The arrays are laid out in rows.
Outputs: a table with `model_point_id`, `month`, `product` and those columns, for the
         months the run reports.

Upstream  : `morbidity`, `life` and `payout`, through `runner`.
Downstream: `ProjectionResult.frame`, which `amw.reporting` and `amw.runner` read. Every
            column is defined in `docs/data-dictionary.md`.
Back-trace: `docs/formula-map.md` Step 9.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _assemble_frame(model_points: pd.DataFrame, columns: Dict[str, np.ndarray], horizon_months: int) -> pd.DataFrame:
    """One row per model point per month, policy by policy in the order given."""
    # FORMULA-MAP: Step 9 — one row per (model point, month) from the (policies x months) columns.
    P, N = len(model_points), horizon_months
    index = {
        "model_point_id": np.repeat(model_points["model_point_id"].to_numpy(), N),
        "month": np.tile(np.arange(N), P),
        "product": np.repeat(model_points["product"].to_numpy(), N),
    }
    return pd.DataFrame({**index, **{name: values[:, :N].ravel() for name, values in columns.items()}})
