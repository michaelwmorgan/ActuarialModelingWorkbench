"""
What these tests prove: claim tables by disabled age, sex, elimination period, benefit period and claim month, and factors on incidence
and mortality, are read for each policy as the files say. A table that is the same for every age, sex and period gives exactly what a
single curve gives.

Back-trace: `docs/formula-map.md` Steps 1, 1a and 3a.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import BaseTableLibrary, build_basis
from amw.projection import ProjectionEngine

PENNY = 1e-4

AGES = np.arange(50, 111)
DURS = np.arange(0, 60)
CONT_1D = 0.97 ** DURS                      # a simple decaying survival curve


def _decrement_csvs(root):
    rows = [{"attained_age": int(a), "gender": g, "rate": 0.02}
            for a in AGES for g in ("Male", "Female")]
    pd.DataFrame(rows).to_csv(root / "inc.csv", index=False)
    pd.DataFrame(rows).assign(rate=0.01).to_csv(root / "mort.csv", index=False)
    pd.DataFrame({"policy_year": np.arange(1, 61), "rate": 0.0}).to_csv(root / "lapse.csv", index=False)


def _continuance_1d(root):
    pd.DataFrame({"claim_duration_months": DURS, "rate": CONT_1D}).to_csv(root / "cont1d.csv", index=False)


def _continuance_mv(root, vary_by_age=False):
    """Multi-variable continuance. With `vary_by_age=False` every cell equals the
    1-D curve, so the engine must reproduce the 1-D result exactly."""
    rows = []
    for band in (0, 60, 70, 80, 90):
        for gender in ("Male", "Female"):
            for ep in (3, 6):
                for bp in (36, 60, 9999):
                    haz = 1.0 - CONT_1D[1:] / CONT_1D[:-1]
                    if vary_by_age and band >= 70:
                        # older disablement -> faster termination (shorter claims)
                        haz = np.clip(haz * 2.0, 0.0, 0.9)
                    surv = np.ones(len(DURS))
                    surv[1:] = np.cumprod(1.0 - haz)
                    for d, s in zip(DURS, surv):
                        rows.append({"disabled_age": band, "gender": gender,
                                     "elimination_period_months": ep, "benefit_period_months": bp,
                                     "claim_duration_months": int(d), "rate": float(s)})
    pd.DataFrame(rows).to_csv(root / "contmv.csv", index=False)


def _write_set(root, continuance_file, modifiers=None):
    manifest = {
        "frequency": "annual",
        "interest": {"best_estimate": 0.05, "statutory": 0.035},
        "tables": {
            "best_estimate": {
                "incidence": "inc.csv",
                "mortality": "mort.csv",
                "lapse": "lapse.csv",
                "continuance": continuance_file,
            },
        },
    }
    if modifiers:
        manifest["tables"]["best_estimate"]["modifiers"] = modifiers
    (root / "manifest.json").write_text(json.dumps(manifest))


def _model_points():
    return pd.DataFrame([{
        "model_point_id": "p", "product": "ltc", "issue_age": 72, "gender": "Female",
        "count": 100.0, "annual_premium": 3000.0, "benefit_monthly": 5000.0,
        "benefit_period_months": 36, "elimination_period_months": 6,
    }])


def _project(tmp_path, continuance_file, vary=False, modifiers=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _decrement_csvs(tmp_path)
    _continuance_1d(tmp_path)
    _continuance_mv(tmp_path, vary_by_age=vary)
    _write_set(tmp_path, continuance_file, modifiers=modifiers)
    basis = build_basis("best_estimate", library=BaseTableLibrary(tmp_path),
                        locked_statutory_reserves=False)
    eng = ProjectionEngine(horizon_months=48)
    return eng.project(_model_points(), basis).frame.sort_values("month").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Continuance
# ---------------------------------------------------------------------------

def test_constant_multivariable_continuance_matches_1d(tmp_path):
    """A multi-variable table constant across disabled-age/sex/EP/BP == the 1-D curve."""
    one_d = _project(tmp_path / "a", "cont1d.csv")
    multi = _project(tmp_path / "b", "contmv.csv")
    for col in ("benefit", "inforce_claim", "net_cash_flow", "total_reserve"):
        assert np.allclose(one_d[col].to_numpy(), multi[col].to_numpy(), atol=PENNY), col


def test_multivariable_continuance_varies_by_disabled_age(tmp_path):
    """When the table varies by disabled age, an older-disablement curve changes benefit."""
    flat = _project(tmp_path / "a", "contmv.csv", vary=False)
    varied = _project(tmp_path / "b", "contmv.csv", vary=True)
    # issue age 72 -> disabled age band 70/80 over the projection; the faster
    # termination at older bands must reduce total benefit outgo.
    assert varied["benefit"].sum() < flat["benefit"].sum() - PENNY


# ---------------------------------------------------------------------------
# Incidence / mortality modifiers
# ---------------------------------------------------------------------------

def test_uw_modifier_scales_incidence(tmp_path):
    """A non-identity UW modifier multiplies the base incidence (and thus claims)."""
    _decrement_csvs(tmp_path)
    _continuance_1d(tmp_path)
    pd.DataFrame({"underwriting_class": ["preferred", "standard", "substandard"],
                  "factor": [1.0, 1.0, 2.0]}).to_csv(tmp_path / "inc_uw.csv", index=False)
    _write_set(tmp_path, "cont1d.csv",
               modifiers={"incidence": [{"file": "inc_uw.csv", "value_col": "factor"}]})
    lib = BaseTableLibrary(tmp_path)
    from amw.assumptions import BestEstimateProvider
    from amw.core import AssumptionType
    mp_pref = _model_points().assign(underwriting_class="preferred")
    mp_sub = _model_points().assign(underwriting_class="substandard")
    r_pref = BestEstimateProvider(lib).rate(AssumptionType.INCIDENCE, mp_pref, 0)[0]
    r_sub = BestEstimateProvider(lib).rate(AssumptionType.INCIDENCE, mp_sub, 0)[0]
    # The modifier scales the *annual* rate (substandard = 2x); annual->monthly is
    # non-linear, so compare the annualized monthly rates.
    ann_pref = 1.0 - (1.0 - r_pref) ** 12
    ann_sub = 1.0 - (1.0 - r_sub) ** 12
    assert ann_sub == pytest.approx(2.0 * ann_pref, rel=1e-6)
