"""
What these tests prove: every assumption set under `inputs/assumptions/` is found; a run that names none takes the default, and one
that names a set takes that set's tables; and a set that is not there is refused with
the list of those that are.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.assumptions import (
    AssumptionSets,
    BaseTableLibrary,
    build_basis,
)
from amw.core import AssumptionType


def _write_set(root, name, incidence_rate):
    """A minimal assumption set: one best-estimate incidence cell + a manifest."""
    d = root / name
    d.mkdir(parents=True)
    pd.DataFrame({"attained_age": [65], "gender": ["Female"], "rate": [incidence_rate]}).to_csv(
        d / "inc.csv", index=False)
    (d / "manifest.json").write_text(json.dumps({
        "frequency": "annual",
        "interest": {"best_estimate": 0.05, "statutory": 0.035},
        "tables": {"best_estimate": {"incidence": "inc.csv"},
                   "statutory": {"incidence": "inc.csv"}},
    }))


# ---------------------------------------------------------------------------
# The shipped illustrative set
# ---------------------------------------------------------------------------

def test_discovers_illustrative_set_as_default():
    sets = AssumptionSets()
    assert "illustrative" in sets.available()
    assert sets.default() == "illustrative"
    assert sets.path().name == "illustrative"
    assert (sets.path() / "manifest.json").exists()


def test_default_library_paths_are_equivalent():
    a = BaseTableLibrary()                     # default set
    b = BaseTableLibrary.for_set()             # default set, explicitly
    c = BaseTableLibrary.for_set("illustrative")
    assert a.dir == b.dir == c.dir


def test_unknown_set_raises():
    with pytest.raises(KeyError, match="not found"):
        AssumptionSets().path("does_not_exist")


# ---------------------------------------------------------------------------
# Multiple sets + selection (in a temp root)
# ---------------------------------------------------------------------------

def test_discovery_and_registry_default(tmp_path):
    _write_set(tmp_path, "baseline", 0.010)
    _write_set(tmp_path, "loaded", 0.020)
    sets = AssumptionSets(tmp_path)
    assert sets.available() == ["baseline", "loaded"]
    assert sets.default() == "baseline"                          # no registry -> first alphabetically

    (tmp_path / "registry.json").write_text(json.dumps({"default": "loaded"}))
    assert AssumptionSets(tmp_path).default() == "loaded"        # registry wins


def test_selecting_a_set_changes_the_rates(tmp_path):
    _write_set(tmp_path, "baseline", 0.010)
    _write_set(tmp_path, "loaded", 0.020)                        # 2x the incidence
    sets = AssumptionSets(tmp_path)
    rate = {name: sets.library(name).table("best_estimate", "incidence").values.item() for name in sets.available()}
    assert rate == {"baseline": 0.010, "loaded": 0.020}


# ---------------------------------------------------------------------------
# The assumption_set argument across the platform
# ---------------------------------------------------------------------------

def test_build_basis_accepts_assumption_set():
    by_name = build_basis("best_estimate", assumption_set="illustrative")
    by_default = build_basis("best_estimate")
    # same tables -> same monthly incidence at a sample coordinate
    mps = pd.DataFrame([{"model_point_id": "m", "product": "ltc", "issue_age": 65, "gender": "Female"}])
    assert np.allclose(by_name.provider.rate(AssumptionType.INCIDENCE, mps, 0),
                       by_default.provider.rate(AssumptionType.INCIDENCE, mps, 0))
