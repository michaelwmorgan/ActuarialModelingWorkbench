"""
What these tests prove: seriatim-scale runs give the same answers as small ones.
Model-point files read and write correctly; the batched runner
(`project_segments`) matches a full projection to the penny however the
policies are chunked or parallelised.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amw.core import (
    AssumptionType,
    Basis,
    ConstantRateProvider,
    default_model_points_root,
    read_model_points,
    read_valuation_run,
    write_model_points,
    write_valuation_run,
)
from amw.assumptions import BaseTableLibrary, build_basis
from amw.projection import ProjectionEngine, ProjectionProgress

PENNY = 1e-4

ATTRS = dict(product="ltc", issue_age=65, gender="Male", annual_premium=2400.0,
             benefit_monthly=4000.0, benefit_period_months=36, elimination_period_months=3)


@pytest.fixture(scope="module")
def basis():
    return build_basis("best_estimate", library=BaseTableLibrary())


def seriatim(n, region_split=False):
    rows = []
    for i in range(n):
        r = {**ATTRS, "model_point_id": f"p{i}", "count": 1.0}
        r["region"] = ("South" if i % 2 else "West") if region_split else "South"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model-point file IO
# ---------------------------------------------------------------------------

def test_default_model_points_root_is_under_inputs():
    root = default_model_points_root()

    assert root.name == "model_points"
    assert root.parent.name == "inputs"                       # inputs/model_points
    assert (root.parents[1] / "pyproject.toml").exists()      # <repo>/pyproject.toml
    assert (root.parent / "assumptions").exists()             # inputs/assumptions


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_read_write_round_trip(tmp_path, suffix):
    df = seriatim(20)
    path = write_model_points(df, tmp_path / f"mp{suffix}")
    back = read_model_points(path)
    assert list(back["model_point_id"]) == list(df["model_point_id"])
    assert set(back["issue_age"]) == {65}
    assert "count" in back.columns  # coerced optional column present


def test_policy_id_alias(tmp_path):
    df = seriatim(5).rename(columns={"model_point_id": "policy_id"})
    path = write_model_points(df, tmp_path / "mp.parquet")
    back = read_model_points(path)
    assert "model_point_id" in back.columns and "policy_id" not in back.columns


def test_unsupported_suffix_raises(tmp_path):
    with pytest.raises(ValueError):
        read_model_points(tmp_path / "mp.txt")


# ---------------------------------------------------------------------------
# Seriatim batch runner + equivalence
# ---------------------------------------------------------------------------

def test_seriatim_sum_equals_grouped(basis):
    """200 policies at count=1 == one grouped model point at count=200, to the penny."""
    ser = seriatim(200)
    grp = pd.DataFrame([{**ATTRS, "model_point_id": "G", "count": 200.0, "region": "South"}])
    eng = ProjectionEngine(horizon_months=180, chunk_size=64)

    seg = eng.project_segments(ser, basis)                       # streamed, by month
    gtot = eng.project(grp, basis).total_by_month()
    for c in ("premium", "benefit", "net_cash_flow", "inforce_active"):
        assert np.allclose(seg[c].to_numpy(), gtot[c].to_numpy(), atol=PENNY)


def test_project_segments_chunk_invariant(basis):
    ser = seriatim(150)
    a = ProjectionEngine(horizon_months=120, chunk_size=7).project_segments(ser, basis)
    b = ProjectionEngine(horizon_months=120, chunk_size=5000).project_segments(ser, basis)
    for c in ("premium", "benefit", "net_cash_flow"):
        assert np.allclose(a[c].to_numpy(), b[c].to_numpy(), atol=PENNY)


def test_project_segments_progress_callback_and_runtime_attrs(basis):
    events: list[ProjectionProgress] = []
    ser = seriatim(25)
    seg = ProjectionEngine(horizon_months=24, chunk_size=10).project_segments(
        ser,
        basis,
        progress=events.append,
    )

    assert events
    assert events[-1].done
    assert events[-1].processed == len(ser)
    assert events[-1].total == len(ser)
    assert events[-1].n_chunks == 3
    assert seg.attrs["n_model_points"] == len(ser)
    assert seg.attrs["n_chunks"] == 3
    assert seg.attrs["runtime_seconds"] >= 0.0
    assert seg.attrs["rows_per_second"] >= 0.0


def test_project_segments_progress_true_prints_status(basis, capsys):
    ser = seriatim(12)
    ProjectionEngine(horizon_months=12, chunk_size=5).project_segments(
        ser,
        basis,
        progress=True,
        progress_every=2,
    )

    out = capsys.readouterr().out
    assert "[projection]" in out
    assert "complete 12/12 model points" in out
    assert "elapsed" in out


def test_project_progress_reports_loading_and_chunks(basis):
    events: list[ProjectionProgress] = []
    ser = seriatim(20)
    ProjectionEngine(horizon_months=24, chunk_size=8).project(
        ser,
        basis,
        progress=events.append,
    )

    phases = [e.phase for e in events]
    assert "loading" in phases          # file/source load announced
    assert "loaded" in phases
    assert events[-1].phase == "done"
    assert events[-1].done
    loaded = next(e for e in events if e.phase == "loaded")
    assert loaded.total == len(ser)
    # the projecting/done events carry chunk counters
    assert events[-1].n_chunks == 3


def test_project_progress_true_prints_status(basis, capsys):
    ser = seriatim(10)
    ProjectionEngine(horizon_months=12, chunk_size=4).project(ser, basis, progress=True)
    out = capsys.readouterr().out
    assert "[projection]" in out
    assert "loaded 10 model points" in out
    assert "complete 10/10 model points" in out


def test_project_segments_by_region(basis):
    ser = seriatim(80, region_split=True)
    eng = ProjectionEngine(horizon_months=60, chunk_size=16)
    seg = eng.project_segments(ser, basis, by=["region"])

    # independent reference: full detail, merge region, group
    full = eng.project(ser, basis).frame.merge(
        ser[["model_point_id", "region"]], on="model_point_id")
    ref = (full.groupby(["region", "month"])[["premium", "benefit"]].sum()
           .reset_index().sort_values(["region", "month"]).reset_index(drop=True))
    seg = seg.sort_values(["region", "month"]).reset_index(drop=True)
    assert np.allclose(seg["premium"].to_numpy(), ref["premium"].to_numpy(), atol=PENNY)
    assert np.allclose(seg["benefit"].to_numpy(), ref["benefit"].to_numpy(), atol=PENNY)
    assert set(seg["region"]) == {"South", "West"}


def test_a_run_with_no_horizon_ends_with_the_last_policys_coverage():
    """Without `horizon_months` a run goes on to the month the youngest policy reaches its
    maturity age (121: a year past the mortality table), when nobody is left; a run of a
    given length has the same figures, reserves included, for the months it reports."""
    ser = seriatim(40)                                                    # everyone is 65 at the valuation date
    be = build_basis("best_estimate")
    whole = ProjectionEngine(chunk_size=20).project_segments(ser, be)
    assert whole.attrs["horizon_months"] == 12 * (121 - 65) + 1 == len(whole)
    last = whole.iloc[-1]
    assert last[["premium", "benefit", "inforce_active", "inforce_claim", "total_reserve"]].abs().max() == 0.0
    assert last["decrement_matured"] > 0.0

    part = ProjectionEngine(horizon_months=36).project_segments(ser, be)
    pd.testing.assert_frame_equal(part, whole.iloc[:36], check_like=True, rtol=1e-12)


def test_a_run_with_no_horizon_needs_a_maturity_age():
    """Constant rates have no last age, so the engine asks how many months to project."""
    flat = Basis(name="flat", provider=ConstantRateProvider({AssumptionType.MORTALITY: 0.001}))
    with pytest.raises(ValueError, match="horizon_months"):
        ProjectionEngine().project(seriatim(2), flat)
    aged = ProjectionEngine().project(seriatim(2).assign(maturity_age=70), flat)
    assert aged.meta["horizon_months"] == 61


def test_project_segments_parallel_matches_serial(basis):
    """Batches spread over worker processes add up to the same totals."""
    ser = seriatim(120, region_split=True)
    eng = ProjectionEngine(horizon_months=60, chunk_size=20)
    serial = eng.project_segments(ser, basis, by=["region"])
    parallel = eng.project_segments(ser, basis, by=["region"], workers=2)

    serial = serial.sort_values(["region", "month"]).reset_index(drop=True)
    parallel = parallel.sort_values(["region", "month"]).reset_index(drop=True)
    assert set(parallel["region"]) == set(serial["region"])
    assert parallel.attrs["workers"] == 2
    for c in ("premium", "benefit", "net_cash_flow"):
        assert np.allclose(parallel[c].to_numpy(), serial[c].to_numpy(), atol=PENNY)


def test_project_segments_missing_segment_raises(basis):
    with pytest.raises(KeyError):
        ProjectionEngine(horizon_months=12).project_segments(seriatim(5), basis, by=["nope"])


def test_a_model_point_file_projects_as_the_table_does(tmp_path, basis):
    ser = seriatim(30)
    path = write_model_points(ser, tmp_path / "mp.parquet")
    eng = ProjectionEngine(horizon_months=72, chunk_size=8)
    from_file = eng.project(path, basis).total_by_month()
    in_mem = eng.project(ser, basis).total_by_month()
    assert np.allclose(from_file["benefit"].to_numpy(), in_mem["benefit"].to_numpy(), atol=PENNY)


def test_valuation_run_folder_round_trip(tmp_path):
    df = seriatim(10, region_split=True).assign(
        issue_date="2020-06-15",
    )
    run_dir = write_valuation_run(
        "2025-06-14",
        df,
        root=tmp_path,
        manifest={"assumption_set": "illustrative", "description": "unit test run"},
    )

    run = read_valuation_run("2025-06-14", root=tmp_path)
    assert run.root == run_dir
    assert run.valuation_date == "2025-06-14"
    assert run.assumption_set == "illustrative"
    assert len(run.model_points) == len(df)
    assert set(run.model_points["valuation_date"].astype(str)) == {"2025-06-14"}


def test_valuation_run_fills_missing_valuation_date_from_manifest(tmp_path):
    df = seriatim(4).assign(issue_date="2020-06-15")
    run_dir = tmp_path / "2025-06-14"
    run_dir.mkdir()
    write_model_points(df, run_dir / "model_points.parquet")
    (run_dir / "manifest.json").write_text(
        json.dumps({"valuation_date": "2025-06-14", "model_points_file": "model_points.parquet"}),
        encoding="utf-8",
    )

    run = read_valuation_run(run_dir)
    assert set(run.model_points["valuation_date"].astype(str)) == {"2025-06-14"}


def test_read_model_points_accepts_valuation_run_folder(tmp_path, basis):
    df = seriatim(12).assign(issue_date="2020-01-01")
    run_dir = write_valuation_run("2025-12-31", df, root=tmp_path)

    loaded = read_model_points(run_dir)
    assert "valuation_date" in loaded.columns

    eng = ProjectionEngine(horizon_months=24)
    from_folder = eng.project(run_dir, basis).total_by_month()
    from_frame = eng.project(loaded, basis).total_by_month()
    assert np.allclose(from_folder["premium"], from_frame["premium"], atol=PENNY)
