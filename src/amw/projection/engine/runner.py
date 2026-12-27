"""
amw.projection.engine.runner
============================
**`ProjectionEngine`: runs a block of model points through its product's steps.**

Inputs : a model-point table or file, a `Basis` and (optionally) the product.
Calc   : loads and checks the model points, cuts them into batches, hands each batch to
         its product's steps (`morbidity`, `life` or `payout`) and assembles the results.
         A seriatim run keeps only the totals by segment and month and can spread the
         batches over the machine's cores.
Outputs: a `ProjectionResult` (`project`) or a table of totals (`project_segments`), and
         progress messages while it runs.

Upstream  : `amw.core` (model points, `Basis`) and `amw.assumptions` (which builds it).
Downstream: `amw.runner` (scenarios, ALM, capital), `amw.reporting` and the dashboard.
Back-trace: `docs/formula-map.md` Steps 0-9.
"""

from __future__ import annotations

import time
from concurrent.futures import as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from amw.core import (
    PRODUCT_REGISTRY,
    VALUE_COLUMNS,
    Basis,
    BasisKind,
    CashFlow,
    ProjectionResult,
    TaxItem,
    ValuationMethod,
    coerce_model_points,
    policies_in_force,
    process_pool,
    read_model_points,
    resolve_workers,
)

from .base import Product
from .frame import _assemble_frame
from .life import _project_life_batch
from .morbidity import _project_morbidity_batch
from .morbidity_streams import _months_to_maturity
from .payout import _months_to_last_life, _project_payout_batch
from .rbc_items import premium_in_prior_year, rbc_class
from .tax_items import _acquisition_capitalized, acquisition_expense_by_year


ModelPointSource = Union[pd.DataFrame, str, Path]


@dataclass(frozen=True)
class ProjectionProgress:
    """Progress snapshot emitted during a model-point projection run.

    `phase` identifies what the run is doing — `"loading"` while the model-point
    source is being read, `"projecting"` between chunks, and `"done"` on the
    final event. `message` carries a human-readable status line for non-chunk
    phases (e.g. "loaded 100,000 model points"); chunk events leave it `None` and
    expose the counters below instead.
    """

    processed: int
    total: int
    chunk_index: int
    n_chunks: int
    chunk_size: int
    elapsed_seconds: float
    rows_per_second: float
    remaining_seconds: Optional[float]
    done: bool = False
    phase: str = "projecting"
    message: Optional[str] = None

    @property
    def percent(self) -> float:
        return 100.0 if self.total == 0 else 100.0 * self.processed / self.total


ProgressReporter = Union[bool, Callable[[ProjectionProgress], None]]


def _format_elapsed(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--"
    seconds = max(float(seconds), 0.0)
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def _default_progress_reporter(progress: ProjectionProgress) -> None:
    # Non-chunk phases (loading the source, etc.) carry a ready-made status line.
    if progress.message is not None and not progress.done and progress.phase != "projecting":
        print(f"[projection] {progress.message}", flush=True)
        return
    label = "complete" if progress.done else "processed"
    print(
        "[projection] "
        f"{label} {progress.processed:,}/{progress.total:,} model points "
        f"({progress.percent:5.1f}%) | "
        f"chunk {progress.chunk_index:,}/{progress.n_chunks:,} | "
        f"elapsed {_format_elapsed(progress.elapsed_seconds)} | "
        f"rate {progress.rows_per_second:,.0f} model points/s | "
        f"ETA {_format_elapsed(progress.remaining_seconds)}",
        flush=True,
    )


def _resolve_reporter(progress: ProgressReporter) -> Optional[Callable[[ProjectionProgress], None]]:
    """Map the `progress` argument to a reporter callable (or `None` if disabled)."""
    if progress is True:
        return _default_progress_reporter
    if callable(progress):
        return progress
    return None


@dataclass
class ProjectionEngine:
    """Projects a model-point table forward under a basis.

    Parameters
    ----------
    horizon_months
        How many months to report. `None` (the default) runs until the last policy's
        coverage has ended. Reserves do not depend on it: they count every premium and
        claim still to come, however few months are reported.
    chunk_size
        How many model points are projected per batch. Smaller batches use less
        memory on seriatim-scale runs; the results are identical either way.
    """

    horizon_months: Optional[int] = None
    chunk_size: int = 1_000

    # ------------------------------------------------------------------
    def months_to_report(self, model_points: pd.DataFrame, basis: Basis, product: Product) -> int:
        """`horizon_months`, or without one the months until the last policy's coverage has
        ended: at its maturity age, or with the last life of a payout annuity."""
        if self.horizon_months is not None:
            return int(self.horizon_months)
        if product.payout_terms is not None:
            return _months_to_last_life(model_points, basis, product)
        to_maturity = _months_to_maturity(model_points, basis)
        if np.isnan(to_maturity).any():
            raise ValueError("Give the engine `horizon_months`: coverage ends at a maturity age, and neither the model points "
                             "(`maturity_age`) nor this basis (a mortality table by age) gives one.")
        return max(int(to_maturity.max()), 0) + 1

    # ------------------------------------------------------------------
    def project(
        self,
        model_points: ModelPointSource,
        basis: Basis,
        product: Optional[Product] = None,
        scenario: str = "base",
        progress: ProgressReporter = False,
        progress_every: int = 1,
    ) -> ProjectionResult:
        """Run the projection, returning the full per-(model_point, month) result.

        `model_points` may be a DataFrame **or a path to a model-point file**
        (`.csv`/`.parquet`). All rows must share one product (resolved from the
        `product` column when `product` is not passed explicitly).

        This keeps every policy-month in memory; for seriatim volumes use
        `project_segments`, which works batch by batch and keeps only totals.

        Pass `progress=True` to print file-loading and per-chunk status, or a
        callback accepting `ProjectionProgress` to route status elsewhere.
        """
        reporter = _resolve_reporter(progress)
        progress_every = max(int(progress_every), 1)
        started = time.perf_counter()
        loaded_model_points = self._load_announced(model_points, reporter, started)
        product = product or self._resolve_product(loaded_model_points)
        basis = _reporting_statutory_items(basis, product, self._resolve_methods(loaded_model_points, basis.reserve_basis or basis))
        horizon = self.months_to_report(loaded_model_points, basis, product)

        total = int(len(loaded_model_points))
        n_chunks = int(np.ceil(total / self.chunk_size)) if total else 0
        frames = []
        processed = 0
        for chunk_index, i in enumerate(range(0, len(loaded_model_points), self.chunk_size), start=1):
            frames.append(
                self._project_chunk(
                    loaded_model_points.iloc[i : i + self.chunk_size].reset_index(drop=True), basis, product, horizon
                )
            )
            processed += min(self.chunk_size, total - i)
            if reporter is not None and processed < total and chunk_index % progress_every == 0:
                reporter(self._chunk_snapshot(started, processed, total, chunk_index, n_chunks))
        if reporter is not None:
            reporter(self._chunk_snapshot(started, total, total, n_chunks, n_chunks, done=True))
        frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        meta = {
            "product": product.name,
            "horizon_months": horizon,
            "n_model_points": int(len(loaded_model_points)),
            "valuation_method": basis.valuation_method.value,
            "reserve_basis": (basis.reserve_basis or basis).name,
            "reserve_valuation_method": (basis.reserve_basis or basis).valuation_method.value,
            **_block_details(loaded_model_points, basis, product),
        }
        return ProjectionResult(frame=frame, basis=basis.name, scenario=scenario, meta=meta)

    # ------------------------------------------------------------------
    def _chunk_totals(
        self,
        chunk: pd.DataFrame,
        basis: Basis,
        product: Product,
        by: Sequence[str],
        horizon: int,
    ) -> pd.DataFrame:
        """Project one batch and add it up by `by` and month."""
        frame = self._project_chunk(chunk.reset_index(drop=True), basis, product, horizon)
        if by:
            seg = chunk[["model_point_id", *by]].drop_duplicates("model_point_id")
            frame = frame.merge(seg, on="model_point_id", how="left")
        value_cols = [c for c in frame.columns if c in VALUE_COLUMNS]
        return frame.groupby([*by, "month"], observed=True)[value_cols].sum()

    def project_segments(
        self,
        model_points: ModelPointSource,
        basis: Basis,
        by: Optional[Sequence[str]] = None,
        product: Optional[Product] = None,
        scenario: str = "base",
        progress: ProgressReporter = False,
        progress_every: int = 1,
        workers: int = 1,
    ) -> pd.DataFrame:
        """Project a large block a batch of policies at a time, keeping only totals.

        One row for each month, and for each value of the columns in `by` when it names
        some (`["region"]`), with the result columns summed over policies. The totals are
        those of `project(...).aggregate(by=by)`, but only one batch of policies is ever
        held month by month, so a million policies need no more memory than a few thousand.

        `workers` spreads the batches over that many processes; `-1` is one for each core.
        On Windows and macOS a script that uses them must start from
        `if __name__ == "__main__":`, as Python's own rule for new processes asks.

        `progress=True` prints how far the run has come. A function in its place is called
        with a `ProjectionProgress` each time. How long the run took, and its settings, are
        in the table's `attrs`.
        """
        progress_every = max(int(progress_every), 1)
        reporter = _resolve_reporter(progress)
        started = time.perf_counter()
        loaded_model_points = self._load_announced(model_points, reporter, started)
        product = product or self._resolve_product(loaded_model_points)
        basis = _reporting_statutory_items(basis, product, self._resolve_methods(loaded_model_points, basis.reserve_basis or basis))
        horizon = self.months_to_report(loaded_model_points, basis, product)
        by = list(by) if by else []
        missing = [c for c in by if c not in loaded_model_points.columns]
        if missing:
            raise KeyError(f"project_segments(): segment columns not on model points: {missing}")

        total = int(len(loaded_model_points))
        n_workers = resolve_workers(workers)
        # When parallel, target a few chunks per worker: enough to keep every core
        # busy and load-balanced, while keeping each chunk's peak memory bounded.
        chunk_size = self.chunk_size
        if n_workers > 1 and total:
            chunk_size = min(chunk_size, max(1, int(np.ceil(total / (n_workers * 4)))))
        n_chunks = int(np.ceil(total / chunk_size)) if total else 0
        starts = list(range(0, total, chunk_size))

        sums: Optional[pd.DataFrame] = None
        processed = 0

        def _add(batch: pd.DataFrame) -> None:
            nonlocal sums
            sums = batch if sums is None else sums.add(batch, fill_value=0.0)

        def _report(done_chunks: int) -> None:
            if reporter is not None and processed < total and done_chunks % progress_every == 0:
                reporter(self._chunk_snapshot(started, processed, total, done_chunks, n_chunks))

        if n_workers > 1 and n_chunks > 1:
            # The basis/product are shipped once per worker via the initializer, so
            # each worker loads its assumption tables a single time (not per chunk).
            with process_pool(n_workers, initializer=_worker_init, initargs=(basis, product, horizon, by)) as pool:
                futures = {
                    pool.submit(_chunk_totals_task, loaded_model_points.iloc[i : i + chunk_size]): min(chunk_size, total - i)
                    for i in starts
                }
                for done_chunks, future in enumerate(as_completed(futures), start=1):
                    _add(future.result())
                    processed += futures[future]
                    _report(done_chunks)
        else:
            for chunk_index, i in enumerate(starts, start=1):
                _add(self._chunk_totals(loaded_model_points.iloc[i : i + chunk_size], basis, product, by, horizon))
                processed += min(chunk_size, total - i)
                _report(chunk_index)

        final_progress = self._chunk_snapshot(started, total, total, n_chunks, n_chunks, done=True)
        if reporter is not None:
            reporter(final_progress)

        if sums is None:  # no policies
            result = pd.DataFrame(columns=[*by, "month"])
        else:
            result = sums.reset_index().sort_values([*by, "month"]).reset_index(drop=True)
        result.attrs.update({
            "runtime_seconds": final_progress.elapsed_seconds,
            "n_model_points": total,
            "chunk_size": chunk_size,
            "n_chunks": n_chunks,
            "workers": n_workers,
            "horizon_months": horizon,
            "rows_per_second": final_progress.rows_per_second,
            **_block_details(loaded_model_points, basis, product),
        })
        return result

    # ------------------------------------------------------------------
    def _chunk_snapshot(
        self,
        started: float,
        processed: int,
        total: int,
        chunk_index: int,
        n_chunks: int,
        done: bool = False,
    ) -> ProjectionProgress:
        """Build a `projecting`/`done` progress snapshot with rate + ETA."""
        elapsed = time.perf_counter() - started
        rate = processed / elapsed if elapsed > 0.0 and processed > 0 else 0.0
        remaining = ((total - processed) / rate) if rate > 0.0 and processed < total else None
        return ProjectionProgress(
            processed=processed,
            total=total,
            chunk_index=chunk_index,
            n_chunks=n_chunks,
            chunk_size=self.chunk_size,
            elapsed_seconds=elapsed,
            rows_per_second=rate,
            remaining_seconds=remaining,
            done=done,
            phase="done" if done else "projecting",
        )

    # ------------------------------------------------------------------
    def _load_announced(
        self,
        source: ModelPointSource,
        reporter: Optional[Callable[[ProjectionProgress], None]],
        started: float,
    ) -> pd.DataFrame:
        """Load model points, emitting `loading`/`loaded` status events."""
        def _emit(phase: str, message: str, total: int) -> None:
            if reporter is None:
                return
            reporter(ProjectionProgress(
                processed=0, total=total, chunk_index=0, n_chunks=0,
                chunk_size=self.chunk_size, elapsed_seconds=time.perf_counter() - started,
                rows_per_second=0.0, remaining_seconds=None, phase=phase, message=message,
            ))

        if reporter is not None:
            where = f"'{source}'" if isinstance(source, (str, Path)) else "in-memory model points"
            _emit("loading", f"loading model points from {where}", 0)
        model_points = policies_in_force(self._load(source))
        _emit("loaded", f"loaded {len(model_points):,} model points", len(model_points))
        return model_points

    # ------------------------------------------------------------------
    @staticmethod
    def _load(source: ModelPointSource) -> pd.DataFrame:
        """Coerce a frame, or read a model-point file path, into a validated table."""
        if isinstance(source, pd.DataFrame):
            return coerce_model_points(source)
        return read_model_points(source)

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_product(model_points: pd.DataFrame) -> Product:
        if "product" not in model_points.columns or model_points["product"].nunique() != 1:
            raise ValueError(
                "project(): pass `product=` explicitly, or give every model point a "
                "single shared `product` key registered in PRODUCT_REGISTRY."
            )
        return PRODUCT_REGISTRY.get(str(model_points["product"].iloc[0]))

    # ------------------------------------------------------------------
    def _project_chunk(
        self, model_points: pd.DataFrame, basis: Basis, product: Product, N: int
    ) -> pd.DataFrame:
        """Project one chunk of model points for `N` months by its product's own steps, with
        the acquisition expense the tax law spreads over 15 years (Step T2) when the basis
        reports tax reserves."""
        methods = self._resolve_methods(model_points, basis.reserve_basis or basis)
        if product.policy_terms is not None:
            project_batch = _project_life_batch          # life and deferred annuities: exit benefits, account values, curtate reserves
        elif product.payout_terms is not None:
            project_batch = _project_payout_batch        # payout annuities: members, survivors, their pensions and the reserve on them
        else:
            project_batch = _project_morbidity_batch     # long-term care and critical illness: claims, claim and active-life reserves
        columns = project_batch(model_points, basis, product, N, methods)
        if basis.tax_reserves is not None:
            columns[TaxItem.ACQUISITION_CAPITALIZED.value] = _acquisition_capitalized(
                model_points, product, columns[CashFlow.PREMIUM.value])
        return _assemble_frame(model_points, columns, N)

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_methods(model_points: pd.DataFrame, basis: Basis) -> List[ValuationMethod]:
        """Per-model-point valuation method: the optional `valuation_method` column
        overrides the basis default (blank/NaN falls back to the basis)."""
        default = basis.valuation_method
        if "valuation_method" not in model_points.columns:
            return [default] * len(model_points)
        out: List[ValuationMethod] = []
        for v in model_points["valuation_method"]:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                out.append(default)
            else:
                out.append(ValuationMethod(v))
        return out


def _reporting_statutory_items(basis: Basis, product: Product, methods: Sequence[ValuationMethod]) -> Basis:
    """`basis`, without tax reserves and capital exposures when the run holds no statutory
    formula reserve to work them out from (Steps T1 and R2): the tax law takes the reserve
    of the NAIC's method (Section 807(d)(3)), so a gross premium valuation has none. A
    product that does not say its line of business (`rbc_class`) has no capital exposures."""
    held = {ValuationMethod(m) for m in methods} - {ValuationMethod.NONE}
    reserve_basis = basis.reserve_basis or basis
    statutory = bool(held) and ValuationMethod.GROSS_PREMIUM not in held and BasisKind(reserve_basis.kind) is BasisKind.STATUTORY
    return replace(basis, tax_reserves=basis.tax_reserves if statutory else None,
                   rbc_exposures=basis.rbc_exposures and statutory and bool(product.rbc_class))


def _block_details(model_points: pd.DataFrame, basis: Basis, product: Product) -> Dict[str, Any]:
    """What the balance sheet, tax and capital steps need to know of a block beside its
    columns (`amw.core.BLOCK_DETAILS`)."""
    out: Dict[str, Any] = {}
    dates = pd.to_datetime(model_points.get("valuation_date", pd.Series(dtype=object)), errors="coerce")
    if len(dates) and dates.notna().all() and dates.nunique() == 1:
        out["valuation_date"] = str(dates.iloc[0].date())
    if basis.tax_reserves is not None:
        out["acquisition_expense_by_year"] = acquisition_expense_by_year(model_points, product)
    if basis.rbc_exposures:
        out.update(rbc_class=rbc_class(product), premium_in_prior_year=premium_in_prior_year(model_points))
    return out


#: What a parallel run projects, set once in each worker by `_worker_init`, so that each
#: loads the assumption tables once and not for every chunk.
_WORKER_CTX: Dict[str, object] = {}


def _worker_init(basis: Basis, product: Product, horizon_months: int, by: Sequence[str]) -> None:
    """Give a worker process the run it is part of."""
    _WORKER_CTX.update(basis=basis, product=product, by=list(by), horizon=horizon_months)


def _chunk_totals_task(chunk: pd.DataFrame) -> pd.DataFrame:
    """What each parallel worker runs for `ProjectionEngine.project_segments`.

    Projects one batch and adds it up by `by` and month, using the
    run configuration `_worker_init` stashed in the worker. Assumption tables
    load on the first chunk a worker handles and stay cached for the rest.
    (Defined at module level because Python requires that for functions sent
    to worker processes.)
    """
    return ProjectionEngine()._chunk_totals(chunk, **_WORKER_CTX)  # type: ignore[arg-type]


def get_product(name: str) -> Product:
    """Resolve a registered product config by key."""
    return PRODUCT_REGISTRY.get(name)
