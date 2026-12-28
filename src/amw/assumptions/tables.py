"""
amw.assumptions.tables
======================
**Finds an assumption set and reads its tables.**

Inputs : a folder under `inputs/assumptions/`, or in a company's own, with a `manifest.json`; and the CSV files it names, which are
         in the same folder or in a shipped set's (`life/interest_by_issue_year.csv`).
Calc   : - `AssumptionSets`: which sets there are, and which one a run uses when none is named;
         - `BaseTableLibrary`: the tables and factors of one set, for each basis it has;
         - what a table is looked up by, for every policy and month: attained age, policy year, issue year and the policy's own
           columns; and a monthly rate from an annual one, `1 - (1 - q)^(1/12)`.
Outputs: `amw.core` tables of rates.

Upstream  : `soa`, for a table that the manifest names as one of the Society of Actuaries'.
Downstream: `providers`, which makes a basis of them.
Back-trace: `docs/methods.md`; `docs/data-dictionary.md` (assumption inputs); to add a set, table or factor see
            `docs/methods.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from amw.core import (
    MultiplicativeRateTable,
    RateTable,
    calendar_year_grid,
    inputs_root,
    issue_years,
)

from .soa import SoaTableLibrary


def default_assumptions_root() -> Path:
    """`<repo>/inputs/assumptions` — the directory that holds the named assumption sets."""
    return inputs_root() / "assumptions"


def default_tables_dir() -> Path:
    """Directory of the **default** assumption set (see `AssumptionSets`)."""
    return AssumptionSets().path()


def _issue_year_axis(model_points: pd.DataFrame, table) -> np.ndarray:
    """Each policy's year of issue, for a table chosen by it (Step 1d)."""
    years = issue_years(model_points)
    if years is None:
        raise ValueError(
            f"Table '{table.name}' is chosen by year of issue, so every model point needs an `issue_date`, "
            "or a `valuation_date` (with `duration_months`)."
        )
    return years


def resolve_coords_grid(
    table: RateTable,
    model_points: pd.DataFrame,
    grid: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Where to read `table` for every policy and projection month.

    An axis that moves with time (attained age, policy year) comes from `grid`, the timing
    grid of `amw.core.duration_grid`, as a `(policies x months)` array; one that does not
    (gender, underwriting class) from the model-point column of that name. A generational
    table's `calendar_year` is built the first time one asks for it and kept on the grid for
    the next.
    """
    coords: Dict[str, np.ndarray] = {}
    for ax in table.axis_names:
        if ax == "calendar_year" and ax not in grid:
            grid[ax] = calendar_year_grid(model_points, int(np.asarray(grid["attained_age"]).shape[1]))
        if ax == "issue_year" and ax not in grid and ax not in model_points.columns:
            grid[ax] = _issue_year_axis(model_points, table)[:, None]
        if ax in grid:
            coords[ax] = grid[ax]
        elif ax in model_points.columns:
            coords[ax] = model_points[ax].to_numpy()[:, None]
        else:
            raise KeyError(
                f"Table '{table.name}' is by '{ax}', which is neither a timing coordinate {list(grid)} "
                "nor a model-point column."
            )
    return coords


class BaseTableLibrary:
    """Loads and caches the rate tables of one **assumption set** (a directory with a
    `manifest.json` + CSVs under `assumptions/<set>/`).

    Pass `tables_dir` to load a specific set's directory; with no argument the
    **default** set is loaded (`AssumptionSets().default()`). Use
    `for_set` to select a set by name.
    """

    def __init__(self, tables_dir: Path | None = None) -> None:
        self.dir = Path(tables_dir) if tables_dir else default_tables_dir()
        manifest_path = self.dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No assumption-set manifest at {manifest_path}. Name a set "
                f"that is under `inputs/assumptions/`."
            )
        with open(manifest_path) as fh:
            self.manifest = json.load(fh)
        self._cache: Dict[tuple, RateTable] = {}
        self._soa: Optional[SoaTableLibrary] = None

    @classmethod
    def for_set(cls, name: str | None = None, root: Path | None = None) -> "BaseTableLibrary":
        """Load the assumption set `name` (the default set when `name` is None)."""
        return cls(AssumptionSets(root).path(name))

    # ------------------------------------------------------------------
    def file(self, name: str) -> Path:
        """Where a file that the manifest names is: in the set's own folder, or else below `inputs/assumptions/`. So a
        company's set, wherever it is, has its own tables beside it and takes the others from a shipped set by name:
        `"life/interest_by_issue_year.csv"`."""
        own, shipped = self.dir / name, default_assumptions_root() / name
        return shipped if shipped.exists() and not own.exists() else own

    def load(
        self,
        filename: str,
        value_col: str = "rate",
        axis_cols: List[str] | None = None,
        fill: Optional[float] = None,
    ) -> RateTable:
        """Load one CSV file as a `RateTable`, by every column but `value_col` unless
        `axis_cols` says which. `fill` is what a multiplier table gives where it has no row
        (1.0); a table of rates has none, and refuses a policy it has no rate for."""
        key = (filename, value_col, tuple(axis_cols) if axis_cols is not None else None, fill)
        if key not in self._cache:
            df = pd.read_csv(self.file(filename))
            axes = axis_cols or [c for c in df.columns if c != value_col]
            self._cache[key] = RateTable.from_dataframe(
                df, value_col=value_col, axis_cols=axes, name=filename, fill=fill
            )
        return self._cache[key]

    def _load_component(self, spec: Any, default_fill: Optional[float]) -> RateTable:
        if isinstance(spec, str):
            return self.load(spec, fill=default_fill)
        if isinstance(spec, dict) and "soa" in spec:
            # A published SOA table (inputs/tables/soa), e.g. the 2017 CSO or the 2012 IAR.
            key = ("soa", json.dumps(spec, sort_keys=True))
            if key not in self._cache:
                self._cache[key] = self.soa_tables().from_spec(spec)
            return self._cache[key]
        if isinstance(spec, dict):
            filename = spec.get("file")
            if not filename:
                raise ValueError(f"Assumption table spec must include 'file': {spec!r}")
            axis_cols = spec.get("axis_cols")
            if axis_cols is not None:
                axis_cols = list(axis_cols)
            return self.load(
                filename,
                value_col=str(spec.get("value_col", "rate")),
                axis_cols=axis_cols,
                fill=spec.get("fill", default_fill),
            )
        raise TypeError(f"Unsupported assumption table spec {spec!r}.")

    def _table_from_spec(self, basis_kind: str, assumption: str, spec: Any):
        if isinstance(spec, list):
            components = [
                self._load_component(component, default_fill=None if i == 0 else 1.0)
                for i, component in enumerate(spec)
            ]
            return MultiplicativeRateTable(f"{basis_kind}.{assumption}", components)
        return self._load_component(spec, default_fill=None)

    def soa_tables(self) -> SoaTableLibrary:
        """The SOA tables a `"soa"` entry in the manifest reads (`inputs/tables/soa`,
        or the manifest's `soa_tables` folder, relative to the set)."""
        if self._soa is None:
            folder = self.manifest.get("soa_tables")
            self._soa = SoaTableLibrary(self.dir / folder if folder else None)
        return self._soa

    def table(self, basis_kind: str, assumption: str) -> RateTable:
        try:
            spec = self.manifest["tables"][basis_kind][assumption]
        except KeyError as exc:
            raise KeyError(
                f"No table registered for basis '{basis_kind}', assumption "
                f"'{assumption}' in manifest."
            ) from exc
        return self._table_from_spec(basis_kind, assumption, spec)

    def modifiers(self, basis_kind: str, assumption: str) -> List[RateTable]:
        """Optional multiplicative **modifier** tables for a base decrement.

        Read from `manifest["tables"][basis_kind]["modifiers"][assumption]` (a list
        of table specs). Each is a factor table on its own axes — e.g. an issue-age x
        duration select factor, or benefit-period / elimination-period / sex / UW
        modifiers — applied on top of the base rate by the provider. They load with
        `fill=1.0` so any coordinate not present in a modifier leaves the rate
        unchanged. Returns `[]` when none are configured.
        """
        section = self.manifest["tables"].get(basis_kind, {}).get("modifiers")
        if not section:
            return []
        specs = section.get(assumption)
        if not specs:
            return []
        if not isinstance(specs, list):
            specs = [specs]
        return [self._load_component(spec, default_fill=1.0) for spec in specs]

    def interest(self, basis_kind: str) -> float:
        return float(self.manifest["interest"][basis_kind])

    def interest_by_issue_year(self, basis_kind: str) -> Optional[pd.DataFrame]:
        """The basis's valuation and nonforfeiture interest rates by year of issue
        and guarantee duration (the manifest's `"interest_by_issue_year"` file),
        or `None` when the set has none.

        Columns: `first_issue_year`, `last_issue_year`, `max_guarantee_years`
        (the longest guarantee duration a row covers; blank for no limit),
        `valuation_rate` and, optionally, `nonforfeiture_rate` and `plan_type`
        (annuities: A, B or C)."""
        name = self.setting("interest_by_issue_year", basis_kind)
        if not name:
            return None
        key = ("interest_by_issue_year", str(name))
        if key not in self._cache:
            frame = pd.read_csv(self.file(name))
            missing = {"first_issue_year", "last_issue_year", "valuation_rate"} - set(frame.columns)
            if missing:
                raise ValueError(f"{name}: missing columns {sorted(missing)}.")
            if "max_guarantee_years" not in frame:
                frame["max_guarantee_years"] = np.inf
            frame["max_guarantee_years"] = pd.to_numeric(frame["max_guarantee_years"], errors="coerce").fillna(np.inf)
            self._cache[key] = frame
        return self._cache[key]

    def uniform_lifetime(self, basis_kind: str) -> Optional[RateTable]:
        """The IRS Uniform Lifetime Table (`distribution_period` by `attained_age`)
        that floors a tax-qualified contract's withdrawals at its required minimum
        distribution: the manifest's `"uniform_lifetime"` file, or `None`."""
        name = self.setting("uniform_lifetime", basis_kind)
        return self.load(str(name), value_col="distribution_period") if name else None

    def setting(self, key: str, basis_kind: str, default: Any = None) -> Any:
        """An optional per-basis setting from the manifest, e.g.
        `"valuation_method": {"statutory": "commissioners_reserve_valuation_method"}`."""
        return self.manifest.get(key, {}).get(basis_kind, default)

    def assumptions(self, basis_kind: str) -> List[str]:
        return sorted(a for a in self.manifest["tables"][basis_kind] if a != "modifiers")


class AssumptionSets:
    """Discovers and resolves the named **assumption sets** under `assumptions/`.

    Each subdirectory holding a `manifest.json` is a set (its name == the directory
    name), so multiple sets — `illustrative`, a dated valuation set, a company set —
    coexist side by side. `assumptions/registry.json` may name the `default` set;
    otherwise the first set alphabetically is used. `build_basis(..., assumption_set=...)`
    takes a set by its name.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else default_assumptions_root()

    def available(self) -> List[str]:
        """Names of the sets present (subdirectories that contain a `manifest.json`)."""
        return sorted(p.parent.name for p in self.root.glob("*/manifest.json"))

    def default(self) -> str:
        """The default set: `registry.json`'s `default`, else the first available."""
        registry = self.root / "registry.json"
        if registry.exists():
            with open(registry) as fh:
                name = json.load(fh).get("default")
            if name:
                return name
        available = self.available()
        if not available:
            raise FileNotFoundError(
                f"No assumption sets under {self.root} (each needs a manifest.json)."
            )
        return available[0]

    def path(self, name: str | None = None) -> Path:
        """Directory of set `name` (the default set when `name` is None)."""
        name = name or self.default()
        directory = self.root / name
        if not (directory / "manifest.json").exists():
            raise KeyError(
                f"Assumption set '{name}' not found under {self.root}. "
                f"Available: {self.available() or '[none]'}."
            )
        return directory

    def library(self, name: str | None = None) -> BaseTableLibrary:
        """A `BaseTableLibrary` for set `name` (the default set when None)."""
        return BaseTableLibrary(self.path(name))
