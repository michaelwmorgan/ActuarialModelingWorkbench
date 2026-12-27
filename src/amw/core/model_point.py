"""
amw.core.model_point
====================
**A model point: one policy, or a cell of `count` identical ones, and the file they are kept in.**

Inputs : a table with a row for each policy, from a `.csv`, `.parquet` or `.xlsx` file, or a folder under `inputs/model_points/`.
Calc   : `ModelPointSchema` is the one place where the columns, what their cells can be and their defaults are set.
         `coerce_model_points` checks that the needed columns are there and that every cell can be right, and fills the others, so
         that everything after it can rely on the layout. It also has the time grid every projection step uses: months in force,
         policy years and attained ages from the issue and valuation dates.
Outputs: a table of model points.

Every product shares the columns for age, sex, premium, benefit and status, and has some of its own
(`Product.policy_columns` in `amw.projection`).

Upstream  : a company's policy file.
Downstream: `amw.projection` (the policies projected), `amw.assumptions` (what rates are looked up by), `amw.runner.company`.
Back-trace: `docs/data-dictionary.md` (every column); `docs/formula-map.md` Step 0; `inputs/model_points/README.md`.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from .basis import ValuationMethod
from .limits import AGE, AMOUNT, MONTHS, RATE, SHARE, WHOLE_AGE, YEARS, YES_OR_NO, Number
from .paths import inputs_root
from .table_files import as_words, check_words, is_blank, read_dates, read_numbers, read_table, refuse_rows


class State(str, Enum):
    """The four states a life can be in. Products may use a subset."""

    ACTIVE = "active"      # healthy / premium-paying / exposed to incidence
    CLAIM = "claim"        # on claim / disabled (duration-indexed; semi-Markov)
    LAPSED = "lapsed"      # voluntarily terminated (absorbing)
    DEAD = "dead"          # absorbing


#: The `status` of a policy in force with no more premiums to pay (a reduced paid-up policy, say).
PAID_UP = "paid_up"


class ModelPointSchema:
    """The column layout of a model-point table: required columns, accepted id
    aliases, and the default filled in for each optional column when absent."""

    REQUIRED = ("model_point_id", "product", "issue_age")

    # Accepted synonyms for the unique id (a policy-master file often calls it
    # `policy_id`); `read_model_points` maps the first one present onto `model_point_id`.
    ID_ALIASES = ("model_point_id", "policy_id", "policy_number")

    # column -> default used by coerce() when the column is absent
    OPTIONAL_DEFAULTS: Dict[str, Any] = {
        "gender": "U",
        "count": 1.0,
        "issue_date": pd.NaT,
        "valuation_date": pd.NaT,
        "duration_months": 0,
        "annual_premium": 0.0,
        "premium_mode": 12,
        "premium_paying_years": np.nan,
        "benefit_monthly": 0.0,
        "benefit_lump_sum": 0.0,
        "benefit_period_months": np.nan,        # NaN => lifetime / unlimited
        "elimination_period_months": 0,
        "inflation_rider": 0.0,
        "elimination_once_per_lifetime": 0,     # 1 => elimination period served once per lifetime
        "benefit_restoration_months": np.nan,   # NaN => the benefit pool is never restored
        "underwriting_class": "standard",
        "status": State.ACTIVE.value,
        "claim_duration_months": 0,
        "maturity_age": np.nan,                 # NaN => one year past the mortality table's last age
    }

    ALL_COLUMNS = tuple(REQUIRED) + tuple(OPTIONAL_DEFAULTS)

    #: What the numbers of a column can be, for every product's columns. A blank always passes.
    NUMBERS: Dict[str, Number] = {
        "issue_age": WHOLE_AGE, "duration_months": MONTHS, "claim_duration_months": MONTHS,
        "maturity_age": Number(0.0, 999.0, "an age in whole years", whole=True),
        **dict.fromkeys(("count", "annual_premium", "single_premium", "contract_premium", "benefit_monthly", "benefit_lump_sum", "face_amount",
                         "account_value", "nonforfeiture_amount"), AMOUNT),
        **dict.fromkeys(("inflation_rider", "credited_rate", "minimum_credited_rate", "market_rate_at_issue", "valuation_interest_rate",
                         "nonforfeiture_rate", "benefit_increase_rate"), RATE),
        **dict.fromkeys(("mass_lapse_floor", "survivor_percentage", "married", "preretirement_survivor_percentage", "lump_sum_share",
                         "early_retirement_reduction"), SHARE),
        **dict.fromkeys(("premium_paying_years", "guarantee_period_years", "certain_period_years"), YEARS),
        **dict.fromkeys(("normal_retirement_age", "unreduced_retirement_age", "earliest_retirement_age", "expected_retirement_age"), AGE),
        **dict.fromkeys(("elimination_once_per_lifetime", "has_mva", "tax_qualified"), YES_OR_NO),
        "premium_mode": Number(1.0, 12.0, "1, 2, 4 or 12 payments a year"),
        "elimination_period_months": Number(0.0, 36.0, "a whole number of months, such as 3 for 90 days", whole=True),
        "benefit_period_months": Number(0.0, float("inf"), "a whole number of months, or blank for life", whole=True),
        "benefit_restoration_months": MONTHS,
    }
    DATES = ("issue_date", "valuation_date", "premium_date", "date_of_birth", "joint_date_of_birth", "benefit_start_date")
    WORDS = {"status": (*(state.value for state in State), PAID_UP), "valuation_method": tuple(method.value for method in ValuationMethod)}


@dataclass
class ValuationRun:
    """A model-point snapshot for one valuation date, stored under
    `inputs/model_points/<valuation_date>/`.

    The run folder carries a manifest plus the model-point table.
    """

    root: Path
    valuation_date: Optional[str]
    model_points: pd.DataFrame
    manifest: Dict[str, Any] = field(default_factory=dict)

    @property
    def assumption_set(self) -> Optional[str]:
        return (
            self.manifest.get("assumption_set")
            or self.manifest.get("assumption_set_default")
            or self.manifest.get("default_assumption_set")
        )


#: The usual spellings of the text labels rate tables are looked up by, in lower case.
LABEL_SPELLINGS = {
    "gender": {"f": "Female", "female": "Female", "m": "Male", "male": "Male"},
    "joint_gender": {"f": "Female", "female": "Female", "m": "Male", "male": "Male"},
    "smoker_status": {"ns": "nonsmoker", "nonsmoker": "nonsmoker", "non-smoker": "nonsmoker", "non smoker": "nonsmoker",
                      "s": "smoker", "smoker": "smoker", "composite": "composite"},
}


def _standard_labels(values: pd.Series, spellings: Dict[str, str]) -> pd.Series:
    """`F` and `female` as `Female`, and so on; any other label is left for the rate table
    to refuse."""
    known = values.astype("string").str.strip().str.lower().map(spellings)
    return known.where(known.notna(), values).astype(object)


def coerce_model_points(df: pd.DataFrame) -> pd.DataFrame:
    """Check a table of policies and fill the optional columns with their defaults.

    Returns a new frame containing at least all schema columns, with numbers as numbers, dates as
    dates, the usual spellings of gender and smoking status as the rate tables have them
    (`LABEL_SPELLINGS`), and `paid_up` policies as active ones with no premium years left. Refuses
    a cell that cannot be right (`amw.core.table_files`). Extra columns are preserved (they may
    carry product-specific attributes or segment keys).
    """
    missing = [c for c in ModelPointSchema.REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Model-point table missing required columns: {missing}")

    refuse_rows(df, "model_point_id", is_blank(df["model_point_id"]).to_numpy(), "given for every policy", "model_point_id")
    out = read_numbers(df, ModelPointSchema.NUMBERS, "model_point_id")
    out = read_dates(out, ModelPointSchema.DATES, "model_point_id")
    check_words(out, ModelPointSchema.WORDS, "model_point_id")
    for col, default in ModelPointSchema.OPTIONAL_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    for col, spellings in LABEL_SPELLINGS.items():
        if col in out.columns:
            out[col] = _standard_labels(out[col], spellings)
    if out["model_point_id"].duplicated().any():
        raise ValueError("model_point_id must be unique across the model-point table.")
    return _paid_up_as_active(out)


def _paid_up_as_active(model_points: pd.DataFrame) -> pd.DataFrame:
    """Policies with `status` `paid_up` as active ones whose premium-paying years are over: they stay
    in force, pay nothing more, and their net premium reserve counts no premium to come."""
    paid = as_words(model_points["status"]) == PAID_UP
    if not paid.any():
        return model_points
    # FORMULA-MAP: Step 5b — paid up: premium-paying years = the whole years since issue, or fewer where the policy says so.
    years = np.fmin(model_points["premium_paying_years"], months_in_force(model_points) // 12)
    return model_points.assign(premium_paying_years=model_points["premium_paying_years"].mask(paid, years),
                               status=model_points["status"].mask(paid, State.ACTIVE.value))


def policies_in_force(model_points: pd.DataFrame) -> pd.DataFrame:
    """Leave out model points whose `status` is `lapsed` or `dead`, with a warning: such a policy
    has no future premiums or benefits to project."""
    if "status" not in model_points.columns:
        return model_points
    status = as_words(model_points["status"])
    ended = status.isin([State.LAPSED.value, State.DEAD.value])
    if not ended.any():
        return model_points
    if ended.all():
        raise ValueError("Every model point is lapsed or dead: there is nothing to project.")
    counts = ", ".join(f"{n:,} {name}" for name, n in status[ended].value_counts().items())
    warnings.warn(f"Left out {int(ended.sum()):,} model points that are no longer in force ({counts}).", stacklevel=3)
    return model_points.loc[~ended].reset_index(drop=True)


def whole_months_between(start: pd.Series, end: pd.Series) -> np.ndarray:
    """Whole months from each `start` date to its `end` date (negative when `end`
    comes first: the 1st of January seen from the 31st is one month back).

    The calendar months between them, less one when `end` falls before the start
    day in its month. A month shorter than the start day counts as complete on its
    last day: January 31 to June 30 is 5 months."""
    start, end = pd.to_datetime(pd.Series(start)).dt, pd.to_datetime(pd.Series(end)).dt
    # FORMULA-MAP: Step 0 — months in force = 12 (Yv - Yi) + (Mv - Mi), less 1 if min(Di, days in Mv) > Dv.
    between = 12 * (end.year.to_numpy() - start.year.to_numpy()) + end.month.to_numpy() - start.month.to_numpy()
    due_day = np.minimum(start.day.to_numpy(), end.days_in_month.to_numpy())
    return (between - (due_day > end.day.to_numpy())).astype(int)


def months_in_force(model_points: pd.DataFrame) -> np.ndarray:
    """Whole months each policy has been in force at the valuation date (month 0).

    From `issue_date` and `valuation_date` when a policy has both
    (`whole_months_between`): a month shorter than the issue day counts as complete
    on its last day, so at a month-end valuation the issue day makes no difference.
    A policy dated after the valuation date starts at 0. Without both dates, the
    policy's `duration_months`.

    The projection reads the day of the month only here, at month 0 (a payout
    annuity's birthdays and first payment are counted once in the same way). Every
    projection month after it is one whole month later, so each policy year has
    exactly 12 months and an anniversary falls on every twelfth.
    """
    n = len(model_points)
    if "duration_months" in model_points.columns:
        months = pd.to_numeric(model_points["duration_months"], errors="coerce").fillna(0.0).to_numpy().astype(int)
    else:
        months = np.zeros(n, dtype=int)
    if not {"issue_date", "valuation_date"}.issubset(model_points.columns):
        return months
    issue = pd.to_datetime(model_points["issue_date"], errors="coerce")
    valuation = pd.to_datetime(model_points["valuation_date"], errors="coerce")
    dated = (issue.notna() & valuation.notna()).to_numpy()
    if dated.any():
        months[dated] = np.maximum(whole_months_between(issue[dated], valuation[dated]), 0)
    return months


def duration_grid(model_points: pd.DataFrame, n_months: int) -> Dict[str, np.ndarray]:
    """Where each policy stands in its own lifetime in every projection month: Step 0.

    Month 0 is the valuation date, where each policy has been in force `months_in_force`;
    month `t` is `t` whole months later. Policy year and attained age advance every 12
    months from issue. Each value is a (policies x months) array, but for `issue_age`,
    which is one column. Rate tables are looked up by these names (`attained_age`,
    `policy_year`); the engine builds one grid per batch of policies and uses it for every
    assumption and cash flow.
    """
    refuse_rows(model_points, "issue_age", is_blank(model_points["issue_age"]).to_numpy(), WHOLE_AGE.words, "model_point_id")
    months = months_in_force(model_points)[:, None] + np.arange(int(n_months))[None, :]
    completed = months // 12
    issue_age = model_points["issue_age"].to_numpy()[:, None]
    return {
        "issue_age": issue_age,
        "attained_age": issue_age + completed,
        "policy_year": completed + 1,
        "completed_policy_years": completed,
        "months_since_anniversary": months % 12,
        "policy_duration_months": months,
    }


def valuation_months(model_points: pd.DataFrame, needed_for: str) -> np.ndarray:
    """Each policy's calendar month of valuation, as `12 x year + month - 1`. `needed_for`
    says in the error what a policy with no `valuation_date` cannot be worked out for."""
    valuation = (pd.to_datetime(model_points["valuation_date"], errors="coerce")
                 if "valuation_date" in model_points.columns else pd.Series(pd.NaT, index=model_points.index))
    if valuation.isna().any():
        raise ValueError(f"Every model point needs a `valuation_date` for {needed_for}.")
    return valuation.dt.year.to_numpy() * 12 + valuation.dt.month.to_numpy() - 1


def calendar_year_grid(model_points: pd.DataFrame, n_months: int) -> np.ndarray:
    """The calendar year of every projection month, `(policies x months)`, which
    generational mortality tables are looked up by."""
    start = valuation_months(model_points, "a generational mortality table, which is by calendar year")
    return (start[:, None] + np.arange(int(n_months))[None, :]) // 12


def issue_months(model_points: pd.DataFrame) -> Optional[np.ndarray]:
    """Each policy's calendar month of issue, as `12 x year + month - 1`: from its
    `issue_date`, or, for a policy without one, its `valuation_date` less its
    `duration_months`. `None` when some policy has neither date."""
    def month_of(column: str) -> np.ndarray:
        if column not in model_points.columns:
            return np.full(len(model_points), np.nan)
        dates = pd.to_datetime(model_points[column], errors="coerce").dt
        return 12.0 * dates.year.to_numpy(dtype=float) + dates.month.to_numpy(dtype=float) - 1.0

    duration = (pd.to_numeric(model_points["duration_months"], errors="coerce").fillna(0).to_numpy()
                if "duration_months" in model_points.columns else np.zeros(len(model_points)))
    issued = month_of("issue_date")
    # FORMULA-MAP: Step 1d — month of issue = the issue date's, else the valuation date's less the months in force.
    months = np.where(np.isnan(issued), month_of("valuation_date") - duration.astype(int), issued)
    return None if np.isnan(months).any() else months.astype(int)


def issue_years(model_points: pd.DataFrame) -> Optional[np.ndarray]:
    """Each policy's calendar year of issue (`issue_months`), or `None` when it is
    not known for every policy.

    The valuation standard of a life policy or annuity (its statutory mortality
    table, valuation and nonforfeiture interest rates, and whether VM-20 or VM-22
    applies) is set by its year of issue."""
    months = issue_months(model_points)
    return None if months is None else months // 12


def policy_year_grid(model_points: pd.DataFrame, n_years: int) -> Dict[str, np.ndarray]:
    """Annual timing from issue, for valuations that step a year at a time.

    Policy years `1..n_years` for every policy, from its issue date whatever its
    duration at the valuation date: `issue_age` (one column), `policy_year`,
    `completed_policy_years` and `attained_age` (`issue_age + completed years`).
    When the issue year is known (from `issue_date`, or `valuation_date` less
    `duration_months`), `calendar_year` is the year each policy year starts in,
    for generational mortality tables, and `issue_year` the year of issue, for
    tables chosen by it.
    """
    issue_age = model_points["issue_age"].to_numpy()
    completed = np.broadcast_to(np.arange(int(n_years)), (len(model_points), int(n_years)))
    grid = {
        "issue_age": issue_age[:, None],
        "attained_age": issue_age[:, None] + completed,
        "policy_year": completed + 1,
        "completed_policy_years": completed,
    }
    issue_year = issue_years(model_points)
    if issue_year is not None:
        grid["calendar_year"] = issue_year[:, None] + completed
        grid["issue_year"] = issue_year[:, None]
    return grid


def _normalize_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Map the first present id-alias (`policy_id`/`policy_number`) onto `model_point_id`."""
    if "model_point_id" in df.columns:
        return df
    for alias in ModelPointSchema.ID_ALIASES:
        if alias in df.columns:
            return df.rename(columns={alias: "model_point_id"})
    return df


def default_model_points_root() -> Path:
    """`<repo>/inputs/model_points`: the central model-point input root."""
    return inputs_root() / "model_points"


def _resolve_valuation_run_dir(value: Union[str, Path], root: Optional[Union[str, Path]] = None) -> Path:
    path = Path(value)
    if path.exists() and path.is_dir():
        return path
    base = Path(root) if root is not None else default_model_points_root()
    return base / str(value)


def _manifest_file(manifest: Dict[str, Any]) -> str:
    return (
        manifest.get("model_points_file")
        or manifest.get("model_point_file")
        or manifest.get("model_points")
        or "model_points.parquet"
    )


def read_valuation_run(
    value: Union[str, Path],
    root: Optional[Union[str, Path]] = None,
    coerce: bool = True,
) -> ValuationRun:
    """Read a centralized valuation-run folder.

    Expected layout::

        inputs/model_points/<valuation_date>/
          manifest.json
          model_points.parquet  # or model_points.csv

    A relative name is looked for below `inputs/model_points/`, unless `root` is given. The manifest may declare
    `model_points_file` and `assumption_set`. Its
    `valuation_date`, or the date the folder is named by, is added to the
    model-point table when the table does not already carry a `valuation_date`
    column, and fills blank valuation dates when the column is present.
    """
    directory = _resolve_valuation_run_dir(value, root)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No valuation-run manifest at {manifest_path}.")
    with open(manifest_path) as fh:
        manifest = json.load(fh)

    valuation_date = manifest.get("valuation_date") or (directory.name if re.fullmatch(r"\d{4}-\d{2}-\d{2}", directory.name) else None)
    mp_path = directory / _manifest_file(manifest)
    model_points = read_model_points(mp_path, coerce=False)
    if valuation_date:
        given = model_points["valuation_date"] if "valuation_date" in model_points else pd.Series(None, index=model_points.index, dtype=object)
        model_points["valuation_date"] = given.astype(object).where(~is_blank(given), valuation_date)
    if coerce:
        model_points = coerce_model_points(model_points)

    return ValuationRun(
        root=directory,
        valuation_date=str(valuation_date) if valuation_date is not None else None,
        model_points=model_points,
        manifest=manifest,
    )


def write_valuation_run(
    value: Union[str, Path],
    model_points: pd.DataFrame,
    root: Optional[Union[str, Path]] = None,
    manifest: Optional[Dict[str, Any]] = None,
    model_points_file: str = "model_points.parquet",
) -> Path:
    """Write a centralized valuation-run folder and return its directory.

    A relative name goes below `inputs/model_points/`, unless `root` is given.
    """
    directory = _resolve_valuation_run_dir(value, root)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_out = dict(manifest or {})
    manifest_out.setdefault("valuation_date", directory.name)
    manifest_out.setdefault("model_points_file", model_points_file)

    mp = model_points.copy()
    if "valuation_date" not in mp.columns and manifest_out.get("valuation_date"):
        mp["valuation_date"] = manifest_out["valuation_date"]
    write_model_points(mp, directory / model_points_file)
    with open(directory / "manifest.json", "w") as fh:
        json.dump(manifest_out, fh, indent=2)
    return directory


def read_model_points(path: Union[str, Path], coerce: bool = True) -> pd.DataFrame:
    """Read a model-point / seriatim file into a validated frame.

    `path` may be a `.csv`, `.parquet` or `.xlsx` file, or a valuation-run directory
    containing a manifest + model-point file. A `policy_id`/`policy_number` column is
    accepted as the unique id. With `coerce` (default), cells are checked and optional
    columns are filled with schema defaults.
    """
    if Path(path).is_dir():
        return read_valuation_run(path, coerce=coerce).model_points
    df = _normalize_id_column(read_table(path))
    return coerce_model_points(df) if coerce else df


def write_model_points(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Write a model-point table to `.csv` or `.parquet` (by suffix). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported model-point file type {suffix!r}; use .csv or .parquet.")
    return path
