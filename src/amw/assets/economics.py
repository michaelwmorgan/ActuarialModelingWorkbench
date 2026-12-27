"""
amw.assets.economics
====================
**Economic scenarios: yield curves, credit spreads, default and recovery rates by month.**

Inputs : a folder under `inputs/economic/<set>/` with `curves.csv`, `spreads.csv`, `defaults.csv` and a manifest; or a starting curve and
         how it moves.
Calc   : an `EconomicScenario` answers, for a month `t`:

           - `spot(t, tenor)`: the annual spot rate for a payment `tenor` months later, on the line between two terms of the curve
             and flat past its ends; the shortest term is also what cash earns;
           - `spread(t, rating)`, `monthly_default_rate(t, rating)` and `recovery_rate(rating)`.

         `shifted_scenarios` moves a starting curve evenly over some months (Step A12). `bma_sba_scenarios` makes the Bermuda
         Monetary Authority's set for a best estimate: the curve rolled forward on its own forward rates, and eight stresses.
         `AssetShock` changes any scenario's rates, spreads and defaults.
Outputs: `EconomicScenario`, and `EconomicScenarioSet` for several by name.

Upstream  : `inputs/economic/`; `amw.assumptions.treasury` (the spot curve of a month); `ratings`.
Downstream: every step of the asset projection; `amw.runner.market_rates`, which gives a liability the same scenario's rates.
Back-trace: `docs/methods.md`; `docs/formula-map.md` Steps A12 and S4.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from amw.core import MONTHS_PER_YEAR, annual_to_monthly_rate, inputs_root
from amw.core.limits import CHANGE, MONTHS, MULTIPLE, Number, check_limits, check_number

from .ratings import broad_rating, check_ratings, standard_rating

RateByRating = Dict[str, np.ndarray]


@dataclass(frozen=True)
class EconomicScenario:
    """One economic path on a monthly grid.

    Parameters
    ----------
    name
        Scenario identifier (partition key in results).
    tenor_months
        Sorted tenor grid, in months, that `spot_rates` is quoted on
        (e.g. 3, 12, 24, 60, 120, 240, 360, 600).
    spot_rates
        Annual effective spot rates, one row per projection month, one column
        per tenor: `spot_rates[t, k]` prices a cash flow `tenor_months[k]`
        months after projection month `t`. Beyond the last stored month the
        curve is held flat.
    spreads
        Additive annual credit spread by rating, one value per projection month
        (`{"A": array, ...}`). A notched rating it does not list (`BBB+`) takes its
        letter's; a rating it has nothing for is an error. Empty: no spreads at all.
    default_rates
        Annual default rate by rating, one value per projection month, found the same
        way. Empty: nothing defaults.
    recovery_rates
        Recovery on par at default, by rating, found the same way. Empty: nothing
        is recovered.
    label
        Human-readable description for reports.
    """

    name: str
    tenor_months: np.ndarray
    spot_rates: np.ndarray
    spreads: RateByRating = field(default_factory=dict)
    default_rates: RateByRating = field(default_factory=dict)
    recovery_rates: Dict[str, float] = field(default_factory=dict)
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenor_months", np.asarray(self.tenor_months, dtype=float))
        object.__setattr__(self, "spot_rates", np.atleast_2d(np.asarray(self.spot_rates, dtype=float)))
        if self.spot_rates.shape[1] != len(self.tenor_months):
            raise ValueError("spot_rates must have one column per tenor in tenor_months.")
        if np.any(np.diff(self.tenor_months) <= 0):
            raise ValueError("tenor_months must be strictly increasing.")
        object.__setattr__(self, "spreads", {r: np.asarray(v, dtype=float).ravel() for r, v in self.spreads.items()})
        object.__setattr__(
            self, "default_rates", {r: np.asarray(v, dtype=float).ravel() for r, v in self.default_rates.items()}
        )

    # ------------------------------------------------------------------
    @property
    def horizon_months(self) -> int:
        """Months of stored curve data (held flat beyond this)."""
        return int(self.spot_rates.shape[0])

    def _month_row(self, month: int) -> int:
        return int(min(max(month, 0), self.horizon_months - 1))

    def _path_at(self, path: np.ndarray, month: int) -> float:
        idx = int(min(max(month, 0), len(path) - 1))
        return float(path[idx])

    # ------------------------------------------------------------------
    def spot(self, month: int, tenors_months) -> np.ndarray:
        """Annual spot rate(s) at projection `month` for tenor(s) in months,
        linearly interpolated across the tenor grid (held flat outside it)."""
        row = self.spot_rates[self._month_row(month)]
        t = np.asarray(tenors_months, dtype=float)
        return np.interp(t, self.tenor_months, row)

    def short_rate(self, month: int) -> float:
        """The cash / short rate: the spot rate at the shortest stored tenor."""
        return float(self.spot_rates[self._month_row(month), 0])

    def _of_rating(self, values: Mapping[str, object], rating: str, what: str):
        """The value for `rating`: its own, or its letter's (`BBB` for `BBB+`). `None` when the
        scenario has no such values for any rating."""
        if not values:
            return None
        found = values.get(rating)
        if found is None:
            found = values.get(standard_rating(rating), values.get(broad_rating(rating)))
        if found is None:
            raise ValueError(f"Scenario {self.name!r} has no {what} for rating {rating!r}: it has {sorted(values)}. Add the "
                             "rating to the scenario, or give the asset one of those.")
        return found

    def spread(self, month: int, rating: str) -> float:
        """Additive annual credit spread for `rating` at projection `month`."""
        path = self._of_rating(self.spreads, rating, "credit spread")
        return 0.0 if path is None else self._path_at(path, month)

    def annual_default_rate(self, month: int, rating: str) -> float:
        """The annual default rate for `rating` at projection `month`."""
        path = self._of_rating(self.default_rates, rating, "default rate")
        return 0.0 if path is None else self._path_at(path, month)

    def monthly_default_rate(self, month: int, rating: str) -> float:
        """The month's default decrement: 1 - (1 - annual)^(1/12)."""
        return float(annual_to_monthly_rate(self.annual_default_rate(month, rating)))

    def recovery_rate(self, rating: str) -> float:
        """The share of par recovered when an asset of `rating` defaults."""
        rate = self._of_rating(self.recovery_rates, rating, "recovery rate")
        return 0.0 if rate is None else float(rate)

    # ------------------------------------------------------------------
    def shifted(self, months: int) -> "EconomicScenario":
        """The same scenario seen from projection month `months`: its month 0 is
        this scenario's month `months`. The engine uses it to project assets
        bought during the run exactly the way it projects the opening holdings."""
        k = int(max(months, 0))
        if k == 0:
            return self

        def tail(path: np.ndarray) -> np.ndarray:
            return path[min(k, len(path) - 1):]

        return replace(
            self,
            spot_rates=self.spot_rates[min(k, self.horizon_months - 1):],
            spreads={r: tail(v) for r, v in self.spreads.items()},
            default_rates={r: tail(v) for r, v in self.default_rates.items()},
        )


def flat_economic_scenario(
    rate: float = 0.04,
    spread: float = 0.0,
    annual_default_rate: float = 0.0,
    recovery_rate: float = 0.0,
    ratings=("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "AGENCY", "CM1", "CM2", "CM3", "CM4", "CM5"),
    name: str = "flat",
) -> EconomicScenario:
    """A deliberately simple scenario — one flat rate, one flat spread — the
    asset-side analogue of `ConstantRateProvider`: used by the tests and handy
    for hand-checks where you want rates you can multiply in your head."""
    tenors = np.array([3.0, 600.0])
    curve = np.full((1, 2), float(rate))
    one = np.array([1.0])
    return EconomicScenario(
        name=name,
        tenor_months=tenors,
        spot_rates=curve,
        spreads={r: one * float(spread) for r in ratings},
        default_rates={r: one * float(annual_default_rate) for r in ratings},
        recovery_rates={r: float(recovery_rate) for r in ratings},
        label="Flat hand-check scenario",
    )


def shifted_scenarios(
    credit: EconomicScenario,
    tenor_months: np.ndarray,
    spot_rates: np.ndarray,
    shifts: Mapping[str, float],
    over_months: int = 24,
    floor: float = 0.0025,
) -> Dict[str, EconomicScenario]:
    """Scenarios that start from one spot curve and move the whole of it, evenly over
    `over_months`, by each of `shifts` (`{"level": 0.0, "up 3%": 0.03}`), and then stay there.

    Spreads, default rates and recoveries are `credit`'s in every scenario. No rate goes below
    `floor`. To move today's curve itself, shock the scenarios with an `AssetShock`."""
    if over_months < 1:
        raise ValueError("`over_months` must be at least 1: every scenario starts from today's curve. To move today's curve itself, give a "
                         "what-if's market a `rate_shift` (an `AssetShock`).")
    if not shifts:
        raise ValueError("`shifts` needs at least one, such as {\"level\": 0.0}.")
    check_number("shifts", shifts, CHANGE)
    check_number("floor", floor, Number(-0.05, 0.10, "a rate as a fraction, such as 0.0025 for 0.25%"))
    # FORMULA-MAP: Step A12 — spot[t, tenor] = max(today's spot[tenor] + shift x min(t / months it takes, 1), floor).
    reached = np.minimum(np.arange(over_months + 1) / over_months, 1.0)[:, None]
    today = np.asarray(spot_rates, dtype=float).ravel()
    return {name: replace(credit, name=name, label=name, tenor_months=np.asarray(tenor_months, dtype=float),
                          spot_rates=np.maximum(today + shift * reached, floor))
            for name, shift in shifts.items()}


# ---------------------------------------------------------------------------
# Sensitivity shocks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AssetShock:
    """A named sensitivity applied on top of a base economic scenario.

    `rate_shift` moves the whole curve (and so the cash rate) additively;
    `spread_shift` widens/narrows rating spreads additively — one number for
    every rating, or a `{rating: shift}` mapping for a shock graded by credit
    quality (ratings it leaves out are unchanged);
    `default_multiplier` scales every rating default-rate path;
    `term_shift` moves the curve by term: `((tenor_months, shift), ...)`, the
    shift at each listed term, linear between them and held flat outside
    (a key-rate bump is one term at the bump and its neighbours at zero).
    Shifts are annual rates (e.g. `0.01` = +100bps). Rates are floored at -99%
    so discounting stays defined.
    """

    name: str
    rate_shift: float = 0.0
    spread_shift: Union[float, Mapping[str, float]] = 0.0
    default_multiplier: float = 1.0
    label: str = ""
    term_shift: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        check_limits(self, {"rate_shift": CHANGE, "spread_shift": CHANGE, "default_multiplier": MULTIPLE})
        check_number("term_shift", [term for term, _ in self.term_shift], MONTHS)
        check_number("term_shift", [shift for _, shift in self.term_shift], CHANGE)

    def apply(self, base: EconomicScenario) -> EconomicScenario:
        """Derive the shocked scenario, named `<base>+<shock>`."""
        if isinstance(self.spread_shift, Mapping):
            check_ratings("spread_shift", [rating for rating in self.spread_shift if rating not in base.spreads])
        tenors, spots = self._shift_curve(base)
        spreads = {r: v + self._spread_shift_for(r) for r, v in base.spreads.items()}
        defaults = {r: np.clip(v * self.default_multiplier, 0.0, 1.0) for r, v in base.default_rates.items()}
        return replace(
            base,
            name=f"{base.name}+{self.name}",
            tenor_months=tenors,
            spot_rates=spots,
            spreads=spreads,
            default_rates=defaults,
            label=self.label or self.name,
        )

    def _shift_curve(self, base: EconomicScenario) -> Tuple[np.ndarray, np.ndarray]:
        """The shifted spot curve. A term shift first adds its terms to the
        tenor grid (values interpolated, so the curve itself is unchanged),
        which makes the shifted curve exactly the base plus the shift at every
        term. Terms at or below the shortest stored tenor add no node: the
        curve is held flat there and the short rate stays the shortest tenor."""
        tenors, spots = base.tenor_months, base.spot_rates
        if self.term_shift:
            keys = np.array([float(k) for k, _ in self.term_shift])
            moves = np.array([float(v) for _, v in self.term_shift])
            order = np.argsort(keys)
            keys, moves = keys[order], moves[order]
            extra = keys[keys > tenors[0]]
            grid = np.union1d(tenors, extra)
            if len(grid) > len(tenors):
                spots = np.vstack([np.interp(grid, tenors, row) for row in spots])
                tenors = grid
            # FORMULA-MAP: Step A12 — term shift: spot[t, tenor] += interp(tenor; key terms, key shifts).
            spots = spots + np.interp(tenors, keys, moves)[None, :]
        return tenors, np.maximum(spots + self.rate_shift, -0.99)

    def _spread_shift_for(self, rating: str) -> float:
        if isinstance(self.spread_shift, Mapping):
            return float(self.spread_shift.get(rating, self.spread_shift.get(broad_rating(rating), 0.0)))
        return float(self.spread_shift)


# Credit-spread widening graded by rating: lower quality widens more, so the shock
# hits a portfolio differently from a parallel rate move (a flat +100bps on every
# spread prices the same as rates +100bps for these bonds).
GRADED_SPREAD_WIDENING: Dict[str, float] = {
    "AAA": 0.0050, "AA": 0.0075, "A": 0.0100, "BBB": 0.0150, "BB": 0.0300, "B": 0.0400, "CCC": 0.0600,
    "AGENCY": 0.0030,
    "CM1": 0.0060, "CM2": 0.0080, "CM3": 0.0110, "CM4": 0.0160, "CM5": 0.0250,
}


# ---------------------------------------------------------------------------
# BMA scenario-based approach (SBA)
# ---------------------------------------------------------------------------

#: The eight SBA interest-rate stresses (BMA Guidance Notes for Commercial
#: Insurers and Groups, para. 257). Each is `(name, label, shape)`: `shape` is
#: either `("parallel", path)` with the parallel shift reached in each of years
#: 1-10 (held at the year-10 value after), or `("twist", points)` with the shift
#: at the 1-, 10- and 30-year spot rates reached after ten years, graded in
#: evenly over years 1-10 and interpolated linearly across terms.
BMA_SBA_STRESSES = (
    ("decrease", "Rates fall 1.5% evenly over 10 years",
     ("parallel", tuple(-0.0015 * y for y in range(1, 11)))),
    ("increase", "Rates rise 1.5% evenly over 10 years",
     ("parallel", tuple(0.0015 * y for y in range(1, 11)))),
    ("down_up", "Rates fall 1.5% over 5 years, back by year 10",
     ("parallel", tuple(-0.003 * min(y, 10 - y) for y in range(1, 11)))),
    ("up_down", "Rates rise 1.5% over 5 years, back by year 10",
     ("parallel", tuple(0.003 * min(y, 10 - y) for y in range(1, 11)))),
    ("decrease_positive_twist", "Decrease with positive twist (1y -1.5%, 10y -1.0%, 30y -0.5%)",
     ("twist", (-0.015, -0.010, -0.005))),
    ("decrease_negative_twist", "Decrease with negative twist (1y -0.5%, 10y -1.0%, 30y -1.5%)",
     ("twist", (-0.005, -0.010, -0.015))),
    ("increase_positive_twist", "Increase with positive twist (1y +0.5%, 10y +1.0%, 30y +1.5%)",
     ("twist", (0.005, 0.010, 0.015))),
    ("increase_negative_twist", "Increase with negative twist (1y +1.5%, 10y +1.0%, 30y +0.5%)",
     ("twist", (0.015, 0.010, 0.005))),
)

_TWIST_TERMS_MONTHS = np.array([12.0, 120.0, 360.0])


def forward_curve_path(
    tenor_months: np.ndarray, spot_curve: np.ndarray, horizon_months: int
) -> np.ndarray:
    """Future spot curves implied by today's curve: the curve at month `t` for
    term `m` is the forward rate today's curve locks in from `t` to `t + m`,

        (1 + s_t(m))^(m/12) = (1 + s_0(t + m))^((t + m)/12) / (1 + s_0(t))^(t/12),

    with today's curve held flat beyond its longest term. Returns
    `(horizon_months x terms)` annual effective spot rates.
    """
    tenors = np.asarray(tenor_months, dtype=float)
    curve0 = np.asarray(spot_curve, dtype=float)

    def growth(months: np.ndarray) -> np.ndarray:
        rate = np.interp(months, tenors, curve0)
        return (1.0 + rate) ** (months / MONTHS_PER_YEAR)

    t = np.arange(horizon_months, dtype=float)[:, None]
    m = tenors[None, :]
    ratio = growth(t + m) / growth(np.broadcast_to(t, (horizon_months, 1)))
    return ratio ** (MONTHS_PER_YEAR / m) - 1.0


def _sba_shift(shape, tenor_months: np.ndarray, horizon_months: int) -> np.ndarray:
    """The shift each SBA stress adds to the base curve, `(months x terms)`.

    Month 0 is the valuation date and is never shifted. Projection year `y`
    (months 12(y-1)+1 to 12y) carries the year-`y` step; from year 10 on the
    shift stays at its year-10 value."""
    months = np.arange(horizon_months)
    year = np.clip(np.ceil(months / MONTHS_PER_YEAR).astype(int), 0, 10)
    kind, values = shape
    if kind == "parallel":
        by_year = np.concatenate([[0.0], np.asarray(values, dtype=float)])
        return np.repeat(by_year[year][:, None], len(tenor_months), axis=1)
    final = np.interp(np.asarray(tenor_months, dtype=float), _TWIST_TERMS_MONTHS, np.asarray(values, dtype=float))
    return (year / 10.0)[:, None] * final[None, :]


def bma_sba_scenarios(
    base: EconomicScenario,
    horizon_months: Optional[int] = None,
    prefix: str = "",
) -> Dict[str, EconomicScenario]:
    """The BMA scenario-based approach set, built from `base`'s month-0 curve.

    Nine scenarios: `base`, whose future curves are today's forward rates
    (BMA Guidance Notes para. 257A), and the eight prescribed stresses in
    `BMA_SBA_STRESSES` added on top of those forward curves. Credit spreads,
    default and recovery rates are carried over from `base` unchanged: the SBA
    stresses interest rates only. The guidance sets no floor, so none is
    applied here.

    Under the SBA, the best estimate liability is the largest amount of
    starting assets any of the nine scenarios needs to meet the liability cash
    flows; these scenarios are the input to that calculation.
    """
    horizon = int(horizon_months or max(base.horizon_months, 601))
    forward = forward_curve_path(base.tenor_months, base.spot_rates[0], horizon)
    out: Dict[str, EconomicScenario] = {}
    name = f"{prefix}base"
    out[name] = replace(base, name=name, spot_rates=forward,
                        label="BMA SBA base: today's curve rolled forward on its forward rates")
    for stress, label, shape in BMA_SBA_STRESSES:
        name = f"{prefix}{stress}"
        shifted = forward + _sba_shift(shape, base.tenor_months, horizon)
        out[name] = replace(base, name=name, spot_rates=np.maximum(shifted, -0.99), label=f"BMA SBA: {label}")
    return out


# ---------------------------------------------------------------------------
# Scenario sets on disk
# ---------------------------------------------------------------------------

def default_economic_root() -> Path:
    """Repository-relative root for economic scenario sets (`inputs/economic`)."""
    return inputs_root() / "economic"


class EconomicScenarioSet:
    """A named folder of economic scenarios under `inputs/economic/<set>/`.

    The folder holds a `manifest.json` plus three CSVs:

      - `curves.csv`   — scenario, month, tenor_months, rate. Months may be
        sparse (e.g. annual nodes); rates are interpolated to a monthly grid.
      - `spreads.csv`  — scenario, month, rating, spread (sparse months OK).
      - `defaults.csv` — scenario, rating, annual_default_rate, recovery_rate
        (constant over the projection; a `month` column is accepted and
        interpolated the same way if present).

    `inputs/economic/registry.json` (`{"default": "<set>"}`) names the set used
    when none is passed — the same convention as assumption sets.
    """

    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No economic scenario set at {self.root} (missing manifest.json).")
        self.manifest: Dict = json.loads(manifest_path.read_text())
        self._scenarios: Optional[Dict[str, EconomicScenario]] = None

    # ------------------------------------------------------------------
    @classmethod
    def resolve(cls, set_name: Optional[str] = None, root: Optional[Path] = None) -> "EconomicScenarioSet":
        """Open `inputs/economic/<set_name>`, falling back to the default set
        named in `inputs/economic/registry.json`."""
        base = Path(root) if root is not None else default_economic_root()
        if set_name is None:
            registry = base / "registry.json"
            if registry.exists():
                set_name = json.loads(registry.read_text()).get("default")
            if set_name is None:
                raise FileNotFoundError(
                    f"No economic scenario set named and no default in {registry}. "
                )
        return cls(base / set_name)

    # ------------------------------------------------------------------
    def scenario_names(self) -> List[str]:
        return list(self.manifest.get("scenarios", []))

    def scenarios(self) -> Dict[str, EconomicScenario]:
        """Load every scenario in the set (cached after the first call)."""
        if self._scenarios is None:
            self._scenarios = self._load_all()
        return self._scenarios

    def scenario(self, name: str) -> EconomicScenario:
        try:
            return self.scenarios()[name]
        except KeyError:
            raise KeyError(f"Scenario named {name!r} not in set {self.root.name}: {self.scenario_names()}")

    # ------------------------------------------------------------------
    @staticmethod
    def _monthly_path(months: np.ndarray, values: np.ndarray, horizon: int) -> np.ndarray:
        """Interpolate sparse (month, value) nodes onto months 0..horizon-1,
        held flat outside the stored range."""
        grid = np.arange(horizon, dtype=float)
        return np.interp(grid, np.asarray(months, dtype=float), np.asarray(values, dtype=float))

    def _load_all(self) -> Dict[str, EconomicScenario]:
        curves = pd.read_csv(self.root / "curves.csv")
        spreads = pd.read_csv(self.root / "spreads.csv")
        defaults = pd.read_csv(self.root / "defaults.csv")
        horizon = int(self.manifest.get("horizon_months") or (curves["month"].max() + 1))

        out: Dict[str, EconomicScenario] = {}
        for name in self.scenario_names():
            c = curves[curves["scenario"] == name]
            if c.empty:
                raise ValueError(f"curves.csv has no rows for scenario {name!r}.")
            tenors = np.sort(c["tenor_months"].unique().astype(float))
            spot = np.column_stack([
                self._monthly_path(
                    c.loc[c["tenor_months"] == k, "month"].to_numpy(),
                    c.loc[c["tenor_months"] == k, "rate"].to_numpy(),
                    horizon,
                )
                for k in tenors
            ])

            s = spreads[spreads["scenario"] == name]
            spread_paths = {
                str(r): self._monthly_path(
                    s.loc[s["rating"] == r, "month"].to_numpy(),
                    s.loc[s["rating"] == r, "spread"].to_numpy(),
                    horizon,
                )
                for r in s["rating"].unique()
            }

            d = defaults[defaults["scenario"] == name]
            if "month" in d.columns:
                default_paths = {
                    str(r): self._monthly_path(
                        d.loc[d["rating"] == r, "month"].to_numpy(),
                        d.loc[d["rating"] == r, "annual_default_rate"].to_numpy(),
                        horizon,
                    )
                    for r in d["rating"].unique()
                }
            else:
                default_paths = {
                    str(row.rating): np.full(horizon, float(row.annual_default_rate)) for row in d.itertuples()
                }
            recoveries = {str(row.rating): float(row.recovery_rate) for row in d.drop_duplicates("rating").itertuples()}

            out[name] = EconomicScenario(
                name=name,
                tenor_months=tenors,
                spot_rates=spot,
                spreads=spread_paths,
                default_rates=default_paths,
                recovery_rates=recoveries,
                label=str(self.manifest.get("labels", {}).get(name, name)),
            )
        return out


def load_economic_scenarios(set_name: Optional[str] = None, root: Optional[Path] = None) -> Dict[str, EconomicScenario]:
    """Convenience: open a scenario set and return a dict of name -> EconomicScenario."""
    return EconomicScenarioSet.resolve(set_name, root).scenarios()
