"""
amw.runner.distributable
========================
**Steps D1-D7 — distributable earnings: what a block can pay its owner each year and still hold
the capital it needs, and what that is worth.**

Inputs : a finished ALM run (`AlmResult`, Steps S1-S3 and T1-T8), with US risk-based capital in it
         (Steps R1-R7) or with what the Bermuda requirement needs (Steps B1-B8); the choices
         (`DividendRules`).
Calc   : Step D1: a dividend leaves the block's assets on December 31, just before the year-end
         balance sheet is struck (`amw.runner.alm`). A negative one is money the owner adds.
         Step D2: what can be paid is the capital above the target. On the Bermuda basis the
         statutory surplus of the company may not go below a floor either, so the smaller amount counts.
         Step D3: paying a dividend lowers what the assets earn, the capital charged on them and
         every later dividend. So the run is repeated, with the dividends corrected each time,
         until capital after the dividend is the target at every year-end.
         How much deferred tax counts in statutory surplus falls at once below some RBC ratios
         (Step T7). Where the target is within such a jump, the most is paid that does not fall
         below it, and capital stays above the target.
         Step D4: the account of each year. What the owner has in the block is its statutory
         surplus, on either basis:

             distributable earnings = net income + other changes in surplus
                                      - increase in the surplus held

         Step D5: present values at each discount rate, the cost of holding capital and the
         return on it.
         Step D6: the dividend an insurer may pay without asking its regulator first.
         Step D7: several blocks in one company. The company's requirement is less than the
         blocks' added up; each block holds its share of the company's capital, so that all of
         them have the company's ratio. How much deferred tax and negative IMR counts in statutory
         surplus is the company's too, on either basis.
Outputs: `DistributableResult`: one row per scenario and year-end, and the values.

**The first date.** The capital a block opens with is seldom the target. The difference is paid out
or put in at the valuation date and is shown on its own (`day_one`). How much deferred tax counts
as surplus depends on surplus itself, so it moves with that payment (`day_one_deferred_tax`).

**The last date.** The surplus the block still holds at the last December 31 of the run is released
then, as if the rest of the block were handed over at its statutory reserve. Run it long enough
for little to be left.

**What is left out**: new business and what it cost to acquire the block, debt, dividends in the
course of a year, and any limit the law sets on dividends (Step D6 only reports it).

Upstream  : `alm` (the run, repeated with dividends), `rbc` and `bscr` (capital), `income_tax` (how much deferred tax counts).
Downstream: `company` (`pay_dividends`), `company_tables`, `amw.audit.dividends`.
Back-trace: `docs/formula-map.md` Steps D1-D7.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetBalance, default_strategy
from amw.core import MONTHS_PER_YEAR, ReserveItem, Workers, resolve_workers
from amw.core.limits import AT_LEAST_ONE, Number, check_limits
from amw.runner.alm import AlmResult, liability_totals, project_alm, year_totals
from amw.runner.bscr import BscrResult, BscrRules, combine_bscr, repeat_bscr
from amw.runner.bscr_liability import LiabilityBlock
from amw.runner.income_tax import DEFERRED_TAX
from amw.runner.rbc import RbcResult, RbcRules, combine_rbc, year_end_months
from amw.runner.sba import SbaBelResult

BASES = ("us", "bermuda")
#: The dividend an insurer may pay without its regulator's approval, as a share of the statutory
#: surplus at the last year-end: Delaware and many other states (or the year's net gain from
#: operations when that is more), and Bermuda (Insurance Act 1978, Section 31B).
ORDINARY_SHARE = {"us": 0.10, "bermuda": 0.25}
#: What the requirement is charged on, before the risks offset each other, by basis: the columns of
#: `RbcResult.frame` and `BscrResult.frame` added up in `capital_table`.
CHARGES = {
    "us": {"asset_charge": ("asset_risk",), "insurance_charge": ("insurance_risk",), "interest_charge": ("interest_rate_risk",),
           "other_charge": ("business_risk", "operational_risk")},
    "bermuda": {"asset_charge": ("fixed_income", "concentration"), "insurance_charge": ("insurance_risk",), "interest_charge": ("interest",),
                "other_charge": ("operational_risk",)},
}
#: A reserve above this share of the opening one at the last date is worth a warning.
RESERVE_LEFT = 0.10


class ReserveLeft(UserWarning):
    """The run ends with much of the opening reserve still held."""


@dataclass(frozen=True)
class DividendRules:
    """The choices in distributable earnings.

    Parameters
    ----------
    basis
        The capital a dividend is measured against. `"us"`: statutory surplus over the target
        multiple of the authorized control level, which is `RbcRules.target_ratio` (8 is 400%
        of company action level). `"bermuda"`: capital on the economic balance sheet over
        `bermuda_target` times the enhanced capital requirement.
    bermuda_target
        The multiple of the enhanced capital requirement held. `None`: the Bermuda Monetary
        Authority's target capital level, 120%.
    statutory_floor
        Bermuda only: the statutory surplus, in dollars, a dividend may not take the block by
        itself, or the company in all, below. The economic balance sheet counts future profit as
        capital, so without a floor more than the surplus could be paid out. `None`: no floor.
    owner_adds_capital
        True: in a year short of capital the owner puts in the difference, which is a negative
        amount. False: nothing is paid until capital is back at the target.
    discount_rates
        The rates the values are worked out at.
    tolerance
        How close to the target the capital of every block, and of the company in all, must come
        at every date, as a share of the opening statutory reserve.
    max_passes
        The most times the run is repeated.
    """

    basis: str = "us"
    bermuda_target: Optional[float] = None
    statutory_floor: Optional[float] = 0.0
    owner_adds_capital: bool = True
    discount_rates: Tuple[float, ...] = (0.08, 0.10, 0.12)
    tolerance: float = 1e-5
    max_passes: int = 15

    def __post_init__(self) -> None:
        if self.basis not in BASES:
            raise ValueError(f"`basis` must be one of {BASES}, and it is {self.basis!r}.")
        if not self.discount_rates:
            raise ValueError("`discount_rates` needs at least one rate.")
        check_limits(self, {"discount_rates": Number(-0.5, 0.5, "a rate as a fraction, such as 0.1 for 10%"),
                            "bermuda_target": Number(0.0, 10.0, "a multiple of the enhanced capital requirement, such as 1.2 for 120%"),
                            "tolerance": Number(1e-12, 0.01, "a share of the reserve above 0, such as 0.00001"),
                            "max_passes": AT_LEAST_ONE})


@dataclass
class DistributableResult:
    """What a block, or a company of several, can pay its owner.

    `frame` has one row per scenario and year-end, in dollars.

      - `surplus_before`, `distributable_earnings`, `surplus_held`: statutory surplus before the
        dividend, the dividend (negative: added by the owner), and what is left. At the first
        date `surplus_before` is the opening surplus of the run without dividends.
      - `capital`, `required_capital`: after the dividend, on the basis chosen: the surplus held
        against the US target, or capital on the Bermuda economic balance sheet against its target.
      - `net_income`, `other_surplus_changes`: the two parts of the year's change in surplus
        before the dividend. The second is the deferred tax that counts and the negative IMR that
        does not; at the first date, what the payment itself does to them.
      - `income_on_surplus`, `profit_on_business`: the same change split into what the surplus
        held at the start of the year earned after tax and what the business made.
      - `released_at_end`: at the last date, the surplus handed back.
      - `total_reserve`: the statutory reserve.
      - `net_gain`, `ordinary_dividend_limit`, `over_ordinary_limit`: Step D6. The limit is
        blank where it depends on a year before the valuation date.

    `values` has one row per scenario and discount rate (Step D5). `alm` is the run with the
    dividends paid (none for a company) and `capital` its capital requirement. `blocks` has a
    company's blocks, each with its share of the company's requirement; what they pay adds
    up to `frame`, and `statutory` is the company's US risk-based capital, which says how much deferred
    tax and negative IMR counts in its statutory surplus, on either basis. `passes` says how
    often each scenario was repeated.
    """

    frame: pd.DataFrame
    values: pd.DataFrame
    rules: DividendRules
    capital: Union[RbcResult, BscrResult]
    alm: Optional[AlmResult] = None
    blocks: Dict[str, "DistributableResult"] = field(default_factory=dict)
    statutory: Optional[RbcResult] = None
    passes: Dict[str, int] = field(default_factory=dict)
    inputs: Dict[str, Any] = field(default_factory=dict)

    def scenario(self, name: str) -> pd.DataFrame:
        """The year-ends of one scenario."""
        return self.frame[self.frame["scenario"] == name].reset_index(drop=True)

    @property
    def reserve_left(self) -> float:
        """The share of the opening reserve still held at the last date, in the scenario with the most.
        Surplus is released there, and later profit is left out."""
        ends = self.frame.groupby("scenario", sort=False)["total_reserve"].agg(["first", "last", "size"])
        return float((ends["last"] / ends["first"].where(ends["first"] > 0)).max())


# ---------------------------------------------------------------------------
# Running a block again with dividends (Steps D1 and D3)
# ---------------------------------------------------------------------------

@dataclass
class _Block:
    """One block of business: its first run, and what it takes to run it again."""

    alm: AlmResult
    liability: Dict[str, pd.DataFrame]                      # by scenario
    unpaid: AlmResult                                       # the run without dividends
    best_estimate: Optional[SbaBelResult] = None
    block: Optional[LiabilityBlock] = None
    bscr: Optional[BscrRules] = None
    relief: Dict[str, float] = field(default_factory=dict)                 # by scenario: how much its requirement falls for a dollar paid
    kept: Dict[str, Dict[str, Any]] = field(default_factory=dict)          # by scenario: what the dividends do not change

    def __post_init__(self) -> None:
        self.strategy = self.alm.inputs["strategy"] or default_strategy()
        self.purchases: Dict = {}

    @classmethod
    def from_run(cls, alm: AlmResult, **bermuda: Any) -> "_Block":
        given = alm.inputs["run"]["liability"]
        if isinstance(given, Mapping):
            return cls(alm, {name: liability_totals(given[name]) for name in alm.assets}, alm, **bermuda)
        whole = liability_totals(given)
        return cls(alm, {name: whole for name in alm.assets}, alm, **bermuda)

    @property
    def valuation_date(self) -> Any:
        return self.alm.inputs["run"]["valuation_date"]

    def first_run(self, scenario: str, months: np.ndarray) -> Tuple[AlmResult, np.ndarray]:
        """The run the passes start from, for one scenario, and the dividends in it at `months`."""
        def only(table: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
            return None if table is None else table[table["scenario"] == scenario].reset_index(drop=True)
        alm, inputs = self.alm, self.alm.inputs
        paid = inputs["dividends"].get(scenario, np.zeros(int(alm.meta["horizon_months"]) + 1))
        own = {**{part: {scenario: inputs[part][scenario]} for part in ("scenarios", "tax_feeds") if scenario in inputs[part]},
               "dividends": {scenario: paid}}
        return replace(alm, frame=only(alm.frame), assets={scenario: alm.assets[scenario]}, tax_returns=only(alm.tax_returns),
                       inputs={**inputs, **own},
                       rbc=None if alm.rbc is None else self.requirement(scenario, alm, "us")), paid[months]

    def repeat(self, scenario: str, months: np.ndarray, paid: np.ndarray) -> AlmResult:
        """The run of one scenario again, with `paid` leaving the assets at `months`."""
        dividends = np.zeros(int(self.alm.meta["horizon_months"]) + 1)
        dividends[months] = paid
        inputs = self.alm.inputs
        return project_alm(**{**inputs["run"], "liability": self.liability[scenario], "strategy": self.strategy},
                           assets=self.alm.asset_inventory, scenarios={scenario: inputs["scenarios"][scenario]},
                           asset_engine=inputs["asset_engine"], dividends={scenario: dividends}, purchase_cache=self.purchases)

    def requirement(self, scenario: str, run: AlmResult, basis: str, pool: Optional[Workers] = None) -> Union[RbcResult, BscrResult]:
        """The capital requirement of one scenario of a run."""
        if basis == "us":
            whole = run.rbc
            keep = {part: getattr(whole, part) for part in ("frame", "exposures", "by_issuer")}
            return replace(whole, **{k: v[v["scenario"] == scenario].reset_index(drop=True) for k, v in keep.items()})
        return repeat_bscr(run, self.best_estimate, self.block, self.valuation_date, self.bscr, scenario, self.kept.setdefault(scenario, {}), pool)


# ---------------------------------------------------------------------------
# What can be paid (Steps D2, D3 and D7)
# ---------------------------------------------------------------------------

@dataclass
class _State:
    """One scenario after a pass: every block's run and requirement, and the company's. The arrays have a row for each block and a
    column for each date: what a block would have to hold by itself (`alone`), its `capital` after the dividends paid so far, what it
    has to hold in the company at the target (`required`) and its statutory `surplus`, which is its capital in the US. `room` has
    what can still be paid under each limit: the target and, for Bermuda, the floor under statutory surplus, of which only the
    company's total counts. All but the first add up to the company. `statutory` is the company's risk-based capital, whose
    limits the surplus is after (`None`: the runs have none)."""

    runs: List[AlmResult]
    each: List[Union[RbcResult, BscrResult]]
    company: Union[RbcResult, BscrResult]
    statutory: Optional[RbcResult]
    alone: np.ndarray
    capital: np.ndarray
    required: np.ndarray
    surplus: np.ndarray
    room: List[np.ndarray]

    @property
    def measures(self) -> np.ndarray:
        """What a dividend moves, `(measures, blocks, dates)`: the room under each limit, and last what each block would have to hold by
        itself, which sets its share."""
        return np.array([*self.room, self.alone])


def _shares(alone: np.ndarray) -> np.ndarray:
    """Each block's share of the company's requirement, `(blocks, ...)`."""
    total = alone.sum(axis=0)
    # FORMULA-MAP: Step D7 — a block's share of the company's requirement = its own requirement / the blocks' added up.
    return np.divide(alone, total, out=np.full(alone.shape, 1.0 / len(alone)), where=total > 0)


def _counted_capital(each: Sequence[RbcResult], company: RbcResult) -> np.ndarray:
    """Step D7: each block's part of the company's statutory surplus, `(blocks, dates)`. The limits on deferred tax and on a negative IMR
    apply to the company. What does not count of them falls on the blocks that have them, in proportion."""
    def of_blocks(column: str) -> np.ndarray:
        return np.array([result.exposures[column].to_numpy(dtype=float) for result in each])

    def falls_on(held: np.ndarray, not_counted: np.ndarray) -> np.ndarray:
        total = held.sum(axis=0)
        return np.divide(held, total, out=np.zeros_like(held), where=total > 0) * not_counted
    deferred, imr, whole = of_blocks(DEFERRED_TAX), of_blocks(AssetBalance.IMR.value), company.frame
    # FORMULA-MAP: Step D7 — a block's capital in the company = surplus before limits + deferred tax - its part of the deferred tax and the negative
    # IMR that do not count.
    return (of_blocks("surplus_before_limits") + deferred - falls_on(np.maximum(deferred, 0.0),
                                                                     deferred.sum(axis=0) - whole["admitted_deferred_tax"].to_numpy())
            - falls_on(np.maximum(-imr, 0.0), whole["nonadmitted_imr"].to_numpy()))


def _together(each: List[Any], company_rules: Any) -> Any:
    """The requirement of the company that holds the blocks; of a block by itself, its own."""
    if len(each) == 1 and company_rules is None:
        return each[0]
    return (combine_rbc if isinstance(each[0], RbcResult) else combine_bscr)(each, company_rules)


def _statutory_surplus(runs: List[AlmResult], scenario: str, months: np.ndarray,
                       statutory_rules: Optional[RbcRules]) -> Tuple[np.ndarray, Optional[RbcResult]]:
    """Each block's statutory surplus on the Bermuda basis, `(blocks, dates)`, and the company's risk-based capital, whose limits it is
    after. Runs without risk-based capital have limits of their own, for the RBC ratio they were given."""
    each = [run.rbc for run in runs]
    if any(rbc is None for rbc in each):
        return np.array([run.scenario(scenario)["surplus"].to_numpy()[months] for run in runs], dtype=float), None
    company = _together(each, statutory_rules)
    return _counted_capital(each, company), company


def _state(runs: List[AlmResult], each: List[Any], scenario: str, months: np.ndarray, rules: DividendRules, company_rules: Any,
           statutory_rules: Optional[RbcRules], past: float) -> _State:
    """Step D2 for one scenario: what can still be paid under each limit, by block. `past`: the dollars of surplus kept above an RBC ratio
    below which much less of it counts."""
    company = _together(each, company_rules)

    def target(result: Any) -> np.ndarray:
        if rules.basis == "us":
            return result.frame["required_capital"].to_numpy()
        multiple = result.factors.factor("target_capital_level") if rules.bermuda_target is None else rules.bermuda_target
        return multiple * result.frame["enhanced_capital_requirement"].to_numpy()
    alone = np.array([target(result) for result in each])
    share = _shares(alone)
    required = share * target(company)

    def over(least: np.ndarray) -> np.ndarray:
        """The room over the `least` statutory surplus the company may have: in all what can leave its assets, and split so that each block
        is left with its share of what counts."""
        total = surplus.sum(axis=0)
        return surplus + share * ((total - least if statutory is None else statutory.can_leave(least, past)) - total)
    if rules.basis == "us":
        surplus, statutory = _counted_capital(each, company), company
        # FORMULA-MAP: Step D2 — US: can be paid = what can leave the assets with the target ratio x authorized control level of statutory surplus
        # left.
        return _State(runs, each, company, statutory, alone, surplus, required, surplus, [over(target(company))])
    capital = np.array([result.frame["capital"].to_numpy() for result in each])
    # the company's risk margin and deferred tax are not the blocks' added up: each block takes its share of the difference
    capital = capital + share * (company.frame["capital"].to_numpy() - capital.sum(axis=0))
    # FORMULA-MAP: Step D2 — Bermuda: can be paid = the smaller of capital - 120% of the enhanced capital requirement and what leaves the floor of
    # statutory surplus.
    surplus, statutory = _statutory_surplus(runs, scenario, months, statutory_rules)
    room = [capital - required]
    if rules.statutory_floor is not None:
        room.append(over(np.full(len(months), float(rules.statutory_floor))))
    return _State(runs, each, company, statutory, alone, capital, required, surplus, room)


@dataclass
class _Response:
    """What a dollar paid does to `_State.measures`, as far as the passes have shown it. `slope` has five axes: the measure, the block
    and date it is at, and the block and date that pay. A dividend does nothing to an earlier date."""

    slope: np.ndarray

    @classmethod
    def at_first(cls, measures: int, growth: np.ndarray, relief: Sequence[float]) -> "_Response":
        """Before any pass has shown more: a dollar paid is gone at its date and, with what it would have earned, at every later one. What
        the block would have to hold by itself falls by `relief` of that at the later dates: a dividend is paid in cash, so what is
        charged for at its own date is the same. `growth` (blocks, dates) is what a dollar left at the date before has become."""
        blocks, dates = growth.shape
        slope = np.zeros((measures, blocks, dates, blocks, dates))
        for b, since in enumerate(np.cumprod(growth, axis=1)):
            gone = -np.tril(since[:, None] / since[None, :])
            less = relief[b] * np.tril(gone, -1)
            slope[0, b, :, b, :], slope[1:-1, b, :, b, :], slope[-1, b, :, b, :] = gone - less, gone, less
        return cls(slope)

    def learn(self, moved: np.ndarray, change: np.ndarray, small: float) -> "_Response":
        """What the last pass showed: the measures `moved` (measures, blocks, dates) when dividends changed by `change` (blocks, dates).
        The slopes take the smallest change that explains it, date by date (Broyden's method)."""
        slope = self.slope.copy()
        for k in range(change.shape[1]):
            until = change[:, : k + 1]
            size = float((until ** 2).sum())
            if size > small ** 2:
                # FORMULA-MAP: Step D3 — slopes at a date = slopes + (what moved - slopes x changes in dividends until then)
                # x those changes / the sum of their squares.
                missed = moved[:, :, k] - np.tensordot(slope[:, :, k, :, : k + 1], until, axes=([2, 3], [0, 1]))
                slope[:, :, k, :, : k + 1] += missed[:, :, None, None] * until / size
        return _Response(slope)


def _more_to_pay(now: np.ndarray, slope: np.ndarray, paid: np.ndarray, rules: DividendRules) -> np.ndarray:
    """What to add to each block's dividend at one date. `now` (measures, blocks) is `_State.measures` there, and `slope` (measures,
    blocks, blocks) what a dollar paid by one block does to them. Every block is left with its share of the company's capital: the
    target, more if the floor under the company's statutory surplus takes more, and less when the company is short and its owner adds
    nothing."""
    room, share = now[:-1], _shares(now[-1])
    to_target = np.linalg.solve(slope[0], -room[0])
    to_hold = np.linalg.solve(slope[0], share)                        # the change for each dollar the company holds over its target
    over = 0.0
    for left, answers in zip(room[1:], slope[1:-1]):
        # FORMULA-MAP: Step D3 — with the floor the tighter limit: the company holds over its target what brings its statutory surplus to the floor.
        over = max(over, -float((left + answers @ to_target).sum()) / float((answers @ to_hold).sum()))
    if not rules.owner_adds_capital:
        # FORMULA-MAP: Step D3 — when the owner adds no capital: the company's dividend is at least 0, and what it is short of the target is shared
        # like the requirement.
        over = min(over, -float(paid.sum() + to_target.sum()) / float(to_hold.sum()))
    # FORMULA-MAP: Step D3 — each block's room = its share x what the company holds over its target.
    return to_target + over * to_hold


def _off_by(state: _State, paid: np.ndarray, rules: DividendRules) -> np.ndarray:
    """How far each block's dividends are from what the limits leave, `(blocks, dates)`, each date by itself: with a dollar paid taking
    a dollar off the room, and no more."""
    now = state.measures
    dollar_for_dollar = np.zeros((len(now), len(paid), len(paid)))
    dollar_for_dollar[:-1] = -np.eye(len(paid))
    return np.array([_more_to_pay(now[:, :, k], dollar_for_dollar, paid[:, k], rules) for k in range(paid.shape[1])]).T


def _correction(state: _State, paid: np.ndarray, response: _Response, rules: DividendRules) -> np.ndarray:
    """What to add to each block's dividend at each date, `(blocks, dates)`, given how the limits and the requirements answer."""
    now, change = state.measures, np.zeros_like(paid)
    for k in range(paid.shape[1]):
        slope = response.slope[:, :, k]
        # FORMULA-MAP: Step D3 — correction at a date = the change in dividends that takes the room left after the earlier dates' corrections to 0.
        left = now[:, :, k] + np.tensordot(slope[:, :, :, :k], change[:, :k], axes=([2, 3], [0, 1]))
        change[:, k] = _more_to_pay(left, slope[:, :, :, k], paid[:, k], rules)
    return change


@dataclass
class _Settled:
    """One scenario with its dividends settled: the last pass, what each block pays at each date
    `(blocks, dates)`, how often the run was repeated, and how much each block's own requirement fell for a dollar paid before."""

    state: _State
    paid: np.ndarray
    passes: int
    relief: np.ndarray


def _relief(first: _State, last: _State, more_paid: np.ndarray) -> np.ndarray:
    """How much each block's own requirement at a date falls for a dollar less of capital before that date's dividend: the slope that
    fits every date best. `more_paid` is what the last pass pays over the first."""
    gone, less = first.capital - last.capital - more_paid, first.alone - last.alone
    size = (gone ** 2).sum(axis=1)
    return np.divide((gone * less).sum(axis=1), size, out=np.zeros(len(size)), where=size > 0)


@dataclass(frozen=True)
class _Scenario:
    """The dividends of one scenario to settle, for the blocks of one company."""

    name: str
    blocks: List[_Block]
    months: np.ndarray
    rules: DividendRules
    company_rules: Any
    statutory_rules: Optional[RbcRules]

    def run(self, memory: Dict) -> _Settled:
        with Workers(1) as here:
            return self.settle(here)

    def settle(self, pool: Workers) -> _Settled:
        """Step D3: repeat the run until the dividends settle."""
        blocks, name, rules = self.blocks, self.name, self.rules
        allowed = rules.tolerance * max(sum(abs(b.alm.meta["opening_reserve"]) for b in blocks), 1.0)

        def assess(runs: List[AlmResult]) -> _State:
            each = [b.requirement(name, run, rules.basis, pool) for b, run in zip(blocks, runs)]
            return _state(runs, each, name, self.months, rules, self.company_rules, self.statutory_rules, past=allowed)

        runs, before = zip(*(b.first_run(name, self.months) for b in blocks))
        paid, state = np.array(before), assess(list(runs))
        first, growth = state, np.array([_after_tax_growth(b.alm, name, self.months) for b in blocks])
        response = _Response.at_first(len(state.measures), growth, [b.relief.get(name, 0.0) for b in blocks])
        passes = 0
        while True:
            # FORMULA-MAP: Step D3 — settled when every block's dividend, and the company's, is within the tolerance of what the limits leave.
            off = _off_by(state, paid, rules)
            if max(np.abs(off).max(), np.abs(off.sum(axis=0)).max()) <= allowed:
                return _Settled(state, paid, passes, _relief(first, state, paid - np.array(before)))
            if passes >= rules.max_passes:
                raise RuntimeError(f"Dividends did not settle in {rules.max_passes} passes for scenario {name!r}. Allow more (max_passes) or "
                                   "a wider tolerance, and check that the block can meet its target at all.")
            change = _correction(state, paid, response, rules)
            paid = paid + change
            new = assess([b.repeat(name, self.months, row) for b, row in zip(blocks, paid)])
            response, state, passes = response.learn(new.measures - state.measures, change, small=allowed), new, passes + 1


# ---------------------------------------------------------------------------
# The account of each year (Steps D4 and D6)
# ---------------------------------------------------------------------------

def _after_tax_growth(alm: AlmResult, name: str, months: np.ndarray) -> np.ndarray:
    """What a dollar of the block's assets is worth at each date, after a year's net investment
    income less tax on it, for a dollar at the date before. The first date has no year before it."""
    rows, tax = alm.scenario(name), alm.inputs["run"]["income_tax"]
    book = rows["asset_book_value"].to_numpy()[:-1]
    # FORMULA-MAP: Step D4 — after-tax earned rate = product over the year's months of (1 + net investment income / book value x (1 - tax rate)) - 1.
    monthly = 1.0 + np.divide(rows["net_investment_income"].to_numpy()[:-1], book, out=np.zeros(len(book)), where=book > 0) * (
        1.0 - (tax.rate if tax is not None else 0.0))
    return np.array([1.0, *(monthly[a:b].prod() for a, b in zip(months[:-1], months[1:]))])


def _account(name: str, run: AlmResult, opening: float, state: "_State", months: np.ndarray, paid: np.ndarray, at: int) -> pd.DataFrame:
    """Step D4 for one scenario of the block in row `at` of `state`, whose surplus and capital are
    after the dividends, `paid`; `opening` is the block's surplus before any."""
    rows, capital = run.scenario(name), state.capital[at]
    income = rows["net_income"] if "net_income" in rows else rows["statutory_earnings"]
    net_income = year_totals(income.to_numpy(), months)
    surplus = state.surplus[at]
    start = np.concatenate([[opening], surplus[:-1]])
    # FORMULA-MAP: Step D4 — distributable earnings = net income + other changes in surplus - increase in the surplus held.
    other = paid + surplus - start - net_income
    # FORMULA-MAP: Step D4 — income on surplus = after-tax earned rate x surplus held at the start of the year; the rest of the change is profit on
    # the business.
    on_surplus = (_after_tax_growth(run, name, months) - 1.0) * start
    profit = net_income + other - on_surplus
    profit[0] = 0.0                                                                  # the first date closes no year
    before = surplus + paid
    before[0] = opening
    released = np.zeros(len(months))
    released[-1] = surplus[-1]
    # FORMULA-MAP: Step D6 — net gain from operations = net income before default losses and losses on sales taken to income.
    losses = rows["default_loss"].to_numpy() - rows.get("realized_loss_in_income", pd.Series(np.zeros(len(rows)))).to_numpy()
    return pd.DataFrame({
        "scenario": name, "year": state.company.frame["year"].to_numpy(), "month": months, "surplus_before": before, "distributable_earnings": paid,
        "surplus_held": surplus, "capital": capital, "required_capital": state.required[at], "net_income": net_income,
        "other_surplus_changes": other, "income_on_surplus": on_surplus, "profit_on_business": profit, "released_at_end": released,
        "total_reserve": rows[ReserveItem.TOTAL.value].to_numpy()[months], "net_gain": net_income + year_totals(losses, months)})


def _with_ordinary_limit(frame: pd.DataFrame, basis: str) -> pd.DataFrame:
    """Step D6: the dividend that needs no approval, from the year-end before."""
    before = frame.groupby("scenario", sort=False)[["surplus_held", "net_gain", "month"]].shift(1)
    # FORMULA-MAP: Step D6 — ordinary dividend limit = max(10% of last year-end's surplus, last year's net gain from operations); Bermuda: 25% of last
    # year-end's surplus.
    limit = ORDINARY_SHARE[basis] * before["surplus_held"].clip(lower=0.0)
    if basis == "us":
        length = before["month"] - frame.groupby("scenario", sort=False)["month"].shift(2)
        limit = np.maximum(limit, before["net_gain"].where(length == MONTHS_PER_YEAR))        # not known for a year that began before the run
        limit = limit.where(length == MONTHS_PER_YEAR)
    return frame.assign(ordinary_dividend_limit=limit, over_ordinary_limit=(frame["distributable_earnings"] > limit).to_numpy())


# ---------------------------------------------------------------------------
# What it is worth (Step D5)
# ---------------------------------------------------------------------------

def _return_on_capital(flows: np.ndarray, times: np.ndarray) -> float:
    """The rate at which what the owner gets back is worth the surplus held at the start; blank
    when none is held, or no rate between -90% and 1,000% does it."""
    def worth(rate: float) -> float:
        return float(flows @ (1.0 + rate) ** -times)
    low, high = -0.9, 10.0
    if flows[0] >= 0 or worth(low) < 0 or worth(high) > 0:
        return float("nan")
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if worth(middle) > 0 else (low, middle)
    return 0.5 * (low + high)


def distributable_values(frame: pd.DataFrame, discount_rates: Tuple[float, ...]) -> pd.DataFrame:
    """Step D5: what the distributable earnings of `DistributableResult.frame` are worth at the
    valuation date, by scenario and discount rate. `DistributableResult.values` has it at the
    rates of the rules.

    `appraisal_value` is what the owner gets in all: what is paid at the valuation date
    (`day_one`) and the present value of everything after it. It is the opening surplus, the
    change in the deferred tax that counts when `day_one` is paid (`day_one_deferred_tax`) and
    `value_of_business`: the profit on the business less the cost of holding surplus.
    `return_on_capital` is the yearly return on the surplus held at the start."""
    rows = []
    for name, x in frame.groupby("scenario", sort=False):
        times = x["month"].to_numpy() / MONTHS_PER_YEAR
        held, paid = x["surplus_held"].to_numpy(), x["distributable_earnings"].to_numpy()
        later = paid + x["released_at_end"].to_numpy()
        later[0] -= paid[0]
        returned = _return_on_capital(later - np.where(times == 0, held, 0.0), times)
        for rate in discount_rates:
            factor = (1.0 + rate) ** -times
            # FORMULA-MAP: Step D5 — present value = sum of distributable earnings after the valuation date (and the surplus released at the end)
            # x (1 + rate)^-years.
            present = float(later @ factor)
            # FORMULA-MAP: Step D5 — cost of capital = sum of (surplus held at the start of a year x discount rate - after-tax income on it)
            # x discount factor.
            wanted = held[:-1] * ((1.0 + rate) ** np.diff(times) - 1.0)
            cost = float((wanted - x["income_on_surplus"].to_numpy()[1:]) @ factor[1:])
            rows.append({
                "scenario": name, "discount_rate": rate, "opening_surplus": x["surplus_before"].iloc[0], "day_one": paid[0],
                "day_one_deferred_tax": x["other_surplus_changes"].iloc[0], "surplus_held": held[0], "pv_distributable_earnings": present,
                # FORMULA-MAP: Step D5 — appraisal value = day one + present value; value of the business = present value - surplus held = PV of its
                # profit - cost of capital.
                "appraisal_value": paid[0] + present, "value_of_business": present - held[0],
                "pv_profit_on_business": float(x["profit_on_business"].to_numpy() @ factor), "cost_of_capital": cost,
                "return_on_capital": returned})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One block, and several in one company
# ---------------------------------------------------------------------------

def _opening_surplus(blocks: List[_Block], scenario: str, statutory_rules: Optional[RbcRules]) -> np.ndarray:
    """Each block's statutory surplus before any dividend."""
    unpaid = [replace(b.unpaid, rbc=None if b.unpaid.rbc is None else b.requirement(scenario, b.unpaid, "us")) for b in blocks]
    return _statutory_surplus(unpaid, scenario, np.array([0]), statutory_rules)[0][:, 0]


def _join(pieces: List[AlmResult], first: AlmResult) -> AlmResult:
    """The runs of single scenarios as one run; `first` is the one they repeat."""
    def stack(tables: List[Optional[pd.DataFrame]]) -> Optional[pd.DataFrame]:
        return None if tables[0] is None else pd.concat(tables, ignore_index=True)
    rbc = None
    if pieces[0].rbc is not None:
        rbc = _join_requirement([p.rbc for p in pieces])
    by_name = {part: {k: v for p in pieces for k, v in p.inputs[part].items()} for part in ("scenarios", "tax_feeds", "dividends")}
    return replace(first, frame=stack([p.frame for p in pieces]), assets={k: v for p in pieces for k, v in p.assets.items()},
                   tax_returns=stack([p.tax_returns for p in pieces]), rbc=rbc, inputs={**first.inputs, **by_name},
                   meta={**first.meta, "scenarios": list(by_name["scenarios"])})


def _join_requirement(pieces: List[Any]) -> Any:
    """Capital requirements of single scenarios, one after another."""
    parts = ("frame", "exposures", "by_issuer") if isinstance(pieces[0], RbcResult) else ("frame", "exposures", "by_year", "by_counterparty")
    return replace(pieces[0], **{part: pd.concat([getattr(p, part) for p in pieces], ignore_index=True) for part in parts})


def _distributable(blocks: Dict[str, _Block], rules: DividendRules, company_rules: Any, statutory_rules: Optional[RbcRules],
                   workers: int) -> Tuple[DistributableResult, List[DistributableResult]]:
    """Every block's result, and the company's."""
    each, scenarios = list(blocks.values()), list(next(iter(blocks.values())).alm.assets)
    first = each[0]
    months = year_end_months(first.valuation_date, int(first.alm.meta["horizon_months"]))
    tasks = {name: _Scenario(name, each, months, rules, company_rules, statutory_rules) for name in scenarios}
    if rules.basis == "us":                                                           # a scenario to each worker
        with Workers(min(resolve_workers(workers), len(scenarios))) as pool:
            settled = pool.run(tasks)
    else:                                                                            # every scenario in turn, its shocks spread over the workers
        with Workers(workers) as pool:
            settled = {name: task.settle(pool) for name, task in tasks.items()}
    for block in each:
        block.purchases.clear()
    states = {name: done.state for name, done in settled.items()}
    passes = {name: done.passes for name, done in settled.items()}
    opening = {name: _opening_surplus(each, name, statutory_rules) for name in scenarios}
    results = []
    for i, block in enumerate(each):
        frames = [_account(name, states[name].runs[i], opening[name][i], states[name], months, settled[name].paid[i], i) for name in scenarios]
        frame = pd.concat(frames, ignore_index=True)
        results.append(DistributableResult(
            frame=_with_ordinary_limit(frame, rules.basis), values=distributable_values(frame, rules.discount_rates), rules=rules,
            capital=_join_requirement([states[name].each[i] for name in scenarios]),
            alm=_join([states[name].runs[i] for name in scenarios], block.alm),
            passes=passes, inputs={"block": replace(block, relief={name: float(done.relief[i]) for name, done in settled.items()})}))
    keys = ["scenario", "year", "month"]
    total = results[0].frame[keys].copy()
    for column in frame.columns.drop(keys):
        total[column] = sum(r.frame[column] for r in results)
    company = DistributableResult(
        frame=_with_ordinary_limit(total, rules.basis), values=distributable_values(total, rules.discount_rates), rules=rules,
        capital=_join_requirement([states[name].company for name in scenarios]), blocks=dict(zip(blocks, results)), passes=passes,
        statutory=None if states[scenarios[0]].statutory is None else _join_requirement([states[name].statutory for name in scenarios]))
    return company, results


def _checked(result: DistributableResult) -> DistributableResult:
    """The result, with a warning when its run ends early."""
    if result.reserve_left > RESERVE_LEFT:
        warnings.warn(f"The run ends with {result.reserve_left:.0%} of the opening reserve still held. Surplus is released there and later profit is "
                      "left out: project the assets for longer (`AssetProjectionEngine(horizon_months=...)`) if that matters.", ReserveLeft,
                      stacklevel=3)
    return result


def project_distributable_earnings(alm: AlmResult, rules: Optional[DividendRules] = None, best_estimate: Optional[SbaBelResult] = None,
                                   block: Optional[LiabilityBlock] = None, bscr: Optional[BscrRules] = None,
                                   workers: int = 1) -> DistributableResult:
    """What a block can pay its owner each December 31, and what that is worth (Steps D1 to D6).

    Parameters
    ----------
    alm
        The finished run (`project_alm`) without dividends, with a `valuation_date`. Before tax
        unless it has `income_tax`. The US basis needs `rbc` in it, whose `target_ratio` is the
        target.
    rules
        The choices (`DividendRules`). `None`: the US basis with their defaults.
    best_estimate, block, bscr
        The Bermuda basis only: the block's SBA best estimate, the block itself and the choices
        in its capital requirement, as `project_bscr` takes them.
    workers
        Worker processes (`-1` = every core; on Windows call it under
        `if __name__ == "__main__":`). The US basis uses one for each scenario at most.

    The run is repeated until the dividends settle: about five times for each scenario.
    """
    rules = rules or DividendRules()
    arguments = alm.inputs.get("run", {})
    if arguments.get("valuation_date") is None:
        raise ValueError("Distributable earnings need the valuation_date in the ALM run, which sets the year-ends.")
    if alm.inputs["dividends"]:
        raise ValueError("The ALM run pays dividends already: distributable earnings start from the run without them.")
    if rules.basis == "us" and alm.rbc is None:
        raise ValueError("The US basis needs risk-based capital in the ALM run: project_alm(rbc=RbcRules(...)).")
    if rules.basis == "bermuda" and (best_estimate is None or block is None):
        raise ValueError("The Bermuda basis needs the block's best_estimate (sba_best_estimate) and the block (LiabilityBlock).")
    given = {} if rules.basis == "us" else {"best_estimate": best_estimate, "block": block, "bscr": bscr or BscrRules()}
    _, results = _distributable({"block": _Block.from_run(alm, **given)}, rules, None, None, workers)
    return _checked(results[0])


def combine_distributable(blocks: Mapping[str, DistributableResult], requirement: Union[RbcRules, BscrRules, None] = None,
                          rules: Optional[DividendRules] = None, workers: int = 1, statutory: Optional[RbcRules] = None) -> DistributableResult:
    """Several blocks in one company: what the company can pay, and each block's part (Step D7).

    The company's requirement is worked out on the blocks together (`combine_rbc`,
    `combine_bscr`), so their risks offset. Each block then holds the share of the company's
    capital that its own requirement has in the blocks' added up, and the runs are repeated from
    the dividends each pays by itself until the company's settle.

    `blocks` are results of `project_distributable_earnings` by name, with the same scenarios,
    dates and basis. `requirement` sets what depends on the company (issuers, company totals,
    the US target ratio), as `combine_rbc` and `combine_bscr` take it. `rules` replaces the first
    block's choices, on the same basis. `statutory` is for the Bermuda basis: the company's US
    rules, whose RBC ratio says how much deferred tax and negative IMR counts in its statutory
    surplus (by default those of the first block's run)."""
    if not blocks:
        raise ValueError("combine_distributable needs at least one block.")
    results = list(blocks.values())
    first, rules = results[0], rules or results[0].rules
    keys = ["scenario", "year", "month"]
    for other in results:
        if other.alm is None or other.rules.basis != rules.basis or not other.frame[keys].equals(first.frame[keys]):
            raise ValueError("Blocks can be combined only on one basis, with the same scenarios and year-ends, each from "
                             "project_distributable_earnings.")
    company, _ = _distributable({name: replace(r.inputs["block"], alm=r.alm) for name, r in blocks.items()}, rules, requirement,
                                requirement if rules.basis == "us" else statutory, workers)
    return _checked(company)


def capital_table(results: Mapping[str, Sequence[DistributableResult]]) -> pd.DataFrame:
    """The year-ends of several blocks in one table, for a report or the dashboard's Dividends page.

    `results` has each block's results by name, one for each basis. The columns are those of
    `DistributableResult.frame` with `block` and `basis` in front, and two things from the
    capital requirement: `capital_ratio` (US: capital over company action level; Bermuda: over
    the enhanced capital requirement) and what is charged for assets, insurance, interest rates and
    the rest (`asset_charge` and so on), before these offset each other."""
    pieces = []
    for block, each in results.items():
        for result in each:
            basis, capital = result.rules.basis, result.capital.frame
            ratio = capital["rbc_ratio"] / 2.0 if basis == "us" else capital["bscr_ratio"]
            charges = {name: capital[list(parts)].sum(axis=1).to_numpy() for name, parts in CHARGES[basis].items()}
            pieces.append(result.frame.assign(capital_ratio=ratio.to_numpy(), **charges).pipe(
                lambda f: pd.concat([pd.DataFrame({"block": block, "basis": basis}, index=f.index), f], axis=1)))
    return pd.concat(pieces, ignore_index=True)


__all__ = ["DistributableResult", "DividendRules", "capital_table", "combine_distributable", "distributable_values", "project_distributable_earnings"]
