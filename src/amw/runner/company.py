"""
amw.runner.company
==================
**Steps C1-C3 — a company: several blocks of business, each with its assets, under US and Bermuda rules.**

Inputs : a `Company`: its blocks (`Block`: policies, best estimate basis, product and opening
         assets), the economic scenarios, and the choices in each regime. `company_files` reads
         one from a folder.
Calc   : Step C1: each block and its assets are projected in every scenario, after tax, with
         US risk-based capital at each year-end (Steps S0-S3, T1-T9 and R1-R7).
         Step C2: each block's best estimate liability is solved on the Bermuda Monetary
         Authority's nine scenarios, and its Bermuda capital requirement worked out at each
         year-end (Steps S4-S6 and B1-B8).
         Step C3: the company is its blocks together. Assets, liabilities and what they are
         charged on add up, and each regime's formula is applied to the total, so risks
         offset between blocks. With dividends, each block, and then the company, pays out
         every December 31 what it holds above its target (Steps D1-D7).
Outputs: a `CompanyResult` with a `RegimeResult` for each regime: every block's run and capital
         requirement, and the company's under the name `COMPANY`.

The first scenario is the base: the Bermuda best estimate is solved on its curve today, and so is the spread of a holding whose file gives
its market value.

Upstream  : `company_files`; `liability_scenarios` and `alm` (the runs), `sba` (the best
            estimate), `rbc`, `bscr` and `distributable` (capital and dividends).
Downstream: `statements` (balance sheets and income statements), `diversification`, `what_if`,
            the Company page of the dashboard and the workbooks of `amw.audit`.
Back-trace: `docs/formula-map.md` Steps C1-C3.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from amw.assets import (
    AssetProjectionEngine,
    EconomicScenario,
    InvestmentExpenses,
    PrepaymentAssumptions,
    ReinvestmentStrategy,
    SbaAssetRules,
    bma_sba_scenarios,
    match_market_values,
)
from amw.core import MONTHS_PER_YEAR, IncomeTax, Workers, resolve_workers, valuation_months
from amw.core.limits import AMOUNT, Number, check_limits
from amw.runner.admitted_assets import ImrLimits
from amw.runner.alm import AlmResult, project_alm
from amw.runner.bscr import BscrResult, BscrRules, bscr_dates, combine_bscr, project_bscr
from amw.runner.bscr_liability import LiabilityBlock
from amw.runner.distributable import (
    BASES, RESERVE_LEFT, DistributableResult, DividendRules, ReserveLeft, combine_distributable, project_distributable_earnings,
)
from amw.runner.liability_scenarios import project_liability_scenarios
from amw.runner.rbc import RbcResult, RbcRules, combine_rbc
from amw.runner.sba import SbaBelResult, runoff_feed, sba_best_estimate

#: The name the whole company's results are kept under, beside its blocks'.
COMPANY = "company"
#: How closely each scenario's starting assets are solved for, and the share of a block's cash
#: flow that may be left when it counts as run off.
SBA_TOLERANCE, RUNOFF_TOLERANCE = 1e-4, 1e-4


# ---------------------------------------------------------------------------
# What a company is
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Block(LiabilityBlock):
    """A block of business and the assets behind it.

    `model_points`, `basis` (best estimate), `product` and `engine` are the liability
    (`LiabilityBlock`). For the assets:

    Parameters
    ----------
    assets
        The opening inventory (`amw.assets.read_assets`).
    cover
        `None`: the inventory as given. Otherwise the opening assets are scaled, every holding by the same
        factor, to this multiple of the opening statutory reserve.
    strategy
        How spare cash is invested (`None`: the default mix of purchases).
    prior_year_premium, prior_year_claims
        The Annual Statement's figures for the year before the valuation date, for risk-based
        capital. `None`: the projection's estimates (`RbcRules`).
    opening_imr, opening_imr_months
        The interest maintenance reserve at the valuation date, net of tax as the Annual Statement has it
        (negative: an asset), and the months over which it is released in equal parts (Step A10).
    opening_acquisition_expense
        The acquisition expense that the block's tax returns capitalized in each past year, `{2024: 1.2e6}`.
        `None`: the projection's estimate, from the premiums that its policies have paid (Step T2).
    """

    assets: pd.DataFrame
    cover: Optional[float] = None
    strategy: Optional[ReinvestmentStrategy] = None
    prior_year_premium: Optional[float] = None
    prior_year_claims: Optional[float] = None
    opening_imr: float = 0.0
    opening_imr_months: int = 60
    opening_acquisition_expense: Optional[Mapping[int, float]] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cover is not None and not 0.0 < self.cover < 10.0:
            raise ValueError(f"A block's cover is its assets as a multiple of its reserve, such as 1.05 for 105%, and it is {self.cover}.")
        check_limits(self, {"prior_year_premium": AMOUNT, "prior_year_claims": AMOUNT, "opening_imr": Number(-1e12, 1e12, "an amount in dollars"),
                            "opening_imr_months": Number(1, 1200, "a whole number of months, at least 1", whole=True)})
        by_year = IncomeTax(opening_acquisition_expense=self.opening_acquisition_expense).opening_acquisition_expense      # checked there
        object.__setattr__(self, "opening_acquisition_expense", by_year)


@dataclass(frozen=True)
class Company:
    """Blocks of business in one legal entity, and how to run them.

    Parameters
    ----------
    name
        For titles.
    blocks
        Each block by name. All of them are valued on one date. A holding with a `market_value` of its own opens at
        it: the spread that gives it in the base scenario is found here, and stays with the holding from then on.
    scenarios
        The economic scenarios by name, the base first. They all start from today's curve.
    years
        How many years are projected.
    income_tax, imr_limits
        The federal income tax rules and the limits on a negative IMR (`None`: before tax, no limits).
    rbc, bscr
        The choices in each regime's capital formula, for every block and for the company.
    dividends
        The choices when dividends are paid (`run_company(dividends=True)`), in both regimes.
    investment_expenses, prepayment
        What the asset engine charges, and how borrowers prepay.
    sba_rules
        Which assets may back the Bermuda best estimate (`None`: the authority's rules).
    """

    name: str
    blocks: Mapping[str, Block]
    scenarios: Mapping[str, EconomicScenario]
    years: int = 10
    income_tax: Optional[IncomeTax] = IncomeTax()
    imr_limits: Optional[ImrLimits] = ImrLimits()
    rbc: RbcRules = RbcRules()
    bscr: BscrRules = BscrRules()
    dividends: DividendRules = DividendRules()
    investment_expenses: InvestmentExpenses = field(default_factory=InvestmentExpenses)
    prepayment: PrepaymentAssumptions = field(default_factory=PrepaymentAssumptions)
    sba_rules: Optional[SbaAssetRules] = None

    def __post_init__(self) -> None:
        if not self.blocks or not self.scenarios:
            raise ValueError("A company needs at least one block and one scenario.")
        if not 1 <= self.years <= 100:
            raise ValueError(f"A company is projected for 1 to 100 years, not {self.years}.")
        if COMPANY in self.blocks:
            raise ValueError(f"A block cannot be called {COMPANY!r}: that is the whole company's name in the results.")
        if self.rbc.prior_year_premium is not None or self.rbc.prior_year_claims is not None:
            raise ValueError("Last year's premium and claims are a block's: give `prior_year_premium` and `prior_year_claims` in the block, not "
                             "in `rbc`.")
        if self.income_tax is not None and self.income_tax.opening_acquisition_expense is not None:
            raise ValueError("The acquisition expense of past years is a block's: give `opening_acquisition_expense` in the block, not in "
                             "`income_tax`.")
        for name, block in self.blocks.items():
            if "market_value" in block.assets and block.assets["market_value"].notna().any():
                try:
                    assets = match_market_values(block.assets, self.base_scenario, self.prepayment)
                except ValueError as error:
                    raise ValueError(f"The assets of block {name!r}: {error}") from error
                object.__setattr__(self, "blocks", {**self.blocks, name: replace(block, assets=assets)})

    @property
    def valuation_date(self) -> str:
        """The date every block is valued on."""
        dates = {}
        for name, block in self.blocks.items():
            valuation_months(block.model_points, f"The company's block {name!r}")             # says what is missing
            dates.update({str(d.date()): name for d in block.model_points["valuation_date"].unique()})
        if len(dates) != 1:
            raise ValueError(f"A company's blocks are valued on one date; these are on {sorted(dates)}.")
        return next(iter(dates))

    @property
    def base_scenario(self) -> EconomicScenario:
        """The first scenario."""
        return next(iter(self.scenarios.values()))

    def asset_engine(self) -> AssetProjectionEngine:
        """The asset engine for `years` years: the opening position and a month past the last year-end."""
        return AssetProjectionEngine(horizon_months=MONTHS_PER_YEAR * self.years + 1, investment_expenses=self.investment_expenses,
                                     prepayment=self.prepayment)

    def block_asset_engine(self, name: str) -> AssetProjectionEngine:
        """The same with a block's own opening IMR."""
        block = self.blocks[name]
        return replace(self.asset_engine(), opening_imr=block.opening_imr, opening_imr_months=block.opening_imr_months)

    def block_income_tax(self, name: str) -> Optional[IncomeTax]:
        """The company's income tax rules with a block's own acquisition expense of past years."""
        given = self.blocks[name].opening_acquisition_expense
        return self.income_tax and replace(self.income_tax, opening_acquisition_expense=given)

    def block_rbc_rules(self, name: str) -> RbcRules:
        """The company's risk-based capital choices with a block's own figures for last year."""
        block = self.blocks[name]
        return replace(self.rbc, prior_year_premium=block.prior_year_premium, prior_year_claims=block.prior_year_claims)

    def with_block(self, name: str, **changes: Any) -> "Company":
        """The same company with parts of one block changed."""
        return replace(self, blocks={**self.blocks, name: replace(self.blocks[name], **changes)})


# ---------------------------------------------------------------------------
# What a run gives
# ---------------------------------------------------------------------------

@dataclass
class RegimeResult:
    """One regime's view of a company.

    `alm` has every block's run and `capital` its requirement by year-end, with the company's
    under `COMPANY`. When dividends were paid both are after them, a block's as a business on
    its own, and `dividends` has what each pays, the company's again under `COMPANY`."""

    regime: str
    alm: Dict[str, AlmResult]
    capital: Dict[str, Union[RbcResult, BscrResult]]
    dividends: Dict[str, DistributableResult] = field(default_factory=dict)

    def block_capital(self) -> Dict[str, Union[RbcResult, BscrResult]]:
        """Each block's requirement as it is inside the company: with dividends, after its share
        of the company's."""
        if self.dividends:
            return {name: part.capital for name, part in self.dividends[COMPANY].blocks.items()}
        return {name: capital for name, capital in self.capital.items() if name != COMPANY}

    def runs(self, name: str = COMPANY) -> List[AlmResult]:
        """The runs behind a block's figures, or behind the company's: its blocks, each paying its
        share of the company's dividends."""
        if name != COMPANY:
            return [self.alm[name]]
        if self.dividends:
            return [part.alm for part in self.dividends[COMPANY].blocks.values()]
        return list(self.alm.values())


@dataclass
class CompanyResult:
    """A company's results: `regimes` by name (`"us"`, `"bermuda"`), and each block's Bermuda best
    estimate in `best_estimates`. `bermuda_years` are the year-ends asked for in Bermuda (`None`:
    all). When dividends were paid, `before_dividends` has the same company without them."""

    company: Company
    regimes: Dict[str, RegimeResult]
    best_estimates: Dict[str, SbaBelResult] = field(default_factory=dict)
    bermuda_years: Optional[Tuple[int, ...]] = None
    before_dividends: Optional["CompanyResult"] = None

    def __getitem__(self, regime: str) -> RegimeResult:
        if regime not in self.regimes:
            raise KeyError(f"The company was not run under {regime!r}: it has {list(self.regimes)}.")
        return self.regimes[regime]

    @property
    def blocks(self) -> List[str]:
        """The blocks' names."""
        return list(self.company.blocks)


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

@dataclass
class _BlockRun:
    """One block taken through the regimes, before any dividend."""

    alm: AlmResult
    bscr: Optional[BscrResult] = None
    best_estimate: Optional[SbaBelResult] = None


@dataclass(frozen=True)
class _BlockTask:
    """One block to run; `company` holds only that block. `workers` are for its own parts."""

    company: Company
    name: str
    bermuda: bool
    bermuda_years: Optional[Tuple[int, ...]]
    workers: int

    def run(self, memory: Dict) -> _BlockRun:
        company, block = self.company, self.company.blocks[self.name]
        # FORMULA-MAP: Step C1 — a block's run: its liability in every scenario (Step S0), then with its assets (Steps S1-S3, T1-T9, R1-R7).
        liability = self.liability(company.scenarios)
        alm = project_alm(liability, block.assets, company.scenarios, block.strategy, company.block_asset_engine(self.name), block.cover,
                          income_tax=company.block_income_tax(self.name), imr_limits=company.imr_limits, rbc=company.block_rbc_rules(self.name))
        if not self.bermuda:
            return _BlockRun(alm)
        # FORMULA-MAP: Step C2 — its Bermuda best estimate on the nine SBA scenarios (Step S6), then its requirement at each year-end (Steps B1-B8).
        nine = bma_sba_scenarios(company.base_scenario)
        own = self.liability(nine) if block.rate_sensitive else liability
        months = max(runoff_feed(one, runoff_tolerance=RUNOFF_TOLERANCE)[2] for one in (own.values() if isinstance(own, dict) else [own]))
        best = sba_best_estimate(own, block.assets, nine, block.strategy, replace(company.asset_engine(), horizon_months=months), company.sba_rules,
                                 SBA_TOLERANCE, self.workers, RUNOFF_TOLERANCE)
        return _BlockRun(alm, project_bscr(alm, best, block, company.valuation_date, company.bscr, self.bermuda_years, workers=self.workers), best)

    def liability(self, scenarios: Mapping[str, EconomicScenario]) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """The block's liability by month: for each scenario, or one for all of them when its
        cash flows do not move with interest rates."""
        block, needed = self.company.blocks[self.name], scenarios
        if not block.rate_sensitive:
            needed = dict([next(iter(scenarios.items()))])
        out = project_liability_scenarios(block.model_points, block.basis, needed, engine=block.engine, product=block.product, totals=True)
        return out if block.rate_sensitive else next(iter(out.values()))


def _unchanged(company: Company, before: Company, name: str) -> bool:
    """Whether everything a block's run depends on is what it was in an earlier run."""
    settings = [f.name for f in dataclasses.fields(Company) if f.name not in ("name", "blocks", "scenarios", "dividends")]
    return (before.blocks.get(name) is company.blocks[name] and before.scenarios is company.scenarios
            and all(getattr(before, s) == getattr(company, s) for s in settings))


def check_run(companies: Sequence[Company], regimes: Sequence[str] = BASES, dividends: bool = False,
              bermuda_years: Optional[Sequence[int]] = None) -> Optional[Tuple[int, ...]]:
    """Refuse a run that could not finish, before any of it starts: blocks valued on different dates, a year-end that is not in the run, or
    a year whose capital factors are not held. Gives the year-ends of the Bermuda capital: the valuation date's is always one."""
    unknown = [r for r in regimes if r not in BASES]
    if unknown or not regimes:
        raise ValueError(f"Regimes are any of {BASES}, got {list(regimes)}.")
    if dividends and bermuda_years is not None:
        raise ValueError("Dividends are measured at every year-end: leave bermuda_years out.")
    opening = {int(bscr_dates(company.valuation_date, 0)[1][0]) for company in companies}
    years = None if bermuda_years is None else tuple(sorted({*map(int, bermuda_years), *opening}))
    for company in companies:
        bscr_dates(company.valuation_date, MONTHS_PER_YEAR * company.years, years)
        for rules in (company.rbc, company.bscr) if "bermuda" in regimes else (company.rbc,):
            rules.factors(company.valuation_date)
    return years


def run_companies(companies: Mapping[str, Company], regimes: Sequence[str] = BASES, dividends: bool = False, workers: int = 1,
                  reuse: Optional[CompanyResult] = None, bermuda_years: Optional[Sequence[int]] = None) -> Dict[str, CompanyResult]:
    """Several versions of a company, their blocks spread over the workers together. The arguments
    are `run_company`'s."""
    years = check_run(list(companies.values()), regimes, dividends, bermuda_years)
    bermuda, count = "bermuda" in regimes, resolve_workers(workers)
    before = None if reuse is None else reuse.before_dividends or reuse
    if before is not None and bermuda and (not before.best_estimates or before.bermuda_years != years):
        before = None
    runs: Dict[Tuple[str, str], _BlockRun] = {}
    todo: List[Tuple[str, str]] = []
    for label, company in companies.items():
        for name in company.blocks:
            if before is not None and _unchanged(company, before.company, name):
                runs[(label, name)] = _taken_from(before, name, bermuda)
            else:
                todo.append((label, name))
    inner = max(count // max(len(todo), 1), 1)
    with Workers(min(count, max(len(todo), 1))) as pool:
        runs.update(pool.run({(label, name): _BlockTask(replace(companies[label], blocks={name: companies[label].blocks[name]}), name, bermuda,
                                                        years, inner) for label, name in todo}))
    out = {}
    for label, company in companies.items():
        one = _company_result(company, {name: runs[(label, name)] for name in company.blocks}, regimes, years)
        out[label] = pay_dividends(one, count) if dividends else one
    return out


def run_company(company: Company, regimes: Sequence[str] = BASES, dividends: bool = False, workers: int = 1,
                reuse: Optional[CompanyResult] = None, bermuda_years: Optional[Sequence[int]] = None) -> CompanyResult:
    """Take a company through the regimes asked for (Steps C1 to C3).

    Parameters
    ----------
    company
        The blocks, scenarios and choices.
    regimes
        `"us"`, `"bermuda"` or both. Bermuda takes most of the time: each block's best estimate is
        solved for, and its stresses are run again at every year-end.
    dividends
        True: also pay out everything above the capital target each December 31, which repeats
        each run about five times.
    workers
        Worker processes (`-1` = one a core; on Windows call it under
        `if __name__ == "__main__":`). Results do not depend on it.
    reuse
        An earlier result: blocks that have not changed since are taken from it.
    bermuda_years
        The year-ends Bermuda capital is worked out at, such as `(2027, 2031)`, besides the
        valuation date, when not all of them are needed. `None`: every December 31.
    """
    return run_companies({company.name: company}, regimes, dividends, workers, reuse, bermuda_years)[company.name]


def _company_result(company: Company, runs: Mapping[str, _BlockRun], regimes: Sequence[str], years: Optional[Tuple[int, ...]]) -> CompanyResult:
    """The blocks put together."""
    # FORMULA-MAP: Step C3 — the company: what its blocks are charged on added up, then the formula (combine_rbc, combine_bscr).
    out: Dict[str, RegimeResult] = {}
    alm = {name: run.alm for name, run in runs.items()}
    if "us" in regimes:
        each = {name: run.alm.rbc for name, run in runs.items()}
        out["us"] = RegimeResult("us", alm, {**each, COMPANY: combine_rbc(list(each.values()), company.rbc)})
    if "bermuda" in regimes:
        needs = {name: run.bscr for name, run in runs.items()}
        out["bermuda"] = RegimeResult("bermuda", alm, {**needs, COMPANY: combine_bscr(list(needs.values()), company.bscr)})
    best = {name: run.best_estimate for name, run in runs.items() if run.best_estimate is not None}
    return CompanyResult(company, out, best, years)


def _taken_from(result: CompanyResult, name: str, bermuda: bool) -> _BlockRun:
    view = next(iter(result.regimes.values()))
    return _BlockRun(view.alm[name], result.regimes["bermuda"].capital[name] if bermuda else None, result.best_estimates.get(name))


@dataclass(frozen=True)
class _DividendTask:
    """One block's dividends in one regime, as a business on its own."""

    alm: AlmResult
    rules: DividendRules
    bermuda: Dict[str, Any]
    workers: int

    def run(self, memory: Dict) -> DistributableResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReserveLeft)                       # `pay_dividends` says so once, with the names of the blocks
            return project_distributable_earnings(self.alm, self.rules, workers=self.workers, **self.bermuda)


def pay_dividends(result: CompanyResult, workers: int = 1) -> CompanyResult:
    """The same company paying out what it holds above its target every December 31 (Steps D1 to
    D7), in each regime it was run under: every block on its own, and the company."""
    if result.bermuda_years is not None:
        raise ValueError("Dividends are measured at every year-end: run the company without bermuda_years.")
    company, count = result.company, resolve_workers(workers)
    regimes = {}
    for regime, view in result.regimes.items():
        rules = replace(company.dividends, basis=regime)
        tasks = {name: _DividendTask(alm, rules, {} if regime == "us" else {
            "best_estimate": result.best_estimates[name], "block": company.blocks[name], "bscr": company.bscr},
            max(count // len(view.alm), 1)) for name, alm in view.alm.items()}
        with Workers(min(count, len(tasks))) as pool:
            each = pool.run(tasks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReserveLeft)
            whole = combine_distributable(each, company.rbc if regime == "us" else company.bscr, workers=count, statutory=company.rbc)
        regimes[regime] = RegimeResult(regime, {name: r.alm for name, r in each.items()},
                                       {**{name: r.capital for name, r in each.items()}, COMPANY: whole.capital}, {**each, COMPANY: whole})
    left = {name: r.reserve_left for name, r in next(iter(regimes.values())).dividends.items() if r.reserve_left > RESERVE_LEFT}
    if left:
        warnings.warn(f"The run ends after {company.years} years with much of the opening reserve still held: "
                      f"{', '.join(f'{name} {share:.0%}' for name, share in left.items())}. Surplus is released there and later profit is left out. "
                      "Project more years (`years` in company.json, or `--years`) if that matters.", ReserveLeft, stacklevel=3)
    return replace(result, regimes=regimes, before_dividends=result)


__all__ = ["COMPANY", "Block", "Company", "CompanyResult", "RegimeResult", "pay_dividends", "run_companies", "run_company"]
