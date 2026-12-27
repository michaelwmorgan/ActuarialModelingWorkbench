"""
amw.runner.what_if
==================
**Steps W1-W2 — what a change in assumptions, markets or business mix does to a company, in each regime.**

Inputs : a company's results (`amw.runner.company.run_company`), and the changes to try: a `WhatIf`
         each, such as mortality 10% lower, rates up 1% at once, or a block half as large again.
Calc   : Step W1: each change makes a new `Company`, and only the blocks it touches are projected
         again.
         Step W2: the results are laid side by side: surplus or capital, the requirement, the ratio,
         net income since the valuation date, what diversification saves, and with dividends the
         value of the business.
Outputs: `WhatIfResults`: every company's full results, and a table of the figures above.

Upstream  : `company`, `statements`, `diversification`.
Downstream: the Company page of the dashboard and `examples/`.
Back-trace: `docs/formula-map.md` Steps W1-W2.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union, get_type_hints

import pandas as pd

from amw.assets import GRADED_SPREAD_WIDENING, AssetShock
from amw.core import PolicyExpense, assumption_multiples
from amw.core.limits import CHANGE, MULTIPLE, check_limits
from amw.runner.company import COMPANY, Block, Company, CompanyResult, run_companies
from amw.runner.company_files import RULES, check_settings, read_options, read_rules, read_settings, reading
from amw.runner.diversification import MEASURES
from amw.runner.statements import financial_statements

#: The name the company as it stands goes under in the tables.
AS_IS = "as it stands"


@dataclass(frozen=True)
class WhatIf:
    """One change to a company, or several made together.

    Parameters
    ----------
    name
        What to call it in the tables.
    assumptions
        Multiples of best estimate assumptions, by name (`amw.core.AssumptionType`):
        `{"mortality": 0.9}` is 10% fewer deaths, `{"incidence": 1.1}` 10% more new claims.
        They come on top of any multiple a block already has. Statutory reserves are locked in
        and do not change with them.
    mortality_improvement
        How much faster mortality falls, a year.
    expenses, expense_inflation
        A multiple of the cost of looking after policies and settling claims (not of commissions),
        and what is added to its yearly growth.
    size
        A multiple of the blocks' policies and assets.
    cover
        The assets as a multiple of the opening reserve, instead of the block's own.
    blocks
        The blocks all of the above apply to. `None`: every one.
    market
        A shock to every economic scenario from the valuation date on, today's curve included.
    settings
        Other choices of the company's, by the name `Company` has for them: `{"income_tax": None}`,
        `{"rbc": RbcRules(target_ratio=7.0)}`.
    change
        Anything else: a function that takes the company and gives back the changed one
        (`Company.with_block`, `dataclasses.replace`).
    """

    name: str
    assumptions: Mapping[str, float] = field(default_factory=dict)
    mortality_improvement: float = 0.0
    expenses: float = 1.0
    expense_inflation: float = 0.0
    size: float = 1.0
    cover: Optional[float] = None
    blocks: Optional[Sequence[str]] = None
    market: Optional[AssetShock] = None
    settings: Mapping[str, Any] = field(default_factory=dict)
    change: Optional[Callable[[Company], Company]] = None

    def __post_init__(self) -> None:
        assumption_multiples(self.assumptions)
        check_limits(self, {"mortality_improvement": CHANGE, "expense_inflation": CHANGE, "expenses": MULTIPLE, "size": MULTIPLE})
        if self.size == 0:
            raise ValueError("`size` must be above 0.")
        if self.name == AS_IS:
            raise ValueError(f"{AS_IS!r} is the company without any change.")

    def apply(self, company: Company) -> Company:
        """The changed company. A block the change does not touch is the same object, so its
        results can be used again."""
        with reading(f"What-if {self.name!r}"):
            return self._changed(company)

    def _changed(self, company: Company) -> Company:
        out = replace(company, **self.settings) if self.settings else company
        if self.market is not None:
            # FORMULA-MAP: Step W1 — a market shock moves every economic scenario from today on: its curve, spreads and default rates.
            out = replace(out, scenarios={name: replace(self.market.apply(path), name=path.name) for name, path in out.scenarios.items()})
        unknown = sorted(set(self.blocks or ()) - set(company.blocks))
        if unknown:
            raise ValueError(f"the company has no block {unknown}. It has {list(company.blocks)}.")
        for name in self.blocks or company.blocks:
            changes = self._block_changes(out.blocks[name], int(company.valuation_date[:4]))
            if changes:
                out = out.with_block(name, **changes)
        return out if self.change is None else self.change(out)

    def _block_changes(self, block: Block, valuation_year: int) -> Dict[str, Any]:
        """What the liability-side changes make of one block."""
        out: Dict[str, Any] = {}
        basis = block.basis
        if self.assumptions or self.mortality_improvement:
            # FORMULA-MAP: Step W1 — an assumption's rates x its multiple; mortality also x (1 - improvement)^(years from the valuation date).
            basis = replace(basis.stressed(basis.name, assumption_multiples(self.assumptions)),
                            mortality_improvement=basis.mortality_improvement + self.mortality_improvement)
        if (self.expenses != 1.0 or self.expense_inflation) and basis.policy_expense is not None:
            basis = replace(basis, policy_expense=self._expense(basis.policy_expense, valuation_year))
        if basis is not block.basis:
            out["basis"] = basis
        if self.size != 1.0:
            # FORMULA-MAP: Step W1 — a block at another size: its policies' count, its assets and its amounts from past years x the size.
            out["model_points"] = block.model_points.assign(count=block.model_points["count"] * self.size)
            held = [c for c in ("par", "book_value", "tax_basis") if c in block.assets]
            out["assets"] = block.assets.assign(**{c: block.assets[c] * self.size for c in held})
            out.update({k: getattr(block, k) * self.size for k in ("prior_year_premium", "prior_year_claims", "opening_imr")
                        if getattr(block, k) is not None})
            if block.opening_acquisition_expense is not None:
                out["opening_acquisition_expense"] = {year: x * self.size for year, x in block.opening_acquisition_expense.items()}
        if self.cover is not None:
            out["cover"] = self.cover
        return out

    def _expense(self, expense: PolicyExpense, valuation_year: int) -> PolicyExpense:
        """Costs times the multiple, with the faster growth starting at the valuation date."""
        today = expense.per_policy * (1.0 + expense.inflation) ** (valuation_year - expense.base_year if expense.base_year else 0)
        # FORMULA-MAP: Step W1 — expense = today's cost x the multiple x (1 + inflation + what is added)^years.
        return replace(expense, per_policy=today * self.expenses, base_year=None, inflation=expense.inflation + self.expense_inflation,
                       **{k: getattr(expense, k) * self.expenses for k in ("share_of_claims", "share_of_account_value", "share_of_future_benefits")})


def standard_what_ifs() -> List[WhatIf]:
    """One change at a time to each main driver of a life and annuity company."""
    return [
        WhatIf("mortality -10%", {"mortality": 0.9}),
        WhatIf("mortality +10%", {"mortality": 1.1}),
        WhatIf("new claims +10%", {"incidence": 1.1}),
        WhatIf("lapses -20%", {"lapse": 0.8}),
        WhatIf("lapses +20%", {"lapse": 1.2}),
        WhatIf("expenses +10%", expenses=1.1),
        WhatIf("rates +1% at once", market=AssetShock("rates up", rate_shift=0.01)),
        WhatIf("rates -1% at once", market=AssetShock("rates down", rate_shift=-0.01)),
        WhatIf("spreads wider, defaults x2", market=AssetShock("credit", spread_shift=GRADED_SPREAD_WIDENING, default_multiplier=2.0)),
    ]


def read_what_ifs(folder: Union[str, Path]) -> List[WhatIf]:
    """The what-ifs a company's `company.json` lists under `"what_ifs"`, or the standard ones when it
    lists none. Each takes the names of `WhatIf`, with `market` as `{"rate_shift": 0.01, ...}`
    (`amw.assets.AssetShock`) and the company's own settings beside them (`"income_tax": false`)."""
    _, given = read_settings(folder)
    if not given.get("what_ifs"):
        return standard_what_ifs()
    out = []
    for k, one in enumerate(given["what_ifs"], start=1):
        with reading(f"company.json, what-if {one.get('name', k)!r}"):
            out.append(_read_what_if(one))
    _check_names(out)
    return out


def _read_what_if(given: Mapping[str, Any]) -> WhatIf:
    own = {name: kind for name, kind in get_type_hints(WhatIf).items() if name not in ("settings", "change")}
    check_settings(given, {**own, **dict.fromkeys(RULES, Any)}, needed=("name",))
    plain = {name: value for name, value in given.items() if name in own}
    if plain.get("market") is not None:
        with reading("market"):
            plain["market"] = read_options(AssetShock, {"name": given["name"], **plain["market"]})
    return WhatIf(**plain, settings=read_rules(given))


def _check_names(what_ifs: Sequence[WhatIf]) -> None:
    """The results are kept by name."""
    names = [w.name for w in what_ifs]
    if len(set(names)) < len(names):
        raise ValueError(f"Give each what-if a name of its own: {names}.")


def _figures(result: CompanyResult, regime: str, name: str) -> pd.DataFrame:
    """Step W2 for one company: a row for each scenario and year-end."""
    x, view = financial_statements(result, regime, name).frame, result[regime]
    columns = ({"reserves": "total_reserve", "surplus": "surplus", "requirement": "required_capital", "above_requirement": "excess_capital"}
               if regime == "us" else
               {"best_estimate": "best_estimate", "risk_margin": "risk_margin", "capital": "capital", "requirement": "target_capital",
                "above_requirement": "excess_capital"})
    out = x[["scenario", "year", "month"]].assign(**{figure: x[column] for figure, column in columns.items()})
    # FORMULA-MAP: Step W2 — net income = summed over the years since the valuation date.
    out["net_income"] = x.groupby("scenario", sort=False)["net_income"].cumsum()
    if name == COMPANY:
        measure = next(iter(MEASURES[regime]))
        out["diversification"] = sum(part.frame[measure].to_numpy() for part in view.block_capital().values()) - out["requirement"]
    out["ratio"] = x["company_action_ratio" if regime == "us" else "bscr_ratio"]
    if view.dividends:
        values = view.dividends[name].values.groupby("scenario", sort=False)["value_of_business"].agg(lambda v: v.iloc[len(v) // 2])
        out["value_of_business"] = out["scenario"].map(values)
    return out


@dataclass
class WhatIfResults:
    """The company as it stands and under each what-if: full results by name, `AS_IS` first."""

    results: Dict[str, CompanyResult]
    _figures: Dict[Tuple[str, str], pd.DataFrame] = field(default_factory=dict, repr=False)

    def figures(self, regime: str, name: str = COMPANY) -> pd.DataFrame:
        """A row for each what-if, scenario and year-end, in dollars (Step W2). `name` picks a block
        instead of the company.

        US: statutory reserves, surplus, the requirement at the target, what is above it, the RBC
        ratio to company action level, and net income since the valuation date. Bermuda: the best estimate, risk margin,
        economic capital, the requirement, and so on. `diversification` is what the blocks save
        each other. With dividends, `value_of_business` is at the middle discount rate."""
        if (regime, name) not in self._figures:
            every = [_figures(result, regime, name).assign(what_if=label) for label, result in self.results.items()]
            self._figures[(regime, name)] = pd.concat(every, ignore_index=True)
        return self._figures[(regime, name)]

    def table(self, regime: str, scenario: str, year: int, name: str = COMPANY, unit: float = 1.0) -> pd.DataFrame:
        """`figures` at one December 31 of an economic scenario, in `unit` dollars: one row for the
        company as it stands and each what-if."""
        x = self.figures(regime, name)
        x = x[(x["scenario"] == scenario) & (x["year"] == year)]
        if x.empty:
            raise KeyError(f"No year-end {year} in scenario {scenario!r}.")
        x = x[x["month"] == x["month"].max()].drop(columns=["scenario", "year", "month"]).set_index("what_if")
        dollars = x.columns.drop("ratio")
        return x.assign(**{column: x[column] / unit for column in dollars})

    def changes(self, regime: str, scenario: str, year: int, name: str = COMPANY, unit: float = 1.0) -> pd.DataFrame:
        """The same table less the company as it stands."""
        table = self.table(regime, scenario, year, name, unit)
        return table.sub(table.loc[AS_IS]).drop(index=AS_IS)


def run_what_ifs(result: CompanyResult, what_ifs: Optional[Sequence[WhatIf]] = None, workers: int = 1, dividends: bool = False) -> WhatIfResults:
    """The company of `result` under each what-if (by default `standard_what_ifs`), in the regimes
    and at the year-ends it was run in itself. With `dividends` it pays them in every what-if as
    it did in `result`, which repeats each run about five times; without, no one is paid."""
    what_ifs = list(standard_what_ifs() if what_ifs is None else what_ifs)
    if dividends and result.before_dividends is None:
        raise ValueError("What-ifs with dividends need a company that paid them: run_company(dividends=True).")
    as_is = result if dividends else result.before_dividends or result
    _check_names(what_ifs)
    companies = {w.name: w.apply(result.company) for w in what_ifs}
    done = run_companies(companies, tuple(result.regimes), dividends, workers, reuse=result, bermuda_years=result.bermuda_years)
    return WhatIfResults({AS_IS: as_is, **done})


__all__ = ["AS_IS", "WhatIf", "WhatIfResults", "read_what_ifs", "run_what_ifs", "standard_what_ifs"]
