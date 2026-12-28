"""
amw.audit.__main__
==================
**`python -m amw.audit <company>` — the Excel workbooks of a company.**

Inputs : a company's folder, or that of one of its valuation dates (`inputs/companies/<name>` or a path), and the options below.
Calc   : none of its own. For every block it writes the statutory reserves of a few of its policies, by the workbook for its
         product; for long-term care, the projection of those policies too; and the market values of its bonds under the
         company's scenarios. For the company it runs the regimes asked for and writes the capital and the statements in
         each, and the dividends when asked to. When Excel is installed it has every workbook worked out, a reserve
         workbook for each of its policies and scenarios, and says whether it ties to the engine.
Outputs: .xlsx files in `output/companies/<name>-<valuation date>/excel/`.

    python -m amw.audit sample                                       # every workbook but dividends, in both regimes
    python -m amw.audit sample --only whole_life annuity pension     # the reserves of these products
    python -m amw.audit sample --only capital --regimes bermuda
    python -m amw.audit sample --only dividends --regimes us

Upstream  : `amw.runner.company_files` and `amw.runner.company`; `ltc`, `ltc_reserve`, `whole_life_reserve`, `annuity_reserve`,
            `pension_reserve`, `bonds`, `us_capital`, `bermuda_capital`, `statements`, `dividends`, `recalculate`.
Downstream: an actuary with Excel.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from amw.runner.company import Company, CompanyResult, run_company
from amw.runner.company_files import read_company
from amw.runner.company_tables import default_company_output
from amw.runner.distributable import BASES
from amw.runner.liability_scenarios import market_rates

from .annuity_reserve import write_annuity_reserve
from .bermuda_capital import write_bermuda_capital
from .bonds import write_bond_values
from .dividends import write_dividends
from .ltc import write_ltc_projection
from .ltc_reserve import write_ltc_reserve
from .pension_reserve import write_pension_reserve
from .recalculate import excel_is_installed, is_open_elsewhere, recalculate
from .sheets import NotCovered
from .statements import write_statements
from .us_capital import write_us_capital
from .whole_life_reserve import write_whole_life_reserve

#: The kinds of workbook: those of a block, then those that need a run of the company. Dividends need several runs of it, so they are
#: written only when asked for.
OF_A_BLOCK, OF_THE_COMPANY = ("ltc", "whole_life", "annuity", "pension", "bonds"), ("capital", "statements", "dividends")
WITHOUT_ASKING = (*OF_A_BLOCK, "capital", "statements")
#: What makes a policy one of another kind, by product: the ones that are picked have some of each.
KINDS = {
    "ltc": ("status", "benefit_period_months", "elimination_period_months"),
    "whole_life": ("issue_date", "premium_paying_years", "premium_mode", "smoker_status", "gender"),
    "myga": ("renewal", "guarantee_period_years", "has_mva", "tax_qualified", "gender"),
    "prt": ("member_status", "certain_period_years", "survivor_percentage", "lump_sum_share", "early_retirement_reduction", "gender"),
}
#: With more values than this, a column makes only two kinds: filled in or blank.
MOST_VALUES = 6


@dataclass(frozen=True)
class Workbook:
    """A workbook to write: what writes it to a path, and what is to be chosen on its first sheet, one after another, for it to be checked
    at besides what it opens on."""

    write: Callable[[Path], Path]
    trials: Sequence[Mapping[str, Any]] = ()


Workbooks = Dict[str, Workbook]


def _kinds(points: pd.DataFrame, product: str) -> pd.DataFrame:
    """What kind of policy each is, by each column that makes one: a date by its decade."""
    out = {}
    for name in KINDS[product]:
        if name in points:
            column = points[name]
            if pd.api.types.is_datetime64_any_dtype(column):
                column = column.dt.year // 10
            elif column.nunique() > MOST_VALUES:
                column = column.notna()
            out[name] = column.astype("string").fillna("")
    return pd.DataFrame(out, index=points.index)


def some_policies(points: pd.DataFrame, count: int, product: str) -> pd.DataFrame:
    """`count` policies of different kinds, the commonest first: some that have every kind of each column between them, as far as there is room for
    them, then others spread evenly over the rest."""
    kinds = _kinds(points, product)
    how_many = kinds.apply(lambda column: column.map(column.value_counts()))
    rank = how_many.rsub(len(points)).assign(issue_age=points["issue_age"])
    order = rank.sort_values(list(rank.columns), kind="stable").index
    has = pd.get_dummies(kinds.loc[order]).to_numpy(dtype=bool)
    picked: List[int] = []
    missing = np.ones(has.shape[1], dtype=bool)
    while missing.any() and len(picked) < count:
        picked.append(int(has[:, missing].sum(axis=1).argmax()))
        missing &= ~has[picked[-1]]
    others = np.setdiff1d(np.arange(len(order)), picked)
    more = min(count - len(picked), len(others))
    if more > 0:
        picked += others[np.linspace(0, len(others) - 1, more).round().astype(int)].tolist()
    return points.loc[order[sorted(picked)]].reset_index(drop=True)


def _every_choice(points: pd.DataFrame, scenarios: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Every policy, in every scenario, but the first of each, which a workbook opens on."""
    names = points["model_point_id"].astype(str)
    if not scenarios:
        return [{"Chosen_policy": policy} for policy in names][1:]
    return [{"Chosen_policy": policy, "Chosen_scenario": scenario} for policy in names for scenario in scenarios][1:]


def _in_a_file_name(company: Company, name: str) -> str:
    """A block's name with an underscore for what a file's cannot have, and its number where that makes two blocks alike."""
    labels = [re.sub(r"[^\w.-]+", "_", block) for block in company.blocks]
    place = list(company.blocks).index(name)
    return labels[place] if [label.lower() for label in labels].count(labels[place].lower()) == 1 else f"{labels[place]}_{place + 1}"


def _of_a_block(company: Company, name: str, policies: int, months: int) -> Dict[str, Workbooks]:
    """A block's workbooks by kind and file name, each as a function that writes it."""
    block, label = company.blocks[name], _in_a_file_name(company, name)
    product, basis = block.product, block.basis
    out: Dict[str, Workbooks] = {}
    if product.name in KINDS:
        points = some_policies(block.model_points, policies, product.name)
        title = f"{company.name}: {name}, {len(points)} policies"
        rates = {scenario: market_rates(economy) for scenario, economy in company.scenarios.items()}
        each, each_way = _every_choice(points), _every_choice(points, list(rates))
        if product.name == "ltc":
            out["ltc"] = {f"ltc_projection_{label}.xlsx": Workbook(lambda path: write_ltc_projection(path, points, basis, title)),
                          f"ltc_reserve_{label}.xlsx": Workbook(lambda path: write_ltc_reserve(path, points, basis, title), each)}
        elif product.name == "whole_life":
            out["whole_life"] = {f"whole_life_reserve_{label}.xlsx": Workbook(
                lambda path: write_whole_life_reserve(path, points, basis, title, product=product), each)}
        elif product.name == "myga":
            out["annuity"] = {f"annuity_reserve_{label}.xlsx": Workbook(
                lambda path: write_annuity_reserve(path, points, basis, rates, title, product=product), each_way)}
        else:
            out["pension"] = {f"pension_reserve_{label}.xlsx": Workbook(
                lambda path: write_pension_reserve(path, points, basis, rates, title, product=product), each_way)}
    bonds = block.assets[block.assets["asset_class"] == "bond"]
    if len(bonds):
        heading = f"{company.name}: bonds of {name}"
        out["bonds"] = {f"bond_values_{label}.xlsx": Workbook(lambda path: write_bond_values(path, bonds, company.scenarios, months,
                                                                                             company.prepayment, heading))}
    return out


def _of_the_company(result: CompanyResult) -> Dict[str, Workbooks]:
    """The company's workbooks by kind and file name. Capital and statements are of the company before any dividend."""
    capital = {"us": write_us_capital, "bermuda": write_bermuda_capital}
    return {
        "capital": {f"{regime}_capital.xlsx": Workbook(lambda path, regime=regime: capital[regime](path, result.before_dividends or result))
                    for regime in result.regimes},
        "statements": {f"{regime}_statements.xlsx": Workbook(lambda path, regime=regime: write_statements(path, result, regime))
                       for regime in result.regimes},
        "dividends": {f"{regime}_dividends.xlsx": Workbook(lambda path, regime=regime: write_dividends(path, result, regime))
                      for regime in result.regimes},
    }


def _verdict(path: Path, trials: Sequence[Mapping[str, Any]]) -> str:
    """What Excel makes of a workbook, and at which of the choices on its first sheet it does not tie."""
    done = recalculate(path, trials=trials)
    if done.ties:
        of = "policy and scenario" if trials and "Chosen_scenario" in trials[0] else "policy"
        return "ties to the engine" + (f" for every {of} ({len(trials) + 1})" if trials else "")
    at = [", ".join(choice.values()) for choice, said in zip(trials, done.tried) if said != "ties"]
    return f"DIFFERS: see its Check sheet {done.errors or ''}" + (f" for {'; '.join(at[:5])}" if at else "")


def main(arguments: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m amw.audit", description="Write the Excel workbooks that work out a company's results again.")
    parser.add_argument("company", help="a company's folder or its name under inputs/companies/, for its latest valuation date; or "
                                                          "one date's, such as sample/2025-12-31")
    parser.add_argument("--only", nargs="+", choices=(*OF_A_BLOCK, *OF_THE_COMPANY), default=list(WITHOUT_ASKING),
                        help="only these kinds of workbook (default: all but dividends, which take many times as long)")
    parser.add_argument("--blocks", nargs="+", help="reserve and bond workbooks for these blocks only")
    parser.add_argument("--policies", type=int, default=12, help="how many policies a block's reserve workbook has (default 12)")
    parser.add_argument("--months", type=int, default=120, help="how many months ahead bonds are valued (default 120)")
    parser.add_argument("--regimes", nargs="+", choices=BASES, default=list(BASES), help="the regimes for the company's workbooks")
    parser.add_argument("--years", type=int, help="how many years of the company (default: what company.json says)")
    parser.add_argument("--workers", type=int, default=-1, help="worker processes for the run of the company (default: one a core)")
    parser.add_argument("--no-check", action="store_true", help="do not have Excel work the files out")
    chosen = parser.parse_args(arguments)
    try:
        company = read_company(chosen.company)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Nothing was written. {error}") from error
    if chosen.years:
        company = replace(company, years=chosen.years)
    unknown = sorted(set(chosen.blocks or ()) - set(company.blocks))
    if unknown:
        parser.error(f"no block {unknown}: there are {list(company.blocks)}")
    folder, check = default_company_output(company.name, company.valuation_date) / "excel", excel_is_installed() and not chosen.no_check
    print(f"{company.name}: workbooks in {folder}")

    def write(found: Dict[str, Workbooks]) -> int:
        asked_for = [one for kind in chosen.only for one in found.get(kind, {}).items()]
        for file, workbook in asked_for:
            if is_open_elsewhere(folder / file):
                print(f"  {file:45} not written. Another program has it open: close it and run this again.")
                continue
            try:
                path = workbook.write(folder / file)
            except NotCovered as why:
                print(f"  {file:45} not written. {why}")
                continue
            verdict = _verdict(path, workbook.trials) if check else "open it and see its Check sheet"
            print(f"  {file:45} {path.stat().st_size / 1e6:5.1f} MB   {verdict}")
        return len(asked_for)
    count = sum(write(_of_a_block(company, name, chosen.policies, chosen.months)) for name in chosen.blocks or company.blocks)
    if set(OF_THE_COMPANY) & set(chosen.only):
        print("  Running the company, which can take a few minutes...")
        count += write(_of_the_company(run_company(company, chosen.regimes, "dividends" in chosen.only, chosen.workers)))
    if not count:
        print("  Nothing to write: none of these blocks has what a workbook of the kinds asked for is about.")


if __name__ == "__main__":
    main()
