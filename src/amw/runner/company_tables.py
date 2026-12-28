"""
amw.runner.company_tables
=========================
**Step C4 — a company's results as tables, for the dashboard, Excel or another program.**

Inputs : a company's results (`run_company`), and with them any what-ifs (`run_what_ifs`).
Calc   : none of its own: every statement line, diversification figure and what-if is laid out in
         rows, one number to a row where the columns would differ.
Outputs: a folder of parquet files and an `about.json`, by default `output/companies/<name>-<valuation date>/`:

           about              what was run: blocks, scenarios, regimes, dates
           statements         every line of every statement, by regime, block, scenario and year
           checks             whether the statements reconcile (Step F4)
           diversification    company, by_block, pairs and sources (Steps V1-V3), and sizes (Step V4)
           what_ifs           each what-if's figures (Step W2)
           dividends          every block's year-ends with what it pays (`capital_table`, Steps D1-D7)
           policies, assets   every block's cash flows, reserves and assets by feature and year (Step C5)

Upstream  : `company`, `statements`, `diversification`, `what_if`, `distributable`, `by_feature`.
Downstream: the dashboard's Company, Dividends, Projection and Assets pages.
Back-trace: `docs/formula-map.md` Step C4.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from amw.core import repo_root
from amw.runner.by_feature import assets_by_feature, policies_by_feature
from amw.runner.company import COMPANY, CompanyResult
from amw.runner.distributable import capital_table
from amw.runner.diversification import diversification, size_sensitivity
from amw.runner.statements import financial_statements, reconcile
from amw.runner.what_if import WhatIfResults


#: The tables that a run has only when asked to.
_ASKED_FOR = ("what_ifs", "dividends")


def default_company_output(name: str, valuation_date: str) -> Path:
    """`<repo>/output/companies/<name>-<valuation date>`, with the name in lower case and a hyphen for whatever is not a letter or a
    figure. One valuation's results never take the place of another's."""
    company = re.sub(r"[\W_]+", "-", name.lower()).strip("-") or COMPANY
    return repo_root() / "output" / "companies" / f"{company}-{valuation_date}"


def check_output(folder: Union[str, Path]) -> Path:
    """Refuse a folder that has files other than a run's results: a run writes `policies` and `assets`, which a company's own could be called."""
    folder = Path(folder)
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"{folder} is a file. Give the results a folder.")
    if folder.exists() and not (folder / "about.json").exists() and any(path.is_file() for path in folder.iterdir()):
        raise ValueError(f"{folder} has files that are not a run's results. Give the results a folder of their own.")
    return folder


def statements_table(result: CompanyResult) -> pd.DataFrame:
    """Every line of every statement: one row for each regime, block, scenario, year, statement and
    line, with the line's place in the statement and whether it is a total and in dollars."""
    pieces: List[pd.DataFrame] = []
    for regime, view in result.regimes.items():
        for name in view.capital:
            s = financial_statements(result, regime, name)
            for statement, lines in s.lines.items():
                for place, line in enumerate(lines):
                    pieces.append(s.frame[["scenario", "year", "month"]].assign(
                        regime=regime, block=name, statement=statement, place=place, line=line.column, label=line.label, total=line.total,
                        dollars=line.dollars, value=s.frame[line.column].to_numpy(dtype=float)))
    return pd.concat(pieces, ignore_index=True)


def diversification_tables(result: CompanyResult) -> Dict[str, pd.DataFrame]:
    """Steps V1 to V4 for every regime: `company`, `by_block`, `pairs`, `sources` and `sizes`."""
    out: Dict[str, List[pd.DataFrame]] = {name: [] for name in ("company", "by_block", "pairs", "sources", "sizes")}
    for regime in result.regimes:
        found = diversification(result, regime)
        for name in ("company", "by_block", "pairs", "sources"):
            out[name].append(getattr(found, name).assign(regime=regime))
        out["sizes"] += [size_sensitivity(result, regime, block).assign(regime=regime) for block in result.blocks]
    return {name: pd.concat(tables, ignore_index=True) for name, tables in out.items()}


def what_if_table(what_ifs: WhatIfResults) -> pd.DataFrame:
    """Every figure of every what-if (Step W2), for each regime, block, scenario and year-end."""
    views = next(iter(what_ifs.results.values())).regimes
    return pd.concat([what_ifs.figures(regime, name).melt(["what_if", "scenario", "year", "month"],
                                                          var_name="figure").assign(regime=regime, block=name)
                      for regime, view in views.items() for name in view.capital], ignore_index=True)


def about(result: CompanyResult) -> Dict[str, Any]:
    """What was run."""
    company = result.company
    return {"name": company.name, "valuation_date": company.valuation_date, "years": company.years, "blocks": result.blocks,
            "scenarios": list(company.scenarios), "regimes": list(result.regimes), "dividends": result.before_dividends is not None}


def write_company(result: CompanyResult, what_ifs: Optional[WhatIfResults] = None, folder: Optional[Union[str, Path]] = None,
                  workers: int = 1) -> Path:
    """Write a company's tables to `folder` (`None`: `default_company_output`), in place of an earlier run's, and give back where. `workers`
    project the blocks again by feature (Step C5)."""
    folder = check_output(default_company_output(result.company.name, result.company.valuation_date) if folder is None else folder)
    tables = {"statements": statements_table(result), "checks": reconcile(result), "policies": policies_by_feature(result, workers),
              "assets": assets_by_feature(result),
              **{f"diversification_{name}": table for name, table in diversification_tables(result).items()}}
    if what_ifs is not None:
        tables["what_ifs"] = what_if_table(what_ifs)
    if result.before_dividends is not None:
        tables["dividends"] = capital_table({name: [view.dividends[name] for view in result.regimes.values()] for name in (*result.blocks, COMPANY)})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "about.json").write_text(json.dumps(about(result), indent=2) + "\n", encoding="utf-8")
    for name in _ASKED_FOR:
        if name not in tables:
            (folder / f"{name}.parquet").unlink(missing_ok=True)                                          # an earlier run's
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
    return folder


__all__ = ["about", "check_output", "default_company_output", "diversification_tables", "statements_table", "what_if_table", "write_company"]
