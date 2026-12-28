"""
amw.runner.review
=================
**What a company's files say, before anything is run: the first check on a new set of data.**

Inputs : a company's folder, as `company_files` reads it.
Calc   : for each block, what its policies and assets add up to, to compare with the company's own totals, with the statutory reserve
         and the assets' market value at the valuation date. Then the columns of both files: those that nothing reads, a misspelled
         one say, and those that are missing or blank, with what stands in for them. Last, whether the capital factors of the
         valuation date's year are held, and which holdings' market values do not go with their ratings.
Outputs: a `Review`: `blocks`, `columns` and `factors` as tables, `notes`, and `text()` to read it all.

    python -m amw.runner sample --review

Upstream  : `company_files`; `Product.policy_columns` and `AssetSchema`, which say what a blank is taken as.
Downstream: `python -m amw.runner <company> --review`.
Back-trace: `docs/guide.md`; `docs/data-dictionary.md` (what every column means).
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetSchema, EconomicScenario, opening_values
from amw.core import ModelPointSchema, State, issue_years, months_in_force, run_details, whole_months_between
from amw.core.table_files import as_words, is_blank
from amw.projection import ProjectionEngine
from amw.runner.alm import liability_series
from amw.runner.company import Block, Company
from amw.runner.company_files import likely_misspelled, read_block_files, read_company, read_settings
from amw.runner.liability_scenarios import project_liability_scenarios

#: The findings on a column: one that nothing reads is fine when it is a label, such as a region, and a mistake when it is misspelled.
NOT_READ, NOT_GIVEN, BLANK = "not read", "not in the file, so taken as", "blank, so taken as"
#: How far a holding's spread may be from its rating's, either way, before the review asks whether its terms are right.
FAR_FROM_RATING = 0.02


@dataclass
class Review:
    """What a company's files say.

    `blocks` has a column for each block and a row for each figure, in dollars. `columns` has a
    row for each column of a file worth a look: `finding` is `NOT_READ`, `NOT_GIVEN` or `BLANK`,
    `records` how many rows it touches, and `taken_as` what stands in for it (for one that
    nothing reads, the column it may be a misspelling of). `factors` lists the assumption factors
    that do not apply because the policies lack the column they are by. `notes` says what would
    stop a run, and what to ask the company."""

    company: Company
    blocks: pd.DataFrame
    columns: pd.DataFrame
    factors: pd.DataFrame
    notes: List[str]

    def text(self) -> str:
        """The review as text: the figures in $ millions, then what to look at in each block."""
        shown = self.blocks.copy()
        for row in shown.index[shown.index.str.endswith("($)")]:
            shown.loc[row] = [f"{v / 1e6:,.2f}" for v in shown.loc[row]]
        shown.index = shown.index.str.replace("($)", "($ millions)", regex=False)
        parts = [f"{self.company.name}: what its files say at {self.company.valuation_date}", shown.to_string()]
        for name in self.blocks.columns:
            lines = [str(name)]
            for (file, finding), rows in self.columns[self.columns["block"] == name].groupby(["file", "finding"], sort=False):
                lines.append(_paragraph(f"{file}, {finding}", [_said(row) for row in rows.itertuples()]))
            left_out = self.factors[self.factors["block"] == name]
            if len(left_out):
                lines.append(_paragraph("assumption factors that do not apply", [f"{r.table} (by {r.needs})" for r in left_out.itertuples()]))
            parts.append("\n".join(lines))
        return "\n\n".join(parts + [textwrap.fill(note, 130, break_long_words=False, break_on_hyphens=False) for note in self.notes])


def _said(row) -> str:
    """A column and what stands in for it, or what it may be a misspelling of."""
    if row.finding == NOT_READ:
        return row.column + (f" (is it {row.taken_as}?)" if row.taken_as else "")
    return row.column + (f", {row.records:,} records" if row.finding == BLANK else "") + f": {row.taken_as}"


def _paragraph(heading: str, items: List[str]) -> str:
    return textwrap.fill(f"{heading} - " + "; ".join(items), 130, initial_indent="  ", subsequent_indent="      ", break_long_words=False,
                         break_on_hyphens=False)


def review_company(folder: Union[str, Path]) -> Review:
    """Read a company's folder and say what is in it. Only the first month of each block is projected, for its reserve."""
    path, given = read_settings(folder)
    company = read_company(folder)
    figures, columns, factors, notes = {}, [], [], _missing_factors(company)
    for name, block in company.blocks.items():
        policies, assets = read_block_files(path, given["blocks"][name])
        priced = ~is_blank(assets["market_value"]).to_numpy() if "market_value" in assets else np.zeros(len(assets), dtype=bool)
        figures[name] = _figures(block, company.base_scenario, Path(given["blocks"][name].get("assumption_set") or "the default").name,
                                 left_out=len(policies) - len(block.model_points), priced=int(priced.sum()))
        far = block.assets.loc[priced & (block.assets["spread_adjustment"].abs() > FAR_FROM_RATING).to_numpy(), "asset_id"].astype(str)
        if len(far):
            more = f" and {len(far) - 5} more" if len(far) > 5 else ""
            notes.append(f"{name}: check the rating, coupon and maturity of holdings whose market value takes a spread more than "
                         f"{FAR_FROM_RATING:.0%} away from their rating's: {', '.join(far[:5])}{more}.")
        columns += [{"block": name, "file": "policies", **row} for row in _policy_columns(policies, block)]
        columns += [{"block": name, "file": "assets", **row} for row in _asset_columns(assets)]
        for basis in (block.basis, block.basis.reserve_basis):
            factors += [{"block": name, "basis": basis.name, "table": table, "needs": needs} for table, needs in basis.provider.left_out.items()]
    return Review(company, pd.DataFrame(figures), pd.DataFrame(columns, columns=["block", "file", "column", "finding", "records", "taken_as"]),
                  pd.DataFrame(factors, columns=["block", "basis", "table", "needs"]), notes + _scaled(company))


def _scaled(company: Company) -> List[str]:
    """Which blocks do not have the assets of their files."""
    scaled = [f"{name} ({block.cover:g})" for name, block in company.blocks.items() if block.cover is not None]
    if not scaled:
        return []
    return [f"The run scales the assets of these blocks to a multiple of their reserve, their `cover`: {', '.join(scaled)}. Leave `cover` out to "
            "take the assets as the files have them."]


def _missing_factors(company: Company) -> List[str]:
    """What a run would say if the capital factors of the valuation date's year are not held."""
    out = []
    for regime, rules in (("United States", company.rbc), ("Bermuda", company.bscr)):
        try:
            rules.factors(company.valuation_date)
        except ValueError as error:
            out.append(f"{regime}: {error}")
    return out


def _figures(block: Block, scenario: EconomicScenario, assumption_set: str, left_out: int, priced: int) -> Dict[str, object]:
    """One block's totals, as its files give them and as the run takes them. `left_out` is how many of the file's policies are not in
    force, and `priced` how many holdings have a market value of their own."""
    points, assets = block.model_points, block.assets
    count, amount = points["count"].fillna(1.0).to_numpy(dtype=float), block.amounts(block.product.amount_column)
    first = project_liability_scenarios(points, block.basis, {scenario.name: scenario}, engine=ProjectionEngine(horizon_months=1),
                                        product=block.product, totals=True)[scenario.name]
    reserve, book = float(liability_series(first)["total_reserve"].iloc[0]), float(assets["book_value"].sum())
    years, completed, age = issue_years(points), months_in_force(points) // 12, _ages(points)
    paying = completed < points["premium_paying_years"].fillna(np.inf)
    opening, bonds = opening_values(assets, scenario), assets[assets["asset_class"] != "cash"]

    def average(column: str, weight: str) -> float:
        """Over everything but cash."""
        values = opening["book_yield"].to_numpy()[bonds.index] if column == "book_yield" else bonds[column]
        return float(np.average(values, weights=bonds[weight])) if bonds[weight].sum() > 0 else np.nan
    premium = run_details(first).get("premium_in_prior_year", 0.0) if block.prior_year_premium is None else block.prior_year_premium
    out: Dict[str, object] = {
        "product": block.product.name, "assumption set": assumption_set, "records": f"{len(points):,}", "policies": f"{count.sum():,.0f}",
        "on claim": int((as_words(points["status"]) == State.CLAIM.value).sum()), "lapsed or dead, left out": left_out,
        "issued": "not known" if years is None else f"{years.min()} to {years.max()}",
        "average age": f"{np.average(age[age.notna()], weights=count[age.notna()]):.1f}",
        "issued after the valuation date": int((points["issue_date"] > points["valuation_date"]).sum()),
        "amount in force": block.product.amount_column, "amount in force ($)": float((count * amount).sum()),
        "records with no amount": int((amount <= 0).sum()),
        "annual premium ($)": float((count * block.amounts("annual_premium") * paying).sum()), "premium last year ($)": float(premium),
        "statutory reserve ($)": reserve, "holdings": f"{len(assets):,}", "assets at par ($)": float(assets["par"].sum()), "assets at book ($)": book,
        "assets at market ($)": float(opening["market_value"].sum()), "at the file's market value": f"{priced:,}",
        "average coupon": f"{average('coupon_rate', 'par'):.2%}",
        "average book yield": f"{average('book_yield', 'book_value'):.2%}",
        "average years to maturity": f"{average('maturity_months', 'par') / 12:.1f}",
        "opening IMR ($)": block.opening_imr,
        "past acquisition expense": "estimated" if block.opening_acquisition_expense is None else "given",
        "book value / reserve": f"{book / reserve:.2f}" if reserve > 0 else "no reserve",
        "scaled to": "as they are" if block.cover is None else f"{block.cover:.2f}",
    }
    return out


def _ages(points: pd.DataFrame) -> pd.Series:
    """Ages in years at the valuation date: from the dates of birth where they are given, else the issue age and the years since."""
    ages = points["issue_age"] + months_in_force(points) // 12
    if "date_of_birth" not in points:
        return ages
    born = points["date_of_birth"].notna()
    return ages.mask(born, pd.Series(whole_months_between(points.loc[born, "date_of_birth"], points.loc[born, "valuation_date"]) / 12,
                                     index=points.index[born]))


def _policy_columns(policies: pd.DataFrame, block: Block) -> List[Dict[str, object]]:
    """What to look at in a policy file. The columns read are the product's and any that a table
    of the assumption set is by."""
    readable = dict(block.product.policy_columns)
    for basis in (block.basis, block.basis.reserve_basis):
        library, kind = basis.provider.library, basis.kind.value
        for assumption in library.assumptions(kind):
            for table in (library.table(kind, assumption), *library.modifiers(kind, assumption)):
                readable.update({axis: "" for axis in table.axis_names if axis in policies and axis not in readable})
    known = ModelPointSchema.REQUIRED
    everyone = pd.Series(True, index=policies.index)
    return _findings(policies, known, {column: (everyone, blank) for column, blank in readable.items()})


def _asset_columns(assets: pd.DataFrame) -> List[Dict[str, object]]:
    """What to look at in an asset file: each column in the rows that read it, by class and choice."""
    def text(column: str) -> pd.Series:
        given = assets[column] if column in assets else pd.Series("", index=assets.index)
        return given.astype(str).str.strip().str.lower()

    readable = {}
    for name, column in AssetSchema.OPTIONAL.items():
        rows = text("asset_class").isin(column.classes)
        if column.only:
            rows &= text(column.only[0]).isin(column.only[1:])
        readable[name] = (rows, column.blank or str(column.default))
    return _findings(assets, AssetSchema.REQUIRED, readable)


def _findings(table: pd.DataFrame, known: Iterable[str], readable: Mapping[str, Tuple[pd.Series, str]]) -> List[Dict[str, object]]:
    """The columns of a file worth a look. `readable` has, for each column that is read, the rows it matters
    in and what a blank is taken as."""
    names = [*known, *readable]
    near = likely_misspelled(table.columns, names)
    out = [{"column": c, "finding": NOT_READ, "records": len(table), "taken_as": near.get(c, "")} for c in table.columns if c not in names]
    for column, (rows, taken_as) in readable.items():
        if column not in table:
            touched, finding = int(rows.sum()), NOT_GIVEN
        else:
            cells = table.loc[rows, column]
            touched, finding = int(is_blank(cells).sum()), BLANK
        if touched:
            out.append({"column": column, "finding": finding, "records": touched, "taken_as": taken_as})
    return sorted(out, key=lambda row: (NOT_READ, NOT_GIVEN, BLANK).index(row["finding"]))


__all__ = ["Review", "review_company"]
