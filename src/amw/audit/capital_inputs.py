"""
amw.audit.capital_inputs
========================
**The input sheets of the two capital workbooks: the regulator's factors, and what each asset is and is held at.**

Inputs : a regulator's factors (`amw.assumptions.factor_table`), and every block's assets in one regime.
Calc   : in Excel, only what makes the inputs easy to read: the change in a factor from the band before, the factors that the choices pick,
         and rows of assets added up when a block has very many.
Outputs: - `Factors`: the sheets `Factors` and `Factors in use`, and the formulas that read them;
         - `Assets`: the sheet `Assets`, and one with their balance at every year-end.

Upstream  : `amw.assumptions.factor_table`; `amw.assets.rbc` (each asset's balance by date); `amw.runner.alm`; `company_sheets`.
Downstream: `us_capital`, `bermuda_capital`.
Back-trace: `docs/formula-map.md` Steps R1 and B1; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from amw.assets import default_strategy
from amw.assets.engine.base import CASH_ROW_ID, PURCHASE_ROW_PREFIX
from amw.assets.ratings import AGENCY_BSCR_RATING, RATING_SCALE
from amw.assets.rbc import asset_rows, balances_at
from amw.assumptions.factor_table import FactorTable
from amw.runner.alm import AlmResult, operating_cash_flow

from .company_sheets import Dates
from .sheets import Book, Grid, Listed, NotCovered, as_name
from .step_sheets import TOP, Col, Columns, Part, StepSheet

#: How many of a block's largest holdings have a row of their own. The rest are added up by class and rating.
HOLDINGS_LISTED = 150
#: Empty rows on the `Assets` sheet for assets to add.
SPARE_ASSETS = 10
#: The columns of the `Assets` sheet that say what an asset is, with a width for each; those that only the US formula reads; and what a group of
#: holdings has in common.
ASSET_COLUMNS = {"block": 22, "asset_id": 30, "asset_class": 16, "sector": 22, "rating": 10, "naic_designation": 17, "issuer": 24, "names": 20,
                 "repaid_from": 20}
_US_ONLY = ("naic_designation", "repaid_from")
_ALIKE = ["asset_class", "sector", "rating", "naic_designation"]


# ---------------------------------------------------------------------------
# The regulator's factors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Pick:
    """A factor, or one by bands, that a choice picks from two: the name formulas use for it, what it is for, the name of the choice, and the group
    and item of the factor when the choice is "yes" and when it is "no"."""

    name: str
    label: str
    choice: str
    yes: str
    no: str


class Factors:
    """The `Factors` sheet: the regulator's table for one year-end, and the rating scale.

    A factor that formulas use on its own has a name: `F_` and its group and item. Factors that change with an amount or an age
    have a row for each band, and names for where the bands start (`Over_`), their factors (`Band_`) and the change from the
    band before (`Step_`). `by_class` are the groups an asset's class and rating pick from. Groups in `left_out` are not on the sheet."""

    def __init__(self, book: Book, table: FactorTable, by_class: Sequence[str], source: str, left_out: Sequence[str] = ()) -> None:
        rows, self.book = table.table[~table.table["group"].isin(left_out)], book
        rows = pd.concat([own for _, own in rows.groupby("group", sort=False)], ignore_index=True)                     # a group's rows stand together
        taxed, n = "tax_share" in rows, len(rows)
        ws = book.sheet("Factors", "input", f"The regulator's factors for year-end {table.year}, and the rating scale.", source,
                        (26, 34, 16, 12, 12, 38, 14, 62, 4, 12, 12, 16, 14))
        book.headings(ws, TOP - 1, ["Group", "Item", "For amounts over ($), or from", "Factor",
                                    "Share of the tax rate it is relieved of" if taxed else "",
                                    "Group and item", "Change from the band before", "Names in formulas"])
        ws.set_row(TOP - 1, 54)
        over, factor, key, change = (Grid("Factors", TOP, left, n) for left in (2, 3, 5, 6))
        for j, (name, kind) in enumerate((("group", "text"), ("item", "text"), ("over", "dollars"), ("factor", "factor"),
                                          *([("tax_share", "percent")] if taxed else []))):
            book.values(ws, Grid("Factors", TOP, j, n), rows[name].replace("", None).tolist(), kind)
        for name, cells in (("Factor_group", Grid("Factors", TOP, 0, n)), ("Factor_key", key), ("Factor_over", over), ("Factor_value", factor),
                            ("Factor_change", change),
                            *([("Factor_tax_share", Grid("Factors", TOP, 4, n))] if taxed else [])):
            book.name(name, cells.block())
            ws.write_string(TOP - 2, cells.left, name, book.words)
        names = [as_name(f"{g}_{i}" if i else g) for g, i in zip(rows["group"], rows["item"])]
        self.keys = [f"{g}|{i}" for g, i in zip(rows["group"], rows["item"])]
        self._bands = {name: names.count(name) for name in names}
        for i, (name, group) in enumerate(zip(names, rows["group"])):
            book.formula(ws, TOP + i, 5, f'{Grid("Factors", TOP, 0).at(i)}&"|"&{Grid("Factors", TOP, 1).at(i)}')
            book.formula(ws, TOP + i, 6, f"{factor.at(i)}-IF({key.at(i)}={key.at(i - 1)},{factor.at(i - 1)},0)", book.format("factor"))
            if group not in by_class and names.index(name) == i:
                last = i + self._bands[name] - 1
                book.name(f"F_{name}", factor.at(i, fix="rc"))
                if last > i:
                    for prefix, column in (("Over", over), ("Band", factor), ("Step", change)):
                        book.name(f"{prefix}_{name}", column.down(0, i, last))
                ws.write_string(TOP + i, 7, f"F_{name}" + (f", Over_{name}, Band_{name}, Step_{name}" if last > i else ""))
        for heading, words, cells in (("Group and item", "What an asset's own is looked up in.", key),
                                      ("Change from the band before", "Factor - the factor of the row above, when that is the same group and item.",
                                       change)):
            at = Grid("Factors", TOP + (cells is change), cells.left)
            text = 'A7 & "|" & B7' if cells is key else "D8 - IF(F8 = F7, D7, 0)"
            book.lists(Listed(heading, words, at, text))
        for group in dict.fromkeys(rows["group"]):
            own = rows.index[rows["group"] == group]
            book.takes(f"Factors.{group}", f"Factors: {group}", Grid("Factors", TOP + own[0], 0, len(own), 5 if taxed else 4))
        self._scale(ws, 9)
        ws.freeze_panes(TOP, 2)

    def _scale(self, ws: Any, left: int) -> None:
        """The rating scale: a rating in either notation, its NAIC designation and its BSCR rating."""
        rows = [*((rating, moodys or None, naic, bscr) for rating, moodys, _, naic, bscr in RATING_SCALE), ("AGENCY", None, None, AGENCY_BSCR_RATING)]
        cells = Grid("Factors", TOP, left, len(rows), 4)
        self.book.headings(ws, TOP - 1, ["Rating: S&P, Fitch", "Moody's", "NAIC designation", "BSCR rating"], left)
        self.book.values(ws, cells, rows)
        for j, name in enumerate(("Rating_scale", "Rating_moodys", "Rating_naic", "Rating_bscr")):
            self.book.name(name, cells.down(j))
            ws.write_string(TOP - 2, left + j, name, self.book.words)
        self.book.takes("Rating scale", "Factors: rating scale", cells)

    def in_use(self, picks: Sequence[Pick]) -> None:
        """The sheet `Factors in use`: the factors that a choice picks, by the names formulas use: `F_`, and by bands `Over_` and `Step_`."""
        rows = [(pick, band) for pick in picks for band in range(1, self.keys.count(pick.yes) + 1)]
        for pick in picks:
            if self.keys.count(pick.yes) != self.keys.count(pick.no):
                raise NotCovered(f"{pick.yes} and {pick.no} have different numbers of bands in the regulator's table.")
        sheet = StepSheet(self.book, "Factors in use", "The factors that depend on a choice: the ones it picks.", "", "Row", (
            Part("What for", "", (
                Col("what", "Used for", "label", "", "", width=44), Col("yes", "Group and item when the choice is yes", "label", "", "", width=36),
                Col("no", "Group and item when it is no", "label", "", "", width=36), Col("band", "Band", "integer", "", ""))),
            Part("The one picked", "", (
                Col("row", "Row of Factors", "integer", "The row of its first band there, and so many bands on.",
                    lambda row: f'MATCH(IF({rows[row][0].choice}="yes",{{yes}},{{no}}),Factor_key,0)+{{band}}-1'),
                Col("over", "For amounts over ($)", "dollars", "From Factors.", "INDEX(Factor_over,{row})"),
                Col("factor", "Factor", "factor", "From Factors.", "INDEX(Factor_value,{row})"),
                Col("change", "Change from the band before", "factor", "From Factors.", "INDEX(Factor_change,{row})"),
                Col("names", "Names in formulas", "label", "", "", width=52)))), len(rows), start=1)
        first = {pick.name: next(i for i, (one, _) in enumerate(rows) if one is pick) for pick in picks}
        names = []
        for pick in picks:
            top, bands = first[pick.name], self.keys.count(pick.yes)
            self.book.name(f"F_{pick.name}", sheet.grids["factor"].at(top, fix="rc"))
            if bands > 1:
                self.book.name(f"Over_{pick.name}", sheet.grids["over"].down(0, top, top + bands - 1))
                self.book.name(f"Step_{pick.name}", sheet.grids["change"].down(0, top, top + bands - 1))
            self._bands[pick.name] = bands
            names += [f"F_{pick.name}" + (f", Over_{pick.name}, Step_{pick.name}" if bands > 1 else ""), *[None] * (bands - 1)]
        for key, values in (("what", [pick.label for pick, _ in rows]), ("yes", [pick.yes for pick, _ in rows]),
                            ("no", [pick.no for pick, _ in rows]),
                            ("band", [band for _, band in rows]), ("names", names)):
            sheet.fill_in(key, values)
        sheet.write()

    def average(self, name: str, size: str) -> str:
        """The average factor over the bands that `size` fills; the first band's when it is nothing. Each band adds what is over its start times the
        change in the factor there."""
        if self._bands[name] == 1:
            return f"F_{name}"
        return f"IF({size}>0,SUMPRODUCT(({size}>Over_{name})*({size}-Over_{name})*Step_{name})/{size},F_{name})"


# ---------------------------------------------------------------------------
# The assets
# ---------------------------------------------------------------------------

class Assets:
    """The sheet `Assets`, with what each asset of every block is, and those with an amount for each at every year-end of every scenario.

    `name_of` is the engine's rule for the name an asset counts under, and names in `always` have rows of their own. `repaid` gives the months and
    prices an asset could be repaid at, which the US formula asks for. Afterwards `given` has the columns of `Assets`, and `count` how many rows
    there are."""

    def __init__(self, book: Book, runs: Mapping[str, AlmResult], of: Dates, balance: str, name_of: Callable[[pd.DataFrame], pd.Series],
                 always: Set[str],
                 repaid: Optional[Callable[[AlmResult], pd.DataFrame]] = None) -> None:
        self.book, self.of = book, of
        what, self._held, self._back = self._every_asset(runs, balance, name_of, always, repaid)
        self.count = len(what) + SPARE_ASSETS
        columns = {name: width for name, width in ASSET_COLUMNS.items() if repaid or name not in _US_ONLY}
        ws = book.sheet("Assets", "input", "Every asset of the opening inventories, what is bought during the projection, and cash.",
                        f"A block's {HOLDINGS_LISTED} largest holdings, and those of any name among the ten largest, have a row each; the rest are "
                        "added up by class and rating. A row that stands for no name, or for many, is not among the ten largest. Add assets in the "
                        "empty rows.", tuple(columns.values()))
        headings = {"block": "Block", "names": "Names it stands for", "repaid_from": "Can be repaid from month"}
        book.headings(ws, TOP - 1, [headings.get(name, name) for name in columns])
        self.given = Columns({name: Grid("Assets", TOP, j, self.count) for j, name in enumerate(columns)})
        for name, cells in self.given.grids.items():
            values = what[name].replace("", None).tolist() + [None] * SPARE_ASSETS
            book.values(ws, cells, values, "integer" if name in ("names", "repaid_from") else "text")
            book.takes(f"Assets.{name}", f"Assets: {headings.get(name, name)}", cells)
        ws.freeze_panes(TOP, 2)

    def amounts(self, sheet: str, holds: str) -> Columns:
        """A sheet with the assets' balances: a column for every year-end of every scenario, read a row at a time."""
        return self._amounts(sheet, holds, self._held)

    def repayments(self, sheet: str, holds: str) -> Columns:
        """The same with what they would be repaid at."""
        assert self._back is not None
        return self._amounts(sheet, holds, self._back)

    def _amounts(self, sheet: str, holds: str, values: np.ndarray) -> Columns:
        D, book = len(self.of.dates), self.book
        ws = book.sheet(sheet, "input", holds, widths=(22, 30, *[14] * self.of.by_block))
        cells = Grid(sheet, TOP, 2, self.count, self.of.by_block)
        book.headings(ws, TOP - 1, ["Block", "asset_id"])
        for s, scenario in enumerate(self.of.scenarios):
            ws.write_string(TOP - 2, 2 + s * D, scenario, book.format("text", bold=True))
            for d, date in enumerate(self.of.dates):
                book.value(ws, TOP - 1, 2 + s * D + d, date, book.format("date", bold=True, bottom=1, bg_color="#E8EDF0"))
        for i in range(self.count):
            for j, name in enumerate(("block", "asset_id")):
                own = self.given.grids[name].at(i)
                book.formula(ws, TOP + i, j, f'IF({own}="","",{own})')
        book.values(ws, cells, np.vstack([values, np.full((SPARE_ASSETS, cells.columns), np.nan)]), "dollars")
        book.takes(sheet, sheet, cells)
        ws.freeze_panes(TOP, 2)
        return Columns({"by_date": cells})

    def _every_asset(self, runs: Mapping[str, AlmResult], balance: str, name_of: Callable[[pd.DataFrame], pd.Series], always: Set[str],
                     repaid: Optional[Callable[[AlmResult], pd.DataFrame]]) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
        """Every block's assets, their balances and what they would be repaid at: `(assets, scenarios x year-ends)`."""
        kept: List[pd.DataFrame] = []
        held, back, months = [], [], self.of.months
        for block, run in runs.items():
            rows = asset_rows(run.asset_inventory, (run.inputs["strategy"] or default_strategy()).templates)
            values, amounts = [], []
            prices = repaid(run) if repaid else None
            for scenario in self.of.scenarios:
                result = run.assets[scenario]
                own = balances_at(result, rows["asset_id"], months, balance)
                own.loc[CASH_ROW_ID] -= operating_cash_flow(result, run.inputs.get("dividends",
                                                                                   {}).get(scenario))[months]     # after the balance sheet
                values.append(own.to_numpy())
                if prices is not None:
                    par = balances_at(result, prices.index, months, "par_outstanding").to_numpy()
                    amounts.append(pd.DataFrame(prices[list(months)].to_numpy() * par, index=prices.index).reindex(rows["asset_id"]).to_numpy())
            bought = rows["asset_id"].str.startswith(PURCHASE_ROW_PREFIX).to_numpy()
            first = np.full(len(rows), np.nan) if prices is None else prices["first"].reindex(rows["asset_id"]).to_numpy()
            table = rows.assign(block=block, names=np.where(bought, 0, 1), repaid_from=first)
            if not repaid:
                table["naic_designation"] = ""
            table, values, amounts = _listed(table, np.hstack(values), np.hstack(amounts) if amounts else None, months, name_of(rows), always)
            kept.append(table[list(ASSET_COLUMNS)]), held.append(values), back.append(amounts)
        return pd.concat(kept, ignore_index=True), np.vstack(held), np.vstack(back) if repaid else None


def _listed(table: pd.DataFrame, held: np.ndarray, back: Optional[np.ndarray], months: np.ndarray, name: pd.Series,
            always: Set[str]) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
    """One block's assets with a row for each holding of its largest names and of the names in `always`, and the others added up by
    class and rating. Cash and what is bought during the projection have rows of their own too. `name` is what each counts under.

    A row that stands for many has as its repayment amount its book value less what each of them is above its own, so that the
    charge on callable assets is theirs. A name with assets in several rows is counted in the first."""
    holding = ((table["names"] > 0) & (table["asset_class"] != "cash")).to_numpy()
    with_name = pd.DataFrame(held).groupby(name.to_numpy()).transform("sum").max(axis=1).to_numpy()
    largest_first = np.argsort(np.where(holding, -with_name, np.inf), kind="stable")
    alone = ~holding | name.isin(always | set(name[largest_first[: min(HOLDINGS_LISTED, holding.sum())]])).to_numpy()
    if alone.all():
        return table, held, back
    if back is not None:
        due = np.tile(months, held.shape[1] // len(months)) >= table["repaid_from"].fillna(np.inf).to_numpy(dtype=float)[:, None]
        above = np.where(due, np.maximum(held - np.nan_to_num(back), 0.0), 0.0)
    rows, totals, amounts, counted = [table[alone]], [held[alone]], [None if back is None else back[alone]], set()
    for kind, members in table[~alone].groupby(_ALIKE, sort=False).groups.items():
        same, new = dict(zip(_ALIKE, kind)), set(name[members]) - counted
        counted |= new
        rows.append(pd.DataFrame([{**same, "block": table["block"].iloc[0],
                                   "asset_id": f"{len(members)} other {same['asset_class']} {same['rating']} {same['sector']}".strip(),
                                   "issuer": "", "names": len(new), "repaid_from": np.nan if back is None else 0.0}]))
        totals.append(held[members].sum(axis=0, keepdims=True))
        amounts.append(None if back is None else totals[-1] - above[members].sum(axis=0, keepdims=True))
    return pd.concat(rows, ignore_index=True), np.vstack(totals), None if back is None else np.vstack(amounts)


__all__ = ["Assets", "Factors", "Pick"]
