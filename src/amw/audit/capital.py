"""
amw.audit.capital
=================
**What the two capital workbooks share: a regime's formula worked out for every set of a company's blocks (Steps C3 and V1-V4).**

Inputs : a company's results in one regime (`amw.runner.company.run_company`).
Calc   : in Excel, on one sheet, `Cases`. It has a row for each set of blocks at a date and a column for each step of the
         capital formula, the same in every row. What a set is charged on is what its blocks are, each times the size
         typed on `Summary`, added up. The rows are each block and the company at every year-end, every set of blocks
         at the year-end chosen, and one block at other sizes. From them come what each block needs alone, what every
         pair saves, each block's average share over all the orders they could come in, and where the saving arises.
Outputs: `CapitalWorkbook`, the parts of a workbook that do not depend on the regime. `us_capital` and
         `bermuda_capital` add their inputs, what a block is charged on and the steps of their formula.

Upstream  : `amw.runner.company`; `amw.runner.diversification` (the engine's figures, for the `Check` sheet); `company_sheets`.
Downstream: `us_capital`, `bermuda_capital`.
Back-trace: `docs/formula-map.md` Steps C3 and V1-V4; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from amw.runner.alm import AlmResult
from amw.runner.company import COMPANY, CompanyResult
from amw.runner.diversification import diversification, size_sensitivity

from .company_sheets import Dates, difference_sheet, engine_sheet, lists_sheet, place_terms
from .input_map import Entry
from .sheets import Book, Comparison, Grid, Listed, largest, tidy
from .step_sheets import TOP, Col, Columns, DatedSheet, Given, NamedCells, Part, StepSheet, Term

#: With more blocks than this the workbook has each block alone, every pair and all but one, and no average shares.
MOST_BLOCKS_IN_EVERY_SET = 6
#: The sizes one block is tried at, to start with.
SIZES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
#: Amounts closer than this count as equal when the ten largest names are picked: the one listed first goes first.
_TIE = "0.000001"
_LARGEST = 10
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class Case:
    """A row of the `Cases` sheet: a set of blocks at a date. `sizes` has a formula for how much of each block is in it, `blocks` their numbers, and
    `place` the date: 0 the one chosen on `Summary`, 1 and up the year-ends in order."""

    row: int
    what: str
    used_for: str
    sizes: Tuple[str, ...]
    blocks: FrozenSet[int]
    place: int


@dataclass(frozen=True)
class Line:
    """A line of the `Summary` sheet: a step of the formula. Blocks' figures are added up if `adds_up`, and what is saved by being in
    one company is shown if `saves`."""

    step: str
    label: str
    kind: str = "dollars"
    adds_up: bool = True
    saves: bool = True


@dataclass(frozen=True)
class Choices:
    """Choices in a regime's formula that belong together: a title, the engine's step that uses them, and the inputs."""

    title: str
    step: str
    inputs: Sequence[Given]


class CapitalWorkbook:
    """Writes one regime's capital workbook for a company. A regime's own class gives the `choices` in its formula, its
    `inputs`, what a block is charged on (`exposures`), the `steps` of the formula and the `sources` of the saving."""

    regime: ClassVar[str] = ""
    #: The steps that are the capital needed at the target, the capital held, and the ratio of the regime.
    requirement: ClassVar[str] = ""
    held: ClassVar[str] = ""
    ratio: ClassVar[str] = ""
    lines: ClassVar[Tuple[Line, ...]] = ()
    #: Columns of `Exposures` that are not added up on `Cases`.
    not_added: ClassVar[Tuple[str, ...]] = ()
    #: The engine's table of what each block has with every name (the table, its column of names, the amount that ranks them), and
    #: the engine's rule for the name an asset counts under.
    names: ClassVar[Tuple[str, str, str]] = ("", "", "")
    name_of: ClassVar[Callable[[pd.DataFrame], pd.Series]]

    def __init__(self, path: Path, result: CompanyResult, title: str, purpose: str, how_to: Sequence[str], sources: Sequence[str],
                 inputs: Sequence[Entry]) -> None:
        view = result[self.regime]
        self.result, self.company = result, result.company
        self.parts, self.whole = view.block_capital(), view.capital[COMPANY]
        self.blocks = list(self.parts)
        self.runs: Dict[str, AlmResult] = dict(zip(self.blocks, view.runs()))
        frame = self.whole.frame
        self.scenarios = list(dict.fromkeys(frame["scenario"]))
        first = frame[frame["scenario"] == self.scenarios[0]]
        self.months = first["month"].to_numpy(dtype=int)
        self.dates = [pd.Timestamp(self.company.valuation_date) if m == 0 else pd.Timestamp(int(y), 12, 31)
                      for m, y in zip(self.months, first["year"])]
        self.B, self.S, self.D = len(self.blocks), len(self.scenarios), len(self.dates)
        self.of = Dates(self.blocks, self.scenarios, self.dates, self.months)
        self.sets = self._sets()
        self.cases = self._list_cases()
        self.book = Book(path, title, purpose, how_to, sources, inputs)

    # -- what a regime fills in ------------------------------------------------

    def choices(self) -> List[Choices]:
        """The choices in the formula."""
        raise NotImplementedError

    def terms(self) -> List[Term]:
        """What is worked out from the choices alone."""
        return []

    def inputs(self) -> None:
        """Writes the regime's input sheets, and the charge on each asset."""
        raise NotImplementedError

    def exposures(self) -> List[Part]:
        """What a block is charged on: columns of the `Exposures` sheet."""
        raise NotImplementedError

    def between(self) -> None:
        """Writes any sheet of the regime's own that reads the exposures and that the formula reads."""

    def steps(self) -> List[Part]:
        """The formula: columns of the `Cases` sheet."""
        raise NotImplementedError

    def sources(self) -> List[Tuple[str, str]]:
        """Step V3: where the saving comes from: a name and a cell for each, in the engine's order."""
        raise NotImplementedError

    def tests(self) -> List[Tuple[StepSheet, str, str]]:
        """Any sheet of the regime's own that reads the cases, a row for each block and the company at every year-end. Gives back what
        the `Check` sheet compares of it: the sheet, the column, and the engine's."""
        return []

    # -- writing it --------------------------------------------------------------

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        summary = book.sheet("Summary", "result",
                             "The capital requirement at one year-end: each block by itself, and all of them in one company ($).",
                             "Choose a scenario and a year-end, and change the size of any block.", (46, *[17] * (self.B + 4)))
        saving = book.sheet("Diversification", "result",
                            "Which blocks lower each other's capital requirement, at the scenario and year-end chosen on Summary ($).",
                            widths=(60, *[17] * max(self.B + 1, 7)))
        by_year = book.sheet("By year", "result", "Capital at every year-end of the scenario chosen on Summary.", widths=(14, *[17] * (self.B + 3)))
        self._summary_choices(summary)
        self._sizes(saving)
        self._choices_sheet()
        lists_sheet(book, (("Scenario", "Scenario_list", self.scenarios, "text"), ("Year-end", "Year_end_list", self.dates, "date"),
                           ("Its month of the projection", "Month_list", self.months, "integer"), ("Block", "Block_list", self.blocks, "text")))
        self.inputs()
        self._exposures_sheet()
        self.between()
        self._cases_sheet()
        more = self.tests()
        self._average_sheet()
        found = self.sources()
        self._summary(summary)
        self._diversification(saving, found)
        self._by_year(by_year)
        self.book.check(self._compare(found, more))
        return book.close()

    # -- the cases -----------------------------------------------------------------

    def _sets(self) -> List[FrozenSet[int]]:
        """The sets of blocks worked out at the year-end chosen: every one, or with many blocks one, two, all but one and all."""
        sizes = range(1, self.B + 1) if self.B <= MOST_BLOCKS_IN_EVERY_SET else sorted({1, 2, self.B - 1, self.B})
        return [frozenset(names) for size in sizes for names in combinations(range(self.B), size)]

    def _list_cases(self) -> List[Case]:
        blocks, everyone, out = self.blocks, frozenset(range(self.B)), []

        def add(what: str, used_for: str, sizes: Sequence[str], members: FrozenSet[int], place: int) -> None:
            out.append(Case(len(out), what, used_for, tuple(sizes), members, place))

        def of(members: FrozenSet[int]) -> List[str]:
            return [f"Size_{b + 1}" if b in members else "0" for b in range(self.B)]
        for members, what in [*((frozenset([b]), blocks[b]) for b in range(self.B)), (everyone, COMPANY)]:
            for place in range(1, self.D + 1):
                add(what, "By year", of(members), members, place)
        for members in self.sets:
            add(COMPANY if members == everyone else " + ".join(blocks[b] for b in sorted(members)), "Diversification", of(members), members, 0)
        for whole in (False, True):
            for k in range(len(SIZES)):
                rest = of(everyone if whole else frozenset())
                add(("Company with one block at another size" if whole else "One block at another size") + f", {k + 1}", "Other sizes",
                    [f"IF(Sized_no={b + 1},INDEX(Sizes,1,{k + 1}),{rest[b]})" for b in range(self.B)], everyone, 0)
        return out

    def by_year_case(self, entity: int, place: int) -> int:
        """The row of a block (or of the company, numbered after them) at a year-end."""
        return entity * self.D + place - 1

    def set_case(self, members: FrozenSet[int]) -> int:
        """The row of a set of blocks at the year-end chosen."""
        return (self.B + 1) * self.D + self.sets.index(members)

    def size_case(self, k: int, whole: bool) -> int:
        """The row of the block tried at size `k`, by itself or in the company."""
        return (self.B + 1) * self.D + len(self.sets) + k + whole * len(SIZES)

    def cell(self, step: str, case: int) -> str:
        """The cell of `Cases` with a step of a case."""
        return self.table.grids[step].at(case)

    def of_company(self, step: str) -> str:
        """A step for the company at the year-end chosen."""
        return self.cell(step, self.set_case(frozenset(range(self.B))))

    def added(self, step: str) -> str:
        """A step for each block by itself at the year-end chosen, added up: their rows on `Cases` are one under another."""
        first, grid = self.set_case(frozenset([0])), self.table.grids[step]
        return f"SUM({grid.at(first)}:{grid.at(first + self.B - 1).split('!')[1]})"

    def of_blocks(self, name: str, sizes: str = "{sizes}") -> Callable[[int], str]:
        """The formula of a case for what its blocks are charged on together: how much of each block is in it, times the block's own amount at the
        date, added up. The blocks are one under another on `Exposures`, date by date."""
        grid = self.charged.grids[name]

        def of_case(row: int) -> str:
            first = self.cases[row].place * self.B
            return f"MMULT({sizes},{grid.at(first)}:{grid.at(first + self.B - 1).split('!')[1]})"
        return of_case

    # -- choices and lists ------------------------------------------------------------

    def _summary_choices(self, ws: Any) -> None:
        self.book.choice(ws, 4, "Scenario", self.scenarios[0], "text", "Scenario", "=Scenario_list")
        self.book.choice(ws, 5, "Year-end", self.dates[0], "date", "Year_end", "=Year_end_list")
        self.book.headings(ws, 7, ["Size of each block", *self.blocks], figures=1)
        ws.write_string(8, 0, "1 is the block as it is, 0 leaves it out, 2 doubles it")
        sizes = Grid("Summary", 8, 1, 1, self.B)
        self.book.values(ws, sizes, [1.0] * self.B, "number")
        for b in range(self.B):
            self.book.name(f"Size_{b + 1}", sizes.at(0, b, "rc"))
        self.book.name("Block_sizes", sizes.block())
        self.book.takes("Size", "Size of each block", sizes)

    def _sizes(self, ws: Any) -> None:
        """The block to try at other sizes, and the sizes: at the top of `Diversification`."""
        self.book.choice(ws, 3, "Block to try at other sizes", self.blocks[0], "text", "Sized_block", "=Block_list")
        ws.write_string(4, 0, "Its sizes, as multiples of what it is", self.book.format("text", bold=True))
        sizes = Grid("Diversification", 4, 1, 1, len(SIZES))
        self.book.values(ws, sizes, list(SIZES), "number")
        self.book.name("Sizes", sizes.block())
        self.book.takes("Sizes", "Sizes to try the block at", sizes)

    def _choices_sheet(self) -> None:
        cells = NamedCells(self.book, "Choices", "input",
                           "The choices in the capital formula, and what they stand for in the tables that formulas read.",
                           headings=("Choice", "Value", "Name", "What it does"))
        for part in self.choices():
            cells.part(part.title, part.step)
            cells.givens(part.inputs)
        cells.part("The choices on Summary and Diversification, as places in the tables")
        cells.terms([
            *place_terms((("Scenario_no", "Number of the scenario chosen", "Scenario", "Scenario_list"),
                          ("Date_no", "Number of the year-end chosen", "Year_end", "Year_end_list"),
                          ("Sized_no", "Number of the block tried at other sizes", "Sized_block", "Block_list"))),
            Term("Blocks", "How many blocks there are", "COUNTA(Block_list)", how="Counted on Lists."),
            Term("Chosen_row", "Row of the scenario and year-end chosen", "Scenario_start+Date_no", how="In a table with a row for each.")])
        if self.terms():
            cells.part("Worked out from the choices in the formula")
            cells.terms(self.terms())

    def ten_largest_names(self) -> Set[str]:
        """Every name that is among the ten largest of some set of blocks at some year-end of some scenario."""
        table, name, amount = self.names
        held = pd.concat([getattr(part, table).assign(block=b) for b, part in enumerate(self.parts.values())], ignore_index=True)
        dates, found = ["scenario", "month"], set()
        for members in self.sets:
            together = held[held["block"].isin(members)].groupby([*dates, name], as_index=False)[amount].sum()
            found |= set(together.sort_values(amount, ascending=False, kind="stable").groupby(dates).head(_LARGEST)[name])
        return found

    # -- the assets --------------------------------------------------------------------------

    def asset_sheet(self, holds: str, parts: Sequence[Part], amounts: Sequence[Part], names: Mapping[str, str], **others: Columns) -> None:
        """The `Asset charges` sheet: a row for each asset. `names` are the names that formulas of other sheets use for some of its columns."""
        first = Part("The asset", "", (Col("block", "Block", "label", "From Assets.", 'IF({asset.block}="","",{asset.block})', width=22),
                                       Col("asset_id", "asset_id", "label", "From Assets.", 'IF({asset.asset_id}="","",{asset.asset_id})', width=30)))
        self.by_asset = DatedSheet(self.book, "Asset charges", holds, "", "No.", (first, *parts), amounts, self.assets.count, self.D, frozen=3)
        self.book.name("Of_year_end", self.by_asset.numbered.block())
        for name, key in names.items():
            self.book.name(name, self.by_asset.grids[key].block())
        self.by_asset.write(asset=self.assets.given, **others)
        self.kth = min(_LARGEST, self.assets.count)

    @staticmethod
    def total_of_assets(name: str, where: str = "") -> str:
        """An amount of `Asset charges` added up over the assets of the row's block at the row's date, or those also `where`."""
        return f"SUMPRODUCT((Asset_block={{block}})*{where + '*' if where else ''}(Of_year_end={{no}})*{name})"

    def names_sheet(self, sheet: str, holds: str, step: str, ranked: str, charge: str, amount: str, again: str) -> None:
        """A sheet with what each block has with every name at each date: the amount that decides which are the ten largest (the
        column `ranked` of `Asset charges`, called `amount`) and what being one of them adds (`charge`, called `again`). A name's assets are added
        up in the row of the first of them."""
        B, D, asset = self.B, self.D, self.by_asset.grids

        def one(key: str, d: int, b: int, words: str, formula: str) -> Col:
            return Col(f"{key}_{d}_{b}", self.blocks[b], "dollars", words, formula, again=d > 1 or b > 0)

        def of_name(column: str, d: int, b: int) -> str:
            cells = asset[column].down(d - 1)
            return f"SUMIFS({cells},Asset_name,{{name}},Asset_block,INDEX(Block_list,{b + 1}))"

        def chosen(key: str, b: int) -> str:
            return f"INDEX({{{key}s}},1,(Date_no-1)*Blocks+{b + 1})"
        parts = [
            Part("The name", step, (
                Col("name", "Name", "label", "From Asset charges.", "{asset.name}", width=30),
                Col("first", "First asset of the name (1 = yes)", "integer", "Whether no asset above has the same name.",
                    'IF({name}="",0,IF(MATCH({name},Asset_name,0)={t},1,0))'),
                Col("order", "For equal amounts", "tiny", "A trace for each row, so that of two equal amounts the one listed first goes first.",
                    f"{{t}}*{_TIE}"))),
            Part("In the company, as Cases does for every set of blocks", step, (
                Col("whole", amount, "dollars", "Each block's amount x its size, added up.", "SUMPRODUCT({now},Block_sizes)"),
                Col("ranked", "What it is ranked by", "dollars", "The amount less the trace.", "{whole}-{order}"),
                Col("tenth", "The tenth largest", "dollars", "Of the column before: the same in every row.", f"LARGE({{ranked_all}},{self.kth})"),
                Col("largest", "Among the ten largest (1 = yes)", "integer", "Whether it is at least the tenth largest.",
                    "IF({ranked}>={tenth},1,0)"),
                Col("adds", again, "dollars", "Each block's own x its size, added up, for one of the ten largest.",
                    "{largest}*SUMPRODUCT({now_again},Block_sizes)"))),
            Part(f"{amount}, at the year-end chosen", step, tuple(
                one("now", 0, b, "The block's own at that date, from further right.", chosen("amount", b)) for b in range(B))),
            Part(f"{again}, at the year-end chosen", step, tuple(
                one("now_again", 0, b, "The block's own at that date, from further right.", chosen("again", b)) for b in range(B))),
            *[Part(f"{amount}, {date:%Y-%m-%d}", step, tuple(
                one("amount", d, b, "The name's assets in the block, added up in the row of the first.", f"IF({{first}}=1,{of_name(ranked, d, b)},0)")
                for b in range(B))) for d, date in enumerate(self.dates, start=1)],
            *[Part(f"{again}, {date:%Y-%m-%d}", step, tuple(
                one("again", d, b, "The name's assets in the block, added up, where there is an amount.",
                    f"IF({{amount_{d}_{b}}}>0,{of_name(charge, d, b)},0)")
                for b in range(B))) for d, date in enumerate(self.dates, start=1)]]
        own = StepSheet(self.book, sheet, holds, "Cases reads its columns by name: Name_amount_1 and Name_again_1 for the first year-end, and so "
                        "on, and Name_amount_0 and Name_again_0 for the one chosen.", "No.", parts, self.assets.count, width=13, start=1, frozen=2)
        for key in ("now", "now_again"):
            own.together(key, f"{key}_0_0", f"{key}_0_{B - 1}")
        for key in ("amount", "again"):
            own.together(f"{key}s", f"{key}_1_0", f"{key}_{D}_{B - 1}")
            for place in range(D + 1):
                first = f"now{'_again' * (key == 'again')}_0" if place == 0 else f"{key}_{place}"
                own.together(f"{key}_at_{place}", f"{first}_0", f"{first}_{B - 1}")
                self.book.name(f"Name_{key}_{place}", own.grids[f"{key}_at_{place}"].block())
        self.book.name("Name_order", own.grids["order"].block())
        own.write(asset=self.by_asset)

    def ten_largest(self, step: str, key: str, heading: str, words: str, times: str = "") -> Part:
        """What a case's ten largest names add. A name's amount is each block's times how much of the block is in the set, added up."""
        def tenth(row: int) -> str:
            return f"LARGE(MMULT(Name_amount_{self.cases[row].place},TRANSPOSE({{sizes}}))-Name_order,{self.kth})"

        def adds(row: int) -> str:
            place = self.cases[row].place
            return (f"{times}SUM((MMULT(Name_amount_{place},TRANSPOSE({{sizes}}))-Name_order>={{tenth}})"
                    f"*MMULT(Name_again_{place},TRANSPOSE({{sizes}})))")
        return Part("The ten largest names", step, (
            Col("tenth", "Tenth largest name", "dollars",
                "Each name's amount in the set at the year-end, less its trace for equal amounts: the tenth largest.", tenth, array=True),
            Col(key, heading, "dollars", words, adds, array=True)))

    # -- the two sheets everything comes from ----------------------------------------------------

    def input_row(self, columns: Columns) -> Col:
        """The column of `Exposures` with the row of an input table to read."""
        sheet = next(iter(columns.grids.values())).sheet
        return Col("row", f"Row of {sheet}", "integer", "Of the row's block, the scenario chosen and the row's year-end.",
                   "(MATCH({block},Block_list,0)-1)*Scenarios*Year_ends+Scenario_start+{no}")

    def _exposures_sheet(self) -> None:
        rows = self.B * (self.D + 1)
        first = Part("The block and the date", "", (
            Col("block", "Block", "label", "", "", width=22),
            Col("no", "No. of the year-end", "integer", "The one chosen on Summary in the first rows, then each in turn.", "", width=11),
            Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,{no})", width=13)))
        parts = self.exposures()
        self.charged = StepSheet(self.book, "Exposures",
                                 "What each block is charged on at each year-end of the scenario chosen, before anything that depends on the "
                                 "company ($).", "The first rows, in bold, are at the year-end chosen on Summary.", "No.",
                                 (first, *parts), rows,
                                 width=16, height=66, start=1, frozen=4)
        self.charged.fill_in("block", [self.blocks[row % self.B] for row in range(rows)])
        self.charged.fill_in("no", ["=Date_no" if row < self.B else row // self.B for row in range(rows)])
        self.charged.ws.conditional_format(TOP, 0, TOP + self.B - 1, len(self.charged.columns),
                                           {"type": "no_errors", "format": self.book.file.add_format({"bold": True})})
        self.charged.write(**self.tables)
        self.added_up = [column for part in parts for column in part.columns if column.key not in (*self.not_added, "row")]

    def _cases_sheet(self) -> None:
        B, cases = self.B, self.cases
        self.formula = self.steps()
        first = Part("The set of blocks", "", (
            Col("what", "Blocks", "label", "", "", width=44), Col("used_for", "Used for", "label", "", "", width=16),
            Col("no", "No. of the year-end", "integer", "The one chosen on Summary, or each in turn.", "", width=11),
            Col("date", "Year-end", "date", "From Lists.", "INDEX(Year_end_list,{no})", width=13),
            Col("year", "Year", "integer", "Of the year-end.", "YEAR({date})", width=8)))
        sizes = Part("How much of each block is in it", "C3", tuple(
            Col(f"size_{b + 1}", name, "number", "Its size on Summary, or the size tried on Diversification. 0: not in it.",
                lambda row, b=b: cases[row].sizes[b], again=b > 0, width=12) for b, name in enumerate(self.blocks)))
        exposures = Part("What the set is charged on", "C3", tuple(
            Col(one.key, one.heading, one.kind, "How much of each block x its own on Exposures, added up.", self.of_blocks(one.key))
            for one in self.added_up))
        self.table = StepSheet(self.book, "Cases",
                               "The capital formula: a row for each set of blocks, a column for each step. Every row has the same formulas ($).",
                               "MMULT multiplies a row of sizes and a column of amounts one by one and adds up the products.", "No.",
                               (first, sizes, exposures, *self.formula), len(cases), width=17, height=66, start=1, frozen=2)
        self.table.together("sizes", "size_1", f"size_{B}")
        self.table.fill_in("what", [case.what for case in cases])
        self.table.fill_in("used_for", [case.used_for for case in cases])
        self.table.fill_in("no", [case.place or "=Date_no" for case in cases])
        self.write_cases()

    def write_cases(self) -> None:
        """Fill in the `Cases` sheet: a regime whose formula reads another sheet gives it here."""
        self.table.write()

    # -- Step V1: the average over every order ------------------------------------------------------

    def _average_sheet(self) -> None:
        """What each block adds to those before it, averaged over every order, from the requirement of every set."""
        self.averaged = self.B <= MOST_BLOCKS_IN_EVERY_SET
        if not self.averaged:
            return
        n, cases = len(self.sets), [self.set_case(members) for members in self.sets]
        weight = "IF({in_%d}=1,FACT({s}-1)*FACT(Blocks-{s}),-FACT({s})*FACT(MAX(Blocks-{s}-1,0)))/FACT(Blocks)"
        sheet = self.average = StepSheet(
            self.book, "Average share",
            "What each block adds to the requirement of those before it, averaged over every order they could come in (the Shapley value).",
            "The average is the sum over the sets of weight x requirement.", "No.", (
                Part("The set of blocks", "V1", (
                    Col("what", "Set of blocks", "label", "", "", width=44),
                    *[Col(f"in_{b + 1}", f"{name} in it", "integer", "1 = yes.", "") for b, name in enumerate(self.blocks)],
                    Col("s", "Blocks in it", "integer", "Their number, s.", "SUM({in})"),
                    Col("needed", "Requirement ($)", "dollars", "From Cases.", lambda row: self.cell(self.requirement, cases[row])))),
                Part("Weight of the set for each block", "V1", tuple(
                    Col(f"weight_{b + 1}", name, "factor",
                        "With n blocks: (s - 1)! x (n - s)! / n! for a block in it, less s! x (n - s - 1)! / n! for one that is not.",
                        weight % (b + 1), again=b > 0) for b, name in enumerate(self.blocks)))), n, start=1, frozen=2)
        sheet.together("in", "in_1", f"in_{self.B}")
        sheet.fill_in("what", [self.cases[case].what for case in cases])
        for b in range(self.B):
            sheet.fill_in(f"in_{b + 1}", [int(b in members) for members in self.sets])
        self.book.name("Set_requirement", sheet.grids["needed"].block())
        sheet.write()

    # -- Step V3: where the saving comes from -----------------------------------------------------------

    def sources_sheet(self, stages: Sequence[str], columns: Sequence[Col], rows: Sequence[Mapping[str, str]], last: Sequence[Col],
                      more: Sequence[Tuple[str, str]] = (), together: Optional[Mapping[str, Tuple[str, str]]] = None) -> StepSheet:
        """The sheet `Where it comes from`: a row for each stage from the blocks' own requirements to the company's, and in each the formula of `rows`
        for a column, `last` the ones that every row has. `more` are rows under them: a name and a formula for the last column. `together` has the
        first and last of columns that formulas read as one block."""
        def of_stages(one: Col) -> Col:
            """A column of `Cases` on this sheet. The `Formula list` has it from a stage that works it out, when there is one."""
            here = {row: formulas[one.key] for row, formulas in enumerate(rows) if one.key in formulas}
            worked_out = [row for row, formula in here.items() if formula not in (self.added(one.key), self.of_company(one.key))]
            words = one.words if worked_out else "From Cases: the blocks' own added up, or the company's."
            if 0 < len(worked_out) < len(here):
                words += " Or the figures of Cases: the blocks' own added up, or the company's."
            return Col(one.key, one.heading, one.kind, words, lambda row: here.get(row, ""), shows=min(worked_out, default=0))
        own = tuple(of_stages(one) for one in columns)
        end = [Col(one.key, one.heading, one.kind, one.words, lambda row, text=one.formula: text if row < len(rows) else "") for one in last]
        falls = end[-1]
        end[-1] = Col(falls.key, falls.heading, falls.kind, falls.words,
                      lambda row: "" if row == 0 else str(last[-1].formula) if row < len(rows) else more[row - len(rows)][1])
        sheet = StepSheet(self.book, "Where it comes from",
                          "From the blocks' requirements to the company's, a step at a time, at the year-end chosen ($).",
                          "Each row takes one more thing from the company instead of from the blocks. What the requirement falls by is a source of "
                          "the saving.", "No.", (Part("Stage", "V3", (Col("stage", "Stage", "label", "", "", width=70),)),
                                             Part("The formula, with what the stage takes from the blocks and from the company", "V3", own),
                                             Part("What it saves", "V3", tuple(end))), len(rows) + len(more), width=17, height=66, start=1, frozen=2)
        for key, (left, right) in (together or {}).items():
            sheet.together(key, left, right)
        sheet.fill_in("stage", [*stages, *[name for name, _ in more]])
        sheet.write()
        return sheet

    # -- results --------------------------------------------------------------------------------------

    def _line(self, ws: Any, row: int, column: int, formula: str, kind: str = "dollars", heading: str = "", words: str = "", step: str = "",
              name: str = "", **look: Any) -> None:
        """A formula of a result sheet. One with a `heading` is on the `Formula list`, once for all those that are alike."""
        cell = Grid(ws.name, row, column)
        self.book.formula(ws, row, column, formula, self.book.format(kind, **look))
        if name:
            self.book.name(name, cell.at(fix="rc"))
        if heading:
            self.book.lists(Listed(heading, words, cell, tidy(self.book.on(ws, formula)), step, name=name))

    def _summary(self, ws: Any) -> None:
        book, everyone, row, B = self.book, frozenset(range(self.B)), 13, self.B
        book.headings(ws, row, ["At the year-end chosen", *self.blocks, "Added up", "In one company", "Saved", "Saved, %"], figures=1)
        for i, line in enumerate(self.lines):
            at, first, needed = row + 1 + i, i == 0, line.step == self.requirement
            strong = {"bold": True, "top": 1} if line.step in (self.requirement, self.held, self.ratio) else {}
            ws.write_string(at, 0, line.label, book.format("text", **strong))
            for b in range(B):
                self._line(ws, at, 1 + b, self.cell(line.step, self.set_case(frozenset([b]))), line.kind,
                           "A block by itself" if first and b == 0 else "", "Its row of Cases at the year-end chosen.", "C3", **strong)
            whole, added, saved = (Grid("Summary", at, 1 + B + k).at() for k in (1, 0, 2))
            self._line(ws, at, 2 + B, self.cell(line.step, self.set_case(everyone)), line.kind, "In one company" if first else "",
                       "The company's row of Cases at the year-end chosen.", "C3", "Needed_together" if needed else "", **strong)
            if line.adds_up:
                self._line(ws, at, 1 + B, f"SUM({Grid('Summary', at, 1, 1, B).across(0)})", line.kind, "Added up" if first else "",
                           "The blocks by themselves.", "", "Needed_apart" if needed else "", **strong)
            if line.adds_up and line.saves:
                self._line(ws, at, 3 + B, f"{added}-{whole}", line.kind, "Saved" if first else "", "Added up - in one company.", "V1",
                           "Saved_together" if needed else "", **strong)
                self._line(ws, at, 4 + B, f"IF({added}=0,0,{saved}/{added})", "percent", "Saved, %" if first else "", "Saved / added up.", "V1",
                           **strong)
        look = {"bold": True, "font_color": "#1F4E79"}
        self._line(ws, 10, 0, '"By themselves these blocks need $"&TEXT(Needed_apart/1000000,"#,##0.00")&" million at the target."', "text", **look)
        self._line(ws, 11, 0, '"In one company they need $"&TEXT(Needed_together/1000000,"#,##0.00")&" million: $"'
                   '&TEXT(Saved_together/1000000,"#,##0.00")&" million less."', "text", **look)

    def _diversification(self, ws: Any, sources: Sequence[Tuple[str, str]]) -> None:
        """Steps V1 to V4 at the year-end chosen."""
        book, everyone, B = self.book, frozenset(range(self.B)), self.B
        bold, grey = book.format("text", bold=True), book.format("text", italic=True, font_color="#595959")

        def needs(*members: int) -> str:
            return self.cell(self.requirement, self.set_case(frozenset(members)))
        self.found: Dict[str, List[Tuple[str, str]]] = {"blocks": [], "pairs": [], "sources": [], "sizes": []}

        # what each block needs and adds
        row = TOP
        ws.write_string(row, 0, "What each block needs, and what it adds to the company", bold)
        book.headings(ws, row + 1, ["Block", "Alone", "All the others", "Added last", "Average share", "Saved", "Saved, %"], figures=1)
        table = Grid("Diversification", row + 2, 1, B, 6)
        for b, block in enumerate(self.blocks):
            at, first = row + 2 + b, b == 0
            alone, others, last, average, saved = (table.at(b, j) for j in range(5))
            ws.write_string(at, 0, block)
            self._line(ws, at, 1, needs(b), heading="Alone" * first, words="The requirement of the block by itself, from Cases.", step="V1")
            self._line(ws, at, 2, needs(*(everyone - {b})) if B > 1 else "0", heading="All the others" * first,
                       words="The requirement of the company without the block, from Cases.", step="V1")
            self._line(ws, at, 3, f"Needed_together-{others}", heading="Added last" * first, words="The company's requirement - all the others'.",
                       step="V1")
            self.found["blocks"] += [(f"{block}: {what}", cell) for what, cell in (("alone", alone), ("added last", last))]
            if self.averaged:
                weight = self.average.grids[f"weight_{b + 1}"].block()
                self._line(ws, at, 4, f"SUMPRODUCT({weight},Set_requirement)", heading="Average share" * first,
                           words="Weight of each set x its requirement, added up, from Average share.", step="V1")
                self._line(ws, at, 5, f"{alone}-{average}", heading="Saved by a block" * first, words="Alone - average share.", step="V1")
                self._line(ws, at, 6, f"IF({alone}=0,0,{saved}/{alone})", "percent")
                self.found["blocks"].append((f"{block}: average share", average))
        at = row + 2 + B
        ws.write_string(at, 0, "Added up", book.format("text", "total"))
        for j in (0, 3, 4) if self.averaged else (0,):
            book.formula(ws, at, 1 + j, f"SUM({table.down(j)})", book.format("dollars", "total"))
        ws.write_string(at + 1, 0, "In one company")
        self._line(ws, at + 1, 1, "Needed_together")
        ws.write_string(at + 2, 0,
                                   "Average share: what the block adds to those before it, averaged over every order. The shares add up to the "
                                   "company's requirement.", grey)
        if self.averaged and B > 1:
            book.bars(ws, f"{_LETTERS[min(max(B + 1, 7) + 2, 25)]}4", "Capital each block needs ($m)", Grid("Diversification", row + 2, 0, B).block(),
                      [("Alone", table.down(0)), ("Average share in the company", table.down(3))])
        row = at + 4

        # what each pair needs together and saves, in dollars and as a share
        def pair(kind: str, i: int, j: int) -> str:
            return Grid("Diversification", tops[kind] + 2 + i, 1 + j).at()

        def apart(i: int, j: int) -> str:
            return f"{table.at(i, 0)}+{table.at(j, 0)}"
        tops = {kind: row + k * (B + 3) for k, kind in enumerate(("together", "saved", "share"))}
        matrices = (("together", "What each pair needs together ($)", "dollars", "Its row of Cases at the year-end chosen."),
                    ("saved", "What each pair saves by being together ($)", "dollars", "Alone, the one + the other - what they need together."),
                    ("share", "The same, as a share of what the two need apart", "percent", "Saved / what they need apart."))
        for kind, title, figures, words in matrices:
            top = tops[kind]
            ws.write_string(top, 0, title, bold)
            book.headings(ws, top + 1, ["", *self.blocks], figures=1)
            for i in range(B):
                ws.write_string(top + 2 + i, 0, self.blocks[i])
                for j in range(B):
                    if i == j:
                        ws.write_blank(top + 2 + i, 1 + j, None, book.format("text", bg_color="#F2F2F2"))
                        continue
                    text = (needs(i, j) if kind == "together" else f"{apart(i, j)}-{pair('together', i, j)}" if kind == "saved"
                            else f"IF({apart(i, j)}=0,0,{pair('saved', i, j)}/({apart(i, j)}))")
                    self._line(ws, top + 2 + i, 1 + j, text, figures, title if (i, j) == (0, 1) else "", words, "V2")
                    if kind == "saved" and i < j:
                        self.found["pairs"].append((f"{self.blocks[i]} + {self.blocks[j]}", pair(kind, i, j)))
            if B > 1 and kind != "together":
                ws.conditional_format(top + 2, 1, top + 1 + B, B, {"type": "2_color_scale", "min_color": "#FFFFFF", "max_color": "#8FBCE6"})
        row += 3 * (B + 3)

        # where it comes from
        ws.write_string(row, 0, "Where the saving comes from", bold)
        book.headings(ws, row + 1, ["Source", "Saved ($)", "Share of it"], figures=1)
        saved_by = Grid("Diversification", row + 2, 1, len(sources))
        total = Grid("Diversification", row + 2 + len(sources), 1).at(fix="rc")
        for i, (name, cell) in enumerate(sources):
            ws.write_string(row + 2 + i, 0, name)
            self._line(ws, row + 2 + i, 1, cell, heading="Saved by a source" * (i == 0), words="From Where it comes from.", step="V3")
            self._line(ws, row + 2 + i, 2, f"IF({total}=0,0,{saved_by.at(i)}/{total})", "percent")
            self.found["sources"].append((name, saved_by.at(i)))
        ws.write_string(row + 2 + len(sources), 0, "All of it", book.format("text", "total"))
        book.formula(ws, row + 2 + len(sources), 1, f"SUM({saved_by.block()})", book.format("dollars", "total"))
        row += len(sources) + 4

        # one block at other sizes
        self._line(ws, row, 0, '"The company with "&Sized_block&" at other sizes"', "text", bold=True)
        book.headings(ws, row + 1, ["", *[""] * len(SIZES)])
        for k in range(len(SIZES)):
            book.formula(ws, row + 1, 1 + k, f'"x "&TEXT(INDEX(Sizes,1,{k + 1}),"0.0#")', book.figure_heading)
        block = Grid("Diversification", row + 2, 1, 5, len(SIZES))
        for i, (label, words) in enumerate((
                ("The block alone", "One block at another size, from Cases."), ("The other blocks", "All the others, from the first table."),
                ("In one company", "Company with one block at another size, from Cases."),
                ("Saved", "The block alone + the other blocks - in one company."),
                ("What a dollar of the block's own requirement adds to the company's", "(In one company - the other blocks) / the block alone."))):
            ws.write_string(row + 2 + i, 0, label)
            for k in range(len(SIZES)):
                alone, rest, together = (block.at(r, k) for r in range(3))
                formula = (self.cell(self.requirement, self.size_case(k, False)), f"INDEX({table.down(1)},Sized_no)",
                           self.cell(self.requirement, self.size_case(k, True)),
                           f"{alone}+{rest}-{together}", f"IF({alone}=0,0,({together}-{rest})/{alone})")[i]
                self._line(ws, row + 2 + i, 1 + k, formula, "percent" if i == 4 else "dollars", label if k == 0 else "", words, "V4")
        self.found["sizes"] = [(f"size {k + 1}: {what}", block.at(r, k)) for k in range(len(SIZES)) for r, what in ((0, "alone"), (2, "together"))]

    def _by_year(self, ws: Any) -> None:
        book, row, B = self.book, TOP - 2, self.B
        needed, held, ratio = (next(line for line in self.lines if line.step == name) for name in (self.requirement, self.held, self.ratio))
        charts = []
        for line, adds_up in ((needed, True), (held, False), (ratio, False)):
            ws.write_string(row, 0, line.label, book.format("text", bold=True))
            book.headings(ws, row + 1, ["Year-end", *self.blocks, "In one company", *(["Added up", "Saved"] if adds_up else [])], figures=1)
            for d in range(self.D):
                at = row + 2 + d
                book.formula(ws, at, 0, f"INDEX(Year_end_list,{d + 1})", book.format("date"))
                for e in range(B + 1):
                    self._line(ws, at, 1 + e, self.cell(line.step, self.by_year_case(e, d + 1)), line.kind, line.label if (d, e) == (0, 0) else "",
                               "From the rows of Cases for each year-end.", "C3")
                if adds_up:
                    whole, added = (Grid("By year", at, 1 + B + k).at() for k in (0, 1))
                    self._line(ws, at, 2 + B, f"SUM({Grid('By year', at, 1, 1, B).across(0)})")
                    self._line(ws, at, 3 + B, f"{added}-{whole}")
            charts.append([Grid("By year", row + 2, c, self.D).block() for c in (0, 1 + B, 2 + B)])
            row += self.D + 3
        (dates, together, apart), (_, capital, _), _ = charts
        book.lines(ws, f"{_LETTERS[min(B + 5, 25)]}5", "Capital needed and held ($m)", dates,
                   [("Needed in one company", together), ("Needed, blocks added up", apart), ("Held", capital)], '#,##0,,', every=1)

    # -- the check ---------------------------------------------------------------------------------------

    def _compare(self, sources: Sequence[Tuple[str, str]], more: Sequence[Tuple[StepSheet, str, str]]) -> List[Comparison]:
        """The engine's figures for the same cases, how far the workbook's are from them, and the lines of the `Check` sheet."""
        book, frames, entities = self.book, [*(part.frame for part in self.parts.values()), self.whole.frame], [*self.blocks, COMPANY]
        same = [*((self.table, column, column.key) for part in self.formula for column in part.columns if column.key in frames[0]),
                *((sheet, next(column for column in sheet.columns if column.key == key), name) for sheet, key, name in more)]
        of = Dates(entities, self.scenarios, self.dates, self.months)
        engine = engine_sheet(book, "Block", of, [(column, name) for _, column, name in same], frames)
        at_date = self._engine_savings(sources)
        out = difference_sheet(book, "Block", of, [(sheet, column) for sheet, column, _ in same], engine)

        ws = book.sheet("Savings differ", "check", "What the blocks save each other, on Diversification, less the engine's figures ($).",
                        "At the scenario and year-end chosen.", (60, 17, 17, 17))
        row = TOP - 2
        for group, what in (("blocks", "What each block needs alone, adds last and its average share"), ("pairs", "What each pair saves"),
                            ("sources", "Where the saving comes from"), ("sizes", "The company with one block at other sizes")):
            items = self.found[group]
            if not items:
                continue
            ws.write_string(row, 0, what, book.format("text", bold=True))
            book.headings(ws, row + 1, ["", "Workbook", "Engine", "Difference"], figures=1)
            cells = Grid("Savings differ", row + 2, 1, len(items), 3)
            for i, (label, cell) in enumerate(items):
                ws.write_string(row + 2 + i, 0, label)
                book.formula(ws, row + 2 + i, 1, cell, book.format("dollars"))
                book.formula(ws, row + 2 + i, 2, at_date[group][i], book.format("dollars", "engine"))
                book.formula(ws, row + 2 + i, 3, f"{cells.at(i, 0)}-{cells.at(i, 1)}", book.format("tiny"))
            out.append(Comparison(what, largest(cells.down(2)), largest(cells.down(1))))
            row += len(items) + 3
        return out

    def _engine_savings(self, sources: Sequence[Tuple[str, str]]) -> Dict[str, List[str]]:
        """The engine's diversification at every year-end of every scenario, on a sheet; and for each item the formula that reads it
        at the ones chosen."""
        found = diversification(self.result, self.regime)
        mine = {name: table[table["measure"] == self.requirement] for name, table in (("blocks", found.by_block), ("pairs", found.pairs))}
        columns: List[Tuple[str, str, np.ndarray]] = []
        for block in self.blocks:
            rows = mine["blocks"][mine["blocks"]["block"] == block]
            columns += [("blocks", f"{block}: {name}", rows[name].to_numpy())
                        for name in ("alone", "adds_last", "average_share")[:3 if self.averaged else 2]]
        for one, other in combinations(self.blocks, 2):
            rows = mine["pairs"][(mine["pairs"]["block"] == one) & (mine["pairs"]["other"] == other)]
            columns.append(("pairs", f"{one} + {other}", rows["benefit"].to_numpy()))
        by_source = found.sources.groupby("source", sort=False)
        columns += [("sources", name, by_source.get_group(name)["benefit"].to_numpy()) for name, _ in sources]
        tables = [size_sensitivity(self.result, self.regime, block, SIZES) for block in self.blocks]
        for size in SIZES:
            columns += [("sizes", f"{block} x {size}, {name}", table.loc[table["size"] == size, name].to_numpy()) for name in ("alone", "together")
                        for block, table in zip(self.blocks, tables)]
        n = self.of.by_block
        ws = self.book.sheet("Engine savings", "check", "The engine's figures for diversification, at every year-end of every scenario ($).",
                             widths=(16, 13, *[17] * len(columns)))
        self.book.headings(ws, TOP - 1, ["Scenario", "Year-end", *[label for _, label, _ in columns]], figures=1)
        self.book.values(ws, Grid("Engine savings", TOP, 0, n), [s for s in self.scenarios for _ in self.dates], role="engine")
        self.book.values(ws, Grid("Engine savings", TOP, 1, n), [d for _ in self.scenarios for d in self.dates], "date", "engine")
        out: Dict[str, List[str]] = {}
        sizes_from = next(i for i, column in enumerate(columns) if column[0] == "sizes")
        for j, (group, _, values) in enumerate(columns):
            cells = Grid("Engine savings", TOP, 2 + j, n, self.B if group == "sizes" else 1)
            self.book.values(ws, Grid("Engine savings", TOP, 2 + j, n), values, "dollars", "engine")
            if group != "sizes":
                out.setdefault(group, []).append(f"INDEX({cells.block()},Chosen_row)")
            elif (j - sizes_from) % self.B == 0:                                                      # a column for each block it could be
                out.setdefault(group, []).append(f"INDEX({cells.block()},Chosen_row,Sized_no)")
        ws.freeze_panes(TOP, 2)
        return out


__all__ = ["CapitalWorkbook", "Case", "Choices", "Line"]
