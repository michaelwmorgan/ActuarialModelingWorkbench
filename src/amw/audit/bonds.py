"""
amw.audit.bonds
===============
**The market value of a bond in Excel, for any scenario and month: Steps A1 to A4 worked out again.**

Inputs : bonds in the asset inventory layout, and economic scenarios: spot curves by month and term, credit spreads and default rates by month
         and rating.
Calc   : each bond's terms, with the platform's default for a blank. Then a sheet for each step, with a row for every bond, the terms its
         formula reads at the left of the row, and a column for every month:

           - what is due by month, for a bullet, a sinking fund or level payments;
           - the month a callable bond is called, and what the bond pays with that;
           - the value, at every month, of what is still to come, discounted at that month's curve plus the bond's spread. A callable bond is
             worth the lower of that and its value if called on any later call date;
           - the share of the bond not lost to defaults, the book yield and the book value.

Outputs: a workbook that ties to the engine for every bond and month under every scenario. Its first sheet takes a scenario, a bond and a month,
         and `Payments to come` shows what the bond is worth then payment by payment.

Upstream  : `amw.assets` (the inventory layout, the scenarios, and `AssetProjectionEngine` for the figures the `Check` sheet compares with);
            `step_sheets`.
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps A1 to A5; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_col_to_name

from amw.assets import (
    AssetProjectionEngine, EconomicScenario, InvestmentExpenses, PrepaymentAssumptions, PurchaseTemplate, ReinvestmentStrategy, coerce_assets,
)
from amw.assets.ratings import RATING_SCALE

from .input_map_company import BOND_VALUES
from .sheets import Book, Comparison, Grid, Listed, NotCovered, fill, largest, tidy
from .step_sheets import TOP, Col, Columns, Part, StepSheet

#: The inventory columns the workbook reads, and what kind of figure each is.
BOND_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("asset_id", "text"), ("rating", "text"), ("par", "dollars"), ("coupon_rate", "rate"), ("maturity_months", "integer"),
    ("coupon_interval_months", "integer"), ("months_to_next_coupon", "integer"), ("amortization", "text"), ("sinking_fund_start_months", "integer"),
    ("sinking_fund_rate", "rate"), ("spread_adjustment", "rate"), ("call_type", "text"), ("first_call_months", "integer"), ("call_price", "factor"),
    ("par_call_months", "integer"), ("call_month", "integer"), ("book_value", "dollars"), ("purchase_yield", "rate"),
)
#: The rows left empty for bonds, for scenarios and for a new scenario's months.
SPARE_BONDS, SPARE_SCENARIOS, SPARE_MONTHS = 3, 3, 121
#: Steps of Newton's method in the search for the book yield, and the monthly rate it starts from.
YIELD_STEPS, FIRST_YIELD = 10, 0.004
#: The three tables of a scenario: the sheet, and what the names of its cells start with.
TABLES = (("Curves", "Curve"), ("Spreads", "Spread"), ("Default rates", "Default"))
#: What the engine reports for each bond: a key, what it is, the engine's column or columns, and the key of the sheet with the workbook's own.
REPORTED = (("value", "Market value", ("market_value",)), ("book", "Book value", ("book_value",)),
            ("cash", "Coupons and principal", ("coupon", "principal", "prepayment", "prepayment_premium")))
_HOW_TO = [
    "One bond: pick a scenario, a bond and a month. The sheet says what the bond is worth then, and Payments to come shows every payment, the rate "
    "it is discounted at and what it comes to. The scenario chosen there is used on every other sheet.",
    "Bonds: type or paste over the bonds on file, or use the empty rows at the end. A blank takes the platform's default (a coupon every 6 months, "
    "counted back from the maturity, all principal at maturity, no call, book value at par).",
    "Curves, Spreads and Default rates: change the rates of a scenario, or add one. To add one, type its name in the list on Scenarios and put its "
    "months (0, 1, 2 and so on) in the empty rows of the three tables. A scenario stays as it is after its last month.",
    "Reported value and Reported book hold every bond at every month after expected defaults, as the projection reports them. Portfolio adds them "
    "up.",
    "To follow the calculation, take one bond: its row on Bond terms, then the same row of each sheet from Coupon dates so far on. A sheet does one "
    "step, with the same formula for every bond and month: the terms it reads are at the left of the row, and the month is at the top of the column.",
    "The Check sheet compares with the engine's results for the inputs as written, for the scenario chosen on One bond. After you change an input it "
    "shows what the change does.",
]


def write_bond_values(path: Union[str, Path], bonds: pd.DataFrame, scenarios: Mapping[str, EconomicScenario], months: int = 120,
                      prepayment: Optional[PrepaymentAssumptions] = None, title: str = "Bond market values") -> Path:
    """Write the workbook for these bonds under these scenarios, valued at months 0 to `months`, and give back where it is.

    `bonds` is an asset inventory with bonds only. A bond takes about 12 formulas for every month to the longest maturity, and as many again
    for every month it is valued at, so a file is for a few dozen bonds."""
    return _Values(Path(path), coerce_assets(bonds).reset_index(drop=True), dict(scenarios), months, prepayment or PrepaymentAssumptions(),
                   title).write()


def _months_that_differ(path: np.ndarray, most: int) -> np.ndarray:
    """A path by month, cut after the last month it changes: it stays at its last value."""
    path = np.asarray(path)[:most]
    rows = path.reshape(len(path), -1)
    changes = np.flatnonzero((rows != rows[-1]).any(axis=1))
    return path[: int(changes[-1]) + 2 if len(changes) else 1]


def _by_rating(values: Mapping[str, Any], ratings: Sequence[str], at: Callable[[int, str], float], most: int) -> np.ndarray:
    """A scenario's spreads or default rates by month and rating: `at(month, rating)`, for as many months as it has. A rating it has none for is
    left blank."""
    months = min(most, max((np.size(path) for path in values.values()), default=1))
    out = np.full((months, max(len(ratings), 1)), 0.0 if not values else np.nan)
    for j, rating in enumerate(ratings if values else ()):
        try:
            out[:, j] = [at(month, rating) for month in range(months)]
        except ValueError:
            continue
    return out


@dataclass(frozen=True)
class Monthly:
    """A step with a sheet of its own: a row for each bond and a column for each month. `holds` is what its figures are, `words` how they are worked
    out, and `terms` the columns of `Bond terms` that its formula reads, which are repeated at the left of each row.

    The formula is the same in every cell, but for the first month when that has an `opening`, and the last when it has an `ending`. In it `{t}` is
    the month at the top of the column and `{term}` one of the bond's terms. `{key}` is the same bond and month on the sheet of that key,
    `{key_before}` the month before, and `{key_later}` every month after this one. `{spot}` and `{ahead}` are the scenario's spot rates in the month
    for each of those later months, and how many months ahead they are."""

    key: str
    name: str
    kind: str
    step: str
    holds: str
    words: str
    terms: Tuple[str, ...]
    formula: str
    opening: str = ""
    ending: str = ""
    array: bool = False


#: The discount factors of what is due in every later month: at the month's spot rate for so many months, and the bond's spread.
_FACTORS = "(1+{spot}+{spread})^(-{ahead}/12)"
#: The steps with a column for every month to the last maturity, up to what each bond pays.
PAYMENTS = (
    Monthly("n", "Coupon dates so far", "integer", "A1", "How many coupon dates each bond has had by each month.",
            "Whole periods since the first one, and 1; none before it.", ("first", "every"), "IF({t}<{first},0,INT(({t}-{first})/{every})+1)"),
    Monthly("on", "Coupon dates", "integer", "A1", "1 in the months a bond pays interest.",
            "At maturity, and before it whenever the number of coupon dates so far goes up.", ("matures",),
            "IF(OR({t}={matures},AND({t}<{matures},{n}>{n_before})),1,0)", opening="0"),
    Monthly("level", "Level payments", "factor", "A1", "Of a bond with level payments, the share of its par still owed. 0 for any other bond.",
            "What the payments still to come are worth, over all of them, at the bond's own coupon: (growth - (1 + coupon)^paid) / (growth - 1).",
            ("kind", "matures", "rate", "growth", "dates"),
            'IF(OR({kind}<>"level",{t}>={matures}),0,IF({rate}>0,({growth}-(1+{rate})^{n})/({growth}-1),1-{n}/{dates}))'),
    Monthly("owed", "Par outstanding", "dollars", "A1", "The par still owed after each month's payment, if the bond is never called ($).",
            "Level payments: the share on that sheet. Any other bond: par, less a sinking fund payment for each coupon date from its first one on. 0 "
            "from maturity.",
            ("matures", "kind", "par", "sink_from", "sinks"),
            'IF({t}>={matures},0,IF({kind}="level",{par}*{level},{par}-MIN({par},MAX(0,{n}-{sink_from})*{sinks})))'),
    Monthly("interest", "Interest owed", "cents", "A1", "The interest owed at the end of each month ($), whether it is paid then or not.",
            "On the par owed the month before, for the months since the last coupon date before this month, or since the valuation date.",
            ("coupon", "first", "every"),
            "{owed_before}*{coupon}/12*IF({n_before}=0,{t},{t}-{first}-{every}*({n_before}-1))", opening="0"),
    Monthly("due", "Payments due", "cents", "A1", "Coupon and principal due in each month, if the bond is never called ($).",
            "The interest owed, on a coupon date; and the fall in the par outstanding. Interest accrued before the valuation date is a separate "
            "asset.",
            (),
            "IF({on}=1,{interest},0)+{owed_before}-{owed}", opening="0"),
    Monthly("spread", "Credit spread", "rate", "A3", "Each bond's spread over the curve in each month, a year.",
            "The spread of its rating in the row of Spreads for the month, and its own on top.", ("rated", "extra"),
            "INDEX(Spread_rates,INDEX(Spread_row,{t}+1),{rated})+{extra}"),
    Monthly("straight", "Straight value", "cents", "A3", "What the payments due after each month are worth then, if the bond is never called ($).",
            "Each payment times its discount factor: (1 + spot rate for that many months + the bond's spread) ^ -(months / 12).", (),
            "SUMPRODUCT({due_later}*" + _FACTORS + ")", ending="0"),
    Monthly("can", "Can be called", "integer", "A1", "1 in the months the issuer may call a bond.",
            "On coupon dates from the first call month on, before maturity.", ("fixed", "call_from", "matures"),
            "IF(AND({fixed}=1,{on}=1,{t}>={call_from},{t}<{matures}),1,0)"),
    Monthly("amount", "Call amount", "cents", "A1", "What the issuer would pay to call each bond in each month ($).",
            "The par still owed, times the call price, which moves in a line from the first call month to par in the month it can be called at par.",
            ("price", "call_from", "par_from"),
            '{owed}*IF({par_from}="none",{price},IF({t}>={par_from},1,'
            "{price}+(1-{price})*MAX(0,{t}-{call_from})/MAX(1,{par_from}-{call_from})))"),
    Monthly("pays", "Worth calling", "integer", "A1", "1 in the months a call pays. The first of them is the month the bond is called (Bond terms).",
            "It can be called, and is worth more than the call amount and what a new issue costs (Call_threshold).", (),
            "IF(AND({can}=1,{straight}>{amount}*(1+Call_threshold)),1,0)"),
    Monthly("flow", "Cash flows", "cents", "A1", "What each bond pays in each month under the scenario ($).",
            "What is due until it is called. In that month also the call amount, and interest since the last coupon date when it is not one. Then "
            "nothing.",
            ("called",), "IF(AND({called}>0,{t}>{called}),0,{due}+IF({t}={called},{amount}+(1-{on})*{interest},0))", opening="0"),
)
#: The steps with a column for each month a bond is valued at.
VALUES = (
    Monthly("known", "Value of cash flows", "cents", "A3",
            "What the cash flows after each month are worth then ($): the value of a bond that is not called, or whose call is known.",
            "As Straight value, on the Cash flows sheet.", (), "SUMPRODUCT({flow_later}*" + _FACTORS + ")", ending="0"),
    Monthly("lowest", "Lowest if called", "cents", "A3",
            "The least a bond the issuer may call is worth, over every later month it can be called in ($). 0 for other bonds.",
            "From the inside: each payment times its discount factor; MMULT adds them up to each later month; plus the call amount there, "
            "discounted, if it can be called; the lowest of these. Payments to come shows it step by step.", ("calls",),
            "IF({calls}=1,MIN(MMULT({due_later}*" + _FACTORS + ",(TRANSPOSE({ahead})<={ahead})*1)+IF({can_later}=1,{amount_later}*" + _FACTORS
            + ",1E+99)),0)", ending="0", array=True),
    Monthly("value", "Market value", "cents", "A3", "What each bond is worth at each month if it has not defaulted ($).",
            "One the issuer may call: the lower of its straight value and the lowest if called, and nothing once it is called. Any other: the value "
            "of its cash flows.", ("calls", "called"),
            "IF({calls}<>1,{known},IF(AND({called}>0,{t}>={called}),0,MIN({straight},{lowest})))"),
    Monthly("alive", "Not defaulted", "factor", "A4", "The share of each bond not lost to defaults by each month.",
            "The month before's, times a month's part of 1 less the default rate of its rating. Nothing defaults after its last payment.",
            ("rated", "last"),
            "{alive_before}*IF({t}<={last},(1-INDEX(Default_rates,INDEX(Default_row,{t}),{rated}))^(1/12),1)", opening="1"),
    Monthly("book", "Book value", "cents", "A2", "What each bond is carried at if it has not defaulted ($).",
            "What it still has to pay, discounted at its book yield, so it grows at that rate and falls by what is paid.", ("yield",),
            "SUMPRODUCT({flow_later}*(1+{yield})^(-{ahead}))", ending="0"),
)


class _Values:
    """Writes the workbook. Its size is `B` rows for bonds, `K` months to the last maturity and `N` months valued."""

    def __init__(self, path: Path, bonds: pd.DataFrame, scenarios: Dict[str, EconomicScenario], months: int, prepayment: PrepaymentAssumptions,
                 title: str) -> None:
        other = sorted(set(bonds["asset_class"].astype(str)) - {"bond"})
        if other or not len(bonds):
            raise NotCovered(f"The workbook values bonds: give it at least one, and leave out {other or 'nothing'}.")
        if len({tuple(s.tenor_months) for s in scenarios.values()}) != 1:
            raise NotCovered("The workbook has one set of terms for every curve: these scenarios have different ones.")
        self.bonds, self.scenarios, self.prepayment = bonds, scenarios, prepayment
        self.names, self.terms = list(scenarios), next(iter(scenarios.values())).tenor_months
        self.B, self.K = len(bonds) + SPARE_BONDS, int(bonds["maturity_months"].max())
        self.N = min(int(months), self.K) + 1
        self.engine = {name: self._engine_figures(scenario) for name, scenario in scenarios.items()}
        self.sheets = {**{one.key: self._cells(one, self.K + 1) for one in PAYMENTS}, **{one.key: self._cells(one, self.N) for one in VALUES}}
        self.book = Book(path, title,
                         "Works out what each bond is worth at any month under any scenario: every payment still to come, discounted at that "
                         "month's curve plus the bond's credit spread, with the issuer's right to call it. It is the calculation of amw.assets "
                         "(Steps A1 to A4 of docs/formula-map.md) worked out again in Excel, and the Check sheet shows that the two agree.",
                         _HOW_TO, inputs=BOND_VALUES)

    def _cells(self, one: Monthly, months: int) -> Grid:
        """The cells of a step, by bond and month: after the bond's name and the terms repeated there."""
        return Grid(one.name, TOP, 1 + len(one.terms), self.B, months)

    def _engine_figures(self, scenario: EconomicScenario) -> Dict[str, np.ndarray]:
        """What the engine reports for each bond by month, with nothing sold: there are no expenses or outgo to pay. What it buys
        with the cash is left out, so any one bond will do."""
        engine = AssetProjectionEngine(horizon_months=max(self.N, 2), prepayment=self.prepayment, investment_expenses=InvestmentExpenses.none())
        new_money = ReinvestmentStrategy("one_bond",
                                         (PurchaseTemplate("new_money", rating=str(self.bonds["rating"].iloc[0]), maturity_months=60, weight=1.0),))
        frame = engine.project(self.bonds, scenario, new_money).frame
        out = {}
        for key, _, columns in REPORTED:
            by_bond = frame.assign(value=frame[list(columns)].sum(axis=1)).pivot(index="asset_id", columns="month", values="value")
            own = by_bond.loc[self.bonds["asset_id"]].to_numpy()[:, :self.N]
            out[key] = np.vstack([own, np.zeros((SPARE_BONDS, self.N))])
        return out

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        one = book.sheet("One bond", "result", "What one bond is worth at a month under a scenario. Choose them in the yellow cells.",
                         widths=(62, 24, 20, 4, 44, 18))
        portfolio = StepSheet(book, "Portfolio", "All the bonds together, by month, under the scenario chosen on One bond ($).", "", "Month",
                              self._portfolio(), self.N, height=30, kind="result")
        self._bonds()
        self._scenarios()
        self._terms_sheet()
        self._months()
        self._spot_rates()
        for step in PAYMENTS:
            self._monthly(step)
        for step in VALUES[:-1]:
            self._monthly(step)
        self._book_yield()
        self._monthly(VALUES[-1])
        self._reported()
        self._fill_in_terms()
        self._one_bond(one)
        portfolio.write()
        book.lines(portfolio.ws, "L8", "Market value and book value of all the bonds ($ millions)", portfolio.number.block(),
                   [(what, portfolio.whole(f"own_{key}")) for key, what, _ in REPORTED[:2]], "#,##0.0,,", by_date=False)
        book.check([
            *[Comparison(f"{what} after defaults, by bond and month", largest(self.sheets[f"apart_{key}"].block()),
                         largest(self.sheets[f"reported_{key}"].block())) for key, what, _ in REPORTED],
            Comparison("The value on One bond against the Market value sheet", "ABS(Value_then-INDEX(Market_value,Bond_row,Valuation_month+1))",
                       "Value_then")])
        return book.close()

    # -- inputs ------------------------------------------------------------------

    def _bonds(self) -> None:
        ws = self.book.sheet("Bonds", "input",
                             "The bonds, in the platform's asset inventory layout (docs/data-dictionary.md). Months count from today.",
                             "amortization: bullet, sinking_fund or level. call_type: none, fixed or make_whole. call_price is per $1 of par. Rates "
                             "are annual.", [max(13, len(name) + 2) for name, _ in BOND_COLUMNS])
        self.book.headings(ws, TOP - 1, [name for name, _ in BOND_COLUMNS])
        self.bond: Dict[str, Grid] = {}
        for j, (name, kind) in enumerate(BOND_COLUMNS):
            self.bond[name] = Grid("Bonds", TOP, j, self.B)
            self.book.values(ws, self.bond[name], [None if pd.isna(v) else v for v in self.bonds[name]] + [None] * SPARE_BONDS, kind)
            self.book.name(f"Bonds_{name}", self.bond[name].block())
            self.book.takes(f"Bonds.{name}", f"Bonds: {name}", self.bond[name])
        for name, choices in (("amortization", ["bullet", "sinking_fund", "level"]), ("call_type", ["none", "fixed", "make_whole"])):
            ws.data_validation(TOP, self.bond[name].left, TOP + self.B - 1, self.bond[name].left, {"validate": "list", "source": choices})
        ws.freeze_panes(TOP, 1)

    def _scenarios(self) -> None:
        """The scenarios' tables: each has the months of one scenario after another's, months 0, 1, 2 and so on up to the last that changes."""
        most, every = self.K + 1, self.scenarios.values()
        self.ratings = list(dict.fromkeys(rating for s in every for rating in (*s.spreads, *s.default_rates)))
        tables = {
            "Curves": ("Spot rates by month and term: annual effective, for a payment that many months ahead.", [float(t) for t in self.terms],
                       {n: s.spot_rates for n, s in self.scenarios.items()}),
            "Spreads": ("Credit spreads by month and rating, a year.", self.ratings or ["none"],
                        {n: _by_rating(s.spreads, self.ratings, s.spread, most) for n, s in self.scenarios.items()}),
            "Default rates": ("The chance that a bond defaults in a year, by month and rating.", self.ratings or ["none"],
                              {n: _by_rating(s.default_rates, self.ratings, s.annual_default_rate, most) for n, s in self.scenarios.items()})}
        for name, called in TABLES:
            holds, labels, paths = tables[name]
            ws = self.book.sheet(name, "input", holds,
                                 "Months 0, 1, 2 and so on for each scenario, up to the last one that changes. The empty rows at the end are for "
                                 "another scenario.", (22, 9, *[10] * len(labels)))
            self.book.headings(ws, TOP - 1, ["Scenario", "Month", *labels])
            kept = {n: _months_that_differ(p, most) for n, p in paths.items()}
            rows = sum(len(p) for p in kept.values())
            of, when, rates = (Grid(name, TOP, left, rows + SPARE_MONTHS, columns) for left, columns in ((0, 1), (1, 1), (2, len(labels))))
            self.book.values(ws, of, [n for n, p in kept.items() for _ in p] + [None] * SPARE_MONTHS)
            self.book.values(ws, when, [t for p in kept.values() for t in range(len(p))] + [None] * SPARE_MONTHS, "integer")
            self.book.values(ws, rates, [*np.vstack(list(kept.values())).tolist(), *[[None] * len(labels)] * SPARE_MONTHS], "rate")
            self.book.name(f"{called}_scenarios", of.block())
            self.book.name(f"{called}_rates", rates.block())
            self.book.name(f"{called}_{'terms' if name == 'Curves' else 'ratings'}", Grid(name, TOP - 1, 2, 1, len(labels)).block())
            self.book.takes(name, name, rates)
            ws.freeze_panes(TOP, 2)
        # The rows of a curve that need working out: as many months as it changes over, with room for a scenario to be added.
        self.R = min(self.K, max(SPARE_MONTHS, max(len(_months_that_differ(s.spot_rates, most)) for s in every)))
        self._scenario_list()

    def _scenario_list(self) -> None:
        book, count, scale = self.book, len(self.names) + SPARE_SCENARIOS, [(rating, moodys, letter) for rating, moodys, letter, *_ in RATING_SCALE]
        ws = book.sheet("Scenarios", "input",
                        "The scenarios to choose from, and where each one's rows are in the three tables; and the rating scale.",
                        "Type a new scenario's name in an empty row. A rating with a notch takes its letter's spread and default rate when the "
                        "tables have none of its own.", (26, *[17] * 6))
        book.headings(ws, TOP - 1, ["Scenario", *[f"{name}: {what}" for name, _ in TABLES for what in ("its first row", "its months")]], figures=1)
        names = Grid("Scenarios", TOP, 0, count)
        book.values(ws, names, [*self.names, *[None] * SPARE_SCENARIOS])
        book.name("Scenario_names", names.block())
        book.takes("Scenarios", "Scenarios", names)
        for k, (name, called) in enumerate(TABLES):
            for j, (what, formula, words) in enumerate((
                    ("first_row", "IFERROR(MATCH({own},%s_scenarios,0),0)", f"The first row of {name} with its name."),
                    ("months", "COUNTIF(%s_scenarios,{own})", f"How many rows of {name} have its name."))):
                cells = Grid("Scenarios", TOP, 1 + 2 * k + j, count)
                book.name(f"{called}_{what}", cells.block())
                for i in range(count):
                    book.formula(ws, TOP + i, cells.left, f'IF({{own}}="",0,{formula % called})'.replace("{own}", names.at(i, fix="c")),
                                 book.format("integer"))
                shown = f'IF({{own}}="",0,{formula % called})'.replace("{own}", names.at(0, fix="c"))
                book.lists(Listed(f"{name}: its {what.replace('_', ' ')}", f"{words} 0 for an empty row.", cells, tidy(book.on(ws, shown)),
                                  name=f"{called}_{what}"))
        ws.write_string(TOP - 2, 9, "Rating scale", book.format(bold=True))
        book.headings(ws, TOP - 1, ["S&P, Fitch", "Moody's", "Letter"], 9)
        book.values(ws, Grid("Scenarios", TOP, 9, len(scale), 3), scale)
        for j, name in enumerate(("Scale_ratings", "Scale_moodys", "Scale_letters")):
            book.name(name, Grid("Scenarios", TOP, 9 + j, len(scale)).block())
        book.takes("Rating scale", "Scenarios: rating scale", Grid("Scenarios", TOP, 9, len(scale), 3))

    # -- each bond's terms ------------------------------------------------------

    def _terms_sheet(self) -> None:
        """A row for each bond, with the platform's default where the inventory has a blank. It is filled in once every sheet it reads is there."""
        in_scale = "INDEX(Scale_letters,MATCH({rating},%s,0))"
        rated = "IFERROR(MATCH({rating},Spread_ratings,0),MATCH({letter},Spread_ratings,0))"
        self.own = StepSheet(self.book, "Bond terms",
                             "Each bond's terms as the other sheets use them, with the platform's default where Bonds has a blank.", "",
                             "No.", (
            Part("The bond", "A1", (
                Col("name", "Bond", "label", "From Bonds.", 'IF({given.asset_id}="","",{given.asset_id})'),
                Col("par", "Par ($)", "dollars", "From Bonds. 0 for an empty row.", "N({given.par})"),
                Col("coupon", "Coupon a year", "rate", "From Bonds.", "N({given.coupon_rate})"),
                Col("matures", "Maturity month", "integer", "From Bonds.", "N({given.maturity_months})"))),
            Part("Its coupon dates", "A1", (
                Col("every", "Months between coupons", "integer", "From Bonds. Blank: 6.",
                    'IF({given.coupon_interval_months}="",6,{given.coupon_interval_months})'),
                Col("over", "Months over, after whole periods to maturity", "integer", "What is left of the months to maturity.",
                    "MOD({matures},{every})"),
                Col("back", "First coupon, counted back from maturity", "integer", "The months over, or a whole period.",
                    "IF({over}=0,{every},{over})"),
                Col("first", "First coupon month", "integer",
                    "From Bonds. Blank: counted back. At 0 a coupon is paid today, and the next is a period later.",
                    'IF({given.months_to_next_coupon}="",{back},IF({given.months_to_next_coupon}<=0,{every},{given.months_to_next_coupon}))'),
                Col("dates", "Coupon dates to maturity", "integer", "Periods from the first one to maturity, a part of one counted as one, and 1.",
                    "IF({matures}<={first},1,ROUNDUP(({matures}-{first})/{every},0)+1)"))),
            Part("How its par is repaid", "A1", (
                Col("kind", "Repayment", "text", "From Bonds. Blank: bullet, all of it at maturity.",
                    'IF({given.amortization}="","bullet",{given.amortization})'),
                Col("rate", "Coupon for a whole period", "rate", "A year's, for so many months.", "{coupon}*{every}/12"),
                Col("growth", "$1 with that coupon added at every date", "factor", "For level payments.", "(1+{rate})^{dates}"),
                Col("sink_from", "Coupon dates before the first sinking fund payment", "integer",
                    "It is on the first coupon date from the month Bonds gives.",
                    "ROUNDUP(MAX(0,N({given.sinking_fund_start_months})-{first})/{every},0)"),
                Col("sinks", "Sinking fund payment ($)", "cents", "A year's share of par, for so many months. 0 for a bond without a sinking fund.",
                    'IF({kind}="sinking_fund",N({given.sinking_fund_rate})*{par}*{every}/12,0)'))),
            Part("Its spread and default rate", "A3, A4", (
                Col("rating", "Rating", "text", "From Bonds. Blank: A.", 'IF({given.rating}="","A",{given.rating})'),
                Col("letter", "Its letter", "text", "From the rating scale on Scenarios, in either notation.",
                    f"IFERROR({in_scale % 'Scale_ratings'},{in_scale % 'Scale_moodys'})"),
                Col("rated", "Its column in Spreads and Default rates", "integer", "The rating's own, or its letter's.",
                    f"IF({{par}}=0,1,{rated})" if self.ratings else "1"),
                Col("extra", "Spread of its own", "rate", "From Bonds.", "N({given.spread_adjustment})"))),
            Part("Its call", "A1", (
                Col("fixed", "The issuer may call it at the call price (1 = yes)", "integer", "When Bonds says fixed.",
                    'IF({given.call_type}="fixed",1,0)'),
                Col("call_from", "First call month", "integer", "From Bonds.", "N({given.first_call_months})"),
                Col("price", "Call price then, for $1 of par", "factor", "From Bonds. Blank: 1.", 'IF({given.call_price}="",1,{given.call_price})'),
                Col("par_from", "Month it can be called at par from", "integer", "From Bonds. Blank: none, the call price stays.",
                    'IF({given.par_call_months}="","none",{given.par_call_months})'),
                Col("calls", "How it is called: 0 never, 1 if it pays, 2 in a known month", "integer", "In a known month when Bonds gives one.",
                    'IF({given.call_month}<>"",2,{fixed})'),
                Col("given_call", "Known month of its call (0 = none)", "integer", "From Bonds, when it is before maturity.",
                    "IF(AND(N({given.call_month})>=1,N({given.call_month})<{matures}),ROUND({given.call_month},0),0)"),
                Col("first_pays", "First month a call pays (0 = none)", "integer", "The first 1 in its row of Worth calling.",
                    "IFERROR(MATCH(1,{sheet.pays},0)-1,0)"),
                Col("called", "Month it is called (0 = not)", "integer", "The known month, else the first that pays.",
                    "IF({given_call}>0,{given_call},{first_pays})"),
                Col("last", "Month of its last payment", "integer", "Of its call or its maturity.", "IF({called}>0,{called},{matures})"))),
            Part("Its book value", "A2", (
                Col("booked", "Book value today ($)", "dollars", "From Bonds. Blank: par.", 'IF({given.book_value}="",{par},{given.book_value})'),)),
            Part("For the comparison", "", (
                Col("engine_row", "Its row on Engine, within each figure", "integer", "The bonds of the scenarios before, and its number.",
                    f"(Scenario_row-1)*{self.B * len(REPORTED)}+{{t}}"),))), self.B, width=14, height=68, start=1)
        self.own.ws.freeze_panes(TOP, 2)

    def _fill_in_terms(self) -> None:
        self.own.write(given=Columns(self.bond), sheet=Columns({"pays": self.sheets["pays"]}))

    def _of_bond(self, term: str) -> Grid:
        """Where a term of the bonds is: on `Bond terms`, or the yield on `Book yield`."""
        return self.yields.grids["yield"] if term == "yield" else self.own.grids[term]

    # -- the scenario chosen, by month ------------------------------------------------------------

    def _months(self) -> None:
        """Which row of the scenario tables each month reads."""
        parts = (Part("Rows of the chosen scenario", "A3, A4", tuple(
            Col(called, f"Row of {name}", "integer", "The scenario's first row there, and so many months on: its last one from then on.",
                f"INDEX({called}_first_row,Scenario_row)+MIN({{t}},INDEX({called}_months,Scenario_row)-1)", again=called != "Curve")
            for name, called in TABLES)),)
        sheet = StepSheet(self.book, "Months", "Which row of the scenario tables each month reads, for the scenario chosen.", "", "Month", parts,
                          self.K + 1, width=24,
                          height=20)
        sheet.write()
        for _, called in TABLES:
            self.book.name(f"{called}_row", sheet.whole(called))

    def _spot_rates(self) -> None:
        """The curve at every month ahead: by month down, and by how many months ahead a payment is across."""
        book, K = self.book, self.K
        ws = book.sheet("Spot rates", "calculation",
                        "The chosen scenario's spot rate in each month (down) for a payment so many months ahead (across).",
                        "On the line between the two terms of the curve around it. Months after the last row have the rates of the last row.",
                        (52, 16, *[11] * K))
        for row, label in ((TOP - 3, "The curve's last term at or before it (its number)"), (TOP - 2, "Weight on the next one's rate")):
            ws.write_string(row, 0, label, book.format(bold=True))
        book.headings(ws, TOP - 1, ["Month, and months ahead", "Row of Curves", *range(1, K + 1)], figures=1)
        place, share, ahead = (Grid(ws.name, row, 2, 1, K) for row in (TOP - 3, TOP - 2, TOP - 1))
        self.spot, self.ahead = Grid(ws.name, TOP, 2, self.R, K), ahead
        rows = Grid(ws.name, TOP, 1, self.R)
        book.name("Spot_rates", self.spot.block())

        def at(k: int, t: int = 0) -> Dict[str, str]:
            return {"ahead": ahead.at(0, k, "r"), "place": place.at(0, k, "r"), "weight": share.at(0, k, "r"), "row": rows.at(t, 0, "c"),
                    "t": Grid(ws.name, TOP, 0).at(t, 0, "c")}
        steps = (
            (place, "The curve's last term at or before it", "Short of the very last. The first one for a payment before it.",
             f"MAX(1,MIN({len(self.terms) - 1},IFERROR(MATCH({{ahead}},Curve_terms,1),1)))", "integer"),
            (share, "Weight on the next one's rate", "How far the payment is on the way to the next term.",
             "MAX(0,MIN(1,({ahead}-INDEX(Curve_terms,{place}))/(INDEX(Curve_terms,{place}+1)-INDEX(Curve_terms,{place}))))", "factor"),
            (rows, "Row of Curves", "From Months.", "INDEX(Curve_row,{t}+1)", "integer"),
            (self.spot, "Spot rate", "The rates at the two terms, by their weights.",
             "INDEX(Curve_rates,{row},{place})*(1-{weight})+INDEX(Curve_rates,{row},{place}+1)*{weight}", "rate"))
        for cells, heading, words, formula, kind in steps:
            fmt, text = book.format(kind), tidy(formula)
            for t in range(cells.rows):
                for k in range(cells.columns):
                    ws.write_formula(cells.top + t, cells.left + k, "=" + book.on(ws, fill(text, at(k, t).__getitem__)), fmt)
            book.lists(Listed(heading, words, cells, book.on(ws, fill(text, at(0).__getitem__)), "A3"))
        for t in range(self.R):
            ws.write_number(TOP + t, 0, t, book.format("integer"))
        ws.freeze_panes(TOP, 2)

    # -- a sheet for each step, by bond and month -------------------------------------------------------

    def _monthly(self, one: Monthly, kind: str = "calculation") -> None:
        """Write a step for every bond and month."""
        book, cells = self.book, self.sheets.setdefault(one.key, self._cells(one, self.N))
        ws = book.sheet(one.name, kind, one.holds, one.words, (20, *[12] * (len(one.terms) + cells.columns)))
        if one.terms:
            ws.write_string(TOP - 2, 1, "Its terms", book.format(bold=True))
        ws.write_string(TOP - 2, cells.left, "By month", book.format(bold=True))
        headings = {"yield": "Book yield, a month", **{column.key: column.heading for column in self.own.columns}}
        book.headings(ws, TOP - 1, ["Bond", *[headings[term] for term in one.terms], *range(cells.columns)], figures=1)
        if one.terms:
            ws.set_row(TOP - 1, 13 * max(-(-len(headings[term]) // 11) for term in one.terms) + 2)
        kinds, fmt = {"yield": "factor", **{column.key: column.kind for column in self.own.columns}}, book.format(one.kind)
        for b in range(self.B):
            for j, term in enumerate(("name", *one.terms)):
                book.formula(ws, TOP + b, j, self._of_bond(term).at(b), book.format(kinds[term], align="right" if j else "left"))
        text, read = tidy(one.formula), {}
        for t in range(cells.columns):
            rule = one.opening if t == 0 and one.opening else one.ending if t == self.K and one.ending else text
            for b in range(self.B):
                formula = fill(rule, lambda name: (read.get(name) or read.setdefault(name, self._reader(one, cells, name)))(b, t))
                if one.array and rule is text:
                    ws.write_array_formula(TOP + b, cells.left + t, TOP + b, cells.left + t, f"{{={formula}}}", fmt)
                else:
                    ws.write_formula(TOP + b, cells.left + t, "=" + formula, fmt)
        shown = 1 if one.opening else 0
        book.lists(Listed(one.name, f"{one.holds} {one.words}", Grid(one.name, TOP, cells.left + shown),
                          fill(text, lambda name: self._reader(one, cells, name)(0, shown)), one.step, one.opening, one.name.replace(" ", "_")))
        book.name(one.name.replace(" ", "_"), cells.block())
        ws.freeze_panes(TOP, cells.left)

    def _reader(self, one: Monthly, cells: Grid, name: str) -> Callable[[int, int], str]:
        """What a `{name}` stands for in the formula of a bond and a month."""
        if name == "t":
            return lambda b, t: f"{xl_col_to_name(cells.left + t)}${TOP}"
        if name in one.terms:
            letter = xl_col_to_name(1 + one.terms.index(name))
            return lambda b, t: f"${letter}{TOP + 1 + b}"
        if name == "ahead":
            return lambda b, t: self.ahead.across(0, 0, self.K - t - 1, "rc")
        if name == "spot":
            return lambda b, t: self.spot.across(min(t, self.R - 1), 0, self.K - t - 1, "rc")
        key, _, ending = name.partition("_")
        other = self.sheets[key]
        front = "" if other.sheet == cells.sheet else other.prefix
        if ending == "later":
            last = xl_col_to_name(other.left + self.K)
            return lambda b, t: f"{front}{xl_col_to_name(other.left + t + 1)}{TOP + 1 + b}:${last}{TOP + 1 + b}"
        moved = other.left - (ending == "before")
        return lambda b, t: f"{front}{xl_col_to_name(moved + t)}{TOP + 1 + b}"

    # -- Step A2: the book yield ----------------------------------------------------------------------------

    def _book_yield(self) -> None:
        """The rate at which what a bond pays is worth its book value today, found in steps by Newton's method."""
        self.book.name("Month_numbers", Grid("Cash flows", TOP - 1, self.sheets["flow"].left, 1, self.K + 1).block())
        parts = [Part("The search", "A2", (Col("name", "Bond", "label", "From Bond terms.", "{own.name}"),
                                           Col("rate0", "Monthly rate to start from", "factor", "The engine starts there too.", f"{FIRST_YIELD}")))]
        for k in range(1, YIELD_STEPS + 1):
            parts.append(Part(f"Step {k}", "A2", (
                Col(f"worth{k}", "Its payments are worth ($)", "cents", "At the rate before.",
                    f"SUMPRODUCT({{sheet.flow}}*(1+{{rate{k - 1}}})^(-Month_numbers))", again=k > 1),
                Col(f"slope{k}", "What that falls by, for each 1 on the rate ($)", "dollars", "Each payment's worth times its month, over 1 + rate.",
                    f"SUMPRODUCT(Month_numbers*{{sheet.flow}}*(1+{{rate{k - 1}}})^(-Month_numbers))/(1+{{rate{k - 1}}})", again=k > 1),
                Col(f"rate{k}", "Next rate", "factor", "The rate before, and (worth - book value) / slope.",
                    f"IF({{own.par}}=0,0,MAX(-0.9,{{rate{k - 1}}}+({{worth{k}}}-{{own.booked}})/{{slope{k}}}))", again=k > 1))))
        parts.append(Part("Its book yield", "A2", (
            Col("yield", "Book yield, a month", "factor",
                "The last rate. A bond that is never called has the purchase yield of Bonds, if there is one.",
                f'IF(AND({{given.purchase_yield}}<>"",{{own.calls}}=0),(1+{{given.purchase_yield}})^(1/12)-1,{{rate{YIELD_STEPS}}})'),
            Col("yearly", "Book yield, a year", "rate", "The same over 12 months.", "(1+{yield})^12-1"))))
        self.yields = StepSheet(self.book, "Book yield", "The monthly rate at which what a bond pays is worth its book value today.",
                                "It is found in steps by Newton's method: next rate = this rate + (worth - book value) / slope.", "No.", parts,
                                self.B, start=1)
        self.yields.write(own=self.own, given=Columns(self.bond), sheet=Columns({"flow": self.sheets["flow"]}))
        self.yields.ws.freeze_panes(TOP, 2)

    # -- what the projection reports, and the engine's -----------------------------------------------------

    def _reported(self) -> None:
        """Every figure after expected defaults, the engine's, and the differences."""
        book, size = self.book, self.B * len(REPORTED)                                 # the rows of one scenario
        for key, name, own, holds in (("value", "Reported value", "value", "Market value after expected defaults ($), as the projection reports it."),
                                      ("book", "Reported book", "book", "Book value after expected defaults ($), as the projection reports it."),
                                      ("cash", "Reported cash", "flow", "Coupons and principal paid by the bonds that have not defaulted ($).")):
            step = Monthly(f"reported_{key}", name, "cents", "A5", holds, "Times the share not defaulted.", (), f"{{{own}}}*{{alive}}")
            self._monthly(step, "result")
        ws = book.sheet("Engine", "check", "What the engine gives for every scenario ($), for the inputs as this file was written.",
                        widths=(26, 24, 20, *[12] * self.N))
        book.headings(ws, TOP - 1, ["Scenario", "Figure", "Bond", *range(self.N)], figures=3)
        ids = [*self.bonds["asset_id"].astype(str), *["(empty)"] * SPARE_BONDS]
        rows = [(name, what, bond) for name in self.names for _, what, _ in REPORTED for bond in ids]
        book.values(ws, Grid("Engine", TOP, 0, len(rows), 3), rows, "text", "engine")
        book.values(ws, Grid("Engine", TOP, 3, len(rows), self.N), np.vstack([self.engine[name][key] for name in self.names for key, *_ in REPORTED]),
                    "cents", "engine")
        ws.freeze_panes(TOP, 3)
        for k, (key, what, _) in enumerate(REPORTED):
            self.sheets[f"engine{key}"] = Grid("Engine", TOP + k * self.B, 3, len(rows) - k * self.B, self.N)
            self._difference(key, what)
        book.name("Engine_values", self.sheets["enginevalue"].block())
        assert size == len(rows) // len(self.names)

    def _difference(self, key: str, what: str) -> None:
        """This workbook's figure less the engine's, for every bond and month: the engine has none, 0, for a scenario that has been added."""
        engine, own, book = self.sheets[f"engine{key}"], self.sheets[f"reported_{key}"], self.book
        name = f"Difference {'value' if key == 'value' else key}"
        cells = self.sheets[f"apart_{key}"] = Grid(name, TOP, 2, self.B, self.N)
        ws = book.sheet(name, "check", f"{what}: this workbook's figure less the engine's ($).",
                        "The engine's is on Engine, in the row for the scenario and bond.",
                        (20, 12, *[12] * self.N))
        book.headings(ws, TOP - 1, ["Bond", "Its row on Engine", *range(self.N)], figures=1)
        ws.set_row(TOP - 1, 28)

        def formula(b: int, t: int) -> str:
            return f"{own.at(b, t)}-IFERROR(INDEX({engine.down(t)},$B{TOP + 1 + b}),0)"
        for b in range(self.B):
            book.formula(ws, TOP + b, 0, self.own.grids["name"].at(b))
            book.formula(ws, TOP + b, 1, self.own.grids["engine_row"].at(b), book.format("integer"))
            for t in range(self.N):
                book.formula(ws, TOP + b, 2 + t, formula(b, t), book.format("tiny"))
        book.lists(Listed(name, f"{what}: this workbook's figure less the engine's.", cells, tidy(formula(0, 0))))
        ws.freeze_panes(TOP, 2)

    # -- results ------------------------------------------------------------------------------------------------

    def _one_bond(self, ws: Any) -> None:
        """The choices, what the bond is worth, and the bond; then its payments on a sheet of their own."""
        book, K = self.book, self.K
        book.choice(ws, 4, "Scenario", self.names[0], "text", "Scenario", "=Scenario_names")
        book.choice(ws, 5, "Bond", str(self.bonds["asset_id"].iloc[0]), "text", "Bond", "=Bonds_asset_id")
        book.choice(ws, 6, f"Valuation month (0 is today, up to {self.N - 1})", 0, "integer", "Valuation_month")
        ws.data_validation(6, 1, 6, 1, {"validate": "integer", "criteria": "between", "minimum": 0, "maximum": self.N - 1,
                                        "error_message": f"A month from 0 to {self.N - 1}."})
        book.choice(ws, 7, "Saving that makes a call worthwhile, of the call price", self.prepayment.call_threshold, "percent", "Call_threshold")

        def line(row: int, name: str, label: str, formula: str, kind: str, words: str = "", step: str = "", role: str = "calc",
                 left: int = 0) -> None:
            cell = Grid(ws.name, row, left + 1)
            ws.write_string(row, left, label)
            book.formula(ws, row, left + 1, formula, book.format(kind, role, align="right"))
            book.name(name, cell.at(fix="rc"))
            book.lists(Listed(label, words, cell, tidy(book.on(ws, formula)), step, name=name))
        line(8, "Bond_row", "Number of the bond", "MATCH(Bond,Bonds_asset_id,0)", "integer", "Its row on every sheet with a row for each bond.")
        line(9, "Scenario_row", "Number of the scenario", "MATCH(Scenario,Scenario_names,0)", "integer", "Its place on Scenarios.")
        book.headings(ws, 3, ["The bond", ""], 4)
        for i, (name, kind) in enumerate(BOND_COLUMNS):
            found = f"INDEX(Bonds_{name},Bond_row)"
            ws.write_string(4 + i, 4, name)
            book.formula(ws, 4 + i, 5, f'IF({found}="","",{found})', book.format(kind, align="right"))
        below = 4 + len(BOND_COLUMNS)
        for row, name, label, term, kind in ((below, "Call_kind", "How it is called: 0 never, 1 if it pays, 2 known", "calls", "integer"),
                                             (below + 1, "Called_in", "Month it is called in (0 = not)", "called", "integer")):
            line(row, name, label, f"INDEX({self.own.whole(term)},Bond_row)", kind, "From Bond terms.", "A1", left=4)
        line(below + 2, "Spread_then", "Its spread at the valuation month", "INDEX(Credit_spread,Bond_row,Valuation_month+1)", "rate",
             "From Credit spread.", "A3",
             left=4)
        flows = StepSheet(
            book, "Payments to come",
            "The bond, scenario and month chosen on One bond: every payment still to come, and what it is worth in that month.", "",
            "Months ahead", (
                Part("What is due", "A1", (
                    Col("month", "Month", "integer", "So many after the valuation month.", "Valuation_month+{t}"),
                    Col("due", "Payment due ($)", "cents", "From Payments due; from Cash flows for a bond whose call is known.",
                        f"IF({{month}}>{K},0,IF(Call_kind=2,INDEX(Cash_flows,Bond_row,{{month}}+1),INDEX(Payments_due,Bond_row,{{month}}+1)))"),
                    Col("owed", "Par owed after it ($)", "dollars", "From Par outstanding.",
                        f"IF({{month}}>{K},0,INDEX(Par_outstanding,Bond_row,{{month}}+1))"))),
                Part("What it is worth", "A3", (
                    Col("spot", "Spot rate for so many months", "rate", "From Spot rates, in the valuation month.",
                        f"INDEX(Spot_rates,MIN(Valuation_month,{self.R - 1})+1,{{t}})"),
                    Col("factor", "Discount factor", "factor", "At that rate and the bond's spread.", "(1+{spot}+Spread_then)^(-{t}/12)"),
                    Col("worth", "Worth then ($)", "cents", "The payment, discounted.", "{due}*{factor}"),
                    Col("total", "Worth of all up to here ($)", "cents", "They are added up.", "SUM({worth_so_far})"))),
                Part("If the issuer calls it here", "A3", (
                    Col("if_called", "Worth of that and the call amount ($)", "cents",
                        "All up to here, and the call amount discounted. Blank when it cannot be called "
                        "then.", f'IF({{month}}>{K},"",IF(INDEX(Can_be_called,Bond_row,{{month}}+1)=1,'
                        '{total}+INDEX(Call_amount,Bond_row,{month}+1)*{factor},""))'),))), K, width=17, height=30, start=1)
        flows.write()
        book.headings(ws, 11, ["What it is worth at that month", "$", "For 100 of par owed"], figures=1)
        lines = (
            ("Held_to_the_end", "Held to its last payment", f"SUM({flows.whole('worth')})", "cents", "All of its payments, discounted.", "A3"),
            ("Lowest_called", "The lowest it is worth if the issuer calls it", f"IF(Call_kind=1,MIN({flows.whole('if_called')}),Held_to_the_end)",
             "cents",
             "Over every month it can be called in. Held to the end when it cannot.", "A3"),
            ("Value_then", "Market value", "IF(AND(Called_in>0,Valuation_month>=Called_in),0,MIN(Held_to_the_end,Lowest_called))", "cents",
             "The lower of the two, and nothing once it is called.", "A3"),
            ("Owed_then", "Par owed ($)", "INDEX(Par_outstanding,Bond_row,Valuation_month+1)", "dollars", "From Par outstanding.", "A1"),
            ("Share_left", "Share not lost to defaults by then", "INDEX(Not_defaulted,Bond_row,Valuation_month+1)", "factor", "From Not defaulted.",
             "A4"),
            ("Reported_then", "Market value after defaults, as the projection reports it", "Value_then*Share_left", "cents", "Their product.", "A5"),
            ("Engine_then", "The engine's figure",
             f"IFERROR(INDEX(Engine_values,(Scenario_row-1)*{self.B * len(REPORTED)}+Bond_row,Valuation_month+1),0)", "cents", "From Engine.", ""),
            ("Apart", "Difference", "Reported_then-Engine_then", "tiny", "", ""))
        for row, (name, label, formula, kind, words, step) in enumerate(lines, start=12):
            line(row, name, label, formula, kind, words, step, "engine" if name == "Engine_then" else "calc")
            if row < 15:
                book.formula(ws, row, 2, f"IF(Owed_then=0,0,100*{name}/Owed_then)", book.format("number"))
        ws.write_string(21, 0, "Do all the bonds tie to the engine?", book.format(bold=True))
        book.formula(ws, 21, 1, "Check!E4", book.format(bold=True, align="right"))

    def _portfolio(self) -> List[Part]:
        """The bonds added up: this workbook's, the engine's, and the differences."""
        def total(key: str) -> Callable[[int], str]:
            return lambda t: f"SUM({Grid(self._name_of(key), TOP, self._left_of(key), self.B, self.N).down(t)})"
        return [
            Part("This workbook", "", tuple(Col(f"own_{key}", what, "dollars", "All the bonds added up.", total(f"reported_{key}"), again=k > 0)
                                            for k, (key, what, _) in enumerate(REPORTED))),
            Part("The engine", "", tuple(Col(f"their_{key}", what, "dollars", "This workbook's less the difference.",
                                             f"{{own_{key}}}-{{apart_{key}}}", again=k > 0)
                                         for k, (key, what, _) in enumerate(REPORTED))),
            Part("Difference", "", tuple(Col(f"apart_{key}", what, "tiny", "All the bonds added up.", total(f"apart_{key}"), again=k > 0)
                                         for k, (key, what, _) in enumerate(REPORTED)))]

    @staticmethod
    def _name_of(key: str) -> str:
        """The sheet with a reported figure, or its difference."""
        kind, _, what = key.partition("_")
        return f"{'Reported' if kind == 'reported' else 'Difference'} {what}"

    @staticmethod
    def _left_of(key: str) -> int:
        """Its first column with a month."""
        return 1 if key.startswith("reported") else 2


__all__ = ["BOND_COLUMNS", "write_bond_values"]
