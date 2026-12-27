"""
amw.audit.ltc_reserve
=====================
**The statutory reserve of one long-term care policy at a time in Excel: Step 6 worked out again in live formulas.**

Inputs : policies in the model point layout and a best estimate `Basis` that holds statutory reserves. `ltc_inputs` writes both bases out
         as input sheets.
Calc   : for the policy and the month chosen on the first sheet. The policy's lives are projected three times, each on a sheet of its own
         (`ltc_lives`): on the best estimate from the valuation date, on the statutory rates from the same date, and on the statutory rates from
         its issue.

           - Active-life reserve: the last of the three gives the net premium, which is fixed at issue; the second gives the reserve held for
             each active life, claim costs to come less net premiums to come; the first says how many lives it is held for.
           - Claim reserve: the claims open in the chosen month, by when they began, times the statutory value of what each is still to be paid.

Outputs: a workbook that ties to the engine for every policy in it, whichever is chosen: the active-life reserve in every month, and the claim
         reserve in the chosen one.

It covers reserves held on a table of claim costs with a net level or preliminary term premium, and the same terms as the projection
workbook (`ltc`).

Upstream  : `ltc_inputs` (the input sheets), `ltc_lives` (the policy's lives) and `ProjectionEngine` (the figures the `Check` sheet compares
            with).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps 6 to 6c; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Union

import numpy as np
import pandas as pd

from amw.core import (
    MONTHS_PER_YEAR, AssumptionType, Basis, Occupancy, ReserveItem, ValuationMethod, coerce_model_points, months_in_force, policies_in_force,
)
from amw.projection import LTCProduct, ProjectionEngine

from .input_map_policies import LTC_RESERVE
from .ltc_inputs import LtcInputs
from .ltc_lives import FOR_LIFE, OF_A_PROJECTION, Projection, claims_and_lives, numbered, own_names, policy_terms, rates_sheet
from .policy_sheets import Chosen, Measure, by_month_sheet, engine_sheet
from .sheets import Book, Comparison, Grid, NotCovered, largest
from .step_sheets import Col, NamedCells, Part, StepSheet, Term

#: The preliminary term of each reserve method, in months.
PRELIMINARY_TERMS = {ValuationMethod.NET_LEVEL_PREMIUM: 0, ValuationMethod.ONE_YEAR_PRELIM_TERM: 12, ValuationMethod.TWO_YEAR_PRELIM_TERM: 24}
METHODS = [method.value for method in PRELIMINARY_TERMS]
_HOW_TO = [
    "Reserve: choose a policy, and a number of months after the valuation date. Every sheet follows.",
    "Policies and the tables: change any figure on yellow. The sheets named Statutory are the reserve's basis, the others the run's.",
    "The Check sheet compares the active-life reserve in every month, and the claim reserve in the chosen one, with the engine's for the inputs as "
    "written.",
    "To follow the calculation, read the sheets from Policy on in order: the policy's terms, its rates, how a claim runs off, its lives, then the "
    "net premium and the two reserves. The sheets of lives and of claims are laid out as in the projection workbook.",
    "Sheets of claims run from the last claim month up to 0, so that a claim that began s months ago lines up with claim month s on the sheets of "
    "lives.",
]


def write_ltc_reserve(path: Union[str, Path], model_points: pd.DataFrame, basis: Basis, title: str = "Long-term care reserves",
                      month: int = 12) -> Path:
    """Write the workbook for these policies, and give back where it is. `basis` is the run's, with the statutory basis its reserves are
    held on. It opens on the first policy, `month` months after the valuation date."""
    return _Reserve(Path(path), policies_in_force(coerce_model_points(model_points)).reset_index(drop=True), basis, title, month).write()


def _refuse_what_is_not_covered(points: pd.DataFrame, run: Basis, statutory: Basis) -> None:
    if (points.get("product", pd.Series("ltc", index=points.index)).astype(str) != "ltc").any():
        raise NotCovered("The workbook values long-term care policies (product 'ltc') only.")
    if not statutory.claim_cost_reserve or statutory.valuation_method not in PRELIMINARY_TERMS:
        raise NotCovered("The workbook needs a reserve on a table of claim costs with a net level or preliminary term premium, as "
                         "build_basis('best_estimate') holds when its assumption set has a `claim_cost` table.")
    if run.lapse_stress is not None or any(b.overlays.get(a, 1.0) != 1.0 for b in (run, statutory)
                                           for a in (AssumptionType.RECOVERY, AssumptionType.CONTINUANCE)):
        raise NotCovered("The workbook has no lapse stress, and no multiple on payments or on the share of terminations that recover: use the lapse, "
                         "claim recovery and claim mortality multiples.")


class _Reserve:
    """Writes the workbook. It has `N` months from the valuation date, `issued` months from issue, and `D` claim months."""

    def __init__(self, path: Path, points: pd.DataFrame, basis: Basis, title: str, month: int) -> None:
        self.statutory = basis.reserve_basis or basis
        _refuse_what_is_not_covered(points, basis, self.statutory)
        self.points, self.basis = points, basis
        self.engine = ProjectionEngine().project(points, basis, product=LTCProduct()).frame
        in_force, ages = months_in_force(points), points["issue_age"].to_numpy(dtype=float)
        ends = [points["maturity_age"].fillna(b.provider.last_table_age(AssumptionType.MORTALITY) + 1.0).to_numpy(dtype=float)
                for b in (basis, self.statutory)]
        self.N = int(max((MONTHS_PER_YEAR * np.ceil(e - ages) - in_force).max() for e in ends)) + 1
        self.issued = int((MONTHS_PER_YEAR * np.ceil(ends[1] - ages)).max()) + 1
        self.years = int(max(self.issued, in_force.max() + self.N)) // MONTHS_PER_YEAR + 1
        self.month = min(max(month, 0), self.N - 1)
        library, law = basis.provider.library, self.statutory.provider.library
        self.book = Book(
            path, title,
            "Works out the statutory reserve of one long-term care policy at a time, from its terms and the rates: the net premium fixed at issue, "
            "the reserve for its active lives in every month, and the reserve for the claims open in the month you choose. It is Step 6 of "
            "docs/formula-map.md worked out again in Excel, and the Check sheet shows that the two agree.",
            _HOW_TO, [f"{what}: assumption set {lib.dir.name}. {lib.manifest.get('_note', '')}"
                      for what, lib in (("The run", library), ("The reserve", law))][:1 if library.dir == law.dir else 2], LTC_RESERVE)

    def write(self) -> Path:
        """The results first, then the inputs, then the calculation in order, then the check."""
        book = self.book
        result = book.sheet("Reserve", "result", "The reserve of one policy. Choose it, and a month, in the yellow cells.",
                            widths=(62, 24, 18, 18))
        by_month = book.sheet("By month", "result", "The chosen policy's reserve month by month: this workbook's, the engine's, and the differences.",
                              widths=(8, 12, *[17] * 9))
        self.run = LtcInputs(book, self.points, self.basis, cash_flows=False, more=("valuation_method",))
        self.law = LtcInputs(book, self.points, self.statutory, of="Statutory", beside=self.run, cash_flows=False, methods=METHODS)
        self.D = self._claim_months_tracked()
        self.chosen = Chosen(book, result, self.run.policy, self.points, self.N, self.month)
        self._policy()
        self._lives()
        self.premium = self._net_premium()
        self.active = self._active_life_reserve()
        self.ahead = self._payments_ahead()
        self.open_claim = self._open_claim()
        self.claims = self._claim_reserve()
        comparisons = self._compare(by_month)
        self._result(result)
        book.check(comparisons)
        return book.close()

    def _claim_months_tracked(self) -> int:
        """How many claim months are laid out: as far as any policy's benefits run."""
        window = self.points["elimination_period_months"].fillna(0.0) + self.points["benefit_period_months"].fillna(np.inf)
        return int(min(max(self.run.claim_months, self.law.claim_months) + 1, np.minimum(window, self.issued).max()))

    # -- the chosen policy, and its lives ---------------------------------------------------

    def _policy(self) -> None:
        """Its record, and what follows from it once: on both bases, where they differ."""
        cells = NamedCells(self.book, "Policy", "calculation", "The chosen policy: its record, and what follows from it once.",
                           "Each line has a name, which the formulas of the next sheets use. Those of the reserve's basis start with Statutory.")
        add = cells.term
        policy_terms(cells, self.chosen, [self.run, self.law])
        cells.part("Its reserve method", "6b")
        if "valuation_method" in self.run.policy:
            self.chosen.record(cells, "valuation_method", "Own_method", "Reserve method of its own", "text", '""',
                               "the usual one on Statutory assumptions")
            add("Method", "Reserve method", 'IF(Own_method<>"",Own_method,Usual_method)', "text", "The policy's own, else the usual one.")
        else:
            add("Method", "Reserve method", "Usual_method", "text", "The one on Statutory assumptions.")
        term = "NA()"
        for method, months in reversed(PRELIMINARY_TERMS.items()):
            term = f'IF(Method="{method.value}",{months},{term})'
        add("Preliminary_term", "Months of preliminary term", term, "integer", "An error for a method this workbook does not have.")
        add("Statutory_months_from_issue", "Statutory months from issue until coverage ends", "Months_in_force+Statutory_months_left")
        cells.part("Whether this workbook covers it")
        add("Third_group", "It needs a third group of lives (1 = yes)",
            f"IF(AND(Restored_after<{FOR_LIFE},OR(Later_elimination<>Elimination,Reclaim_multiple<>1,Statutory_reclaim_multiple<>1)),1,0)", "integer",
            "Its pool can be restored, and a later claim has another elimination period or incidence than a first one.")
        add("Months_needed", "Months from the valuation date it needs", "MAX(Months_left,Statutory_months_left)")
        add("Claim_months_needed", "Claim months it needs", "MIN(First_benefits_end,MAX(Claim_table_months,Statutory_claim_table_months)+1)")
        add("Has_room", "There is room for them (1 = yes)",
            f"IF(OR(Statutory_months_left=0,AND(Months_needed<{self.N},Statutory_months_from_issue<{self.issued})),1,0)", "integer",
            f"The sheets have {self.N} months from the valuation date and {self.issued} from issue. With no months left there is nothing to hold.")
        add("Has_claim_room", "And for its claims (1 = yes)", f"IF(MIN(Claim_months_needed,{self.issued})<={self.D},1,0)", "integer",
            f"The sheets of claims have {self.D} claim months.")
        add("Covered", "This workbook covers it (1 = yes)", "IF(AND(Third_group=0,Has_room=1,Has_claim_room=1),1,0)")

    def _lives(self) -> None:
        """The policy's rates, claims and lives on both bases (Steps 1 to 4b): the statutory lives twice, from the valuation date and from issue."""
        book, law = self.book, own_names(self.law)
        since_issue = {**law, **{name: f"Issue_{name[0].lower()}{name[1:]}" for name in (*OF_A_PROJECTION, *numbered("Weight", self.law))},
                       "Months_left": "Statutory_months_from_issue", "Lives_active": "Policy_count"}
        rates = rates_sheet(book, "Run rates", "The chosen policy's rates in each policy year, as the run expects them.", self.run, self.years, {})
        self.law_rates = rates_sheet(book, "Statutory rates",
                                     "The chosen policy's rates in each policy year, on the reserve's basis, and its claim costs.",
                                     self.law, self.years, law)
        self.run_claims, (self.runs,) = claims_and_lives(
            book, "Run claims", "How one claim of the chosen policy runs off, as the run expects it.", self.run, {}, self.D, [
                Projection("Run lives", "The chosen policy's lives as the run expects them, from the valuation date.", self.N)], rates)
        self.law_claims, (self.held, self.since) = claims_and_lives(
            book, "Statutory claims", "How one claim of the chosen policy runs off, on the reserve's basis.", self.law, law, self.D, [
                Projection("Statutory lives", "The chosen policy's lives on the statutory rates, from the valuation date.", self.N, law),
                Projection("Issue lives", "The chosen policy's lives on the statutory rates, from the day it was issued.", self.issued, since_issue,
                           from_issue=True, key="issue_")], self.law_rates)

    # -- Steps 6b and 6c: the reserve on active lives -----------------------------------------------

    @staticmethod
    def _valued(left: str, since: str) -> Part:
        """What an active-life valuation takes from a projection on the statutory basis: claim costs, and the premium annuity. `left` is how many
        months coverage lasts, and `since` the months since the last anniversary."""
        return Part("Claim costs and premiums, for the statutory lives", "6b, 6c", (
            Col("lives", "Active lives", "lives", "On the statutory rates.", "{lives.active}"),
            Col("benefit", "Benefit a month ($)", "cents", "It grows every policy year with the inflation rider. None after coverage ends.",
                f"IF({{t}}<{left},Monthly_benefit*(1+Benefit_growth)^{{lives.years}},0)"),
            Col("cost", "Claim cost a month for $1 of benefit", "rate", "From Statutory rates, for the policy year.",
                "INDEX({rates.cost_all},{lives.years}+1)"),
            Col("outgo", "Claim costs ($)", "cents", "Lives, times the claim cost, times the benefit.", "{lives}*{cost}*{benefit}"),
            Col("due", "Share of a year's premium due", "factor", "In the months a premium is due, while premiums are payable.",
                f"IF(AND(MOD({since},Premium_step)=0,{{lives.years}}<Premium_years),Premium_step/12,0)"),
            Col("annuity", "$1 a year of premium", "lives", "Lives, times the share due.", "{lives}*{due}"),
            Col("discount", "Discount factor", "factor", "At the statutory interest rate.", "(1+Statutory_interest)^(-{t}/12)")))

    def _net_premium(self) -> StepSheet:
        """The net premium that pays for the claims expected at issue. In the preliminary term it pays for that term's claims only, so no
        reserve is held at the end of it."""
        sheet = StepSheet(
            self.book, "Net premium",
            "The net premium, fixed when the policy was issued: claim costs and premiums from issue on the statutory basis.", "",
            "Month since issue", (self._valued("Statutory_months_from_issue", "{t}"), Part("Their value at issue", "6b", (
                Col("outgo_then", "Claim costs ($)", "cents", "Discounted to issue.", "{outgo}*{discount}"),
                Col("annuity_then", "$1 a year of premium ($)", "cents", "Discounted to issue.", "{annuity}*{discount}")))),
            self.issued, height=44, width=16, beside=(4, 66, 18, 26))
        sheet.write(lives=self.since, rates=self.law_rates)
        after = 'SUMIF({t_all},">="&Term_months,{%s_all})'
        sheet.beside((
            Term("Term_months", "Preliminary term, no longer than coverage (months)",
                 f"MIN(Preliminary_term,Statutory_months_from_issue,{self.issued - 1})"),
            Term("Costs_at_issue", "Claim costs from issue ($)", "SUM({outgo_then_all})", "cents", "Their value at issue."),
            Term("Costs_after_term", "Claim costs after the preliminary term ($)", after % "outgo_then", "cents", "Their value at issue."),
            Term("Premium_at_issue", "$1 a year of premium from issue ($)", "SUM({annuity_then_all})", "cents", "Its value at issue."),
            Term("Premium_after_term", "$1 a year of premium after the preliminary term ($)", after % "annuity_then", "cents", "Its value at issue."),
            Term("Level_net_premium", "Net level premium a year ($)", "IF(Premium_at_issue>0,Costs_at_issue/Premium_at_issue,0)", "cents",
                 "Claim costs, for each $1 a year."),
            Term("Later_net_premium", "Net premium a year after the preliminary term ($)",
                 "IF(Term_months=0,Level_net_premium,IF(Premium_after_term>0,Costs_after_term/Premium_after_term,0))", "cents",
                 "It pays for the claims after the term. With no term, the level one."),
            Term("Costs_in_term", "Claim costs left for the preliminary term's premiums ($)", "Costs_at_issue-Later_net_premium*Premium_after_term",
                 "cents", "All of them, less what the later premiums pay for."),
            Term("Premium_in_term", "$1 a year of premium in the preliminary term ($)", "Premium_at_issue-Premium_after_term", "cents"),
            Term("First_net_premium", "Net premium a year in the preliminary term ($)",
                 "IF(Term_months=0,Level_net_premium,IF(Premium_in_term>0,Costs_in_term/Premium_in_term,Later_net_premium))", "cents",
                 "With no term, the level one.")), "6b")
        return sheet

    def _active_life_reserve(self) -> StepSheet:
        """Claim costs to come less net premiums to come, on the statutory lives, then for the lives the run has."""
        def to_come(flow: str, value: str) -> str:
            return f"{{{flow}}}+(1+Statutory_interest)^(-1/12)*{{{value}_after}}"
        sheet = StepSheet(
            self.book, "Active-life reserve",
            "Claim costs to come less net premiums to come, for the statutory lives; then the same for each life of the run.",
            "It takes in the cover of lives now on claim who will recover, in the proportion the statutory basis has them.", "Month", (
                self._valued("Statutory_months_left", "Months_since_anniversary+{t}"),
                Part("Net premiums, and what is still to come: read it upwards", "6b", (
                    Col("premium", "Net premiums ($)", "cents", "$1 a year, times the net premium of the preliminary term or the later one.",
                        "{annuity}*IF(Months_in_force+{t}<Term_months,First_net_premium,Later_net_premium)"),
                    Col("costs", "Claim costs to come ($)", "cents", "This month's, and next month's value discounted a month.",
                        to_come("outgo", "costs")),
                    Col("premiums", "Net premiums to come ($)", "cents", "This month's, and next month's value discounted a month.",
                        to_come("premium", "premiums")),
                    Col("apart", "Claim costs less net premiums ($)", "cents", "The difference of the two.", "{costs}-{premiums}"))),
                Part("The reserve", "6", (
                    Col("reserve", "Reserve on the statutory lives ($)", "cents", "The difference, or 0 when it is only rounding in the claim costs.",
                        "IF({costs}=0,{apart},IF(ROUND({apart}/{costs},12)=0,0,{apart}))"),
                    Col("held", "The run's lives for each of them", "factor",
                        "Active lives of the run over the statutory ones. 1 when none are left.",
                        "IF({lives}>0,{runs.active}/{lives},1)"),
                    Col("alr", "Active-life reserve ($)", "cents", "For the lives the run has.", "{reserve}*{held}")))), self.N, height=54, width=16)
        sheet.write(lives=self.held, rates=self.law_rates, runs=self.runs)
        sheet.grey_once("{t}>=Statutory_months_left")
        return sheet

    # -- Step 6a: the reserve on open claims -------------------------------------------------------------

    def _payments_ahead(self) -> StepSheet:
        """What a claim pays from the chosen month on, laid out like the sheets of claims."""
        sheet = StepSheet(
            self.book, "Payments", "What a life on claim is paid so many months after the chosen one, and what that is worth in the chosen month.",
            "It runs from the last month up to 0, so that it lines up with the claim months on Statutory claims.", "Months after the chosen one", (
                Part("From the chosen month on", "6a", (
                    Col("benefit", "Benefit a month ($)", "cents", "From Active-life reserve. None past its last month.",
                        "IFERROR(INDEX({active.benefit_all},Chosen_month+{t}+1),0)"),
                    Col("discount", "Discount factor", "factor", "Back to the chosen month.", "(1+Statutory_interest)^(-{t}/12)"),
                    Col("worth", "Worth in the chosen month ($)", "cents", "The benefit, discounted.", "{benefit}*{discount}"))),),
            self.D, width=18, height=30, counts_down=True)
        sheet.write(active=self.active)
        return sheet

    def _open_claim(self) -> StepSheet:
        """The value of the claim open at the valuation date, worked backwards: this month's payment, and next month's value for the share
        still open then."""
        sheet = StepSheet(
            self.book, "Open claim",
            "The claim open at the valuation date, when the chosen policy has one: what it is still to be paid, for each life on it.",
            "Read it upwards: this month's benefit, and next month's value for the share of claims still open then, discounted a month.", "Month", (
                Part("For each life on it", "6a", (
                    Col("month", "Claim month", "integer", "Months since it began.", "Open_claim_began+{t}"),
                    Col("paid", "Benefit paid ($)", "cents", "From Active-life reserve, once its benefits begin and until they end.",
                        "IF(AND(Is_on_claim=1,{month}>=Elimination,{month}<First_benefits_end),{active.benefit},0)"),
                    Col("open", "Share of such claims still open", "factor",
                        "From Statutory claims, for its age band. None past the last claim month there.",
                        "IFERROR(INDEX({claims.open_all},MATCH({month},{claims.t_all},0),Statutory_open_claim_band),0)"),
                    Col("stays", "Of them, still open a month later", "factor", "Next month's share over this one's.",
                        "IF({open}>0,{open_after}/{open},0)"),
                    Col("value", "Value for each life on it ($)", "cents",
                        "The benefit paid, and next month's value for those still on it, discounted.",
                        "{paid}+(1+Statutory_interest)^(-1/12)*{stays}*{value_after}"))),
                Part("For the run's lives on it", "6a", (
                    Col("lives", "The run's lives on it", "lives", "From Run lives.", "{runs.open}"),
                    Col("reserve", "Reserve ($)", "cents", "Value of each, times the lives.", "{value}*{lives}")))), self.N, width=18)
        sheet.write(active=self.active, claims=self.law_claims, runs=self.runs)
        sheet.grey_once("{t}>=Open_claim_runs")
        return sheet

    def _claim_reserve(self) -> StepSheet:
        """The claims open in the chosen month, a row for each month one can have begun in, and the statutory value of what each is still to
        be paid."""
        D = self.D

        def value(paid: str) -> Callable[[int], str]:
            """The payments to come of a claim that began `row + 1` months ago, for each still open: from its claim month on, the share open then, x
            whether it is paid, x what a payment then is worth in the chosen month."""
            def formula(row: int) -> str:
                d = row + 1
                return (f"IF({{open_law}}>0,SUMPRODUCT((Statutory_age_bands={{band_law}})*{{law.open[$0:{D - 1 - d}]}}*{{{paid}[$0:{D - 1 - d}]}}"
                        f"*{{ahead.worth[${d}:{D - 1}]}})/{{open_law}},0)")
            return formula
        value_words = "Over later claim months: the share open then, where it is paid, times the payment's worth; for each still open now."

        def of(key: str, title: str, lives: str, paid: str) -> Part:
            return Part(title, "6a", (
                Col(key, "Claims that began", "lives", "From Run lives, in that month. None before the valuation date.",
                    f"IF({{began}}<0,0,INDEX({{runs.{lives}_all}},{{row}}))"),
                Col(f"{key}_open", "Still open", "lives", "Times the share still open on the run's curve.", f"{{{key}}}*{{open_run}}"),
                Col(f"{key}_value", "Value of each ($)", "cents", value_words, value(paid)),
                Col(f"{key}_reserve", "Reserve ($)", "cents", "Those still open, times the value of each.", f"{{{key}_open}}*{{{key}_value}}")))
        sheet = StepSheet(
            self.book, "Claim reserve",
            "Claims open in the chosen month by when they began, times the statutory value of what each is still to be paid.",
            "", "Began months ago", (
                Part("When it began", "6a", (
                    Col("began", "Month it began", "integer", "Months after the valuation date. Negative: before it.", "Chosen_month-{t}"),
                    Col("row", "Row of that month", "integer", "On the sheets of lives.", "MAX({began},0)+1"),
                    Col("place", "Row of its claim month", "integer", "On the sheets of claims.", "MATCH({t},{law.t_all},0)"))),
                Part("Such claims still open", "6a", (
                    Col("band_run", "Age band: the run", "integer", "From Run lives, in that month.", "INDEX({runs.band_all},{row})"),
                    Col("open_run", "Share still open: the run", "factor", "From Run claims, for that age band.",
                        "INDEX({run.open_all},{place},MATCH({band_run},Age_bands,0))"),
                    Col("band_law", "Age band: the reserve", "integer", "From Statutory lives, in that month.", "INDEX({held.band_all},{row})"),
                    Col("open_law", "Share still open: the reserve", "factor", "From Statutory claims, for that age band.",
                        "INDEX({law.open_all},{place},MATCH({band_law},Statutory_age_bands,0))"))),
                of("first", "First claims, or claims of lives who have had no benefits", "new", "law.first_paid"),
                of("later", "Later claims: what is left of the pool", "again", "run.later_paid")),
            max(D - 1, 1), width=15, height=44, beside=(4, 66, 18, 24), start=1)
        sheet.write(runs=self.runs, held=self.held, run=self.run_claims, law=self.law_claims, ahead=self.ahead)
        sheet.beside((
            Term("First_claims_reserve", "Reserve for first claims ($)", "SUM({first_reserve_all})", "cents"),
            Term("Later_claims_reserve", "Reserve for later claims ($)", "SUM({later_reserve_all})", "cents"),
            Term("Open_claim_reserve", "Reserve for the claim open at the valuation date ($)", "INDEX({open.reserve_all},Chosen_month+1)", "cents",
                 "From Open claim, in the chosen month."),
            Term("Claim_reserve", "Claim reserve ($)", "IF(Chosen_month<Months_left,First_claims_reserve+Later_claims_reserve+Open_claim_reserve,0)",
                 "cents",
                 "The three of them, while the policy lasts."),
            Term("Lives_with_open_claims", "Lives on claim whose claim has a month behind it",
                 "IF(Chosen_month<Months_left,SUM({first_open_all})+SUM({later_open_all})+INDEX({open.lives_all},Chosen_month+1),0)", "lives")), "6a",
                 open=self.open_claim)
        return sheet

    # -- results and the engine's -----------------------------------------------------------------------------

    def _compare(self, ws: Any) -> List[Comparison]:
        """The chosen policy's active lives and active-life reserve, against the engine's, and the engine's claim reserve beside them."""
        measures = (Measure("active", "Active lives", Occupancy.ACTIVE.value, "lives", self.runs.grids["active"]),
                    Measure("alr", "Active-life reserve ($)", ReserveItem.ALR.value, "cents", self.active.grids["alr"]),
                    Measure("dlr", "Claim reserve ($)", ReserveItem.DLR.value))
        self.engine_cells = engine_sheet(self.book, measures, self.points, {"": self.engine}, self.N)
        self.monthly = by_month_sheet(self.book, ws, measures, self.engine_cells, self.chosen, self.N)
        active, alr, dlr = (self.monthly[m.key] for m in measures)
        assert active.difference is not None and alr.difference is not None
        return [Comparison("Active lives of the run, by month", largest(active.difference.down()), largest(active.engine.down())),
                Comparison("Active-life reserve, by month ($)", largest(alr.difference.down()), largest(alr.engine.down())),
                Comparison("Claim reserve in the chosen month ($)", "ABS(Claim_reserve-Engine_claim_reserve)",
                           f"MAX(ABS(Engine_claim_reserve),{largest(dlr.engine.down())})"),
                Comparison(
                           "The policy's terms are ones this workbook covers (0 = yes): no pool restored to lives who claim on other terms, and "
                           "room for its months", "1-Covered", "1")]

    def _result(self, ws: Any) -> None:
        book, at, top = self.book, "Chosen_month+1", self.chosen.after
        ws.write_string(top, 0, "Does it tie to the engine?", book.format(bold=True))
        book.formula(ws, top, 1, "Check!E4", book.format(bold=True, align="right"))
        row = top + 2
        book.headings(ws, row, ["At that date ($)", "This workbook", "The engine", "Difference"], figures=1)
        for k, (label, own, key) in enumerate((("Active-life reserve", f"INDEX({self.active.whole('alr')},{at})", "alr"),
                                               ("Claim reserve", "Claim_reserve", "dlr")), start=1):
            ws.write_string(row + k, 0, label)
            book.formula(ws, row + k, 1, own, book.format("cents"))
            book.formula(ws, row + k, 2, f"INDEX({self.engine_cells[key].block()},{at},Policy_row)", book.format("cents", "engine"))
        book.name("Engine_claim_reserve", Grid(ws.name, row + 2, 2).at(fix="rc"))
        ws.write_string(row + 3, 0, "Total", book.format(bold=True))
        for column, letter in ((1, "B"), (2, "C")):
            book.formula(ws, row + 3, column, f"{letter}{row + 2}+{letter}{row + 3}", book.format("cents", "total"))
        for k in (1, 2, 3):
            book.formula(ws, row + k, 3, f"B{row + k + 1}-C{row + k + 1}", book.format("tiny"))
        reserve = f"B{row + 2}"
        row += 5
        book.headings(ws, row, ["What it is made of", ""])
        active = f"B{row + 2}"
        for k, (label, formula, kind) in enumerate((
                ("Active lives", f"INDEX({self.runs.whole('active')},{at})", "lives"),
                ("Active-life reserve for each ($)", f"IF({active}>0,{reserve}/{active},0)", "cents"),
                ("Lives on claim whose claim has a month behind it", "Lives_with_open_claims", "lives"),
                ("Claim reserve for each ($)", "IF(Lives_with_open_claims>0,Claim_reserve/Lives_with_open_claims,0)", "cents"),
                ("Net premium a year in the preliminary term ($)", "First_net_premium", "cents"),
                ("Net premium a year after it ($)", "Later_net_premium", "cents"), ("Premium charged a year ($)", "Annual_premium", "cents"),
                ("Net premium after it, of the premium charged", "IF(Annual_premium>0,Later_net_premium/Annual_premium,0)", "percent")), start=1):
            ws.write_string(row + k, 0, label)
            book.formula(ws, row + k, 1, formula, book.format(kind))
        dates, own = Grid("By month", 6, 1, self.N).down(), self.monthly["alr"].own
        assert own is not None
        book.lines(ws, f"A{row + 11}", "The chosen policy's reserve by month ($): active lives, this workbook's; claims, the engine's", dates,
                   [("Active-life reserve", own.down()), ("Claim reserve (engine)", self.monthly["dlr"].engine.down())], "#,##0")


__all__ = ["write_ltc_reserve"]
