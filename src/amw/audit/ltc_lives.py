"""
amw.audit.ltc_lives
===================
**The lives of one long-term care policy in Excel, month by month: Steps 0 to 4b, laid out once for both long-term care workbooks.**

Inputs : the input sheets of `ltc_inputs`, whose cells formulas read by name, and which line of `Policies` the policy is on.
Calc   : for one policy on one basis:

           - its terms: months in force, when its coverage ends, its cover, its premiums, and where its rates are;
           - rates: its yearly rates in each policy year, step by step, and a month's part of each;
           - claims: one claim that begins, by claim month and the age band it began in. The chance that it ends in recovery or death, the
             share still open, the share that recovers, and which claim months count;
           - lives: month by month, the active lives, the claims that begin, the recoveries, and the claim open at the valuation date.

         Lives who have had benefits are kept apart from those who have not, because a later claim has a smaller pool left (Step 4b).
Outputs: the sheets, whose columns the workbooks go on from. A projection's own names, such as `Months_left`, can be given another start or
         an ending, so that one workbook can hold several policies, or the same policy on two bases.

Upstream  : `ltc_inputs`, and `step_sheets`, which lays the steps out.
Downstream: `ltc` (cash flows of every policy) and `ltc_reserve` (the statutory reserve of one).
Back-trace: `docs/formula-map.md` Steps 0 to 4b; `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from amw.core import AssumptionType

from .ltc_inputs import DECREMENTS, LtcInputs
from .policy_sheets import Record
from .sheets import Book
from .step_sheets import Col, Part, StepSheet, Term
from .table_sheets import CALLED, At, Reading, annual_reading, joined

#: A benefit period for life, in months; and how a number of months or years says "never" or "to the end".
FOR_LIFE = 1_000_000
#: The key of each decrement's columns on the sheets of rates and of lives.
KEYS = {AssumptionType.MORTALITY: "q", AssumptionType.LAPSE: "w", AssumptionType.INCIDENCE: "i"}
#: The names that a basis has for itself: those of a second basis start with its word.
OF_A_BASIS = ("Interest", "Improvement", "Reclaim_multiple", "Recovery_multiple", "Claim_mortality_multiple", "Last_age", "Age_bands",
              "Claim_recovery",
              "Claim_mortality", "Claim_table_months", "Coverage_ends", "Months_left", "Open_claim_band", "Open_claim_runs", "Claim_kind")
#: The names that a projection has for itself, worked out beside the claims it reads.
OF_A_PROJECTION = ("Open_claim_share", "Open_claim_scale", "Used_by_first_claims", "Used_by_open_claim", "Months_used", "Later_benefits_end")
#: The policy columns whose terms have a name that is not the column's own.
_TERM_OF = {"elimination_period_months": "Elimination", "benefit_period_months": "Benefit_period", "premium_mode": "Premiums_a_year"}


def own_names(inputs: LtcInputs) -> Dict[str, str]:
    """What stands for each of the names that a basis, or a projection on it, has for itself."""
    names = (*OF_A_BASIS, *OF_A_PROJECTION, *numbered("Claim_column", inputs), *numbered("Weight", inputs))
    return {name: inputs.named(name) for name in names} if inputs.of else {}


def numbered(name: str, inputs: LtcInputs) -> List[str]:
    """A name for each age band of the claim tables."""
    return [f"{name}_{b}" for b in range(1, inputs.bands + 1)]


# -- Steps 0, 1, 2 and 5b: a policy's terms --------------------------------------------------------------------------------------

def readings(inputs: LtcInputs) -> Dict[str, Reading]:
    """How each yearly rate of the policy is read, by the key of its column: the claim cost too when the basis has them."""
    row = {"attained_age": "{age}", "policy_year": "{t}+1"}
    out = {KEYS[a]: annual_reading(inputs.tables[a], KEYS[a], _said(inputs, DECREMENTS[a]), At(row, _TERM_OF)) for a in DECREMENTS}
    if inputs.costs is not None:
        nearest = {axis: inputs.named(f"Nearest_cost_{CALLED.get(axis, axis)}") for axis, one in inputs.cost_lists.items() if one.by_nearest}
        out["cost"] = annual_reading([inputs.costs], "cost", _said(inputs, "Claim cost"), At(row, {**_TERM_OF, **nearest}))
    return out


def _said(inputs: LtcInputs, what: str) -> str:
    """A label for one of a basis's things: a second basis has its word before it."""
    return f"{inputs.of} {what[0].lower()}{what[1:]}" if inputs.of else what


def policy_terms(cells: Any, policy: Record, bases: Sequence[LtcInputs]) -> None:
    """The policy's record, and what is worked out once for it. Each line has a name, which the formulas of the other sheets use."""
    add = cells.term
    cells.part("What it is")
    policy.record(cells, "model_point_id", "Policy_id", "Policy", "text")
    policy.record(cells, "issue_age", "Issue_age", "Issue age", "integer")
    for axis in dict.fromkeys(axis for inputs in bases for axis in inputs.classes if axis not in _TERM_OF):
        policy.record(cells, axis, axis.capitalize(), axis.replace("_", " ").capitalize(), "text")
    policy.record(cells, "count", "Policy_count", "Policies it stands for", "number", "1")
    policy.record(cells, "status", "Status", "Status", "text", '"active"', "active")
    add("Is_on_claim", "On claim at the valuation date (1 = yes)", 'IF(LOWER(TRIM(Status))="claim",1,0)')
    add("Lives_active", "Active lives", "Policy_count*(1-Is_on_claim)", "lives")
    add("Lives_on_claim", "Lives on claim", "Policy_count*Is_on_claim", "lives")
    cells.part("How long it has been in force", "0")
    policy.time_in_force(cells)
    add("Months_since_anniversary", "Months since its last anniversary", "MOD(Months_in_force,12)")
    cells.part("When its coverage ends", "2")
    policy.record(cells, "maturity_age", "Maturity_age", "Maturity age", "integer", '"none"', "a year past the last age of the mortality table")
    for inputs in bases:
        n = inputs.named
        add(n("Coverage_ends"), _said(inputs, "Age its coverage ends at"), f"IF(ISNUMBER(Maturity_age),Maturity_age,{n('Last_age')}+1)")
        add(n("Months_left"), _said(inputs, "Months from the valuation date until then"),
            f"MAX(0,12*ROUNDUP({n('Coverage_ends')}-Issue_age,0)-Months_in_force)", "integer", "It ends on an anniversary.")
    _cover(cells, policy)
    _open_claim(cells, policy, bases)
    cells.part("Its premiums", "5b")
    policy.record(cells, "annual_premium", "Annual_premium", "Premium a year ($)", "cents", "0")
    policy.record(cells, "premium_mode", "Premiums_a_year", "Premiums paid each year", "integer", "12")
    add("Premium_step", "Months between premiums", "12/Premiums_a_year")
    policy.record(cells, "premium_paying_years", "Premium_years", "Years premiums are payable", "integer", str(FOR_LIFE),
                  f"{FOR_LIFE}, for as long as the policy lasts")
    for inputs in bases:
        _where_its_rates_are(cells, inputs)


def _cover(cells: Any, policy: Record) -> None:
    add = cells.term
    cells.part("What it covers", "3, 4b")
    add("Elimination", "Elimination period (months)", f"INT({policy.of('elimination_period_months')})", "integer",
        "Policies sheet, column elimination_period_months, in whole months.")
    policy.record(cells, "benefit_period_months", "Benefit_period", "Benefit period (months)", "integer", str(FOR_LIFE), f"{FOR_LIFE}, for life")
    add("First_benefits_end", "A first claim's benefits end before claim month", "Elimination+Benefit_period")
    policy.record(cells, "elimination_once_per_lifetime", "Elimination_once", "Elimination period served once in a lifetime (1 = yes)", "integer",
                  "0")
    add("Later_elimination", "Elimination period of a later claim (months)", "IF(Elimination_once>0,0,Elimination)")
    policy.record(cells, "benefit_restoration_months", "Restoration", "Months off claim that restore the pool of benefits", "integer", '"never"',
                  "never")
    add("Own_pool", "Each claim has a pool of its own (1 = yes)", "IF(ISNUMBER(Restoration),IF(Restoration=0,1,0),0)", "integer",
        "When it is restored after 0 months off claim.")
    add("Pool_shrinks", "The pool shrinks with use (1 = yes)", f"IF(AND(Benefit_period<{FOR_LIFE},Own_pool=0),1,0)", "integer",
        "Not for benefits for life, nor with a pool for each claim.")
    add("Restored_after", "Months off claim after which a pool that has shrunk is restored",
        f"IF(AND(ISNUMBER(Restoration),Pool_shrinks=1),Restoration,{FOR_LIFE})", "integer", f"{FOR_LIFE}: never.")
    policy.record(cells, "benefit_monthly", "Monthly_benefit", "Benefit a month at issue ($)", "cents", "0")
    policy.record(cells, "inflation_rider", "Benefit_growth", "Growth of the benefit a year", "percent", "0")


def _open_claim(cells: Any, policy: Record, bases: Sequence[LtcInputs]) -> None:
    add = cells.term
    cells.part("A claim open at the valuation date", "4")
    add("Open_claim_began", "Months since it began", f"IF(Is_on_claim=1,{policy.of('claim_duration_months')},0)", "integer",
        "Policies sheet, column claim_duration_months.")
    add("Open_claim_age", "Age it began at", "Issue_age+INT(MAX(Months_in_force-Open_claim_began,0)/12)")
    add("Open_benefits_from", "Month from now that its benefits begin", "Elimination-Open_claim_began", "integer", "Negative when they have begun.")
    add("Open_pool_ends", "Month from now that uses the last of its pool", "First_benefits_end-1+Own_pool-Open_claim_began", "integer",
        "One who recovers from then on has nothing left for a later claim, unless each claim has its own pool.")
    for inputs in bases:
        n = inputs.named
        add(n("Open_claim_band"), _said(inputs, "Number of the age band it began in"), f"MATCH(Open_claim_age,{n('Age_bands')},1)")
        add(n("Open_claim_runs"), _said(inputs, "Months from now that it can still be open"),
            f"IF(Is_on_claim=1,MIN({n('Months_left')},MIN(First_benefits_end,{n('Claim_table_months')}+1)-Open_claim_began),0)", "integer",
            "To the end of its benefits, of the claim tables or of coverage, whichever is first. 0 for a policy not on claim.")


def _where_its_rates_are(cells: Any, inputs: LtcInputs) -> None:
    add, n = cells.term, inputs.named
    cells.part(_said(inputs, "Where its rates are on the tables, and factors that are the same every year"), "1")
    for reading in readings(inputs).values():
        cells.terms(reading.terms)
    for axis, labels in inputs.cost_lists.items():
        if labels.by_nearest:
            add(n(f"Nearest_cost_{CALLED.get(axis, axis)}"), _said(inputs,
                                                                   f"{axis.replace('_', ' ').capitalize()} of the claim costs nearest to its own"),
                labels.read(_TERM_OF[axis]), "integer", "The lower of a tie.")
    cells.part(_said(inputs, "Where its claims are on the claim tables"), "3a")
    kind = []
    for axis in inputs.claim_axes:
        labels, value = inputs.lists[axis], _TERM_OF.get(axis, axis.capitalize())
        if labels.by_nearest:
            name = n(f"Nearest_{CALLED.get(axis, axis)}")
            add(name, _said(inputs, f"{axis.replace('_', ' ').capitalize()} of the claim tables nearest to its own"), labels.read(value), "integer",
                "The lower of a tie.")
            value = name
        kind.append(value)
    if kind:
        add(n("Claim_kind"), _said(inputs, "Kind of claim, after the age band"), joined(kind, as_text=False), "text",
            "Its labels, with a bar between them.")
    for b, name in enumerate(numbered("Claim_column", inputs), start=1):
        own = f'"|"&{n("Claim_kind")}' if kind else '""'
        add(n(name), _said(inputs, f"Column of the claim tables for a claim that begins in age band {b}"),
            f'MATCH(INDEX({n("Age_bands")},{b})&{own},{n("Claim_recovery")}_classes,0)')


# -- Step 1: rates by policy year ------------------------------------------------------------------------------------------------

def rates_sheet(book: Book, name: str, holds: str, inputs: LtcInputs, years: int, names: Mapping[str, str],
                listed: Optional[str] = None) -> StepSheet:
    """The policy's rates in each policy year: the steps that read each yearly rate, then a month's part of it with the multiple."""
    found, parts = readings(inputs), [Part("Age", "0", (Col("age", "Attained age", "integer", "Issue age, and a year for each year completed.",
                                                              "Issue_age+{t}"),))]
    for a, called in DECREMENTS.items():
        key = KEYS[a]
        month = Col(f"month_{key}", f"{called}: in a month", "rate", "A month's part of the yearly rate, times the multiple.",
                    f"(1-(1-{{{key}}})^(1/12))*{inputs.named(called)}_multiple")
        parts.append(Part(f"{called}, a year", "1", (*found[key].columns, month)))
    if "cost" in found:
        parts.append(Part("Claim costs, a month for $1 of monthly benefit", "6c", tuple(found["cost"].columns)))
    sheet = StepSheet(book, name, holds, "A row is read across: the rates of each table, each factor, then the rate the policy takes.",
                      "Policy years completed", [part.renamed(names) for part in parts], years, listed=listed)
    sheet.write()
    return sheet


# -- the two sheets of a projection, which read each other ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Projection:
    """One projection of a policy's lives: its sheet, what that holds, how many months it has, and the names its formulas have for its own cells.
    One that starts `from_issue` has no claim open at its start. `key` starts the keys of its columns on the sheet of claims."""

    sheet: str
    holds: str
    months: int
    names: Mapping[str, str] = field(default_factory=dict)
    from_issue: bool = False
    key: str = ""


def _claim_parts(inputs: LtcInputs, names: Mapping[str, str], of: Sequence[Projection], cash_flows: bool) -> List[Part]:
    """One claim that begins, a row for each claim month and a column for each age band it can begin in (Step 3a); then which claim months count, and
    for how much (Steps 3 and 4b). The row below has the claim month before."""
    def by_band(key: str, heading: str, kind: str, words: str, formula: str, first: Optional[str] = None) -> Tuple[Col, ...]:
        return tuple(Col(f"{key}_{b}", f"{heading}: age band {b}", kind, words, formula.replace("#", str(b)), first, again=b > 1)
                     for b in range(1, inputs.bands + 1))
    parts = [
        Part("Chance that a claim ends in the month, by the age band it began in", "3a", (
            *by_band("rate", "Recovery", "rate", "From Claim recovery, times the multiple. None past the table's last month.",
                     "IF({t}<Claim_table_months,Recovery_multiple*INDEX(Claim_recovery,{t}+1,Claim_column_#),0)"),
            *by_band("death", "Death", "rate", "From Claim mortality, times the multiple. Past the table's last month nobody is left: 100%.",
                     "IF({t}<Claim_table_months,Claim_mortality_multiple*INDEX(Claim_mortality,{t}+1,Claim_column_#),1)"))),
        Part("Of one claim that begins", "3a", (
            *by_band("open", "Still open", "factor", "The month before's share, less those whose claim ended in it. All at claim month 0.",
                     "{open_#_after}*(1-MIN(1,{rate_#_after}+{death_#_after}))", "1"),
            *by_band("closes", "Recovers", "factor", "The share open, times the chance of recovery. Both chances together end no more than all.",
                     "{open_#}*{rate_#}/MAX(1,{rate_#}+{death_#})"))),
        Part("Which claim months count: a first claim (1 = yes)", "3, 4b", (
            *((Col("first_open", "First claim: on claim", "factor", "From the month after it began until its benefits end.",
                   "IF(AND({t}>0,{t}<First_benefits_end),1,0)"),) if cash_flows else ()),
            Col("first_paid", "First claim: paid", "factor", "From the end of the elimination period until its benefits end.",
                "IF(AND({t}>=Elimination,{t}<First_benefits_end),1,0)"),
            Col("first_unpaid", "First claim: recovers before benefits", "factor", "In the elimination period.",
                "IF({t}<MIN(Elimination,First_benefits_end),1,0)"),
            Col("first_left", "First claim: recovers with some of the pool left", "factor", "Once paid, and before the last month of its benefits.",
                "IF(AND({t}>=Elimination,{t}<First_benefits_end-1+Own_pool),1,0)")))]
    parts = [part.renamed(names) for part in parts]
    weights = "+".join(f"{{closes_{b}}}*Weight_{b}" for b in range(1, inputs.bands + 1))
    for one in of:
        k, said = one.key, f" ({one.sheet})" if len(of) > 1 else ""
        later = [
            Part(f"The months of benefit used when a life recovers{said}", "4b", (
                Col(f"{k}average", "Recovers, over all age bands", "factor", "Each band's share, times the first claims expected to begin in it.",
                    weights),
                Col(f"{k}counted", "Weight of a recovery in this claim month", "factor",
                    "Of those, the ones with some of the pool left while the policy "
                    "lasts.", f"IF({{t}}<Months_left-1,{{first_left}}*{{{k}average}},0)"),
                Col(f"{k}months", "Weight times the months used", "factor", "Benefits paid from the end of the elimination period to that month.",
                    f"{{{k}counted}}*({{t}}-Elimination+1)"))),
            Part(f"Which claim months count: a later claim, on what is left of the pool{said}", "3, 4b", (
                *((Col(f"{k}later_open", "Later claim: on claim", "factor", "As a first claim. Its last month counts in part.",
                       "IF({t}=0,0,MAX(0,MIN(1,Later_benefits_end-{t})))"),) if cash_flows else ()),
                Col(f"{k}later_paid", "Later claim: paid", "factor", "As a first claim. Its last month is paid in part.",
                    "IF({t}<Later_elimination,0,MAX(0,MIN(1,Later_benefits_end-{t})))"),
                Col(f"{k}later_left", "Later claim: recovers with some of the pool left", "factor",
                    "As a first claim, and before benefits began too.",
                    "MAX(0,MIN(1,Later_benefits_end-{t}-IF({t}>=Later_elimination,1-Own_pool,0)))")))]
        parts += [part.renamed(one.names) for part in later]
    return parts


def _beside_the_claims(inputs: LtcInputs, one: Projection) -> List[Term]:
    """What a projection's later claims have left of the pool (Step 4b), and what its open claim comes from."""
    k = one.key
    terms = [Term(name, f"First claims expected to begin in age band {b}, for each life active at the start",
                  f"SUMIF({{lives.band_all}},INDEX(Age_bands,{b}),{{lives.expected_all}})", "factor", f"From {one.sheet}, before coverage ends.")
             for b, name in enumerate(numbered("Weight", inputs), start=1)]
    terms.append(Term("Used_by_first_claims", "Months used by a first claim that recovers, on average",
                      f"IFERROR(SUM({{{k}months_all}})/SUM({{{k}counted_all}}),0)", "factor", "The two columns of weights. 0 when none recovers."))
    used = "Used_by_first_claims"
    if not one.from_issue:
        terms.append(Term("Used_by_open_claim", "Months used by the open claim when it recovers, on average",
                          "IFERROR(SUM({lives.ends_months_all})/SUM({lives.ends_left_all}),0)", "factor", f"From {one.sheet}. 0 when it cannot."))
        used = "IF(Is_on_claim=1,Used_by_open_claim,Used_by_first_claims)"
    terms += [Term("Months_used", "Months of the pool used before a later claim", f"IF(Pool_shrinks=0,0,{used})", "factor",
                   "None when the pool does not shrink."),
              Term("Later_benefits_end", "A later claim's benefits end before claim month", "Later_elimination+Benefit_period-Months_used", "factor")]
    if not one.from_issue:
        terms += [Term("Open_claim_share", "Of claims like the open one, the share still open after as long",
                       "IF(Open_claim_runs>0,INDEX({open_all},MATCH(Open_claim_began,{t_all},0),Open_claim_band),0)", "factor"),
                  Term("Open_claim_scale", "Lives on the open claim, for each such share", "IF(Open_claim_runs>0,Lives_on_claim/Open_claim_share,0)",
                       "factor", "Times the share open in any later month, it gives the lives still on it.")]
    return [term.renamed(one.names) for term in terms]


def _life_parts(one: Projection, claim_months: int, cash_flows: Sequence[Part]) -> List[Part]:
    """The policy's lives, a row for each month (Steps 1, 2, 3, 4 and 4b)."""
    D, k = claim_months, one.key

    def from_claims(claims: str, share: str, counts: str) -> Callable[[int], str]:
        """Over the claims that began in this and every earlier month: how many, x the `share` of them on the curve of the age band they began in,
        where their claim month counts. A claim that began s months ago is s rows up here, and s rows from the bottom of the sheet of claims."""
        def formula(t: int) -> str:
            first, oldest = max(0, t - D + 1), max(0, D - 1 - t)
            return (f"IF({{covered}}=1,SUMPRODUCT({{{claims}[{first}:{t}]}}*({{band[{first}:{t}]}}=Age_bands)"
                    f"*{{claims.{share}[${oldest}:{D - 1}]}}*{{claims.{counts}[${oldest}:{D - 1}]}}),0)")
        return formula
    adding = "Over claims begun in this and earlier months: how many, times the share of their age band's curve that"

    def of_open_claim(share: str) -> str:
        return "IF({place}=0,0,Open_claim_scale*INDEX({claims.%s_all},{place},Open_claim_band))" % share
    opened = () if one.from_issue else (Part("A claim open at the valuation date", "4", (
        Col("place", "Open claim: row of its claim month", "integer", "On the sheet of claims. 0 when it can no longer be open, or there is none.",
            "IF({t}<Open_claim_runs,MATCH(Open_claim_began+{t},{claims.t_all},0),0)"),
        Col("open", "Open claim: lives still on it", "lives", "Its lives, times the share of such claims still open.", of_open_claim("open")),
        Col("ends", "Open claim: lives who recover", "lives", "Its lives, times the share that recovers in the month.", of_open_claim("closes")),
        Col("ends_left", "Open claim: recover with some of the pool left", "lives", "Those who recover once paid, before the pool's last month.",
            "IF(AND({t}>=Open_benefits_from,{t}<Open_pool_ends),{ends},0)"),
        Col("ends_months", "Open claim: months those have used", "lives", "Lives, times the months paid to then.",
            "{ends_left}*(Open_claim_began+{t}-Elimination+1)"))),)
    unpaid, left = ("", "") if one.from_issue else ("+IF({t}<Open_benefits_from,{ends},0)", "+{ends_left}")
    stays = "neither die, lapse nor claim"
    parts = [
        Part("Where the month is", "0", (
            Col("years", "Policy years completed", "integer", "Whole years since issue.",
                "INT({t}/12)" if one.from_issue else "INT((Months_in_force+{t})/12)"),
            Col("band", "Age band of a claim that begins", "integer", "The last age on the list that the life has reached.",
                "INDEX(Age_bands,MATCH(MAX(Issue_age+{years},MIN(Age_bands)),Age_bands,1))"))),
        Part("Chances in the month for an active life", "1", (
            Col("q", "Mortality", "rate", "From the sheet of rates, with faster improvement; at most 1.",
                "MIN(1,INDEX({rates.month_q_all},{years}+1)*(1-Improvement)^({t}/12))"),
            Col("i", "Claim incidence", "rate", "From the sheet of rates; no more than those who do not die.",
                "MIN(1-{q},INDEX({rates.month_i_all},{years}+1))"),
            Col("w", "Lapse", "rate", "From the sheet of rates; no more than those who neither die nor claim.",
                "MIN(1-{q}-{i},INDEX({rates.month_w_all},{years}+1))"))),
        Part("One life active at the start", "2", (
            Col("stays", "Stays active in the month", "rate", f"Those who {stays}.", "MAX(0,1-{q}-{w}-{i})"),
            Col("persists", "Active all the time so far", "factor", "The month before's, times those who stayed.", "{persists_before}*{stays_before}",
                "1"),
            Col("expected", "Makes a first claim in the month", "factor", "While coverage lasts. It weighs the age bands.",
                "IF({t}<Months_left,{persists}*{i},0)"))),
        *opened,
        Part("Active lives at the start of the month", "2, 4", (
            Col("fresh", "Active: no benefits yet", "lives",
                "Those who stayed, those who recovered before benefits, and those whose pool was restored.",
                "IF({t}<Months_left,{fresh_before}*{stays_before}+{unpaid_before}+{restored_before},0)", "IF(Months_left>0,Lives_active,0)"),
            Col("used", "Active: have had benefits", "lives",
                "Those who stayed, and those who recovered with some of the pool left, less pools restored.",
                "IF({t}<Months_left,{used_before}*MAX(0,1-{q_before}-{w_before}-Reclaim_multiple*{i_before})+{left_before}-{restored_before},0)",
                "0"),
            Col("active", "Active lives", "lives", "Both.", "{fresh}+{used}"))),
        Part("Claims that begin in the month", "2, 4b", (
            Col("new", "First claims", "lives", "Of those with no benefits yet.", "{fresh}*{i}"),
            Col("again", "Later claims", "lives", "Of those who have had benefits.", "{used}*Reclaim_multiple*{i}"),
            Col("covered", "Coverage lasts (1 = yes)", "integer",
                "It also reads the month's new claims, never below 0, so that Excel works the months out in order.",
                "IF(AND({t}<Months_left,{new}>=0,{again}>=0),1,0)"))),
        Part("Lives who recover in the month", "4, 4b", (
            Col("unpaid_new", "First claims: before benefits", "lives", f"{adding} recovers before benefits.",
                from_claims("new", "closes", "first_unpaid"), shows=D - 1),
            Col("unpaid", "Recover before benefits", "lives", "Active again as if they had not claimed: first claims, and the open claim.",
                "{unpaid_new}" + unpaid),
            Col("left_new", "First claims: with some of the pool left", "lives", f"{adding} recovers with some of the pool left.",
                from_claims("new", "closes", "first_left"), shows=D - 1),
            Col("left_again", "Later claims: with some of the pool left", "lives", f"{adding} recovers with some of the pool left.",
                from_claims("again", "closes", f"{k}later_left"), shows=D - 1),
            Col("left", "Recover with some of the pool left", "lives", "Active again with less for a later claim: first, later and open claims.",
                "{left_new}+{left_again}" + left))),
        Part("Pools restored at the end of the month", "4b", (
            Col("since", "Row of those whose pool is restored now", "integer", "The month they recovered in, counted from 1. 0: none.",
                "IF(AND({t}>=Restored_after,{t}<Months_left),{t}-Restored_after+1,0)"),
            Col("restored", "Lives whose pool is restored", "lives", "Those who recovered then, times the chance of being active ever since.",
                "IF({since}=0,0,IFERROR(INDEX({left_so_far},{since})*{persists_after}/INDEX({persists_so_far},{since}+1),0))"))),
        *cash_flows,
    ]
    return [part.renamed(one.names) for part in parts]


def on_claim_parts(claim_months: int) -> List[Part]:
    """The lives on claim and those being paid in each month, for a projection of cash flows (Step 3)."""
    D = claim_months

    def from_claims(claims: str, counts: str) -> Callable[[int], str]:
        def formula(t: int) -> str:
            first, oldest = max(0, t - D + 1), max(0, D - 1 - t)
            return (f"IF({{covered}}=1,SUMPRODUCT({{{claims}[{first}:{t}]}}*({{band[{first}:{t}]}}=Age_bands)"
                    f"*{{claims.open[${oldest}:{D - 1}]}}*{{claims.{counts}[${oldest}:{D - 1}]}}),0)")
        return formula
    adding = "Over claims begun in this and earlier months: how many, times the share of their age band's curve still open, where the claim month"
    return [Part("Lives on claim at the start of the month", "3", (
                Col("open_new", "First claims still open", "lives", f"{adding} counts as on claim.", from_claims("new", "first_open"), shows=D - 1),
                Col("open_again", "Later claims still open", "lives", f"{adding} counts as on claim.", from_claims("again", "later_open"),
                    shows=D - 1),
                Col("on_claim", "Lives on claim", "lives", "First, later and open claims, times the multiple of payments.",
                    "Payment_multiple*({open_new}+{open_again}+{open})"))),
            Part("Lives being paid", "3", (
                Col("paid_new", "First claims paid", "lives", f"{adding} is paid.", from_claims("new", "first_paid"), shows=D - 1),
                Col("paid_again", "Later claims paid", "lives", f"{adding} is paid.", from_claims("again", "later_paid"), shows=D - 1),
                Col("paid", "Lives paid", "lives",
                    "First and later claims, and the open claim once its benefits begin, times the multiple of payments.",
                    "Payment_multiple*({paid_new}+{paid_again}+IF({t}>=Open_benefits_from,{open},0))")))]


def claims_and_lives(book: Book, sheet: str, holds: str, inputs: LtcInputs, names: Mapping[str, str], claim_months: int, of: Sequence[Projection],
                     rates: StepSheet, cash_flows: Sequence[Part] = (), listed: Tuple[Optional[str], Optional[str]] = (None, None),
                     **others: StepSheet) -> Tuple[StepSheet, List[StepSheet]]:
    """The sheet of claims called `sheet`, and a sheet of lives for each projection `of` the policy on the same basis. `cash_flows` are further
    columns of the sheets of lives, `others` further sheets that those read, and `listed` what the `Read me` sheet says of the two."""
    claims = StepSheet(
        book, sheet, holds, "Claim months run from the last down to 0, so that a claim that began s months ago lines up with claim month s on the "
        "sheet of lives. The age bands are on Claim kinds.", "Claim month", _claim_parts(inputs, names, of, bool(cash_flows)), claim_months, width=13,
        height=66,
        beside=(4, 74, 16, 28), counts_down=True, listed=listed[0])
    for block in ("open", "closes"):
        claims.together(block, f"{block}_1", f"{block}_{inputs.bands}")
    note = ("At the start of each month. Deaths, lapses and claims are during it. A sum over claims pairs those that began in each month with "
            "the claim month they have reached, which is why the sheet of claims counts down.")
    lives = [StepSheet(book, one.sheet, one.holds, note, "Month", _life_parts(one, claim_months, cash_flows), one.months, width=14, height=66,
                       listed=listed[1]) for one in of]
    claims.write()
    top = 0
    for one, own in zip(of, lives):
        terms = _beside_the_claims(inputs, one)
        claims.beside(terms, "4b", top, lives=own)
        top += len(terms) + 2
        own.write(rates=rates, claims=claims, **others)
        own.grey_once("{t}>=" + one.names.get("Months_left", "Months_left"))
    return claims, lives


__all__ = ["FOR_LIFE", "OF_A_PROJECTION", "Projection", "claims_and_lives", "numbered", "on_claim_parts", "own_names", "policy_terms", "rates_sheet"]
