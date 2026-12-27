"""
amw.runner.diversification
==========================
**Steps V1-V4 — how much less capital blocks need in one company than apart, in each regime.**

Inputs : a company's results (`amw.runner.company.run_company`): what each block is charged on at
         every year-end, before any step that depends on the company as a whole.
Calc   : the capital formula is applied to every combination of blocks: each alone, each pair,
         all but one, and all together.
         Step V1: the benefit of a block is what it needs alone less what it adds. What it adds
         depends on which blocks are there first, so it is shown added last, and averaged over
         every order the blocks could come in (the Shapley value), which adds up to the company's
         requirement exactly.
         Step V2: for each pair, what the two need apart less what they need together.
         Step V3: where the benefit comes from: the formula is taken from the blocks' own figures
         to the company's one step at a time.
         Step V4: the same with a block at other sizes, down to none of it.
Outputs: `Diversification` (tables by scenario and year-end), and a table by size.

The requirement is capital at the target: `RbcRules.target_ratio` times the authorized control
level in the US, 120% of the enhanced capital requirement in Bermuda. Bermuda's risk margin,
which also falls when blocks are held together, is measured beside it.

Upstream  : `company`; `rbc` and `bscr` (the formulas, `combine_*` and `scale_*`).
Downstream: `what_if`, the Company page of the dashboard, `examples/` and the capital workbooks.
Back-trace: `docs/formula-map.md` Steps V1-V4.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence

import numpy as np
import pandas as pd

from amw.runner.bscr import BscrResult, charges_by_module, combine_bscr, requirement_before_relief, scale_bscr
from amw.runner.company import CompanyResult
from amw.runner.rbc import RbcResult, combine_rbc, control_level, insurance_total, scale_rbc

#: What is measured in each regime: the column of the capital result, and its name.
MEASURES = {"us": {"required_capital": "Capital at the target"},
            "bermuda": {"target_capital": "Capital at the target", "risk_margin": "Risk margin"}}
#: With more blocks than this only a block alone, added last and in pairs is worked out: every
#: combination of ten blocks is a thousand.
MOST_BLOCKS_IN_EVERY_ORDER = 10
_KEYS = ["scenario", "year", "month"]
#: The charges that go into each Bermuda module (`amw.runner.bscr.charges_by_module`).
_CHARGES = ["fixed_income", "concentration", "interest", "interest_old", "mortality", "morbidity", "longevity", "other", "lapse", "expense"]
_MODULES = ["market_risk", "insurance_risk", "old_market_risk", "old_insurance_risk"]


@dataclass
class Diversification:
    """One regime's diversification between a company's blocks, in dollars.

    `by_block` has a row for each measure, scenario, year-end and block (Step V1): what it needs
    `alone`, what it `adds_last` to the others, its `average_share` over every order, and
    `benefit`, alone less the average share. `pairs` has every pair (Step V2), and `sources` where the benefit
    comes from (Step V3). `company` has the totals: `apart`, `together` and `benefit`."""

    regime: str
    blocks: List[str]
    company: pd.DataFrame
    by_block: pd.DataFrame
    pairs: pd.DataFrame
    sources: pd.DataFrame

    def at(self, table: str, scenario: str, year: int, measure: str = "") -> pd.DataFrame:
        """The rows of one of the tables at one December 31 of a scenario, for one measure (by default
        capital at the target)."""
        x = getattr(self, table)
        chosen = (x["scenario"] == scenario) & (x["year"] == year)
        if "measure" in x:
            chosen &= x["measure"] == (measure or next(iter(MEASURES[self.regime])))
        x = x[chosen]
        return x[x["month"] == x["month"].max()].drop(columns=[c for c in ("scenario", "year", "month", "measure") if c in x]).reset_index(drop=True)

    def matrix(self, scenario: str, year: int, share: bool = False) -> pd.DataFrame:
        """Step V2 as a square table: what each pair saves, in dollars or as a share of what the
        two need apart."""
        found = self.at("pairs", scenario, year)
        out = pd.DataFrame(0.0, index=self.blocks, columns=self.blocks)
        for one, other, benefit, part in found[["block", "other", "benefit", "benefit_share"]].itertuples(index=False):
            out.loc[one, other] = out.loc[other, one] = part if share else benefit
        return out


def _combine(result: CompanyResult, regime: str, parts: Sequence[Any]) -> Any:
    """The company's formula on some of its blocks."""
    company = result.company
    return combine_rbc(parts, company.rbc) if regime == "us" else combine_bscr(parts, company.bscr)


def _shapley(needed: Mapping[FrozenSet[str], np.ndarray], blocks: Sequence[str], name: str) -> np.ndarray:
    """What a block adds to those before it, averaged over every order of the blocks."""
    others, count = [b for b in blocks if b != name], len(blocks)
    out = np.zeros_like(needed[frozenset([name])])
    for size in range(count):
        # FORMULA-MAP: Step V1 — average share = sum over the sets S of other blocks of |S|! (n - |S| - 1)! / n!
        # x (requirement with the block - without it).
        weight = factorial(size) * factorial(count - size - 1) / factorial(count)
        for before in map(frozenset, combinations(others, size)):
            out += weight * (needed[before | {name}] - (needed[before] if before else 0.0))
    return out


def diversification(result: CompanyResult, regime: str) -> Diversification:
    """What the blocks of a company save each other, in one regime (Steps V1 to V3)."""
    parts = result[regime].block_capital()
    blocks, count = list(parts), len(parts)
    every = count <= MOST_BLOCKS_IN_EVERY_ORDER
    sizes = range(1, count + 1) if every else sorted({1, 2, count - 1, count})
    # FORMULA-MAP: Step V1 — the requirement of every combination of blocks: their exposures added up, then the formula.
    done = {frozenset(names): _combine(result, regime, [parts[n] for n in names]) for size in sizes for names in combinations(blocks, size)}
    keys = done[frozenset(blocks)].frame[_KEYS].reset_index(drop=True)
    totals, by_block, pairs = [], [], []
    for measure in MEASURES[regime]:
        needed = {names: found.frame[measure].to_numpy(dtype=float) for names, found in done.items()}
        whole, apart = needed[frozenset(blocks)], sum(needed[frozenset([n])] for n in blocks)
        head = keys.assign(measure=measure)
        totals.append(head.assign(apart=apart, together=whole, benefit=apart - whole, benefit_share=_share(apart - whole, apart)))
        for name in blocks:
            alone, others = needed[frozenset([name])], frozenset(blocks) - {name}
            average = _shapley(needed, blocks, name) if every else np.full(len(whole), np.nan)
            by_block.append(head.assign(block=name, alone=alone, adds_last=whole - (needed[others] if others else 0.0), average_share=average,
                                        benefit=alone - average, benefit_share=_share(alone - average, alone)))
        for one, other in combinations(blocks, 2):
            two, together = needed[frozenset([one])] + needed[frozenset([other])], needed[frozenset([one, other])]
            # FORMULA-MAP: Step V2 — a pair's benefit = requirement of one + of the other - of the two together.
            pairs.append(head.assign(block=one, other=other, apart=two, together=together, benefit=two - together,
                                     benefit_share=_share(two - together, two)))
    find = _us_sources if regime == "us" else _bermuda_sources
    sources = pd.concat([keys.assign(source=name, benefit=amount) for name, amount in find(list(parts.values()), done[frozenset(blocks)]).items()],
                        ignore_index=True)
    return Diversification(regime, blocks, pd.concat(totals, ignore_index=True), pd.concat(by_block, ignore_index=True),
                           pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=[*_KEYS, "measure", "block", "other", "benefit"]),
                           sources)


def _share(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    return np.divide(part, whole, out=np.zeros_like(whole), where=whole > 0)


# ---------------------------------------------------------------------------
# Step V3: where it comes from
# ---------------------------------------------------------------------------

def _us_sources(each: List[RbcResult], company: RbcResult) -> Dict[str, np.ndarray]:
    """The benefit in capital at the target, by where the formula makes it."""
    factors, target, whole = company.factors, company.rules.target_ratio, company.frame

    def summed(column: str) -> np.ndarray:
        return sum(one.frame[column].to_numpy(dtype=float) for one in each)

    def level(assets: np.ndarray, insurance: np.ndarray) -> np.ndarray:
        return control_level(assets, insurance, summed("business_risk"), factors)["authorized_control_level"]
    together = whole["asset_risk"].to_numpy() + whole["interest_rate_risk"].to_numpy()
    # FORMULA-MAP: Step V3 — US: the authorized control level with (1) the blocks' own added up, (2) their risks added up, (3) the company's asset
    # risk, (4) mortality against longevity, (5) the company's factors; each step's fall is a source.
    steps = [summed("authorized_control_level"),
             level(summed("asset_risk") + summed("interest_rate_risk"), summed("insurance_risk")),
             level(together, summed("insurance_risk")),
             level(together, insurance_total(summed("mortality_risk"), summed("longevity_risk"), summed("health_risk"), factors)),
             whole["authorized_control_level"].to_numpy()]
    names = ("Asset and interest rate risk against insurance risk", "Large exposures and number of issuers", "Mortality against longevity",
             "Lower factors for a larger amount at risk")
    return {name: target * (before - after) for name, before, after in zip(names, steps[:-1], steps[1:])}


def _bermuda_sources(each: List[BscrResult], company: BscrResult) -> Dict[str, np.ndarray]:
    """The benefit in capital at the target, by where the formula makes it."""
    factors, rules, whole = company.factors, company.rules, company.frame
    lapse_weight, new_weight = whole["lapse_weight"].to_numpy(), whole["new_formula_weight"].to_numpy()
    rates_up = whole["loss_rates_up"].to_numpy() >= whole["loss_rates_down"].to_numpy()

    def summed(column: str) -> np.ndarray:
        return sum(one.frame[column].to_numpy(dtype=float) for one in each)

    def before_relief(charges: pd.DataFrame) -> np.ndarray:
        return requirement_before_relief(charges_by_module(charges, rates_up, lapse_weight, factors), new_weight, rules, factors)["before_relief"]
    charges = pd.DataFrame({name: summed(name) for name in _CHARGES})
    netted = charges.assign(interest=whole["interest"].to_numpy(), interest_old=whole["interest_old"].to_numpy())
    # FORMULA-MAP: Step V3 — Bermuda: the BSCR before tax relief with (1) the blocks' own added up, (2) their modules added up, (3) their charges
    # added up, (4) the company's interest rate charge, (5) all the company's charges; each step's fall is a source.
    steps = [summed("before_relief"),
             requirement_before_relief({name: summed(name) for name in _MODULES}, new_weight, rules, factors)["before_relief"],
             before_relief(charges), before_relief(netted), whole["before_relief"].to_numpy()]
    names = ("Market risk against insurance risk", "Between risks of the same module, such as mortality against longevity",
             "Interest rate gains against losses", "Size, concentration and lapses")
    out = {name: before - after for name, before, after in zip(names, steps[:-1], steps[1:])}
    # FORMULA-MAP: Step V3 — less tax relief lost, and the minimum margin each block would have to meet by itself.
    out["Tax relief (less of it when negative)"] = whole["tax_relief"].to_numpy() - summed("tax_relief")
    lifted = whole["enhanced_capital_requirement"] - whole["bscr"]
    out["Minimum margin of solvency met once"] = summed("enhanced_capital_requirement") - summed("bscr") - lifted.to_numpy()
    target = factors.factor("target_capital_level")
    return {name: target * amount for name, amount in out.items()}


# ---------------------------------------------------------------------------
# Step V4: at other sizes
# ---------------------------------------------------------------------------

def size_sensitivity(result: CompanyResult, regime: str, block: str, sizes: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)) -> pd.DataFrame:
    """The company's requirement with one block at each of `sizes` times its size, and the
    benefit then (Step V4). The others stay as they are, and what the block is charged on
    grows in proportion, so nothing has to be projected again.

    One row for each size, scenario and year-end: `alone` (the block at that size), `others`
    (the company without it), `together`, `benefit`, and what a dollar of the block's
    requirement adds to the company's (`added_share`)."""
    parts = result[regime].block_capital()
    if block not in parts:
        raise KeyError(f"No block {block!r}: there are {list(parts)}.")
    if min(sizes) < 0:
        raise ValueError("A block's size cannot be negative.")
    scale, measure = (scale_rbc if regime == "us" else scale_bscr), next(iter(MEASURES[regime]))
    rest = [part for name, part in parts.items() if name != block]
    others = _combine(result, regime, rest).frame[measure].to_numpy(dtype=float) if rest else 0.0
    rows = []
    for size in sizes:
        one = scale(parts[block], float(size))
        alone = _combine(result, regime, [one]).frame[measure].to_numpy(dtype=float) if size > 0 else np.zeros(len(one.frame))
        whole = _combine(result, regime, [*rest, one])
        together = whole.frame[measure].to_numpy(dtype=float)
        # FORMULA-MAP: Step V4 — benefit at a size = requirement of the block at that size + of the others - of all together.
        rows.append(whole.frame[_KEYS].assign(block=block, size=float(size), alone=alone, others=others, together=together,
                                              benefit=alone + others - together, added_share=_share(together - others, alone)))
    return pd.concat(rows, ignore_index=True)


__all__ = ["MEASURES", "Diversification", "diversification", "size_sensitivity"]
