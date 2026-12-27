"""
amw.audit.limits
================
**How much of a negative interest maintenance reserve and of a deferred tax asset counts as surplus, a step at a time (Steps T7 and T9).**

Inputs : the limits of a run (`amw.runner.admitted_assets.AdmissionRules`).
Calc   : in Excel. Both limits depend on the RBC ratio before the asset they limit, and on a share of the surplus before it.
Outputs: `limit_choices`, the limits as inputs of a workbook; `imr_steps` and `deferred_tax_steps`, the columns that apply them.

Upstream  : `amw.runner.admitted_assets`, `amw.runner.income_tax` (the ratios and shares of SSAP No. 101).
Downstream: `us_capital`, `statements` and `dividends`.
Back-trace: `docs/formula-map.md` Steps T7, T9 and R7; `docs/guide.md`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from amw.runner.admitted_assets import ImrLimits
from amw.runner.income_tax import DEFERRED_TAX_LIMITS

from .step_sheets import Col, Given


def limit_choices(limits: Optional[ImrLimits], ratio: float) -> List[Given]:
    """The limits as inputs. `limits` are the ones on a negative IMR (`None`: it counts in full), and `ratio` the RBC ratio a run was given for them
    (0: worked out)."""
    (above_3, _, share_3), (above_1, _, share_1) = DEFERRED_TAX_LIMITS
    return [
        Given("Imr_limited", "A negative IMR counts only in part", "no" if limits is None else "yes", "text", "SSAP No. 7 and INT 23-01.",
              ("yes", "no")),
        Given("Imr_share", "Most of surplus that a negative IMR can count for", 0.10 if limits is None else limits.admitted_share, "percent",
              "Of surplus before it and any deferred tax."),
        Given("Imr_ratio", "RBC ratio above which a negative IMR counts", 3.0 if limits is None else limits.min_rbc_ratio, "percent",
              "The ratio is before the negative IMR and deferred tax."),
        Given("Tax_ratio_3y", "RBC ratio above which 3 years of deferred tax counts", above_3, "percent",
              "The ratio is before deferred tax (SSAP No. 101, paragraph 11.b)."),
        Given("Tax_share_3y", "Most of surplus that 3 years of deferred tax can count for", share_3, "percent", "Of surplus before deferred tax."),
        Given("Tax_ratio_1y", "RBC ratio above which 1 year of deferred tax counts", above_1, "percent", "The ratio is before deferred tax."),
        Given("Tax_share_1y", "Most of surplus that 1 year of deferred tax can count for", share_1, "percent", "Of surplus before deferred tax."),
        Given("Ratio_given", "RBC ratio to use for these limits (0: the one worked out)", ratio, "percent",
              "For a block that is part of a larger company."),
    ]


def _ratio(surplus: str, level: str) -> str:
    return f"IF(Ratio_given>0,Ratio_given,IF({level}>0,{surplus}/{level},IF({surplus}>0,1E+99,0)))"


def imr_steps(imr: str, surplus: str, level: str) -> Tuple[Col, ...]:
    """Step T9: the part of a negative IMR that does not count, `nonadmitted_imr`, and the surplus after it. `imr` is the reserve, `surplus` what
    there is before any limit and `level` the authorized control level."""
    return (
        Col("imr_asset", "Negative IMR", "dollars", "The reserve when it is negative: an asset.", f"MAX(-{imr},0)"),
        Col("before_imr", "Surplus before it", "dollars", "Surplus before limits - negative IMR.", f"{surplus}-{{imr_asset}}"),
        Col("ratio_before_imr", "RBC ratio before it", "percent", "Surplus before it / authorized control level, or the ratio given on Choices.",
            _ratio("{before_imr}", level)),
        Col("imr_most", "Most of it that can count", "dollars", "A share of the surplus before it, with an RBC ratio above the limit; else nothing.",
            "IF({ratio_before_imr}>Imr_ratio,Imr_share*MAX({before_imr},0),0)"),
        Col("nonadmitted_imr", "Negative IMR that does not count", "dollars", "What is over the most that can. Nothing when Choices has no limit.",
            'IF(Imr_limited="yes",MAX({imr_asset}-{imr_most},0),0)'),
        Col("before_tax_asset", "Surplus before deferred tax", "dollars", "Surplus before limits - negative IMR that does not count.",
            f"{surplus}-{{nonadmitted_imr}}"))


def deferred_tax_steps(deferred: str, soon_3: str, soon_1: str, level: str) -> Tuple[Col, ...]:
    """Step T7: the deferred tax that counts, `admitted_deferred_tax`. `soon_3` and `soon_1` are what of it reverses in 3 years and in 1. It reads the
    last of the `imr_steps`."""
    def by_ratio(three: str, one: str) -> str:
        return f"IF({{ratio_before_tax}}>Tax_ratio_3y,{three},IF({{ratio_before_tax}}>Tax_ratio_1y,{one},0))"
    return (
        Col("ratio_before_tax", "RBC ratio before deferred tax", "percent",
            "Surplus before deferred tax / authorized control level, or the ratio given.",
            _ratio("{before_tax_asset}", level)),
        Col("tax_soon", "Deferred tax that reverses soon enough", "dollars", "In 3 years with a ratio above the first limit, in 1 above the second.",
            by_ratio(soon_3, soon_1)),
        Col("tax_share", "Share of surplus it can be", "percent", "By the same two limits.", by_ratio("Tax_share_3y", "Tax_share_1y")),
        Col("tax_most", "Most deferred tax that can count", "dollars", "The smaller of what reverses soon enough and the share of surplus.",
            "MIN(MAX({tax_soon},0),{tax_share}*MAX({before_tax_asset},0))"),
        Col("admitted_deferred_tax", "Deferred tax that counts", "dollars", "Up to the most that can. A liability counts in full.",
            f"MIN({deferred},{{tax_most}})"))


__all__ = ["deferred_tax_steps", "imr_steps", "limit_choices"]
