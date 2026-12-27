"""
amw.runner.admitted_assets
==========================
**Steps T7, T9 and R7 — how much of a negative IMR and of deferred tax counts in statutory surplus.**

Inputs : surplus with the IMR counted in full and before deferred tax (Steps S3 and T8); the IMR;
         the deferred tax, and what of it reverses soon (Step T7); capital over the authorized
         control level (Step R5).
Calc   : both are assets that count only in part, and less when the company's RBC ratio is low.
         Step T9: a loss on a sale makes the IMR negative. NAIC INT 23-01 (through 2027) and the
         revised SSAP 7 (from 2028, paragraphs 24 and 25) let it count up to 10% of surplus before
         that asset and any deferred tax, with an RBC ratio above 300%. From January 1, 2028 a loss
         on a sale made to raise cash that is paid out goes to income at once (paragraphs 12 and
         13), while gains are still deferred.
         Step T7: a deferred tax asset counts for what reverses within 3 years, up to 15% of
         surplus, with a ratio above 300% (1 year and 10% above 200%; none below). A deferred tax
         liability is held in full (SSAP 101 paragraph 11.b).
         Step R7: each test takes the ratio before the asset it limits, so nothing has to be
         solved for.
         Step D2: the same backwards, for dividends: the least surplus before the limits with
         which a given amount counts after them.
Outputs: `nonadmitted_imr`, `admitted_deferred_tax` and the surplus after both; the surplus needed
         before them.

**The limits belong to the company.** A block's run applies them to the block, as if it stood
alone; `combine_rbc` applies them again to the blocks' totals.

Upstream  : `alm` (a block's months), `rbc` (its year-ends, and a company's), `income_tax`.
Downstream: `alm` (surplus), `rbc` and `company` (total adjusted capital of a block and of the company),
            `distributable` (what can be paid).
Back-trace: `docs/formula-map.md` Steps T7, T9, R7 and D2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from amw.assets import AssetBalance
from amw.core import MONTHS_PER_YEAR
from amw.core.limits import SHARE, Number, check_limits
from amw.runner.income_tax import DEFERRED_TAX, DEFERRED_TAX_LIMITS, REVERSING_COLUMNS, DateLike, first_projected_month

#: A ratio of capital to the authorized control level.
CONTROL_LEVELS = Number(0.0, 50.0, "a multiple of the authorized control level, such as 8 for 400% of company action level")


@dataclass(frozen=True)
class ImrLimits:
    """The statutory limits on a negative IMR.

    `admitted_share` of surplus is the most that counts, with an RBC ratio above
    `min_rbc_ratio`. Losses on sales go straight to income from
    `liquidity_losses_to_income_from` on; `None`: they are always deferred."""

    admitted_share: float = 0.10
    min_rbc_ratio: float = 3.0
    liquidity_losses_to_income_from: Optional[DateLike] = "2028-01-01"

    def __post_init__(self) -> None:
        check_limits(self, {"admitted_share": SHARE, "min_rbc_ratio": CONTROL_LEVELS})
        if self.liquidity_losses_to_income_from is not None:
            pd.Timestamp(self.liquidity_losses_to_income_from)                      # refuses what is not a date

    def losses_to_income_month(self, valuation_date: DateLike) -> Optional[int]:
        """The first asset month whose losses go straight to income (asset month `t` ends
        ALM month `t - 1`)."""
        if self.liquidity_losses_to_income_from is None:
            return None
        start = first_projected_month(valuation_date)
        effective = pd.Timestamp(self.liquidity_losses_to_income_from)
        return max(effective.year * MONTHS_PER_YEAR + effective.month - start, 0)

    def nonadmitted(self, imr: np.ndarray, surplus: np.ndarray, rbc_ratio: Union[float, np.ndarray]) -> np.ndarray:
        """The part of a negative IMR that does not count, given `surplus` with it counted in
        full. `rbc_ratio` is one figure, or one for each date."""
        asset = np.maximum(-imr, 0.0)
        # FORMULA-MAP: Step T9 — nonadmitted = negative IMR - min(negative IMR, 10% x surplus before it).
        counted = np.minimum(asset, self.admitted_share * np.maximum(surplus - asset, 0.0))
        return np.where(np.asarray(rbc_ratio) > self.min_rbc_ratio, asset - counted, asset)


def admitted_deferred_tax(deferred: np.ndarray, reversing: Sequence[np.ndarray], surplus: np.ndarray,
                          rbc_ratio: Union[float, np.ndarray]) -> np.ndarray:
    """How much of a deferred tax asset counts, given `surplus` before it; a liability (negative)
    is held in full. `reversing` is the deferred tax that reverses within the months of each of
    `DEFERRED_TAX_LIMITS`."""
    admitted = np.minimum(deferred, 0.0)
    for (above, _, share), soon in reversed(list(zip(DEFERRED_TAX_LIMITS, reversing))):        # a higher ratio replaces a lower one's
        # FORMULA-MAP: Step T7 — admitted = min(deferred tax, what of it reverses in 3 years, 15% of surplus) with RBC above 300%.
        counted = np.minimum(np.maximum(soon, 0.0), share * np.maximum(surplus, 0.0))
        admitted = np.where(np.asarray(rbc_ratio) > above, np.minimum(deferred, counted), admitted)
    return admitted


@dataclass(frozen=True)
class AdmissionRules:
    """How a run decides what counts: the IMR limits (`None`: it counts in full), and the
    company's RBC ratio when it is given rather than worked out."""

    imr_limits: Optional[ImrLimits] = None
    rbc_ratio: Optional[float] = None

    def apply(self, rows: pd.DataFrame, ratio_of: Callable[[np.ndarray], np.ndarray]) -> pd.DataFrame:
        """`rows` (one a month, or one a year-end) with what counts taken into `surplus`, which
        comes in with a negative IMR in full and before deferred tax. `ratio_of` gives the RBC
        ratio of an amount of capital."""
        ratio = ratio_of if self.rbc_ratio is None else lambda capital: np.full(len(capital), self.rbc_ratio)
        out, surplus = rows.copy(), rows["surplus"].to_numpy(dtype=float)
        # FORMULA-MAP: Step R7 — the ratio for the IMR limit leaves out deferred tax and the negative IMR; the deferred tax one, deferred tax only.
        if self.imr_limits is not None:
            imr = rows[AssetBalance.IMR.value].to_numpy(dtype=float)
            out["nonadmitted_imr"] = self.imr_limits.nonadmitted(imr, surplus, ratio(surplus - np.maximum(-imr, 0.0)))
            surplus = surplus - out["nonadmitted_imr"].to_numpy()
        if DEFERRED_TAX in rows:
            out["admitted_deferred_tax"] = admitted_deferred_tax(
                rows[DEFERRED_TAX].to_numpy(dtype=float), [rows[c].to_numpy(dtype=float) for c in REVERSING_COLUMNS], surplus, ratio(surplus))
            # FORMULA-MAP: Step T8 — surplus = assets - IMR - reserve - tax owed + admitted deferred tax.
            surplus = surplus + out["admitted_deferred_tax"].to_numpy()
        return out.assign(surplus=surplus)

    def needed_before(self, wanted: np.ndarray, rows: pd.DataFrame, level: np.ndarray, past: float) -> np.ndarray:
        """`apply` backwards: the least surplus before the limits with which `wanted` counts after them. `level` is the authorized
        control level.

        Above some RBC ratios more of both assets counts, so what counts jumps when surplus passes one. If `wanted` falls within
        such a jump, no surplus gives it exactly: the answer is what passes the ratio by `past` dollars, and more than `wanted` counts."""
        def least(wanted: np.ndarray, limits: Sequence[Tuple[float, float, np.ndarray]]) -> np.ndarray:
            """The least x that is worth `wanted` with what counts on top of it: above each ratio, the lesser of an asset and a share of x."""
            x = wanted
            for above, share, asset in limits:                                       # from the lowest ratio
                passes = above * level + past if self.rbc_ratio is None else np.full(len(level), -np.inf if self.rbc_ratio > above else np.inf)
                # FORMULA-MAP: Step D2 — surplus needed before a limit = max(wanted - the asset, wanted / (1 + share)) above its ratio, and at least
                # what passes the ratio.
                with_it = np.where(wanted > 0, np.maximum(wanted - asset, wanted / (1.0 + share)), wanted)
                x = np.where(x > passes, np.maximum(with_it, passes), x)
            return x
        deferred, imr = rows[DEFERRED_TAX].to_numpy(dtype=float), np.maximum(-rows[AssetBalance.IMR.value].to_numpy(dtype=float), 0.0)
        soon = [np.clip(rows[column].to_numpy(dtype=float), 0.0, np.maximum(deferred, 0.0)) for column in REVERSING_COLUMNS]
        x = least(wanted - np.minimum(deferred, 0.0),
                  [(above, share, asset) for (above, _, share), asset in reversed(list(zip(DEFERRED_TAX_LIMITS, soon)))])
        if self.imr_limits is None:
            return x
        return imr + least(x, [(self.imr_limits.min_rbc_ratio, self.imr_limits.admitted_share, imr)])


__all__ = ["AdmissionRules", "ImrLimits", "admitted_deferred_tax"]
