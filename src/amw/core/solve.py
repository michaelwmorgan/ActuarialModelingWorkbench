"""
amw.core.solve
==============
**Finds the number at which a calculation comes out at its target, for many rows at once.**

Inputs : a function that says how far each row is above its target, and two numbers for each row: one that leaves it below, and one that
         takes it above.
Calc   : false position. The next number tried is where a straight line between the two ends would be zero, and it takes the place of the
         end on its own side. When the same end is kept twice running its distance is halved (the Illinois step), which stops the search
         from closing in from one side only.
Outputs: each row's number.

Upstream  : nothing.
Downstream: `amw.assets.engine.purchases` (the coupon at which a purchase is worth par), `amw.assets.opening` (the spread at which a holding
            is worth the market value its file gives).
Back-trace: `docs/formula-map.md` Steps A3 and A8.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def false_position(
    excess: Callable[[np.ndarray], np.ndarray], low: np.ndarray, excess_low: np.ndarray, high: np.ndarray, excess_high: np.ndarray,
    tolerance: float = 1e-12, steps: int = 100,
) -> np.ndarray:
    """Each row's number between `low` and `high` at which `excess` is zero, to `tolerance`.

    `excess_low` and `excess_high` are its values at the two ends: at most zero at `low` and at least zero at `high`, which the caller
    checks. Where `excess` is a straight line the first step lands on the answer."""
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    f_low, f_high = excess_low, excess_high
    tried, side = low.copy(), np.zeros(len(low))
    for _ in range(steps):
        apart = f_high > f_low                                                # both are zero once an end is the answer
        tried = np.where(apart, (low * f_high - high * f_low) / np.where(apart, f_high - f_low, 1.0), low)
        f = excess(tried)
        if np.all(np.abs(f) < tolerance):
            break
        below = f < 0
        low, f_low = np.where(below, tried, low), np.where(below, f, f_low)
        high, f_high = np.where(below, high, tried), np.where(below, f_high, f)
        # Illinois: an end kept twice running has its value halved
        f_high = np.where(below & (side < 0), f_high / 2.0, f_high)
        f_low = np.where(~below & (side > 0), f_low / 2.0, f_low)
        side = np.where(below, -1.0, 1.0)
    return tried


__all__ = ["false_position"]
