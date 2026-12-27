"""
amw.runner.liability_spread
===========================
**Step S7 — the one spread over the risk-free curve at which a block's cash flows are worth its best estimate.**

Inputs : the block's net cash flows by month; the base economic scenario (its month-0 risk-free curve); the best estimate.
Calc   : the block's net outgo (benefits and expenses less premiums), `-feed[t]`, is worth at month 0::

             PV = sum_t -feed[t] x (1 + s(t) + z)^(-t/12)

         with `s(t)` the scenario's month-0 spot rate for a term of `t` months. `z` is found by bisection so that PV is the best
         estimate.
Outputs: `liability_pv` and `solve_liability_spread`.

Upstream  : `sba` (the best estimate and the cash flows behind it).
Downstream: `bscr`, which values the block on that spread after each stress (Step B2).
Back-trace: `docs/formula-map.md` Step S7.
"""

from __future__ import annotations

import numpy as np

from amw.assets import EconomicScenario


def liability_pv(feed, scenario: EconomicScenario, spread: float = 0.0) -> float:
    """Present value at month 0 of the block's net outgo `-feed[t]`, on the
    scenario's month-0 spot curve plus `spread`."""
    feed = np.asarray(feed, dtype=float)
    t = np.arange(len(feed), dtype=float)
    # FORMULA-MAP: Step S7 — PV = sum_t -feed[t] (1 + s(t) + z)^(-t/12), s = month-0 spot for term t.
    discount = (1.0 + scenario.spot(0, t) + spread) ** (-t / 12.0)
    return float(np.sum(-feed * discount))


def solve_liability_spread(feed, scenario: EconomicScenario, target: float, low: float = -0.05,
                           high: float = 0.50, tolerance: float = 1e-12) -> float:
    """The single spread `z` over the month-0 spot curve at which the block's
    net outgo is worth `target` (found by bisection between `low` and `high`)."""
    f_low = liability_pv(feed, scenario, low) - target
    f_high = liability_pv(feed, scenario, high) - target
    if f_low * f_high > 0:
        raise ValueError(f"No spread between {low:.0%} and {high:.0%} values the liability at {target:,.0f} "
                         f"(it is worth {f_low + target:,.0f} to {f_high + target:,.0f} there).")
    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = liability_pv(feed, scenario, mid) - target
        if abs(f_mid) <= tolerance * max(abs(target), 1.0) or high - low < 1e-14:
            return mid
        if f_mid * f_low > 0:
            low, f_low = mid, f_mid
        else:
            high = mid
    return 0.5 * (low + high)


__all__ = ["liability_pv", "solve_liability_spread"]
