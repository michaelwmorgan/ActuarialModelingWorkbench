"""
amw.core.discount
=================
**Present values on a monthly grid. Every one in the liability projection, reserves included, is worked out here.**

Inputs : a flat annual effective rate, or annual spot rates by month (`spot_rates[k]` is for a cash flow in month `k`).
Calc   : months count from the valuation date, and month 0 has a factor of exactly 1::

             v(t) = (1 + i)^(-t/12)        or        v(t) = (1 + s[t])^(-t/12)

Outputs: `DiscountCurve`: discount factors, and the present value at every month of the cash flows from then on.

Upstream  : a basis's interest assumption (`amw.assumptions`).
Downstream: `amw.projection.reserves` and the life, annuity and pension reserves; present values in `amw.runner` and `amw.reporting`.
Back-trace: `docs/formula-map.md` Step 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

MONTHS_PER_YEAR = 12

ArrayLike = Union[float, int, Sequence[float], np.ndarray]


@dataclass(frozen=True)
class DiscountCurve:
    """A discount curve on a monthly grid.

    Parameters
    ----------
    annual_rate
        Flat annual rate used when `spot_rates` is not given. Interpreted per
        `compounding`. `0.0` means no discounting (PV equals the plain sum).
    spot_rates
        Optional list of annual spot rates, one per month. When given, it
        overrides `annual_rate`. A cash flow at month `k` is discounted at
        `spot_rates[k]`; beyond the end of the list the last rate is held flat.
    compounding
        `"effective"` (annual effective; the default) or `"continuous"`.
    """

    annual_rate: float = 0.0
    spot_rates: Optional[np.ndarray] = None
    compounding: str = "effective"

    def __post_init__(self) -> None:
        if self.compounding not in ("effective", "continuous"):
            raise ValueError("compounding must be 'effective' or 'continuous'.")
        if self.spot_rates is not None:
            object.__setattr__(self, "spot_rates", np.asarray(self.spot_rates, dtype=float))
            if self.spot_rates.ndim != 1:
                raise ValueError("spot_rates must be a 1-D array of annual rates.")

    # ------------------------------------------------------------------
    def _rate_at(self, t_months: np.ndarray) -> np.ndarray:
        if self.spot_rates is None:
            return np.full(t_months.shape, float(self.annual_rate))
        idx = np.clip(t_months.astype(int), 0, len(self.spot_rates) - 1)
        return self.spot_rates[idx]

    def discount_factor(self, t_months: ArrayLike) -> np.ndarray:
        """Discount factor(s) v(t) for time(s) measured in months. v(0) == 1.0."""
        t = np.asarray(t_months, dtype=float)
        years = t / MONTHS_PER_YEAR
        r = self._rate_at(t)
        if self.compounding == "continuous":
            return np.exp(-r * years)
        return (1.0 + r) ** (-years)

    def pv(self, cashflows: ArrayLike, times_months: Optional[ArrayLike] = None) -> float:
        """Present value of a cash-flow stream.

        `cashflows[k]` occurs at `times_months[k]` (defaults to months 0, 1, 2, ...).
        """
        cf = np.asarray(cashflows, dtype=float)
        t = np.arange(len(cf)) if times_months is None else np.asarray(times_months, dtype=float)
        return float(np.sum(cf * self.discount_factor(t)))
