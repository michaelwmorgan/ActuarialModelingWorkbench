"""
amw.core.market
===============
**`MarketRates`: the market interest rates that a liability depends on.**

Inputs : annual reference rates by projection month and term.
Calc   : reads the rate at a month and term: on the line between two terms, flat past the ends, the last month's from then on.
Outputs: what a deferred annuity's renewal credited rate, the rate its competitors offer and its market value adjustment are
         worked out from, and a pension lump sum's segment rates.

It is here, not with the assets, so that the liability projection needs nothing from `amw.assets`. A `Basis` carries it
(`Basis.market`), so that every economic scenario has its own liability.

Upstream  : `amw.runner.market_rates`, from an economic scenario's yield curves; `amw.assumptions.treasury`, from Treasury history.
Downstream: `amw.projection.engine.rate_sensitive`, `policy_values` and `payout_streams`.
Back-trace: `docs/formula-map.md` Steps 1c and 2c.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class MarketRates:
    """Annual effective reference rates by projection month and tenor.

    Parameters
    ----------
    tenor_years
        Increasing tenors, in years, the rates are quoted at (e.g. 1, 5, 10, 30).
    rates
        `rates[t, k]`: the rate at tenor `tenor_years[k]` in projection month `t`.
        Months past the last row hold the last row's rates.
    name
        Identifies the path (a scenario's name).
    """

    tenor_years: np.ndarray
    rates: np.ndarray
    name: str = "market"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenor_years", np.asarray(self.tenor_years, dtype=float).ravel())
        object.__setattr__(self, "rates", np.atleast_2d(np.asarray(self.rates, dtype=float)))
        if self.rates.shape[1] != len(self.tenor_years):
            raise ValueError("MarketRates: rates need one column per tenor.")
        if np.any(np.diff(self.tenor_years) <= 0):
            raise ValueError("MarketRates: tenor_years must be increasing.")

    @classmethod
    def flat(cls, rate: float, tenor_years: Sequence[float] = (1.0, 30.0), name: str = "flat") -> "MarketRates":
        """The same rate at every tenor and month."""
        tenors = np.asarray(tenor_years, dtype=float)
        return cls(tenors, np.full((1, len(tenors)), float(rate)), name=name)

    def rate(self, tenor_years, months) -> np.ndarray:
        """The rate at `tenor_years` in projection month `months` (arrays broadcast
        together): straight-line between the quoted tenors, flat beyond the
        shortest and longest."""
        tenor = np.asarray(tenor_years, dtype=float)
        month = np.asarray(months)
        row = np.clip(np.asarray(month, dtype=np.int64), 0, self.rates.shape[0] - 1)
        if len(self.tenor_years) == 1:
            return np.broadcast_to(self.rates[row, 0], np.broadcast_shapes(tenor.shape, month.shape)).copy()
        t = np.clip(tenor, self.tenor_years[0], self.tenor_years[-1])
        j = np.clip(np.searchsorted(self.tenor_years, t, side="right") - 1, 0, len(self.tenor_years) - 2)
        weight = (t - self.tenor_years[j]) / (self.tenor_years[j + 1] - self.tenor_years[j])
        return self.rates[row, j] * (1.0 - weight) + self.rates[row, j + 1] * weight


__all__ = ["MarketRates"]
