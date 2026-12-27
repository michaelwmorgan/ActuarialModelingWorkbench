"""
amw.assets.prepayment
=====================
**How borrowers prepay and issuers call: the assumptions, and the prepayment rate that a scenario's interest rates give.**

Inputs : `PrepaymentAssumptions`; the scenario's mortgage rate, the pool's note rate (WAC) and the age of its loans.
Calc   : rates follow the market's conventions. *CPR* is the annual share of the balance left after scheduled amortization that prepays,
         *SMM* the monthly one, `SMM = 1 - (1 - CPR)^(1/12)`, and *PSA* the standard ramp: 0.2% CPR in a loan's first month, 0.2%
         more each month to 6% at month 30, level after that ("150 PSA" is 1.5 times that).
Outputs: a monthly prepayment rate for each pool and month.

**Agency (residential) collateral**::

    CPR = ramp(age) x [ turnover x lock_in(I) + refi(I) x burnout ]

  - `I`, the incentive to refinance: the note rate less the mortgage rate of the month before, which is the scenario's 10-year spot rate
    plus `mortgage_rate_spread`;
  - `refi(I) = refi_max_cpr / (1 + exp(-(I - refi_midpoint) / refi_width))`: slight when `I` is negative, half the most at
    `refi_midpoint`, and close to the most three widths above it;
  - `lock_in(I) = clip(1 + lock_in_slope x I / 1%, lock_in_floor, 1)`: fewer moves when a borrower would give up a low rate;
  - `burnout = exp(-burnout_rate x exposure)`, the exposure being the incentive above zero added up since the valuation date, in
    percent-years: those left in a pool that could have refinanced for years are the ones who do not;
  - `ramp(age)`: the PSA ramp, scaled to reach 1 at `seasoning_months`.

**Commercial mortgages** do not prepay in lockout. While yield maintenance applies they do only at `loan_turnover_cpr`, with a penalty that
makes the lender whole at Treasury rates. After that a curve in the incentive is added.

**Structured collateral** (CMBS, ABS, CLO) prepays at the constant rate of `structured_cpr`: credit and loan terms drive it more than rates.

**Bond calls**: an issuer calls on a call date when the bond's value at the issuer's own borrowing rate (spot rate plus the rating's spread)
is above the call price by more than `call_threshold`, the cost of refinancing.

An asset row can set its own `prepay_cpr`, `prepay_psa` or `call_month`. The defaults are illustrative round numbers: set them from your
own experience, or a vendor's model, before you rely on the results.

Upstream  : an inventory's terms (`schema`) and a scenario's rates (`economics`).
Downstream: `pools` (prepayments); `engine.holdings` and `engine.purchases`, which hand the call rule to `bonds`.
Back-trace: `docs/methods.md` (prepayments and calls); `docs/formula-map.md` Step A1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping

import numpy as np

from amw.core import MONTHS_PER_YEAR, annual_to_monthly_rate
from amw.core.limits import AT_LEAST_ONE, CHANGE, MONTHS, RATE, SHARE, Number, check_limits

#: one percentage point, the unit incentives and exposures are measured in
_ONE_POINT = 0.01


def cpr_to_smm(cpr) -> np.ndarray:
    """Single monthly mortality equivalent to an annual CPR: 1 - (1 - CPR)^(1/12)."""
    return annual_to_monthly_rate(np.clip(np.asarray(cpr, dtype=float), 0.0, 1.0))


def psa_cpr(loan_age_months, speed) -> np.ndarray:
    """CPR on the PSA ramp at a given loan age (months since origination,
    counting the first payment month as 1) and PSA speed (100 = the standard).

    `CPR = speed/100 x 6% x min(age, 30) / 30`.
    """
    age = np.maximum(np.asarray(loan_age_months, dtype=float), 0.0)
    return np.asarray(speed, dtype=float) / 100.0 * 0.06 * np.minimum(age, 30.0) / 30.0


def refi_s_curve(incentive, max_cpr: float, midpoint: float, width: float) -> np.ndarray:
    """Refinancing CPR on a logistic S-curve in the rate incentive."""
    x = (np.asarray(incentive, dtype=float) - midpoint) / width
    return max_cpr / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _default_structured_cpr() -> Dict[str, float]:
    return {"cmbs": 0.0, "abs": 0.18, "clo": 0.20}


@dataclass(frozen=True)
class PrepaymentAssumptions:
    """How borrowers prepay and issuers call, per asset class.

    Residential (agency MBS and CMO collateral)
    -------------------------------------------
    mortgage_rate_tenor_months, mortgage_rate_spread
        The current mortgage rate is `spot(tenor) + spread`. The default, the
        10-year spot plus 1.75%, is roughly the long-run gap between US
        30-year mortgage rates and the 10-year Treasury.
    turnover_cpr
        Prepayments from home sales, for a fully seasoned pool with no
        refinancing incentive.
    seasoning_months
        Months for a new pool to reach full speed (the PSA ramp's 30).
    refi_max_cpr, refi_midpoint, refi_width
        The refinancing S-curve: the most refinancing adds to CPR, the
        incentive at half of that, and how quickly the curve rises.
    burnout_rate
        Proportional fall in refinancing per 100bp-year of in-the-money
        exposure.
    lock_in_slope, lock_in_floor
        Turnover falls by `lock_in_slope` per 1% the loans are below market,
        down to `lock_in_floor` x turnover.

    Commercial mortgage loans
    -------------------------
    loan_turnover_cpr
        Prepayment from property sales once out of lockout.
    loan_refi_max_cpr, loan_refi_midpoint, loan_refi_width
        The open-period refinancing S-curve. The incentive is the loan rate
        minus spot(`mortgage_rate_tenor_months`) plus the loan's rating spread.

    Structured collateral
    ---------------------
    structured_cpr
        Constant CPR by asset class (`cmbs`, `abs`, `clo`) when an asset row
        gives no `prepay_cpr` of its own.

    Bond calls
    ----------
    call_threshold
        An issuer calls once the bond's value at its own borrowing rate
        exceeds the call price by this fraction, the cost of refinancing.
    """

    mortgage_rate_tenor_months: int = 120
    mortgage_rate_spread: float = 0.0175
    turnover_cpr: float = 0.06
    seasoning_months: int = 30
    refi_max_cpr: float = 0.45
    refi_midpoint: float = 0.0075
    refi_width: float = 0.0025
    burnout_rate: float = 0.30
    lock_in_slope: float = 0.20
    lock_in_floor: float = 0.40

    loan_turnover_cpr: float = 0.02
    loan_refi_max_cpr: float = 0.30
    loan_refi_midpoint: float = 0.0100
    loan_refi_width: float = 0.0030

    structured_cpr: Mapping[str, float] = field(default_factory=_default_structured_cpr)

    call_threshold: float = 0.01

    def __post_init__(self) -> None:
        speed, width = Number(0.0, 0.99, "a share a year, such as 0.06 for 6%"), Number(1e-6, 0.1, "above 0, such as 0.0025 for 0.25%")
        speeds = ("turnover_cpr", "refi_max_cpr", "loan_turnover_cpr", "loan_refi_max_cpr", "structured_cpr")
        check_limits(self, {**dict.fromkeys(speeds, speed), **dict.fromkeys(("refi_width", "loan_refi_width"), width),
                            **dict.fromkeys(("mortgage_rate_spread", "refi_midpoint", "loan_refi_midpoint"), CHANGE), "call_threshold": RATE,
                            "lock_in_slope": SHARE, "lock_in_floor": SHARE, "burnout_rate": Number(0.0, 10.0, "a share such as 0.3 for 30%"),
                            "mortgage_rate_tenor_months": MONTHS, "seasoning_months": AT_LEAST_ONE})
        unknown = sorted(set(self.structured_cpr) - set(_default_structured_cpr()))
        if unknown:
            raise ValueError(f"`structured_cpr` has {unknown}, and is by {list(_default_structured_cpr())}.")

    # ------------------------------------------------------------------
    def seasoning_ramp(self, loan_age_months) -> np.ndarray:
        """Share of full speed reached at a loan age: min(1, age / seasoning_months)."""
        age = np.maximum(np.asarray(loan_age_months, dtype=float), 0.0)
        return np.minimum(1.0, age / float(self.seasoning_months))

    def lock_in(self, incentive) -> np.ndarray:
        """Turnover multiplier for borrowers holding below-market loans."""
        i = np.asarray(incentive, dtype=float)
        return np.clip(1.0 + self.lock_in_slope * i / _ONE_POINT, self.lock_in_floor, 1.0)

    def burnout(self, exposure_100bp_years) -> np.ndarray:
        """Refinancing multiplier after a given in-the-money exposure."""
        return np.exp(-self.burnout_rate * np.asarray(exposure_100bp_years, dtype=float))

    def agency_cpr(self, incentive, loan_age_months, exposure_100bp_years) -> np.ndarray:
        """Rate-driven CPR for residential collateral (all arguments broadcast)."""
        refi = refi_s_curve(incentive, self.refi_max_cpr, self.refi_midpoint, self.refi_width)
        cpr = self.seasoning_ramp(loan_age_months) * (
            self.turnover_cpr * self.lock_in(incentive) + refi * self.burnout(exposure_100bp_years)
        )
        return np.clip(cpr, 0.0, 0.99)

    def loan_open_cpr(self, incentive) -> np.ndarray:
        """Rate-driven CPR for a commercial mortgage loan in its open period."""
        refi = refi_s_curve(incentive, self.loan_refi_max_cpr, self.loan_refi_midpoint, self.loan_refi_width)
        return np.clip(self.loan_turnover_cpr + refi, 0.0, 0.99)

    def structured_class_cpr(self, asset_class: str) -> float:
        """The default constant CPR for a structured asset class."""
        return float(self.structured_cpr.get(str(asset_class), 0.0))


def exposure_increment(incentive) -> np.ndarray:
    """One month's addition to in-the-money exposure, in 100bp-years."""
    return np.maximum(np.asarray(incentive, dtype=float), 0.0) / _ONE_POINT / MONTHS_PER_YEAR


__all__ = [
    "PrepaymentAssumptions",
    "cpr_to_smm",
    "psa_cpr",
    "refi_s_curve",
    "exposure_increment",
]
