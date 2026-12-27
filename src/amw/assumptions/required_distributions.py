"""
amw.assumptions.required_distributions
======================================
**What a tax-qualified annuity must pay out each year (Internal Revenue Code Section 401(a)(9)).**

Inputs : the owner's year of birth and age, and the Uniform Lifetime Table (26 CFR 1.401(a)(9)-9(c); IRS Publication 590-B,
         Appendix B, Table III), which is in the code.
Calc   : from the age that the year of birth sets, each year at least the account value divided by the table's distribution
         period at the owner's age.
Outputs: that share of the account value, and the age it starts.

Upstream  : `amw.core.RateTable`.
Downstream: `providers`; the partial withdrawals of a `myga` policy.
Back-trace: `docs/formula-map.md` Step 2d.
"""

from __future__ import annotations

import numpy as np

from amw.core import RateTable

#: The age distributions start at, for births through 1950, 1951-1959, and 1960 on (26 CFR
#: 1.401(a)(9)-2(b)(2)). Births before July 1949 started at 70 1/2; the Uniform Lifetime Table starts at 72.
FIRST_AGES = ((1950, 72), (1959, 73), (np.inf, 75))


def required_distribution_age(birth_year: np.ndarray) -> np.ndarray:
    """The age required distributions start at, by year of birth: 72 for births
    through 1950, 73 for 1951-1959 (1959 as the IRS proposed in July 2024), 75
    from 1960."""
    year = np.asarray(birth_year)
    return np.select([year <= last for last, _ in FIRST_AGES], [age for _, age in FIRST_AGES])


def required_distribution_share(uniform_lifetime: RateTable, attained_age: np.ndarray,
                                birth_year: np.ndarray) -> np.ndarray:
    """The share of the account value that must be paid out in the year, by policy
    and month: `1 / distribution period` at the attained age from the first
    distribution age of the year of birth, else 0. `attained_age` is (policies x
    months) and `birth_year` has one entry a policy. Ages past the end of the table
    use its last period."""
    # FORMULA-MAP: Step 2d — RMD share = 1 / distribution period(attained age) from the first distribution age.
    ages = np.asarray(uniform_lifetime.axes["attained_age"])
    age = np.asarray(attained_age, dtype=np.int64)
    started = age >= required_distribution_age(birth_year)[:, None]
    period = uniform_lifetime.lookup(attained_age=np.clip(age, int(ages.min()), int(ages.max())))
    return np.where(started, 1.0 / period, 0.0)


__all__ = ["required_distribution_age", "required_distribution_share"]
