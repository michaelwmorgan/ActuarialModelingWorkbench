"""
amw.core.limits
===============
**What a number can be, in a cell of a company's file or in a setting.**

Inputs : a number, or several of one kind, and the `Number` that says what it can be.
Calc   : no figures. A number outside its limits is refused, because a run would take it and give an answer: 8 for a discount rate of 8%, say,
         would discount at 800%.
Outputs: an error that says what the number must be, and what it is.

Upstream  : a company's files.
Downstream: `amw.core.table_files` (cells), and the classes that hold a company's choices: `amw.core.IncomeTax`, `amw.core.PolicyExpense`,
            `amw.runner.rbc.RbcRules`, `amw.runner.bscr.BscrRules`, `amw.runner.distributable.DividendRules`, `amw.assets.AssetShock` and others.
Back-trace: `docs/data-dictionary.md` (what a cell can be); `inputs/companies/README.md` (the settings).
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping


@dataclass(frozen=True)
class Number:
    """What a number can be: from `least` to `most`, only a `whole` number or any, and the same in words."""

    least: float
    most: float
    words: str
    whole: bool = False


AMOUNT = Number(0.0, 1e13, "an amount of 0 or more, without commas or a currency sign")
RATE = Number(0.0, 0.25, "a rate as a fraction, such as 0.045 for 4.5%")
CHANGE = Number(-0.25, 0.25, "a change of a yearly rate as a fraction, such as 0.01 for 1%")
TAX_RATE = Number(0.0, 0.9, "a rate as a fraction, such as 0.21 for 21%")
SHARE = Number(0.0, 1.0, "a share between 0 and 1, such as 0.5 for 50%")
MULTIPLE = Number(0.0, 20.0, "a multiple such as 1.1 for 10% more, 20 at most")
YES_OR_NO = Number(0.0, 1.0, "1 for yes or 0 for no")
AGE = Number(0.0, 130.0, "an age in years")
WHOLE_AGE = Number(0.0, 130.0, "an age in whole years", whole=True)
YEARS = Number(0.0, 130.0, "a number of years")
MONTHS = Number(0.0, 1200.0, "a whole number of months, 1,200 at most", whole=True)
AT_LEAST_ONE = Number(1.0, 1e6, "a whole number of at least 1", whole=True)


def check_number(name: str, given: Any, limit: Number) -> None:
    """Refuse a setting outside its limit. `None` passes, and of several values in a list or by name each is looked at."""
    for value in given.values() if isinstance(given, Mapping) else given if isinstance(given, (list, tuple)) else (given,):
        if value is not None and not (isinstance(value, Real) and limit.least <= value <= limit.most and not (limit.whole and value % 1)):
            raise ValueError(f"`{name}` must be {limit.words}, and it is {value!r}.")


def check_limits(settings: Any, limits: Mapping[str, Number]) -> None:
    """Refuse any of the `limits`' settings of a class that is outside its limit."""
    for name, limit in limits.items():
        check_number(name, getattr(settings, name), limit)


__all__ = ["AGE", "AMOUNT", "AT_LEAST_ONE", "CHANGE", "MONTHS", "MULTIPLE", "RATE", "SHARE", "TAX_RATE", "WHOLE_AGE", "YEARS", "YES_OR_NO", "Number",
           "check_limits", "check_number"]
