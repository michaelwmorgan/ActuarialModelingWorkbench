"""
amw.assets.ratings
==================
**One table of credit ratings: each agency's notation, and what each regime reads from it.**

Inputs : a rating as an inventory gives it: `BBB+`, `Baa1` or just `BBB`; `AGENCY`, a
         commercial mortgage category (`CM2`) or `cash`.
Calc   : looks it up in `RATING_SCALE`. A rating with no notch is the middle one of its
         three.
Outputs: `standard_rating` (Standard & Poor's notation), `broad_rating` (the letter a
         scenario's spreads and default rates are by), `naic_designation` (US risk-based
         capital, Step R1) and `bscr_rating` (the Bermuda solvency capital, Step B1).

Upstream  : `schema` (the inventory's `rating` column).
Downstream: `economics` (spreads, defaults and recoveries by rating), `rbc`, `bscr`, `sba`.
Back-trace: the designation of each rating is the NAIC's (Purposes and Procedures Manual,
Part One, "NAIC designation categories"); the BSCR ratings are the Bermuda Monetary
Authority's (`docs/methods.md`).
"""

from __future__ import annotations

from typing import Iterable

#: Rating (Standard & Poor's and Fitch), Moody's equivalent, letter, NAIC designation
#: category and BSCR rating, best first. Below CCC- the NAIC has one designation, 6.
RATING_SCALE = (
    ("AAA", "AAA", "AAA", "1.A", "1"),
    ("AA+", "AA1", "AA", "1.B", "2"),
    ("AA", "AA2", "AA", "1.C", "2"),
    ("AA-", "AA3", "AA", "1.D", "2"),
    ("A+", "A1", "A", "1.E", "3"),
    ("A", "A2", "A", "1.F", "3"),
    ("A-", "A3", "A", "1.G", "3"),
    ("BBB+", "BAA1", "BBB", "2.A", "4"),
    ("BBB", "BAA2", "BBB", "2.B", "4"),
    ("BBB-", "BAA3", "BBB", "2.C", "4"),
    ("BB+", "BA1", "BB", "3.A", "5"),
    ("BB", "BA2", "BB", "3.B", "5"),
    ("BB-", "BA3", "BB", "3.C", "5"),
    ("B+", "B1", "B", "4.A", "6"),
    ("B", "B2", "B", "4.B", "6"),
    ("B-", "B3", "B", "4.C", "6"),
    ("CCC+", "CAA1", "CCC", "5.A", "7"),
    ("CCC", "CAA2", "CCC", "5.B", "7"),
    ("CCC-", "CAA3", "CCC", "5.C", "7"),
    ("CC", "CA", "CC", "6", "8"),
    ("C", "C", "C", "6", "8"),
    ("D", "", "D", "6", "8"),
)
#: The BSCR rating of an agency (rated AA+ and Aa1, like the US government), and of anything not rated.
AGENCY_BSCR_RATING, NOT_RATED = "2", "8"

_FROM_MOODYS = {moodys: rating for rating, moodys, *_ in RATING_SCALE if moodys and moodys != rating}
_BROAD = {rating: broad for rating, _, broad, *_ in RATING_SCALE}
_NAIC = {rating: designation for rating, _, _, designation, _ in RATING_SCALE}
_BSCR = {**{rating: own for rating, *_, own in RATING_SCALE}, "AGENCY": AGENCY_BSCR_RATING}


#: Ratings that are not on the scale: an agency's guarantee, the categories of commercial mortgages, and none.
OTHER_RATINGS = ("AGENCY", "CM1", "CM2", "CM3", "CM4", "CM5", "CM6", "CM7", "NR")


def check_ratings(name: str, ratings: Iterable[str]) -> None:
    """Refuse a setting with a rating that would match no asset: `Baa2` and `bbb` are `BBB` here."""
    unknown = [r for r in ratings if r not in _BROAD and r not in OTHER_RATINGS]
    if unknown:
        raise ValueError(f"`{name}` has {unknown}, which is not a rating as Standard & Poor's writes them, such as 'BBB', or one of "
                         f"{', '.join(OTHER_RATINGS)}.")


def standard_rating(rating: object) -> str:
    """The rating in Standard & Poor's notation: `Baa1` is `BBB+`. Anything not on the scale
    (`AGENCY`, `CM2`, `NR`) comes back as given, in capitals."""
    text = str(rating).strip().upper()
    return _FROM_MOODYS.get(text, text)


def broad_rating(rating: object) -> str:
    """The rating without its notch: `BBB+` and `BBB-` are both `BBB`."""
    text = standard_rating(rating)
    return _BROAD.get(text, text)


def naic_designation(rating: object) -> str:
    """The NAIC designation category of a rating (`2.A` for `BBB+`), or `""` when it has none."""
    return _NAIC.get(standard_rating(rating), "")


def bscr_rating(rating: object) -> str:
    """The BSCR rating of a rating, from 1 for AAA to 8 for below CCC- or not rated."""
    return _BSCR.get(standard_rating(rating), NOT_RATED)


__all__ = ["RATING_SCALE", "bscr_rating", "broad_rating", "check_ratings", "naic_designation", "standard_rating"]
