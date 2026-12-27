# Expected retirement ages (PBGC)

When a member with a pension not yet in payment is expected to start it, from the
Pension Benefit Guaranty Corporation's rule for valuing the plans it takes over:
[29 CFR 4044.55 to 4044.58](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XL/subchapter-E/part-4044).

| File | Holds |
|---|---|
| `retirement_rate_categories.csv` | Table I: by the year the member reaches the unreduced retirement age, the monthly pension below which the member is in the low retirement rate category, and above which in the high one |
| `expected_retirement_ages.csv` | Tables II-A (low), II-B (medium) and II-C (high): the expected retirement age by the member's earliest age now and unreduced age |

`amw.assumptions.pension` reads them (`docs/formula-map.md` Step P2). A larger
pension means an earlier retirement: with an earliest age of 55 and an unreduced
age of 65, the expected ages are 61, 60 and 58.

The PBGC moves the limits of Table I each year, usually in December.

Read on 2026-12-23, when the rule was current to 2026-12-21 (Table I for valuation
dates in 2026).
