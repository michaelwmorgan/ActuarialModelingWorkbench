# BMA tables

The Bermuda Monetary Authority's (BMA) factors and shocks for the capital a long-term insurer must
hold (the BSCR). `amw.assumptions.bscr` reads them (`docs/formula-map.md` Steps B1 to B8).

## Capital factors

`bscr_factors.csv` holds the factors for Class C, D and E insurers, which are the same, from
year-end 2024.

| Column | Meaning |
|---|---|
| `from_year` | The first year-end the row applies to; a later row with the same group and item replaces it |
| `group`, `item` | What is charged, such as `bond` `4` (the BSCR rating) or `longevity` `in_payment` |
| `over` | Where the band starts: dollars, an age, or years, for factors that change with size, age or a guarantee |
| `factor` | As printed |

The `correlation_*` groups hold the correlation matrices, one row a pair (`mortality|longevity`).
`phase_in` has the weight of the new formula, and of its lapse and expense charges, by year.

Read on 2026-12-23 from:

- the [2024 amendment rules](https://cdn.bma.bm/documents/2025-07-10-15-35-38-2024-03-28-13-20-55-Insurance-Prudential-Standards-Class-C-Class-D-Class-E-Solvency-Requirement-Amendment-Rules-2024.pdf)
  for Class C, D and E, with every formula;
- the [2024 long-term handbook](https://cdn.bma.bm/documents/2024-12-02-12-56-21-2024-Year-end-Long-Term-Instructions-Handbook.pdf);
- the [2026 group handbook](https://cdn.bma.bm/documents/2026-12-18-13-39-34-2026-Year-end-Insurance-Group-Instructions-Handbook.pdf),
  whose factors are the same as 2024's.

**Not read:** the consolidated rules dated October 20, 2026. The BMA's own site refuses automated
readers, so open them yourself and compare before you file.

## Interest rate shocks

`interest_rate_shocks.csv` holds what is added to the US dollar risk-free spot rate at each term
from 1 to 100 years, with rates up and down, from Table A.1 of the BMA's
[consultation of March 2018](https://cdn.bma.bm/documents/2018-12-29-06-00-28-BSCR-Update-Proposal-March-2018.pdf).
They are not floored at zero. **Check them against the BMA's current file**, which could not
be read. To add a currency, add its rows.
