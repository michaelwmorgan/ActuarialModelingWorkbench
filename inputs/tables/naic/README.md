# NAIC tables

## Income annuity valuation rates (VM-V)

The maximum statutory valuation interest rates for income annuities bought since
2018, under Section 1 of the Valuation Manual's VM-V: immediate annuities,
structured settlements and the certificates of a group annuity (pension risk
transfer). The NAIC publishes them by valuation rate bucket, A to D.

| File | Holds | Used for |
|---|---|---|
| `vm_v_quarterly_rates.csv` | One row a calendar quarter from 2018 | Contracts of less than $250 million |
| `vm_v_daily_rates.csv` | One row a calendar day from January 1, 2018 | Jumbo contracts ($250 million or more) |

`amw.assumptions.income_annuity` picks each certificate's bucket and rate
(`docs/formula-map.md` Step P8).

Downloaded on 2026-12-23 from the "Non-Jumbo and Jumbo Valuation Rates" workbooks,
one a year, on the NAIC's principle-based reserving page
([content.naic.org](https://content.naic.org/pbr_data.htm)). Check the rates against that page before you file with them.

## Life risk-based capital factors

`life_rbc_factors.csv` holds the factors of the life and fraternal RBC formula for year-ends 2023
to 2026, typed in from the instructions. `amw.assumptions.rbc` reads it (`docs/formula-map.md`
Steps R1 to R5).

| Column | Meaning |
|---|---|
| `from_year` | The first year-end the row applies to; a later row with the same group and item replaces it |
| `group`, `item` | What is charged, such as `bond` `2.B` or `interest` `medium` |
| `over` | Where the band starts, in dollars or issuers, for factors that fall with size |
| `factor` | Before tax, as printed |
| `tax_share` | How much of the 21% tax rate comes off it: 0.80 bonds, 0.75 mortgages and cash, 1.00 most others, 0 none |

Read on 2026-12-23 from:

- the [2024 instructions and blanks](https://in.gov/idoi/files/RBCL24-INpdf.pdf), checked against
  [2023](https://secure.in.gov/idoi/files/INRBCL.pdf);
- the NAIC's list of changes for [2025](https://content.naic.org/sites/default/files/inline-files/2025_RBC%20Newsletter_Life%20and%20Fraternal.pdf)
  and [2026](https://content.naic.org/sites/default/files/inline-files/01-2026-rbc-newsletter-life-and-fraternal.pdf);
- the [CLO factors](https://content.naic.org/sites/default/files/inline-files/2026-12-ire.pdf), new for
  year-end 2026.

To add a year: add rows for what the NAIC changed, then raise the second year of `RBC_YEARS`.
Check the factors against the instructions before you file with them.
