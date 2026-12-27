# Mortality for pension lump sums (IRS)

`static_mortality_2027.csv` holds annual rates of death by age (0 to 120) from the
IRS's static tables for 2027, in the appendix of
[Notice 2026-27](https://www.irs.gov/pub/irs-drop/n-26-27.pdf). Its `unisex` column,
half the male rate and half the female, is the table a pension plan works out its
smallest permitted lump sum on when payments would have started in a stability
period that begins in 2027 (Internal Revenue Code Section 417(e)(3)).

`amw.assumptions.pension` reads it for the lump sum option (`docs/formula-map.md`
Step P6) and for actuarially equivalent early retirement factors (Step P3). The
interest rates that go with it, the three segment rates, are in the `group_annuity`
assumption set's manifest.

Copied from the notice on 2026-12-23. The IRS publishes a new table each year: add
it here, and the new segment rates to the manifest.
