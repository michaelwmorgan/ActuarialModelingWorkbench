# Code map

Where things are. [What to read for a question](#what-to-read-for-a-question) starts from what you want to understand; [every
file](#every-file) says what each one is for; [inputs and results](#inputs-and-results) says where the data is.

Each file opens with the same header: what it is for, its inputs, what it works out, its outputs, what comes before it (`Upstream`), what
uses it (`Downstream`), and the steps of the [formula map](formula-map.md) that have its formulas (`Back-trace`). To follow a number
rather than a topic, start from the [data dictionary](data-dictionary.md). To see a run drawn, open the [visual code map](visual-code-map.md).

A layer uses only the ones below it, which `lint-imports` checks:

```
audit          Excel workbooks
runner         assets and liabilities together, tax, capital, dividends, companies
reporting      results added up
projection     liabilities                 assets     holdings and purchases          (neither uses the other)
assumptions    tables and factors
core           dates, discounting, results, the basis
```

---

## What to read for a question

| To understand | Start with | Then | Steps |
|---|---|---|---|
| **A company**: blocks, statements, what-ifs | [`runner/company.py`](../src/amw/runner/company.py) | [`statements.py`](../src/amw/runner/statements.py), [`what_if.py`](../src/amw/runner/what_if.py), [`company_files.py`](../src/amw/runner/company_files.py) | C, F, W |
| **Which blocks offset each other** | [`runner/diversification.py`](../src/amw/runner/diversification.py) | `combine_rbc` in [`rbc.py`](../src/amw/runner/rbc.py), `combine_bscr` in [`bscr.py`](../src/amw/runner/bscr.py) | V |
| **US risk-based capital** | [`runner/rbc.py`](../src/amw/runner/rbc.py) | [`assets/rbc.py`](../src/amw/assets/rbc.py), [`engine/rbc_items.py`](../src/amw/projection/engine/rbc_items.py), [`assumptions/rbc.py`](../src/amw/assumptions/rbc.py) | R |
| **Bermuda capital and balance sheet** | [`runner/bscr.py`](../src/amw/runner/bscr.py) | [`bscr_liability.py`](../src/amw/runner/bscr_liability.py), [`assets/bscr.py`](../src/amw/assets/bscr.py), [`assumptions/bscr.py`](../src/amw/assumptions/bscr.py) | B |
| **The Bermuda best estimate** | [`runner/sba.py`](../src/amw/runner/sba.py) | [`assets/sba.py`](../src/amw/assets/sba.py), [`liability_spread.py`](../src/amw/runner/liability_spread.py) | S4–S7 |
| **Dividends and value** | [`runner/distributable.py`](../src/amw/runner/distributable.py) | [`runner/alm.py`](../src/amw/runner/alm.py) (`dividends`) | D |
| **A block with its assets** | [`runner/alm.py`](../src/amw/runner/alm.py) | [`liability_scenarios.py`](../src/amw/runner/liability_scenarios.py), [`admitted_assets.py`](../src/amw/runner/admitted_assets.py) | S0–S3 |
| **Income tax** | [`runner/income_tax.py`](../src/amw/runner/income_tax.py) | [`core/income_tax.py`](../src/amw/core/income_tax.py), [`engine/tax_items.py`](../src/amw/projection/engine/tax_items.py), [`assets/engine/income_tax.py`](../src/amw/assets/engine/income_tax.py) | T |
| **Long-term care and critical illness** | [`engine/morbidity.py`](../src/amw/projection/engine/morbidity.py) | [`active.py`](../src/amw/projection/engine/active.py), [`claims.py`](../src/amw/projection/engine/claims.py), [`cashflows.py`](../src/amw/projection/engine/cashflows.py) | 0–5 |
| **Recovery from a claim** | [`engine/recovery.py`](../src/amw/projection/engine/recovery.py) | [`claim_curves.py`](../src/amw/projection/claim_curves.py), [`core/claim_tables.py`](../src/amw/core/claim_tables.py); [`tests/recovery_reference.py`](../tests/recovery_reference.py), the exact answer it is tested against | 3a, 4 |
| **Long-term care reserves** | [`projection/reserves.py`](../src/amw/projection/reserves.py) | [`engine/reserving.py`](../src/amw/projection/engine/reserving.py) | 6–8 |
| **Whole life** | [`engine/life.py`](../src/amw/projection/engine/life.py) | [`statutory.py`](../src/amw/projection/statutory.py) | 1d, 5b, 6d, 6g–6i |
| **Deferred annuities** | [`engine/life.py`](../src/amw/projection/engine/life.py) | [`policy_values.py`](../src/amw/projection/engine/policy_values.py), [`guarantee_periods.py`](../src/amw/projection/engine/guarantee_periods.py), [`rate_sensitive.py`](../src/amw/projection/engine/rate_sensitive.py) | 1c–1f, 2b–2d, 6e, 6j |
| **Pensions** | [`engine/payout.py`](../src/amw/projection/engine/payout.py) | [`payout_census.py`](../src/amw/projection/engine/payout_census.py), [`payout_streams.py`](../src/amw/projection/engine/payout_streams.py), [`payout_reserves.py`](../src/amw/projection/engine/payout_reserves.py) | P |
| **What a product is** | [`projection/products.py`](../src/amw/projection/products.py) | [`engine/base.py`](../src/amw/projection/engine/base.py), [`engine/terms.py`](../src/amw/projection/engine/terms.py) | |
| **Assumptions** | [`assumptions/providers.py`](../src/amw/assumptions/providers.py) | [`tables.py`](../src/amw/assumptions/tables.py), [`core/basis.py`](../src/amw/core/basis.py) | 1 |
| **Published mortality** | [`assumptions/soa.py`](../src/amw/assumptions/soa.py) | [`core/mortality.py`](../src/amw/core/mortality.py) | 1b, 1d |
| **Valuation interest rates** | [`assumptions/valuation_interest.py`](../src/amw/assumptions/valuation_interest.py), [`income_annuity.py`](../src/amw/assumptions/income_annuity.py) | | 6f, P8 |
| **Assets month by month** | [`assets/engine/runner.py`](../src/amw/assets/engine/runner.py) | [`holdings.py`](../src/amw/assets/engine/holdings.py), [`month_loop.py`](../src/amw/assets/engine/month_loop.py), [`purchases.py`](../src/amw/assets/engine/purchases.py), [`sales.py`](../src/amw/assets/engine/sales.py) | A |
| **What a bond is worth** | [`assets/bonds.py`](../src/amw/assets/bonds.py) | [`economics.py`](../src/amw/assets/economics.py) | A1–A4 |
| **Mortgages and structured securities** | [`assets/pools.py`](../src/amw/assets/pools.py) | [`prepayment.py`](../src/amw/assets/prepayment.py) | A1–A4 |
| **Economic scenarios** | [`assets/economics.py`](../src/amw/assets/economics.py) | [`runner/liability_scenarios.py`](../src/amw/runner/liability_scenarios.py) | A3, S0 |
| **The Excel workbooks** | [`audit/__main__.py`](../src/amw/audit/__main__.py) | [`sheets.py`](../src/amw/audit/sheets.py), and a module for each workbook | |

---

## Every file

These tables are the first line of each file's header. `python tests/test_docs.py` writes them again after a file is added or its purpose
changes.

<!-- files: begin -->
### `src/amw/core/`

What every other part of the platform is written in terms of.

| File | |
|---|---|
| [`basis.py`](../src/amw/core/basis.py) | A `Basis`: the assumptions, reserve method and discount curve that a projection runs on |
| [`claim_tables.py`](../src/amw/core/claim_tables.py) | How a long-term care claim runs off: who is still on claim, and who recovers |
| [`discount.py`](../src/amw/core/discount.py) | Present values on a monthly grid. Every one in the liability projection, reserves included, is worked out here |
| [`income_tax.py`](../src/amw/core/income_tax.py) | Step T5: a block's federal income tax return, built up month by month |
| [`limits.py`](../src/amw/core/limits.py) | What a number can be, in a cell of a company's file or in a setting |
| [`market.py`](../src/amw/core/market.py) | `MarketRates`: the market interest rates that a liability depends on |
| [`model_point.py`](../src/amw/core/model_point.py) | A model point: one policy, or a cell of `count` identical ones, and the file they are kept in |
| [`mortality.py`](../src/amw/core/mortality.py) | Mortality tables that a plain table of rates cannot hold |
| [`parallel.py`](../src/amw/core/parallel.py) | Spreads independent pieces of work over the computer's cores |
| [`paths.py`](../src/amw/core/paths.py) | Where the input files are |
| [`rate_table.py`](../src/amw/core/rate_table.py) | `RateTable`: a table of rates or factors, looked up by one or more named axes |
| [`registry.py`](../src/amw/core/registry.py) | Finds a product by its name: `"ltc"`, `"whole_life"` and the others |
| [`result.py`](../src/amw/core/result.py) | `ProjectionResult`: what the liability projection gives, one row for each model point and month |
| [`solve.py`](../src/amw/core/solve.py) | Finds the number at which a calculation comes out at its target, for many rows at once |
| [`table_files.py`](../src/amw/core/table_files.py) | Reads a policy or asset file, and refuses a cell that cannot be right |

### `src/amw/assumptions/`

Assumption sets and published tables, put together into the `Basis` a projection runs on.

| File | |
|---|---|
| [`bscr.py`](../src/amw/assumptions/bscr.py) | The Bermuda Monetary Authority's solvency capital factors by year (Steps B1-B8) |
| [`factor_table.py`](../src/amw/assumptions/factor_table.py) | A regulator's capital factors by year |
| [`income_annuity.py`](../src/amw/assumptions/income_annuity.py) | The highest interest rates for reserves on income annuities bought since 2018 (Valuation Manual VM-V, Section 1) |
| [`pension.py`](../src/amw/assumptions/pension.py) | Published tables for the members of a US pension plan whose benefits a group annuity takes over (pension risk transfer) |
| [`providers.py`](../src/amw/assumptions/providers.py) | From an assumption set to the `Basis` a projection runs on |
| [`rbc.py`](../src/amw/assumptions/rbc.py) | The NAIC's life risk-based capital factors by year (Steps R1-R4) |
| [`required_distributions.py`](../src/amw/assumptions/required_distributions.py) | What a tax-qualified annuity must pay out each year (Internal Revenue Code Section 401(a)(9)) |
| [`soa.py`](../src/amw/assumptions/soa.py) | The Society of Actuaries' published mortality tables |
| [`tables.py`](../src/amw/assumptions/tables.py) | Finds an assumption set and reads its tables |
| [`treasury.py`](../src/amw/assumptions/treasury.py) | Treasury yields: the Federal Reserve's monthly history, and the spot curve of a month |
| [`valuation_interest.py`](../src/amw/assumptions/valuation_interest.py) | The highest interest rate for reserves by year of issue, from an assumption set's own table |

### `src/amw/projection/`

The liability projection: policies month by month, with their cash flows, reserves and what tax and capital are worked out on.

| File | |
|---|---|
| [`claim_curves.py`](../src/amw/projection/claim_curves.py) | Step 3a — the curves each policy's claims run off along |
| [`explain.py`](../src/amw/projection/explain.py) | One long-term care or critical illness policy, month by month, with the working shown |
| [`products.py`](../src/amw/projection/products.py) | The products: what each one's policies pay, and which decrements they have |
| [`reserves.py`](../src/amw/projection/reserves.py) | Steps 6-8 — the reserves held on long-term care and critical illness policies |
| [`statutory.py`](../src/amw/projection/statutory.py) | Statutory reserves and minimum cash values for life insurance and annuities, a year at a time from issue (NAIC Model #820) |

### `src/amw/projection/engine/`

The projection engine: a table of model points walked forward month by month on a `Basis`.

| File | |
|---|---|
| [`active.py`](../src/amw/projection/engine/active.py) | Steps 1-2 — decrement rates and active lives |
| [`base.py`](../src/amw/projection/engine/base.py) | What every step of the liability projection shares: the `Product`, and the arrays that the steps hand each other |
| [`cashflows.py`](../src/amw/projection/engine/cashflows.py) | Step 5 — premium, expenses and net product cash flow |
| [`claims.py`](../src/amw/projection/engine/claims.py) | Step 3 — benefits on long-term care and critical illness claims |
| [`frame.py`](../src/amw/projection/engine/frame.py) | Step 9 — the result table: one row per model point per month |
| [`guarantee_periods.py`](../src/amw/projection/engine/guarantee_periods.py) | Step 1e — a deferred annuity's guarantee periods, renewals and surrender charges |
| [`life.py`](../src/amw/projection/engine/life.py) | The projection of life insurance and deferred annuities: products with `PolicyValueTerms` |
| [`morbidity.py`](../src/amw/projection/engine/morbidity.py) | Long-term care and critical illness: Steps 0-6 for one batch of policies |
| [`morbidity_streams.py`](../src/amw/projection/engine/morbidity_streams.py) | Steps 1-5 for long-term care and critical illness, one batch of policies on one basis |
| [`payout.py`](../src/amw/projection/engine/payout.py) | The projection of pensions: products with `PayoutAnnuityTerms` (pension risk transfer) |
| [`payout_census.py`](../src/amw/projection/engine/payout_census.py) | Steps P1-P3 — the census of a payout annuity |
| [`payout_reserves.py`](../src/amw/projection/engine/payout_reserves.py) | Steps P7-P8 — the statutory reserve of a payout annuity |
| [`payout_streams.py`](../src/amw/projection/engine/payout_streams.py) | Steps P4-P6 and P9 — a payout annuity's lives and payments |
| [`policy_values.py`](../src/amw/projection/engine/policy_values.py) | Steps 2b, 2c and 2d — account values, cash values, partial withdrawals and the benefit paid on each exit (life and annuity products) |
| [`rate_sensitive.py`](../src/amw/projection/engine/rate_sensitive.py) | Steps 1c and 1f — interest rates that move a policy's credited rate, lapses and surrender value (life and annuity products) |
| [`rbc_items.py`](../src/amw/projection/engine/rbc_items.py) | Step R2 — what the risk-based capital formula charges on, contract by contract |
| [`recovery.py`](../src/amw/projection/engine/recovery.py) | Step 4 — lives who recover from a claim and become active again |
| [`reserving.py`](../src/amw/projection/engine/reserving.py) | Step 6 — the reserves a long-term care or critical illness run holds |
| [`runner.py`](../src/amw/projection/engine/runner.py) | `ProjectionEngine`: runs a block of model points through its product's steps |
| [`tax_items.py`](../src/amw/projection/engine/tax_items.py) | Steps T1 and T2 — what a federal income tax return needs from each contract |
| [`terms.py`](../src/amw/projection/engine/terms.py) | What the contract of a life, annuity or pension product may say |

### `src/amw/assets/`

The asset projection: book value, market value, income, purchases and sales of a portfolio, month by month.

| File | |
|---|---|
| [`bonds.py`](../src/amw/assets/bonds.py) | Steps A1-A4 for bonds: cash flows, calls, book yield, book value, market value and defaults |
| [`bscr.py`](../src/amw/assets/bscr.py) | Step B1 — the Bermuda solvency charge on each asset |
| [`economics.py`](../src/amw/assets/economics.py) | Economic scenarios: yield curves, credit spreads, default and recovery rates by month |
| [`opening.py`](../src/amw/assets/opening.py) | Step A3 at the valuation date: what each holding is worth, and the spread at which it is worth the market value its file gives |
| [`pools.py`](../src/amw/assets/pools.py) | Steps A1-A4 for mortgage and loan pools and the tranches cut from them: assets whose principal comes back month by month |
| [`prepayment.py`](../src/amw/assets/prepayment.py) | How borrowers prepay and issuers call: the assumptions, and the prepayment rate that a scenario's interest rates give |
| [`ratings.py`](../src/amw/assets/ratings.py) | One table of credit ratings: each agency's notation, and what each regime reads from it |
| [`rbc.py`](../src/amw/assets/rbc.py) | Step R1 — the risk-based capital charge on each asset |
| [`result.py`](../src/amw/assets/result.py) | `AssetResult`: what the asset projection gives, one row for each asset and month |
| [`sba.py`](../src/amw/assets/sba.py) | Step S4 — which assets may back a BMA SBA best estimate liability, and which may be sold |
| [`schema.py`](../src/amw/assets/schema.py) | The asset inventory: one row for each holding |
| [`statutory.py`](../src/amw/assets/statutory.py) | Investment expenses and the interest maintenance reserve: what turns income as it accrues into statutory investment income |
| [`strategy.py`](../src/amw/assets/strategy.py) | What a portfolio buys with surplus cash, and what it sells when it is short |

### `src/amw/assets/engine/`

`AssetProjectionEngine`: a portfolio month by month, under a scenario and a reinvestment strategy. One module for each group of steps.

| File | |
|---|---|
| [`base.py`](../src/amw/assets/engine/base.py) | Names that every step of the asset projection shares |
| [`frame.py`](../src/amw/assets/engine/frame.py) | Step A11 — the result frame |
| [`holdings.py`](../src/amw/assets/engine/holdings.py) | Steps A1-A5 — the opening holdings |
| [`income_tax.py`](../src/amw/assets/engine/income_tax.py) | Steps T4 and T6 — what the tax return takes from the assets, and paying the tax |
| [`month_loop.py`](../src/amw/assets/engine/month_loop.py) | Step A7, and the month-by-month walk through Steps A5-A9 |
| [`purchases.py`](../src/amw/assets/engine/purchases.py) | Steps A6 and A8 — assets bought during the projection |
| [`runner.py`](../src/amw/assets/engine/runner.py) | `AssetProjectionEngine`: runs Steps A1-A11 in order, for one scenario or many |
| [`sales.py`](../src/amw/assets/engine/sales.py) | Steps A9-A10 — forced sales and the interest maintenance reserve |

### `src/amw/reporting/`

Results added up.

| File | |
|---|---|
| [`summary.py`](../src/amw/reporting/summary.py) | Totals of a projection by month, year and segment, and present values |

### `src/amw/runner/`

The top layer: whole runs, from one block's policies and assets to a company's statements, capital and dividends.

| File | |
|---|---|
| [`__main__.py`](../src/amw/runner/__main__.py) | Runs a company from its folder: `python -m amw.runner <company>` |
| [`admitted_assets.py`](../src/amw/runner/admitted_assets.py) | Steps T7, T9 and R7 — how much of a negative IMR and of deferred tax counts in statutory surplus |
| [`alm.py`](../src/amw/runner/alm.py) | Steps S1-S3 — a liability block and the assets backing it, under each economic scenario |
| [`bscr.py`](../src/amw/runner/bscr.py) | Steps B2-B8 — the Bermuda solvency capital requirement of a long-term block and its assets |
| [`bscr_liability.py`](../src/amw/runner/bscr_liability.py) | Steps B2-B5 — the liability side of the Bermuda capital requirement, policy by policy |
| [`by_feature.py`](../src/amw/runner/by_feature.py) | Step C5 — each block's cash flows, reserves and assets by year, added up by the features of its policies and holdings |
| [`company.py`](../src/amw/runner/company.py) | Steps C1-C3 — a company: several blocks of business, each with its assets, under US and Bermuda rules |
| [`company_files.py`](../src/amw/runner/company_files.py) | Reads a company from its folder |
| [`company_tables.py`](../src/amw/runner/company_tables.py) | Step C4 — a company's results as tables, for the dashboard, Excel or another program |
| [`distributable.py`](../src/amw/runner/distributable.py) | Steps D1-D7 — distributable earnings: what a block can pay its owner each year and still hold the capital it needs, and what that is worth |
| [`diversification.py`](../src/amw/runner/diversification.py) | Steps V1-V4 — how much less capital blocks need in one company than apart, in each regime |
| [`income_tax.py`](../src/amw/runner/income_tax.py) | Steps T3, T7 and T8 — a block's taxable income before its assets, its deferred tax, and its results after tax |
| [`liability_scenarios.py`](../src/amw/runner/liability_scenarios.py) | Step S0 — a liability projected on each economic scenario's interest rates |
| [`liability_spread.py`](../src/amw/runner/liability_spread.py) | Step S7 — the one spread over the risk-free curve at which a block's cash flows are worth its best estimate |
| [`rbc.py`](../src/amw/runner/rbc.py) | Steps R3-R7 — US life risk-based capital along a run of a block and its assets |
| [`review.py`](../src/amw/runner/review.py) | What a company's files say, before anything is run: the first check on a new set of data |
| [`sba.py`](../src/amw/runner/sba.py) | Steps S5-S6 — the starting assets a block needs in a scenario, and the BMA SBA best estimate liability |
| [`statements.py`](../src/amw/runner/statements.py) | Steps F1-F4 — balance sheets, income statements and capital by year, in the US and in Bermuda |
| [`what_if.py`](../src/amw/runner/what_if.py) | Steps W1-W2 — what a change in assumptions, markets or business mix does to a company, in each regime |

### `src/amw/audit/`

Excel workbooks that work out the engine's results again, with formulas an actuary can follow.

| File | |
|---|---|
| [`__main__.py`](../src/amw/audit/__main__.py) | `python -m amw.audit <company>` — the Excel workbooks of a company |
| [`annuity_reserve.py`](../src/amw/audit/annuity_reserve.py) | The CARVM reserve of one deferred annuity at a time in Excel: Step 6e worked out again in live formulas, from the account value up |
| [`bermuda_capital.py`](../src/amw/audit/bermuda_capital.py) | Bermuda solvency capital and the economic balance sheet in Excel, for each block and the company: Steps B1, B3, B6-B8, C3 and V1-V4 worked out again |
| [`bonds.py`](../src/amw/audit/bonds.py) | The market value of a bond in Excel, for any scenario and month: Steps A1 to A4 worked out again |
| [`capital.py`](../src/amw/audit/capital.py) | What the two capital workbooks share: a regime's formula worked out for every set of a company's blocks (Steps C3 and V1-V4) |
| [`capital_inputs.py`](../src/amw/audit/capital_inputs.py) | The input sheets of the two capital workbooks: the regulator's factors, and what each asset is and is held at |
| [`company_sheets.py`](../src/amw/audit/company_sheets.py) | The sheets that the workbooks of a whole company share: the lists to choose from, amounts by block and year-end, and the comparison with the engine |
| [`dividends.py`](../src/amw/audit/dividends.py) | Distributable earnings in Excel: what each block and the company can pay their owner every year, and what that is worth (Steps D1-D7) |
| [`engine_code.py`](../src/amw/audit/engine_code.py) | Finds lines in the engine's own code: those that do a step, and the one where an input enters |
| [`input_map.py`](../src/amw/audit/input_map.py) | What the input map says of an input: what it is, where it is set, and the lines of the engine that read it |
| [`input_map_company.py`](../src/amw/audit/input_map_company.py) | The input map of the asset and company workbooks: every input of the bond, capital, statement and dividend workbooks |
| [`input_map_policies.py`](../src/amw/audit/input_map_policies.py) | The input map of the policy workbooks: every input of the whole life, annuity, pension and long-term care workbooks |
| [`limits.py`](../src/amw/audit/limits.py) | How much of a negative interest maintenance reserve and of a deferred tax asset counts as surplus, a step at a time (Steps T7 and T9) |
| [`ltc.py`](../src/amw/audit/ltc.py) | A seriatim long-term care projection in Excel: Steps 0 to 5 worked out again in live formulas |
| [`ltc_inputs.py`](../src/amw/audit/ltc_inputs.py) | The input sheets of the long-term care workbooks: policies, assumptions and rate tables |
| [`ltc_lives.py`](../src/amw/audit/ltc_lives.py) | The lives of one long-term care policy in Excel, month by month: Steps 0 to 4b, laid out once for both long-term care workbooks |
| [`ltc_reserve.py`](../src/amw/audit/ltc_reserve.py) | The statutory reserve of one long-term care policy at a time in Excel: Step 6 worked out again in live formulas |
| [`pension_reserve.py`](../src/amw/audit/pension_reserve.py) | The statutory reserve of one pension certificate at a time in Excel: Steps P1 to P8 worked out again in live formulas, from the census up |
| [`policy_sheets.py`](../src/amw/audit/policy_sheets.py) | What the workbooks of policies share: the policy file, the policy that is chosen, its terms by name, and the comparison with the engine |
| [`recalculate.py`](../src/amw/audit/recalculate.py) | Works a workbook out and reads its `Check` sheet |
| [`sheets.py`](../src/amw/audit/sheets.py) | What every workbook of this package shares: its look, how its formulas are written, and the sheets that document and check it |
| [`statements.py`](../src/amw/audit/statements.py) | Balance sheets and income statements in Excel, rolled forward month by month with the federal income tax (Steps S3, T2-T9 and F1-F3) |
| [`step_sheets.py`](../src/amw/audit/step_sheets.py) | How a calculation is laid out so that it can be followed: one step in each cell, with what it does beside it in words |
| [`table_sheets.py`](../src/amw/audit/table_sheets.py) | Rate tables as input sheets, and the formulas that read them |
| [`us_capital.py`](../src/amw/audit/us_capital.py) | US life risk-based capital in Excel, for each block and the company: Steps R1-R7, C3 and V1-V4 worked out again |
| [`whole_life_reserve.py`](../src/amw/audit/whole_life_reserve.py) | The statutory reserve of one whole life policy at a time in Excel: Step 6 for life insurance worked out again in live formulas |

### `dashboard/`

| File | |
|---|---|
| [`app.py`](../dashboard/app.py) | The dashboard: a page for each part of the platform |
| [`block_data.py`](../dashboard/block_data.py) | What the pages about a block show, as small tables: its policies' cash flows and reserves, and its assets |
| [`company_data.py`](../dashboard/company_data.py) | What the pages about a company show, as small tables |
| [`theme.py`](../dashboard/theme.py) | The look that every page shares |

### `dashboard/pages/`

The dashboard's pages, in the order of the navigation bar.

| File | |
|---|---|
| [`base.py`](../dashboard/pages/base.py) | What every page has: whether its data is there, a heading, and what to run when it is not |
| [`company.py`](../dashboard/pages/company.py) | The Company page: statements, capital, what the blocks save each other, and what-ifs, in each regime |
| [`dividends.py`](../dashboard/pages/dividends.py) | The Dividends page: what a block can pay its owner and still hold its capital, and what that is worth |
| [`home.py`](../dashboard/pages/home.py) | The Overview page: what each page shows, whether its data is there, and what to run when it is not |
| [`investments.py`](../dashboard/pages/investments.py) | The Assets page: what is behind a block, what it earns and loses, and how it compares with the reserve |
| [`projection.py`](../dashboard/pages/projection.py) | The Projection page: a block's cash flows, reserves, profit and lives to the end of the block, split by any feature of its policies |
<!-- files: end -->

---

## Examples and tests

The three [examples](../examples) run [a block](../examples/project_a_block.py), [a company](../examples/run_a_company.py) and [one valuation
after another](../examples/compare_two_dates.py).

Each test file opens with what its tests prove. Most are named after the part they test. Some look after the whole:

| Test | Fails when |
|---|---|
| [`test_formula_map.py`](../tests/test_formula_map.py) | a link of the formula map no longer lands on its line of code, or a step in the code is not in it |
| [`test_input_map.py`](../tests/test_input_map.py) | the line of the engine that reads an input of an Excel workbook is not there, or a company's setting is not explained |
| [`test_visual_code_map.py`](../tests/test_visual_code_map.py) | a link of the visual code map no longer lands on its function |
| [`test_docs.py`](../tests/test_docs.py) | a guide has a broken link, names something that is not there or has an example that cannot be run, or a column is missing from the data dictionary |
| [`test_file_headers.py`](../tests/test_file_headers.py) | a file has no header, or its header names something that is not there |
| [`test_no_unused_code.py`](../tests/test_no_unused_code.py) | nothing uses a function, class or name |
| [`test_monthly_timing.py`](../tests/test_monthly_timing.py) | a day of the month changes a projection |
| [`test_valuation_dates.py`](../tests/test_valuation_dates.py) | a valuation date reads another's files, or the sample's two dates are not one history |
| [`test_company.py`](../tests/test_company.py) | a company's statements do not reconcile, or its blocks do not add up to it |
| `test_*_workbook.py` | an Excel workbook, worked out again, does not agree with the engine |
| [`test_audit_command.py`](../tests/test_audit_command.py) | the command does not write the workbooks asked for, or a formula of theirs is too long to follow |

---

## Inputs and results

`inputs/` is kept in git, but for the folders of private data. `output/` is not: everything in it can be made again.

| Folder | Holds |
|---|---|
| `inputs/companies/<name>/<valuation date>/` | A company at a date: `company.json`, `policies/` and `assets/` ([format](../inputs/companies/README.md)). `private/` is never committed |
| `inputs/companies/<name>/assumptions/<set>/` | The company's own assumption sets ([how](guide.md#your-own-assumptions)) |
| `inputs/assumptions/<set>/` | Assumption sets: a manifest and CSV files. Those that start with `private_` are never committed |
| `inputs/economic/<set>/` | Economic scenario sets: curves, spreads, defaults, recoveries |
| `inputs/economic/history/` | Past Treasury yields by month |
| `inputs/tables/<publisher>/` | Tables as published by the SOA, NAIC, BMA, PBGC and IRS, with where each comes from |
| `workbooks/` | A sample Excel workbook of each kind |
| `output/companies/<name>-<valuation date>/` | A company's tables, which the dashboard reads, and its workbooks in `excel/`. `python -m amw.runner` and `python -m amw.audit` write them |
