# Data dictionary — every input and output column

What goes in and what comes out, table by table. Each column names the step of the [formula map](formula-map.md) that uses it or
makes it, which has the formula and the line of code.

| Going in | Coming out |
|---|---|
| [Model point inputs](#model-point-inputs): the policies | [Projection outputs](#projection-outputs): lives, cash flows and reserves by policy and month |
| [Assumption inputs](#assumption-inputs): rates, interest and settings of a set | [Asset outputs](#asset-outputs): income, balances and trades by holding and month |
| [Published tables](#published-tables): mortality, valuation rates, capital factors | [ALM run outputs](#alm-run-outputs): balance sheet and earnings by month, tax returns |
| [Economic scenarios](#economic-scenarios): curves, spreads, defaults | [US risk-based capital](#us-risk-based-capital), [Bermuda best estimate](#bermuda-best-estimate) and [solvency capital](#bermuda-solvency-capital) |
| [Asset inputs](#asset-inputs): the holdings | [Distributable earnings](#distributable-earnings) and [company tables](#company-tables): statements, diversification, what-ifs |

A company's own file, `company.json`, is described in [`inputs/companies/README.md`](../inputs/companies/README.md).

---

## Model point inputs

One row a policy, or a row for `count` policies alike. `read_model_points` reads a `.csv`, `.parquet` or `.xlsx` file, and
[`core/model_point.py`](../src/amw/core/model_point.py) fills in the columns that are missing. Every product says which columns it reads and
what a blank is taken as (`policy_columns` in [`projection/products.py`](../src/amw/projection/products.py));
`python -m amw.runner <company> --review` lists the columns of a company's files that nothing reads, and those not given.

**A cell that cannot be right is refused**, with its column, its row and what is in it, here and in the [asset file](#asset-inputs)
([`core/table_files.py`](../src/amw/core/table_files.py)). A blank takes the default. What each column can hold is in `ModelPointSchema.NUMBERS`
and `AssetSchema.NUMBERS`:

| A cell with | Can be | Refused, for example |
|---|---|---|
| a number | digits, with no comma, currency or percent sign | `1,000`, `$500`, `n/a` |
| an amount, a count or an age | 0 or more | `-250` |
| a number of months | 0 or more, whole | `57.5` |
| a rate | a fraction: `0.045` for 4.5% | `4.5`, `4.5%` |
| a date | `2017-07-01`, `20170701`, or `7/1/2017` with the month first | `43282` (a spreadsheet's serial number), `13/7/2017`, `7/1/17` |
| a word from a list, such as `status` | capitals or not | `disabled` |

### Every product

| Column | Blank or missing | Meaning | Step |
|---|---|---|---|
| `model_point_id` | needed | Unique id; `policy_id` or `policy_number` is taken for it. | |
| `product` | needed | `ltc`, `ci`, `whole_life`, `myga` or `prt`. One file has one product. | |
| `issue_age` | needed | Age at issue, on the mortality table's age basis. | 0 |
| `gender` | not known, which a table by sex refuses | `Male` or `Female` (`M` and `F` are read too). | 1 |
| `count` | 1 | Policies the row stands for. Every result is for all of them. | 2 |
| `issue_date`, `valuation_date` | from `duration_months` | Month 0 is the valuation date. The two dates give the whole months in force then; the day of the month is not used after that. With none, the policy is taken as issued on the valuation date, and its first premium is still to come. The year of issue sets the statutory standard. | 0, 1d |
| `duration_months` | 0 | Months in force at the valuation date, when the dates are not given. | 0 |
| `status` | `active` | `active`; `claim`, on claim at the valuation date; `paid_up`, no premiums left; `lapsed` and `dead` rows are left out with a warning. | 2, 3c, 5b |
| `annual_premium` | 0 | Gross premium a year, each `count` policy. | 5b |
| `premium_mode` | 12 | Payments a year: 1, 2, 4 or 12, from each policy anniversary. | 5b |
| `premium_paying_years` | as long as the policy lasts | Years premiums are paid, from issue. | 5b |
| `maturity_age` | a year past the mortality table's last age | Attained age at which active lives leave the block and claims stop. Needed for life insurance and annuities where the reserve basis's table ends before the run's. | 2, 3 |
| `valuation_method` | the reserve basis's | Another reserve method for this row (a `ValuationMethod` value). | 1d, 6 |
| `mass_lapse_floor` | the Bermuda rules', by kind of contract | The least share of the policy that lapses in the year of a mass lapse. | 1g, B5 |

### Long-term care and critical illness

| Column | Blank or missing | Meaning | Step |
|---|---|---|---|
| `benefit_monthly` | 0 | Long-term care: the monthly benefit. | 3 |
| `elimination_period_months` | 0 | Months on claim before benefits are paid. | 3 |
| `benefit_period_months` | for life | Months of benefits a claim can be paid. | 3 |
| `inflation_rider` | 0 | Yearly growth of the benefit from issue: `0.03` for 3%. | 3 |
| `elimination_once_per_lifetime` | 0 | 1: a claim made after a recovery pays from its first month. | 4b |
| `benefit_restoration_months` | never | Months a recovered life must stay off claim before the whole benefit period is available again; `0`: every claim has its own. | 4b |
| `claim_duration_months` | 0 | A `claim` row: months since the claim began. | 3c |
| `benefit_lump_sum` | 0 | Critical illness: paid once, when the claim begins. | 3b |
| `underwriting_class` | `standard` | Class for a table or factor by underwriting. | 1 |

### Life insurance and deferred annuities

A policy's year of issue sets its statutory mortality, valuation and nonforfeiture interest and whether VM-20 or VM-22 applies (Step 1d), so
these products need `issue_date`, or `valuation_date` with `duration_months`.

| Column | Blank or missing | Meaning | Step |
|---|---|---|---|
| `face_amount` | 0 | Whole life: the death benefit, and what is paid at the maturity age. | 2b, 6d |
| `smoker_status` | not known, which a table by smoking refuses | `nonsmoker`, `smoker` or `composite`. | 1b |
| `single_premium` | 0 | An annuity's premium: received in month 0 by a contract issued on the valuation date, and used to estimate the minimum nonforfeiture amount of one in force. | 2c |
| `account_value` | 0, for a contract issued on the valuation date only | Account value at the valuation date. Leave it blank for a contract issued in the month before: its `single_premium` comes in at month 0. | 2c |
| `credited_rate` | 0 | Rate credited now, held to the end of the guarantee in force. | 1c |
| `minimum_credited_rate` | the Model #805 rate | The contract's guaranteed minimum. | 1c, 1f, 6e, 6j |
| `guarantee_period_years` | 0 | Length of the guarantee, from issue. It also picks the surrender charges and the valuation rate. | 1d, 1e |
| `renewal` | `annual` | At the end of the guarantee: `annual`, a rate declared a year at a time; `same_term`, a new guarantee of the same length with new charges. | 1e |
| `has_mva` | 1 | 0: this contract has no market value adjustment. | 1c, 1f |
| `market_rate_at_issue` | needed with a market value adjustment | The index rate when the guarantee in force started. | 1c |
| `tax_qualified` | 0 | 1: an IRA, say. Required minimum distributions apply, and no acquisition expense is capitalized. | 2d, T2 |
| `date_of_birth` | from the issue age | The owner's, for the age required distributions start. | 2d |
| `valuation_plan_type` | B with a market value adjustment, else C | An annuity's plan type for its valuation rate (Model #820 Section 4b). | 1d |
| `valuation_interest_rate` | the set's rate for the year of issue | Interest rate of the statutory reserve. | 1d, 6d, 6e |
| `nonforfeiture_rate` | the set's rate for the year of issue; the Model #805 rate for an annuity | Interest rate of the minimum cash value. | 6g, 6j |
| `nonforfeiture_amount` | estimated from the single premium | The Model #805 minimum amount at the valuation date. | 2c |

### Pension risk transfer

One row a certificate (Steps P1–P9). The last column gives the item of the group annuity mortality data a company reports from 2027
(Valuation Manual VM-51, Appendix 5) that holds the same fact; there is no converter. The rest come from the plan's census or the contract.

| Column | Blank or missing | Meaning | NAIC item |
|---|---|---|---|
| `model_point_id` | needed | The certificate. | 8 |
| `contract_number` | | The group contract, for summaries: the projection does not read it. | 4 |
| `issue_date` | needed for a published valuation rate | When the certificate was bought. It is new business when that is the valuation date. | 9 |
| `premium_date` | the issue date | The date its valuation rate is set on (VM-V's premium determination date), when different. | |
| `valuation_date` | needed | Projection month 0. | |
| `issue_age` | needed | Age when bought; used only where `date_of_birth` is blank. | 10 |
| `date_of_birth` | from the issue age | The member's, or the beneficiary's. | 13 |
| `gender` | needed (not for `certain_only`) | `Female` or `Male`. | 12 |
| `member_status` | needed | `retired`, `deferred`, `beneficiary` (the member has died) or `certain_only` (the rest of a certain period, no life left). | 11, 16 |
| `collar` | all members together | `blue` (hourly paid or union), `white` (salaried and not union) or `all`. | 32; 23, 24 |
| `count` | 1 | Certificates the row stands for. | |
| `benefit_monthly` | 0 | The pension a month: today's for one in payment; for a deferred one, what it pays with no early reduction, in this row's form. | 19 (a year's) |
| `benefit_increase_rate` | 0 | Yearly increase, every January 1 once in payment. | 30 (yes or no) |
| `benefit_start_date` | in payment, or at the retirement age | The first payment. In the past for a pension with a certain period; in the future for a retired member still to be paid, or to settle a deferred member's date. | |
| `certain_period_years` | 0 | Years of payments, from the first, that do not depend on a life. | 21, 22 |
| `survivor_percentage` | 0 | Share that goes on to the joint annuitant after the member's death: `0.5` for joint and 50% survivor. | 20 (a band) |
| `joint_gender` | the other sex | The joint annuitant's, or a deferred member's spouse's. | |
| `joint_date_of_birth` | a husband 3 years older than his wife | The same person's. Naming one on a deferred row means there is a spouse. | |
| `married` | 0.8 of deferred members | The chance of a spouse, where the row names none (`1` or `0` when known). | |
| `preretirement_survivor_percentage` | 0.5 | Share of the pension paid to the spouse if a deferred member dies first. | |
| `normal_retirement_age` | 65 | Deferred members: the latest age payments start. | |
| `unreduced_retirement_age` | the normal age | The earliest age with no reduction. | |
| `earliest_retirement_age` | the unreduced age | The earliest age payments can start. | |
| `early_retirement_reduction` | actuarially equivalent | Reduction for each year before the unreduced age (`0.05` for 5%), taken by month. | |
| `expected_retirement_age` | the PBGC's tables | The age the member is expected to retire, for the best estimate. | |
| `lump_sum_share` | 0 | Share of deferred members who take a lump sum when they retire. | 29 (whether offered) |
| `contract_premium` | 0 | The whole contract's premium: from $250 million it is valued at the daily rate. | |
| `single_premium` | 0 | The certificate's premium, received in month 0 when it is bought on the valuation date. | |
| `valuation_interest_rate` | the NAIC's published rate, from 2018 | Locked statutory rate. Needed for a purchase before 2018, and for a member who has retired since the purchase (Step P8). | |
| `valuation_method` | the reserve basis's | `commissioners_reserve_valuation_method`, `gross_premium_valuation` or `none`. | |

The NAIC's temporary life annuities (benefit classes 2, 4 and 6), cash refunds (5 and 6) and income that changes for another reason
(item 31) are not modelled.

### Any other column

A column such as `region` or `channel` is carried along and can be summed by: `project_segments(by=[...])`, `aggregate(by=[...])`.

---

## Assumption inputs

An **assumption set** is a folder with a `manifest.json` and the CSV files it names. Those that ship are under
[`inputs/assumptions/`](../inputs/assumptions), and a company's own in its folder. `build_basis("best_estimate", assumption_set=...)` turns a
shipped one into a `Basis`, and `tables_dir=...` one in any folder: its best estimate tables, with its statutory basis for the reserves. How to
add or change one is in the [guide](guide.md#your-own-assumptions).

### The sets

| Set | For | Statutory mortality | Best estimate mortality | The rest |
|---|---|---|---|---|
| `illustrative` (the default) | `ltc`, `ci` | illustrative | illustrative | illustrative: replace it |
| `life` | `whole_life` | By year of issue, select and ultimate: the 2001 CSO through 2019 (1136–1141) and the 2017 CSO from 2020 (3287/3288 composite, 3291–3294 smoker distinct) | 2015 VBT: smoker distinct (3265–3268), and unismoke for composite (3273/3274) | lapses illustrative; expenses from the SOA's 2026 GRET |
| `annuity` | `myga` | 2012 IAR: 2012 IAM Period (2585, 2586) with Scale G2 (2583, 2584), rounded | 2012 IAM Basic with Scale G2 | lapses, withdrawals and expenses of VM-22's standard projection |
| `group_annuity` | `prt` | 1994 GAR: 1994 GAM Static (834, 835) with Scale AA (923, 924) | Pri-2012 (3531–3536 all members, 3547–3558 by collar) with Scale MP-2021 (3611, 3612) | expenses of VM-22's standard projection |

The numbers are the SOA's table identities. The sample company's own sets, in `inputs/companies/sample/assumptions/`, are made from these.

### `manifest.json`

| Entry | By basis | Holds | Step |
|---|---|---|---|
| `tables` | yes | Each assumption's file, in the set's folder or under `inputs/assumptions/` (`life/lapse.csv`), or a [published SOA table](#published-tables); under `modifiers`, the factor files that multiply it. | 1 |
| `interest` | yes | The discount rate where nothing more particular is given. | 7 |
| `interest_by_issue_year` | yes | A CSV of maximum valuation and nonforfeiture rates by year of issue: `first_issue_year`, `last_issue_year`, `max_guarantee_years` (blank: no limit), `valuation_rate`, `nonforfeiture_rate`, and `plan_type` for annuities. A policy takes the row with the shortest limit at least its guarantee. | 1d |
| `policy_expense` | yes | What it costs to look after a policy (`PolicyExpense`): `per_policy` a year, `inflation`, `base_year` (the dollars are of that year), `share_of_premium` (renewal commissions and premium taxes), `share_of_claims`, `share_of_account_value`, `share_of_future_benefits`. | 5, P9 |
| `valuation_method` | yes | The reserve method: `one_year_full_preliminary_term` (the statutory default), `net_level_premium`, `two_year_preliminary_term`, `commissioners_reserve_valuation_method`, `commissioners_annuity_reserve_valuation_method`, `gross_premium_valuation`, `none`. | 6 |
| `reserve_timing` | yes | How a yearly reserve is held between anniversaries: `mean` (default), `mid_terminal` or `interpolated`. | 6d |
| `immediate_payment_of_claims` | yes | Life reserves value a death benefit as paid when the death happens (default `true`). | 6d |
| `vm20_from_issue_year`, `life_pbr_exempt` | yes | The first issue year under VM-20 (the `life` set: 2020), and the exemption from it. | 1d, 6i |
| `vm22_from_issue_year`, `annuity_pbr_exempt`, `vm22_exclusion_test_passed` | yes | The first issue year under VM-22 (2029), and what keeps a contract on the older method. | 1d |
| `deferred_retirement_age` | yes | When the statutory reserve takes a deferred pension to start: `greatest` present value, `normal` or `expected` age. No published rule says which. | P7 |
| `uniform_lifetime` | yes | The IRS table that required distributions come from: `attained_age`, `distribution_period`. | 2d |
| `plan_basis` | no | What pension plans convert on: `equivalence_interest` (illustrative) and the three IRS `segment_rates`. | P3, P6 |
| `soa_tables` | no | Another folder of SOA tables than the one that ships. | 1b |

### Assumptions

| Assumption | Key in `tables` | Read by | Rates are | Step |
|---|---|---|---|---|
| Mortality | `mortality` | attained age, or issue age and policy year; sex; class; calendar year | a year | 1, 1b |
| Lapse | `lapse` | policy year, or attained age; an annuity's by `years_from_charge_expiry` (−3 to 3) and `guarantee_status` (1: a year or less; 2: longer, still running; 3: just expired) | a year | 1, 1f |
| New claims | `incidence` | attained age, sex | a year | 1 |
| Claim recovery, claim mortality | `claim_recovery`, `claim_mortality` | `claim_duration_months`, and any of `disabled_age` (bands named by their lowest age), sex, elimination and benefit period | a month | 3a |
| Claims still open | `continuance`, with `recovery` for the share of terminations that recover: instead of the two above | the same | a share | 3a |
| Claim cost | `claim_cost` (statutory) | attained age, and any of sex, elimination and benefit period (the nearest) | claims expected a month for each active life and $1 of monthly benefit | 6c |
| Partial withdrawals | `partial_withdrawal` | attained age and `tax_qualified` | a share of the account value a year | 2d |

- A yearly rate becomes a monthly one as `1 − (1 − q)^(1/12)` (Step 1).
- **Factors** (`modifiers`) multiply a rate by policy year, underwriting class or any other column of the policies. A value they do not have
  multiplies by 1; a factor by a column the policies lack is left out and reported by `--review`.
- **Stresses** multiply rates in the same way (`stress`, `Basis.stressed`). `reclaim` is a stress only: how much
  likelier lives who have recovered are to claim again (Step 4b).

---

## Published tables

Rates as their publishers give them, in [`inputs/tables/`](../inputs/tables). Each folder has a README with the source and the date.

| Folder | Files | Source |
|---|---|---|
| [`soa/`](../inputs/tables/soa) | `t<id>.xml` as published at mort.soa.org, and `catalog.json` with each table's name, age basis and use | The Society of Actuaries |
| [`naic/`](../inputs/tables/naic) | `vm_v_quarterly_rates.csv`, `vm_v_daily_rates.csv`: columns `A` to `D` by quarter or day since 2018 | The NAIC's valuation rates for payout annuities |
| | `life_rbc_factors.csv`: `from_year`, `group`, `item`, `over` (where the band starts), `factor` before tax, `tax_share` | The NAIC's life risk-based capital instructions, year-ends 2023 to 2026 |
| [`bma/`](../inputs/tables/bma) | `bscr_factors.csv`: `from_year`, `group`, `item`, `over`, `factor`, with the correlations and phase-in weights; `interest_rate_shocks.csv`: `up` and `down` by `currency` and `term_years` | The Bermuda Monetary Authority's rules for Class C, D and E insurers |
| [`pbgc/`](../inputs/tables/pbgc) | `retirement_rate_categories.csv`, `expected_retirement_ages.csv` | 29 CFR 4044.55 to 4044.58 |
| [`irs/`](../inputs/tables/irs) | `static_mortality_2027.csv`: `male`, `female` and `unisex` rates by age | IRS Notice 2026-27 |

A manifest names an SOA table with a `"soa"` entry instead of a file:

| `"soa"` | What it makes | Its settings |
|---|---|---|
| `select_ultimate` | Rates by issue age and policy year, then by attained age | `by` (the classes) and `tables` (an `id` for each class). An age a class lacks is an error. |
| `ultimate` | Rates by attained age | as above |
| `improvement` | An improvement scale, by age or by age and year | as above |
| `generational` | A base table projected by calendar year | as above with an `improvement_id` for each; `base_year`; `round_per_thousand` (the 2012 IAR: 3); `extend_with`, the tables to read at the ages one lacks |
| `by_issue_year` | One table for each range of issue years | `tables`: each with `first_issue_year` or `last_issue_year`, and its `table`, another `"soa"` entry |

---

## Economic scenarios

A set is a folder under [`inputs/economic/`](../inputs/economic) with a `manifest.json` and three files. Months may be sparse: the path between
two is a straight line.

| File | Columns |
|---|---|
| `curves.csv` | `scenario`, `month`, `tenor_months`, `rate`: annual effective spot rates |
| `spreads.csv` | `scenario`, `month`, `rating`, `spread`: a year, over the curve |
| `defaults.csv` | `scenario`, `rating`, `annual_default_rate`, `recovery_rate` |

`inputs/economic/history/treasury_constant_maturity.csv` has the monthly Treasury constant maturity yields since 1953 (`month`, then a column a
maturity, as decimals), from the Federal Reserve's H.15 by way of FRED. A company's scenarios start from
the latest month (Step A12); a deferred annuity's nonforfeiture rate reads the month before its issue (Step 6j).

---

## Asset inputs

One row a holding, read by `read_assets` from a `.csv`, `.parquet` or `.xlsx` file; the columns are set in
[`assets/schema.py`](../src/amw/assets/schema.py). A blank takes the default, so one file can mix classes. "Pools" are `mbs`, `cmo`, `cmbs`,
`abs`, `clo` and `mortgage_loan`; "tranches" are `cmo`, `cmbs`, `abs` and `clo`.

| Column | Applies to | Blank or missing | Meaning | Step |
|---|---|---|---|---|
| `asset_id` | all | needed | Unique id; `cusip` or `security_id` is taken for it. | |
| `asset_class` | all | needed | `bond`, `mbs`, `cmo`, `cmbs`, `abs`, `clo`, `mortgage_loan` or `cash`. | A1 |
| `par` | all | needed | Par, or current face held. For `cash`: the balance. | A1 |
| `coupon_rate` | all but cash | 0 | Annual coupon; for pools the pass-through or tranche rate, paid monthly. | A1 |
| `maturity_months` | all but cash | needed | Months to the final payment: maturity, remaining term, or a loan's balloon. | A1 |
| `book_value` | all but cash | par | Amortized cost in dollars, without accrued interest: from 1% to 500% of par. | A2 |
| `purchase_yield` | bonds without a call | the yield that gives the book value | Annual effective yield; used only where cash flows cannot change with the scenario. | A2 |
| `market_value` | all but cash | the value at the rating's spread | Market value in dollars at the valuation date, without accrued interest: from 1% to 500% of par. In a company, the spread that gives it is solved on today's curve and takes the place of `spread_adjustment`; on its own, use `match_market_values`. | A3 |
| `rating` | all | `A`, `AGENCY` for agency securities, the CM category for loans | Keys spreads, defaults and recoveries. | A3, A4 |
| `sector` | all | by class | A label for summaries; government or treasury bonds carry no risk-based capital charge. | R1 |
| `spread_adjustment` | all but cash | 0 | Annual spread over the rating's: a private placement premium, say. | A3, A8 |
| `coupon_interval_months` | bonds | 6 | Months between coupons. | A1 |
| `months_to_next_coupon` | bonds | counted back from the maturity | The month of the next coupon, which pays the interest since the valuation date. 0: one is paid on that date itself. | A1 |
| `amortization` | bonds | `bullet` | `bullet`, `sinking_fund` or `level`. | A1 |
| `sinking_fund_start_months` | sinking fund bonds | the first coupon date | First sinking fund payment. | A1 |
| `sinking_fund_rate` | sinking fund bonds | 0 | Share of par retired a year, on coupon dates. | A1 |
| `call_type` | bonds | `none` | `none`, `fixed` (callable on coupon dates) or `make_whole`. | A1 |
| `first_call_months` | `fixed` calls | needed | First call date. | A1 |
| `call_price` | `fixed` calls | 1 | Call price for $1 of par at the first call date. | A1, A3 |
| `par_call_months` | `fixed` calls | a level call price | The call price grades to par by then. | A1, A3 |
| `call_month` | `fixed` calls | called when it pays the issuer | Called in this month, whatever rates do. | A1 |
| `wac` | pools | the coupon rate | Borrowers' note rate, which drives amortization and refinancing. | A1 |
| `amortization_months` | pools | the maturity | Remaining amortization term; 0: interest only. | A1 |
| `age_months` | pools | fully seasoned | Loan age. | A1 |
| `prepay_cpr` | pools | the prepayment model | A constant annual prepayment rate. | A1 |
| `prepay_psa` | mbs, cmo | the prepayment model | A PSA speed (100: the standard ramp). | A1 |
| `lockout_months` | mortgage loans | 0 | No prepayment until after this month. | A1 |
| `yield_maintenance_months` | mortgage loans | 0 | Prepayments pay yield maintenance until this month. | A1 |
| `ltv`, `dscr` | mortgage loans | 90%, 1.25 | Loan to value and debt service coverage, which give the CM category when `rating` is blank. | A3, A4 |
| `reinvestment_months` | clo | 0 | Collateral held level, its principal reinvested, this long. | A1 |
| `tranche_type` | tranches | `pass_through` | `pass_through`, `sequential`, `pac` or `support`. | A1 |
| `tranche_start`, `tranche_end` | sequential tranches | 0, 1 | Share of the collateral repaid before the tranche is paid principal, and when it is gone. | A1 |
| `pac_share` | pac, support | needed | The PAC's share of the collateral. | A1 |
| `pac_low_psa`, `pac_high_psa` | pac, support | 100, 300 | The PAC's bands. | A1 |
| `collateral_rating` | cmbs, abs, clo | the tranche defaults by its own rating | Rating the collateral defaults at. | A4 |
| `attachment`, `detachment` | cmbs, abs, clo | from the tranche's start and end | Collateral losses at which the tranche starts to lose principal, and is wiped out. | A4 |
| `sellable` | all | `true` | `false`: held to maturity, never sold to raise cash. | A9 |
| `tax_exempt` | all but cash | `false` | A municipal bond: 70% of its interest is not taxed. | T4 |
| `tax_basis` | all but cash | the book value | Cost for tax at the valuation date. | T4 |
| `naic_designation` | bonds, structured | the middle notch of the rating | `1.A` to `5.C`, `6`, or `exempt` for a US government obligation. | R1 |
| `issuer` | all but cash | not known | Who issued it: gives the number of issuers and the ten largest exposures. | R1, B6 |
| `sba_category` | all | by class and rating | What the Bermuda best estimate takes the holding as: `acceptable`, `acceptable_with_approval`, `limited_basis` or `not_acceptable`. | S4 |
| `sba_sellable` | all | by category | Whether the Bermuda best estimate may sell it. | S4 |

Any other column is carried along and not read.

### Purchase templates

What spare cash buys (`PurchaseTemplate` in [`assets/strategy.py`](../src/amw/assets/strategy.py), Steps A6 and A8):

| Field | Default | Meaning |
|---|---|---|
| `name` | needed | The result row is `purchase_<name>`. |
| `asset_class`, `rating` | `bond`, by class | As for a holding; not `cash`. |
| `maturity_months` | 120 | Term at purchase. |
| `weight` | 1 | Share of each month's spare cash, in proportion to the others'. |
| `spread_adjustment`, `sellable` | 0, `true` | As for a holding. |
| `terms` | none | Any other column of the inventory, counted from the purchase month (`TEMPLATE_TERMS` lists them). The coupon, note rate, loan age and book value are set at purchase. |

---
## Projection outputs

`ProjectionEngine().project(...)` gives a `ProjectionResult`: a table with a row for each model point and month, starting with
`model_point_id`, `month` and any segment columns. Values are for all the policies a row stands for, so rows add up;
`aggregate(by=...)` and `project_segments(by=...)` do it. The column names are set in [`core/result.py`](../src/amw/core/result.py).
Balances are at the start of the month, before its cash flows. A product has only the columns that apply to it.

**Statutory profit before tax** is `net_cash_flow + investment_income − reserve_increase` (Step 9).

### Cash flows

| Column | In net cash flow | Meaning | Step |
|---|---|---|---|
| `premium` | + | Premiums due in the month; a single premium in month 0. | 5, 5b |
| `benefit` | − | Long-term care payments, or critical illness lump sums. | 3 |
| `death_benefit`, `surrender_benefit` | − | For the deaths and lapses of the month before, paid at its end. | 2b |
| `maturity_benefit` | − | To the lives reaching the maturity age at the start of the month. | 2b |
| `partial_withdrawal` | − | Withdrawn from account values at the start of the month. | 2c, 2d |
| `annuity_payment` | − | Pensions paid at the start of the month to members, survivors and beneficiaries. | P5 |
| `lump_sum` | − | Paid at the start of the month to members who retire and take one. | P6 |
| `commission` | − | Renewal commissions and premium taxes. | 5 |
| `maint_expense` | − | Looking after the policies in force. | 5, P9 |
| `claim_expense` | − | Settling claims. | 5 |
| `net_cash_flow` | | The total. | 5 |
| `investment_income` | no | Interest on the reserve held at the valuation rate: not what the assets earn, which is the [ALM run's](#alm-run-outputs). | 8, P8 |
| `reserve_increase` | no | Change in the reserve held over the month. | 8, P8 |

### Reserves

Left out when the basis holds no reserve (`valuation_method` `none`).

| Column | Meaning | Step |
|---|---|---|
| `active_life_reserve` | The policy reserve: long-term care and critical illness, for claims not yet incurred net of future valuation premiums (6, 6c); life insurance (6d, 6i); deferred annuities (6e); payout annuities, the payments still to come (P7). | 6–6j, P7 |
| `disabled_life_reserve` | Long-term care: the payments still to come on claims already incurred. Other products: benefits due at the start of the month and not yet paid. | 6a, 6d, P7 |
| `deficiency_reserve` | Life insurance: where the gross premium is less than the valuation net premium. | 6h |
| `total_reserve` | The three added up. | 6 |
| `deferred_premium_asset` | Life insurance beside a mean reserve: net premiums of the policy year not yet due. An asset, not part of `total_reserve`; an ALM run's `total_reserve` is net of it. | 6d |

### Lives

| Column | Meaning | Step |
|---|---|---|
| `inforce_active` | Active lives at the start of the month; for payout annuities every certificate in force. | 2, 4, P4 |
| `inforce_claim` | Lives on claim at the start of the month, in the elimination period or being paid. With the active lives, every policy in force. | 3, 4c |
| `decrement_lapsed` | Lapses so far; for payout annuities, lump sums taken. | 2 |
| `decrement_dead` | Deaths of active lives so far; for payout annuities, certificates with no life and nothing certain left. | 2 |
| `decrement_matured` | Lives that have reached the maturity age, those at the start of the month included. | 2 |
| `inforce_deferred` | Payout annuities: members still to retire, and spouses waiting for a pension. | P4 |
| `inforce_in_payment` | Payout annuities: paying the member. | P4 |
| `inforce_survivor` | Payout annuities: paying a joint annuitant, a widowed spouse or a beneficiary, or the rest of a certain period. | P4 |

### Policy values

| Column | Meaning | Step |
|---|---|---|
| `account_value` | Account value of the policies in force. | 2c |
| `cash_surrender_value` | What they would be paid on surrender. | 2c, 6g |
| `interest_credited` | Interest credited over the month (a flow). | 2c |

### For tax and risk-based capital

A best estimate basis reports these beside its statutory reserves (`tax_reserves`, `rbc_exposures`). The first two are used by the tax steps
and the rest by the capital formula; nothing else in the projection changes with them.

| Column | Meaning | Step |
|---|---|---|
| `tax_reserve` | The reserve deductible for tax. | T1 |
| `acquisition_expense_capitalized` | The part of the month's premium deducted over 15 years (a flow). | T2 |
| `net_amount_at_risk` | Life insurance: face amount in force less the reserve. | R2 |
| `low_interest_risk_reserve` | Reserve that cannot be surrendered, or only at a market value adjusted amount. | R2 |
| `medium_interest_risk_reserve` | Reserve that can be surrendered at book value less a charge of 5% or more. | R2 |
| `high_interest_risk_reserve` | Reserve that can be surrendered at book value less a smaller charge, or none. | R2 |

A run also records about itself (`run_details`): `valuation_date`; `acquisition_expense_by_year`, what past premiums capitalized, by tax year;
`rbc_class`, the line of business in the capital formula (`life`, `deferred_annuity`, `payout_annuity`, `long_term_care` or
`specified_disease`); and `premium_in_prior_year`.

---

## Asset outputs

`AssetProjectionEngine().project(...)` gives an `AssetResult`: a row for each holding and month, with `asset_id`, `asset_class`, `rating`,
`sector` and the columns below ([`assets/result.py`](../src/amw/assets/result.py)). Purchases are rows of their own (`purchase_<name>`), and
the cash account is one row. Flows are over the month ending at `month`; balances are at its end, and month 0 is the opening position.

| Column | Meaning | Step |
|---|---|---|
| `book_value`, `market_value` | Amortized cost, and value on the scenario's curve and spreads. | A2, A3 |
| `par_outstanding` | Par, or tranche face, still outstanding; for cash, its balance. | A1, A4 |
| `cash_balance` | The cash account; negative when borrowed. | A7 |
| `imr_balance` | Interest maintenance reserve: gains and losses on sales not yet released into income. | A10 |
| `investment_income` | Book value times yield; interest on cash. | A2, A5, A7 |
| `coupon`, `principal`, `prepayment` | Interest received; scheduled principal; principal paid early, bonds called included. | A1 |
| `prepayment_premium` | Call premium over par, or yield maintenance. | A1 |
| `recovery`, `default_loss` | Cash recovered on defaults, and book value written off net of it. | A4 |
| `purchase`, `sale_proceeds`, `realized_gain_loss` | Cash spent on assets; market value received on sales; that less the book value sold. | A8, A9 |
| `investment_expense` | Cost of managing the holding: a yearly rate by class on book value, paid in cash. | A5, A7 |
| `imr_amortization` | IMR released into income this month. | A10 |
| `external_cashflow` | What the run was told to pay in or take out: a liability's net cash flow, and dividends. | A7, S2, D1 |
| `income_tax_paid` | Tax paid from cash; a refund is negative. | T6 |
| `realized_loss_in_income` | Losses on sales taken to income instead of the IMR (a negative figure). | T9 |
| `net_asset_cashflow` | What the row put into cash, or took from it when negative. | A11 |

Statutory net investment income is `investment_income − investment_expense + imr_amortization`.

---

## ALM run outputs

`project_alm` gives an `AlmResult`. Its `frame` has a row for each scenario and month (`scenario`, `month`). Balances are at the start of the
month before its cash flows, and flows are over the month; the last month has the closing balance sheet and no flows (Steps S0–S3).

| Column | Meaning | Step |
|---|---|---|
| `active_life_reserve`, `disabled_life_reserve`, `total_reserve` | The reserves held; the total is net of the deferred premium asset. | S2 |
| `asset_book_value`, `asset_market_value` | Every holding and the cash account, before the month's liability cash flow. | S3 |
| `imr_balance` | The interest maintenance reserve, net of tax. | A10, T9 |
| `surplus` | `asset_book_value − total_reserve − imr_balance − nonadmitted_imr − current_tax_payable + admitted_deferred_tax`. | S3, T8 |
| `operating_cash_flow` | Premiums less benefits, commissions and expenses: what the block pays into its assets. | S2 |
| `net_investment_income` | Investment income less expenses, with the IMR released. | S3 |
| `default_loss`, `realized_loss_in_income` | Losses on defaults; losses on sales kept out of the IMR (negative). | S3, T9 |
| `reserve_increase` | Next month's `total_reserve` less this month's. | S3 |
| `statutory_earnings` | Statutory profit before tax: `operating_cash_flow + net_investment_income − default_loss + realized_loss_in_income − reserve_increase`. | S3 |
| `nonadmitted_imr` | The part of a negative IMR that may not be counted. | T9 |
| `tax_reserve`, `undeducted_acquisition_expense` | Balances the tax return is worked out from. | T1, T2 |
| `current_tax_payable` | Tax worked out on last month's income and not yet paid. | T6, T8 |
| `unused_capital_losses`, `unused_operating_losses` | Losses carried forward. | T5 |
| `deferred_tax_asset` | Deferred tax before any limit; a liability when negative. | T7 |
| `deferred_tax_reversing_3_years`, `deferred_tax_reversing_1_year` | How much of it reverses that soon, which the limits look at. | T7 |
| `admitted_deferred_tax` | What surplus counts of it. | T7 |
| `tax_year` | The calendar year the month's income is taxed in. | T5 |
| `ordinary_income`, `capital_gains` | The month's taxable amounts, before losses of other years. | T3, T4 |
| `current_tax`, `tax_paid` | Tax on the month's income; what was paid during the month. | T5, T6 |
| `tax_on_imr` | Tax on the gains and losses that went to the IMR, which stays with them. | T8 |
| `net_income` | `statutory_earnings − current_tax + tax_on_imr`. | T8 |
| `dividend_paid` | Dividends: what leaves for the owner at the end of the month (negative: paid in). `surplus` is after it. | D1 |

- `liability` is the series the assets were fed: `month`, `operating_cash_flow` with its parts, and the reserve columns, `total_reserve` net of the
  deferred premium asset. `liability_by_scenario` has each scenario's, for a product whose policyholders react to rates.
- `assets` has each scenario's `AssetResult`; `asset_inventory` the opening assets after any sizing.
- `tax_returns` has a row for each scenario and tax year (Steps T3–T8): `operating_cash_flow`, `taxable_investment_income`, `ordinary_default_loss`,
  `tax_reserve_increase`, `acquisition_expense_capitalized` and `acquisition_expense_deducted`, which make up `ordinary_income`; `capital_gains`,
  `capital_losses_used`, `capital_losses_carried_back` and `operating_losses_used`; `taxable_income` and `current_tax`; and the year's statutory
  results and closing balances.

---

## US risk-based capital

`AlmResult.rbc`, and a company's `capital` by block, are an `RbcResult` (Steps R1–R7). Its `frame` has a row for each `scenario` and date (`year`,
`month`): the valuation date, then each December 31. Dollars after tax, for the block or for the company as a whole.

| Column | Meaning | Step |
|---|---|---|
| `asset_risk` | C-1, with `issuer_risk` (few names; negative with many) and `concentration_risk` (the ten largest again). | R5 |
| `insurance_risk` | C-2: `mortality_risk` and `longevity_risk` after their offset, and `health_risk`, which is long-term care and specified disease. | R3 |
| `interest_rate_risk` | C-3a: `annuity_interest_risk`, life insurance and callable assets. | R4 |
| `business_risk` | C-4a. | R4 |
| `rbc_after_covariance`, `operational_risk` | The risks combined, and 3% more less business risk. | R5 |
| `authorized_control_level` | Half of those two. | R5 |
| `total_adjusted_capital` | The surplus of the run, with `admitted_deferred_tax` and `nonadmitted_imr` at the limits of whoever is measured. | R6 |
| `rbc_ratio` | Capital over the authorized control level: 8 is 800%, or 400% of company action level. | R6 |
| `rbc_ratio_before_deferred_tax` | The same without the deferred tax asset, which the deferred tax limits look at. | R6, R7 |
| `capital_after_trend`, `action_level` | Capital less the trend test's fall in the margin; `none`, or the level of action it leads to. | R6 |
| `interest_share`, `interest_stress_ratio`, `cash_flow_testing_needed` | Whether the company's annuities need cash flow testing for C-3. | R6 |
| `required_capital`, `excess_capital` | The target ratio times the authorized control level, and capital above it. | R6 |

`exposures` has the same dates before any factor that depends on the size of the company, so that blocks can be added up (Step C3):

| Columns | Meaning |
|---|---|
| `amount_at_risk_flexible`, `amount_at_risk_not_flexible` | Life insurance: net amount at risk, by whether its price can be changed. |
| `longevity_reserve` | Payout annuities: reserve on lives. |
| `annuity_low_risk`, `annuity_medium_risk`, `annuity_high_risk`, `life_low_risk` | Reserves by interest rate risk. |
| `life_premium`, `health_premium`, `ltc_premium`, `ltc_claims`, `ltc_claim_reserve`, `disease_premium`, `disease_claim_reserve` | Last year's premiums and claims, and claim reserves. |
| `bond_charge`, `agency_charge`, `clo_charge`, `mortgage_charge`, `cash_charge` | Charges on the assets before tax; `tax_base` is the tax they save, at 100%. |
| `callable_excess` | Callable assets worth more than their call price. |
| `issuers` | Number of issuers; blank: not known. |
| `surplus_before_limits`, `imr_balance`, `deferred_tax_asset`, `deferred_tax_reversing_3_years`, `deferred_tax_reversing_1_year` | What the limits on deferred tax and a negative IMR are applied to. |

`by_issuer` has each issuer's exposure and charge (`issuer`, `ranked`, `charge`), and `largest` the ten largest.

---

## Bermuda best estimate

### Classification

`SbaPortfolio.classification`: every column of the inventory, and what the Bermuda Monetary Authority's rules make of each holding (Step S4,
[Methods](methods.md#bermuda-best-estimate)).

| Column | Meaning |
|---|---|
| `sba_type` | `cash`, `public_bond`, `private_placement`, `agency_mbs`, `agency_cmo`, `cmbs`, `abs`, `clo` or `commercial_mortgage`. |
| `sba_category` | `acceptable`, `acceptable_with_approval`, `limited_basis` or `not_acceptable`. |
| `sba_needs_approval`, `sba_eligible`, `sba_sellable` | Whether it needs the Authority's prior approval, may back the best estimate, and may be sold to meet a shortfall. |
| `sba_reason` | Why, in words. |
| `opening_market_value`, `share_used`, `market_value_used` | Market value at the valuation date, and how much of it backs the best estimate (less than all where the 10% limit cuts it back). |

`SbaPortfolio.checks` has a row for each limit (`check`: `limited_basis_share`, `limited_basis_average_size`, `excluded_market_value`) with its
`limit`, `value`, `passed` and `note`. `SbaBelResult.menu` has a row for each purchase template: `template`, `sba_type`, `sba_category`, `weight`, `kept`,
`sellable`, `reason` and `weight_used`.

### Best estimate by scenario

`SbaBelResult.by_scenario` (Steps S5 and S6):

| Column | Meaning |
|---|---|
| `scenario`, `biting` | The Authority's scenario, and whether it sets the best estimate. |
| `required_assets` | Market value today of the assets the scenario needs. |
| `scale`, `opening_market_value` | The multiple of the eligible portfolio that was solved for, and the portfolio's market value. |
| `negative` | The block's own cash flows never need assets; `required_assets` is then what they are worth, below zero. |
| `trials`, `lowest_cash` | How many asset projections the solve took, and the lowest cash balance at the solution (zero but for rounding). |
| `asset_sales`, `purchases` | Over the run, with `asset_sales_share_of_bel` and `purchases_share_of_bel`. |
| `ending_market_value` | Assets left at the end. |

---

## Bermuda solvency capital

A company's `capital` by block under Bermuda, and `project_bscr`, are a `BscrResult` (Steps B1–B8). Its `frame` has a row for each `scenario` and date
(`year`, `month`), in dollars:

| Column | Meaning | Step |
|---|---|---|
| `market_value`, `best_estimate`, `risk_margin` | The assets, the best estimate liability, and the margin for the capital to come. | B2, B7 |
| `current_tax_payable`, `deferred_tax` | Tax owed; deferred tax on the economic balance sheet (a liability when negative). | B8 |
| `capital` | Economic capital and surplus: what the assets leave over. | B8 |
| `fixed_income`, `concentration` | Charges on the assets, and on the ten largest names again. | B1, B6 |
| `loss_rates_up`, `loss_rates_down`, `sba_offset`, `interest` | What moving rates costs net of the best estimate (a gain when negative), the offset for the scenario based approach, and the charge. | B3 |
| `duration_mismatch`, `interest_old` | The old formula's mismatch in years and its charge. | B3 |
| `mortality`, `morbidity`, `longevity`, `other`, `lapse`, `expense` | The insurance charges. | B4, B5 |
| `market_risk`, `insurance_risk`, `basic_bscr` | Each after correlation, and the two together. | B6 |
| `old_market_risk`, `old_insurance_risk` | The same two under the old formula. | B6 |
| `operational_risk`, `new_formula`, `old_formula` | The operational charge, and each formula with it. | B6 |
| `new_formula_weight`, `lapse_weight` | How far each change is phased in that year. | B6 |
| `before_relief`, `tax_relief`, `bscr` | The two formulas weighted together, the tax the charge would save, and the requirement after it. | B6, B8 |
| `minimum_margin`, `enhanced_capital_requirement`, `target_capital` | The minimum margin of solvency, the larger of that and `bscr`, and 120% of it. | B8 |
| `bscr_ratio`, `excess_capital` | Capital over the enhanced capital requirement; capital above the target. | B8 |

What blocks are added up from (Step C3):

| Table and columns | Meaning |
|---|---|
| `exposures`: `named_charge`, `rate_exposed_value`, `base_requirement` | Charge on the ten largest names, assets that move with rates, and what the best estimate needs with rates as they are. |
| `asset_loss_up`, `liability_fall_up`, `asset_loss_down`, `liability_fall_down` | What each side loses when rates go up, and down. |
| `asset_dollar_duration`, `liability_dollar_duration` | For the old formula. |
| `temporary_difference`, `tax_rate` | What the deferred tax is worked out from. |
| `by_year`: `ahead`, `risk_free_discount` | Each year ahead of each date until the block has run off, and its discount factor: the risk margin needs them. |
| `lives`, `amount_at_risk_adjustable`, `amount_at_risk_not_adjustable`, `illness_at_risk_adjustable`, `illness_at_risk_not_adjustable` | Lives and amounts at risk, by whether the price can be changed. |
| `lapse_up`, `lapse_down`, `mass_lapse`, `mass_lapse_netted` | What each lapse stress costs. |
| `by_counterparty`: `counterparty`, `value`, `charge` | Each name's market value and charge. `largest` has the ten largest. |

---

## Distributable earnings

A company's `dividends` by block, and `project_distributable_earnings`, are a `DistributableResult` (Steps D1–D7). Its `frame` has a row for each
`scenario` and date (`year`, `month`): the valuation date, then each December 31. In dollars:

| Column | Meaning | Step |
|---|---|---|
| `surplus_before` | Statutory surplus before the dividend. | D3 |
| `distributable_earnings` | The dividend; negative: paid in by the owner. | D3 |
| `surplus_held` | What is left. The limits on what counts in it are the block's own, or the company's for the company and its blocks. | D3, D7 |
| `capital`, `required_capital` | After the dividend: US, surplus against the target; Bermuda, economic capital against its target. The first is more where the Bermuda floor, or a jump in what counts as surplus, takes more than the target. | D2 |
| `net_income`, `other_surplus_changes` | The year's net income; the change in what counts of deferred tax and a negative IMR. | D4 |
| `income_on_surplus`, `profit_on_business` | What the surplus held earned after tax, and the rest of the year's change in surplus. | D4 |
| `released_at_end` | At the last date, the surplus handed back. | D5 |
| `total_reserve` | The statutory reserve. | |
| `net_gain`, `ordinary_dividend_limit`, `over_ordinary_limit` | Net gain from operations; the most that may be paid without approval (blank where it depends on a year before the valuation date); what is over it. | D6 |

`values` has a row for each scenario and `discount_rate`, in dollars at the valuation date (Step D5):

| Column | Meaning |
|---|---|
| `opening_surplus`, `day_one`, `day_one_deferred_tax`, `surplus_held` | Surplus before any dividend; what is paid that day; what that does to the deferred tax that counts; what is left. |
| `pv_distributable_earnings`, `appraisal_value` | The present value of every later dividend and the surplus handed back at the end; the same with `day_one`. |
| `pv_profit_on_business`, `cost_of_capital`, `value_of_business` | The present value of the profit; what holding the surplus costs at this rate; the first less the second. |
| `return_on_capital` | The yearly return on `surplus_held` at the start. Blank when none is held. |

A company's `blocks` has each block inside it (Step D7), and `statutory` its US risk-based capital with the dividends paid.
`CompanyResult.before_dividends` holds the company without dividends.

---

## Company tables

`python -m amw.runner <company>` writes these to `output/companies/<name>-<valuation date>/` (Step C4), one number a row where the columns would
differ. The dashboard reads them. Each date has the calendar `year` it ends and the `month` of the run: 0 is the valuation date, and with a
valuation in the middle of a year two dates have the same `year`. Flows are since the date before: the year's, or those of several years in a run
that left year-ends out (`--bermuda-years`).

| File | Columns |
|---|---|
| `about.json` | `name`, `valuation_date`, `years`, `blocks`, `scenarios`, `regimes`, `dividends` (whether they were worked out) |
| `statements.parquet` | `regime`, `block` (a block, or `company`), `scenario`, `year`, `month`, `statement`, `place` (its place in it), `line`, `label`, `total`, `dollars` (false for a ratio), `value` |
| `checks.parquet` | `regime`, `name`, `check`, `largest_difference`, `share_of_assets`, `holds` (Step F4) |
| `diversification_company.parquet` | `measure`, `apart`, `together`, `benefit`, `benefit_share` (Step V1) |
| `diversification_by_block.parquet` | `block`, `alone`, `adds_last`, `average_share`, `benefit`, `benefit_share` (Step V1) |
| `diversification_pairs.parquet` | `block`, `other`, `apart`, `together`, `benefit`, `benefit_share` (Step V2) |
| `diversification_sources.parquet` | `source`, `benefit` (Step V3) |
| `diversification_sizes.parquet` | `block`, `size`, `alone`, `others`, `together`, `benefit`, `added_share` (Step V4) |
| `what_ifs.parquet` | `what_if`, `regime`, `block`, `scenario`, `year`, `month`, `figure`, `value` (Step W2). The `ratio` is to company action level in the US and the BSCR ratio in Bermuda. |
| `dividends.parquet` | The columns of [distributable earnings](#distributable-earnings), with `block`, `basis`, `capital_ratio` (US: over company action level) and the charges before they offset (`asset_charge`, `insurance_charge`, `interest_charge`, `other_charge`) |
| `policies.parquet` | `block`, `scenario` (`every scenario` when interest rates move nothing), `year`, `month`, a column for each feature of the policies (blank where a block does not have it), then the year's cash flows, the reserves and lives of [a projection](#projection-outputs), and `pv_premium`, `pv_benefits`, `pv_expenses`, `pv_net_cash_flow` (Step C5) |
| `assets.parquet` | `block`, `scenario`, `year`, `month`, `holding` (held at the start, bought since, cash), `asset_class`, `rating`, `sector`, then the year's cash flows and the balances of [the asset run](#asset-outputs) (Step C5) |

### Statement lines

The `line` of each statement and the label it is printed with, in order (Steps F1–F3). A line that is zero in every scenario and year is left out when
a statement is printed.

**US statutory** (`us`)

| Statement | Printed as | `line` | Where it comes from |
|---|---|---|---|
| balance sheet | Bonds; Agency mortgage-backed securities; Collateralized mortgage obligations; Commercial mortgage-backed securities; Asset-backed securities; Collateralized loan obligations; Commercial mortgage loans | `bond`, `mbs`, `cmo`, `cmbs`, `abs`, `clo`, `mortgage_loan` | `book_value` by asset class |
|  | Cash (borrowed when negative) | `cash` | The cash account before that month's liability cash flow (F1) |
|  | **Invested assets at book value** | `invested_assets` | The lines above; equal to `asset_book_value` |
|  | Deferred premiums | `deferred_premium_asset` | Life insurance (6d) |
|  | Deferred tax that counts | `deferred_tax_admitted` | `admitted_deferred_tax`, when it is an asset (T7) |
|  | Negative IMR that counts | `negative_imr_admitted` | A negative `imr_balance` less `nonadmitted_imr` (T9) |
|  | **Total assets** | `total_assets` | Invested assets and the three lines above |
|  | Policy reserves | `active_life_reserve` | 6b, 6c, 6d, 6e, 6i, P7 |
|  | Deficiency reserves | `deficiency_reserve` | 6h |
|  | Claim reserves and benefits due | `disabled_life_reserve` | 6a; other products, benefits due (6d, P7) |
|  | Interest maintenance reserve | `imr_liability` | `imr_balance`, when it is positive (A10) |
|  | Income tax owed | `current_tax_payable` | T6 |
|  | Deferred tax liability | `deferred_tax_liability` | `admitted_deferred_tax`, when it is a liability (T7) |
|  | **Total liabilities** | `total_liabilities` | The lines above |
|  | **Capital and surplus** | `surplus` | Total assets less total liabilities; equal to `total_adjusted_capital` |
| income statement | Premiums | `premium` | The year's `premium` (5, 5b) |
|  | Investment income | `investment_income` | The year's, from the assets (A2, A5, A7) |
|  | Less: investment expenses | `investment_expense` | The year's (A5, A7) |
|  | IMR released into income | `imr_amortization` | The year's (A10) |
|  | **Total revenue** | `revenue` | The lines above |
|  | Claims; Death benefits; Surrender benefits; Maturity benefits; Partial withdrawals; Annuity payments; Lump sums | `benefit`, `death_benefit`, `surrender_benefit`, `maturity_benefit`, `partial_withdrawal`, `annuity_payment`, `lump_sum` | The year's (3, 2b, 2c, P5, P6) |
|  | Increase in reserves, net of deferred premiums | `reserve_increase` | Change in `total_reserve` over the year, net of deferred premiums |
|  | Commissions and premium taxes; Maintenance expenses; Claim expenses | `commission`, `maint_expense`, `claim_expense` | The year's (5, P9) |
|  | **Total benefits and expenses** | `benefits_and_expenses` | Benefits, the increase in reserves and expenses |
|  | **Gain from operations before tax** | `gain_before_tax` | Total revenue less total benefits and expenses |
|  | Less: federal income tax | `income_tax` | `current_tax` less `tax_on_imr`, which stays with the IMR (T5, T8) |
|  | **Net gain from operations** | `net_gain` | The two lines above |
|  | Less: losses on defaults | `default_loss` | The year's (A5) |
|  | Less: losses on sales not held in the IMR | `sale_losses` | `realized_loss_in_income` with its sign turned (T9) |
|  | **Net income** | `net_income` | Net gain less the two lines above; equal to the year's `net_income` |
| surplus account | **Surplus at the start of the year** | `surplus_start` | The last balance sheet's |
|  | Net income | `net_income` | The income statement's |
|  | Change in deferred tax that counts | `change_in_deferred_tax` | In `admitted_deferred_tax` (T7) |
|  | Less: increase in negative IMR that does not count | `change_in_nonadmitted_imr` | In `nonadmitted_imr` (T9) |
|  | Less: dividends to the owner | `dividend` | The year's `dividend_paid` (D3) |
|  | **Surplus at the end of the year** | `surplus` | The balance sheet's (checked, F4) |
| capital | Asset risk (C-1) | `asset_risk` | R5 |
|  | Interest rate risk (C-3a) | `interest_rate_risk` | R4 |
|  | Insurance risk (C-2) | `insurance_risk` | R3 |
|  | Business risk (C-4a) | `business_risk` | R4 |
|  | Less: offset between risks | `covariance` | The four risks added up less the line below |
|  | **Risk-based capital after covariance** | `rbc_after_covariance` | R5 |
|  | Operational risk | `operational_risk` | R5 |
|  | **Authorized control level (half the total)** | `authorized_control_level` | R5 |
|  | **Total adjusted capital** | `surplus` | R6 |
|  | **RBC ratio (authorized control level)** | `rbc_ratio` | R6 |
|  | **RBC ratio (company action level)** | `company_action_ratio` | Half of the line above |
|  | Capital at the target ratio | `required_capital` | R6 |
|  | **Capital above the target** | `excess_capital` | R6 |

**Bermuda economic balance sheet** (`bermuda`)

| Statement | Printed as | `line` | Where it comes from |
|---|---|---|---|
| balance sheet | Bonds; Agency mortgage-backed securities; Collateralized mortgage obligations; Commercial mortgage-backed securities; Asset-backed securities; Collateralized loan obligations; Commercial mortgage loans | `bond`, `mbs`, `cmo`, `cmbs`, `abs`, `clo`, `mortgage_loan` | `market_value` by asset class |
|  | Cash (borrowed when negative) | `cash` | The cash account before that month's liability cash flow (F1) |
|  | **Total assets at market value** | `total_assets` | The lines above; equal to `market_value` |
|  | Best estimate liability | `best_estimate` | S6, B2 |
|  | Risk margin | `risk_margin` | B7 |
|  | **Technical provisions** | `technical_provisions` | The two lines above |
|  | Income tax owed | `current_tax_payable` | T6 |
|  | Deferred tax liability (an asset when negative) | `deferred_tax_liability` | `deferred_tax` with its sign turned (B8) |
|  | **Total liabilities** | `total_liabilities` | Technical provisions and tax |
|  | **Economic capital and surplus** | `capital` | Total assets less total liabilities (B8) |
| income statement | Premiums | `premium` | The year's `premium` (5, 5b) |
|  | Investment income | `investment_income` | The year's, from the assets (A2, A5, A7) |
|  | Less: investment expenses | `investment_expense` | The year's (A5, A7) |
|  | Gains and losses on sales | `realized_gain_loss` | The year's (A9) |
|  | Change in market over book value | `unrealized_gains` | Change over the year in market value less book value |
|  | Less: losses on defaults | `default_loss` | The year's (A5) |
|  | **Total revenue** | `revenue` | The lines above |
|  | Claims; Death benefits; Surrender benefits; Maturity benefits; Partial withdrawals; Annuity payments; Lump sums | `benefit`, `death_benefit`, `surrender_benefit`, `maturity_benefit`, `partial_withdrawal`, `annuity_payment`, `lump_sum` | The year's (3, 2b, 2c, P5, P6) |
|  | Commissions and premium taxes; Maintenance expenses; Claim expenses | `commission`, `maint_expense`, `claim_expense` | The year's (5, P9) |
|  | Increase in the best estimate | `best_estimate_increase` | Change over the year in `best_estimate` |
|  | Increase in the risk margin | `risk_margin_increase` | Change over the year in `risk_margin` |
|  | **Total benefits and expenses** | `benefits_and_expenses` | Benefits, expenses and the two increases |
|  | **Income before tax** | `gain_before_tax` | Total revenue less total benefits and expenses |
|  | Less: current tax | `current_tax` | The year's `current_tax` (T5) |
|  | Less: increase in deferred tax | `deferred_tax_increase` | Change over the year in the deferred tax liability (B8) |
|  | **Net income on the economic balance sheet** | `net_income` | Income before tax less the two lines above |
| surplus account | **Capital at the start of the year** | `capital_start` | The last balance sheet's |
|  | Net income on the economic balance sheet | `net_income` | The income statement's |
|  | Less: dividends to the owner | `dividend` | The year's `dividend_paid` (D3) |
|  | **Capital at the end of the year** | `capital` | The balance sheet's (checked, F4) |
| capital | Fixed income risk | `fixed_income` | B1 |
|  | Concentration risk | `concentration` | B6 |
|  | Interest rate risk | `interest` | B3, B6 |
|  | Less: offset between market risks | `market_offset` | The three risks added up less the line below |
|  | **Market risk** | `market_risk` | B6 |
|  | Mortality risk | `mortality` | B4 |
|  | Morbidity risk | `morbidity` | B4 |
|  | Longevity risk | `longevity` | B4 |
|  | Lapse risk, as phased in | `lapse_charged` | `lapse` × `lapse_weight` (B5) |
|  | Expense risk, as phased in | `expense_charged` | `expense` × `lapse_weight` (B5) |
|  | Other insurance risk, as phased out | `other_charged` | `other` × (1 − `lapse_weight`) (B4) |
|  | Less: offset between insurance risks | `insurance_offset` | The insurance risks added up less the line below |
|  | **Insurance risk** | `insurance_risk` | B6 |
|  | Less: offset between market and insurance risk | `basic_offset` | Market and insurance risk added up less the line below |
|  | **Basic BSCR** | `basic_bscr` | B6 |
|  | Operational risk | `operational_risk` | B6 |
|  | Difference while the new formula is phased in | `phase_in` | `before_relief` less basic BSCR and operational risk |
|  | Less: tax relief | `tax_relief` | B8 |
|  | **BSCR** | `bscr` | B8 |
|  | Minimum margin of solvency | `minimum_margin` | B8 |
|  | **Enhanced capital requirement** | `enhanced_capital_requirement` | B8 |
|  | **Economic capital and surplus** | `capital` | The balance sheet's |
|  | **BSCR ratio** | `bscr_ratio` | B8 |
|  | Target capital level (120%) | `target_capital` | B8 |
|  | **Capital above the target** | `excess_capital` | B8 |
