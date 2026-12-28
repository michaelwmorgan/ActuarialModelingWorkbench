# Companies

A company is a folder: its assumption sets, and a folder for each valuation date with a `company.json`, the policies and the assets.
`sample` is the layout to copy:

```text
sample/
  assumptions/                 the company's assumption sets, a folder each, named by what it is for and the year it was set
    annuities_2025/            used at both dates: nothing has changed
    long_term_care_2025/       used at both dates
    pensions_2025/
    pensions_2026/             the year's IRS rates
    whole_life_2025/
    whole_life_2026/           lower lapses
  2025-12-31/                  a folder a valuation date
    company.json               the blocks, scenarios, opening balances and choices at that date
    policies/                  annuities.csv, long_term_care.csv, pensions.csv, whole_life.csv
    assets/                    the same four
  2026-12-31/                  the same
```

- **A date's folder is named `year-month-day`** and takes only policies whose `valuation_date` is that day.
- **Files are named by block**, the same at every date, so that two dates can be set side by side.
- **An assumption set is never changed once a valuation has used it.** New assumptions are a new set, and `company.json` says which each date
  is on. A set has only the tables that are the company's own, and names the shipped ones it takes
  ([how](../../docs/guide.md#your-own-assumptions)).

[Each new valuation](../../docs/guide.md#each-new-valuation) goes through what to replace at the next date.

Run a company with

```
python -m amw.runner sample --review                         # what its files say, without a run
python -m amw.runner sample                                  # both regimes, at the latest valuation date
python -m amw.runner sample/2025-12-31                       # at another
python -m amw.runner sample --regimes us --what-ifs          # US only, with what-ifs
python -m amw.runner sample --regimes us --years 30 --dividends
```

and look at it with `python dashboard/app.py` (pages Company and Dividends). `sample` is synthetic: four in-force blocks valued at December
31, 2025 and 2026. To model a real company, copy the folder to `inputs/companies/private/<name>`, which is never committed, and replace the
files. `python -m amw.runner` takes the path of any folder, of a company or of one date.

Before anything is run, a mistake that can be recognized stops the command with one sentence that says where it is and what it must be:

- a setting that does not exist, is not of its kind (`"400%"` for a number) or is outside what it can be. **Rates and shares are fractions
  everywhere**: `0.08` is 8%, and `8` is refused;
- a cell of a policy or asset file that cannot be right ([what a cell can be](../../docs/data-dictionary.md#model-point-inputs));
- a file, assumption set, scenario or rating that is not there, blocks valued on different dates or on another than their folder's, or a year
  whose capital factors are not held.

A column of a policy or asset file that nothing reads gives a warning, and `--review` lists those and the ones that were not given.

## `company.json`

| Setting | What it is | Without it |
|---|---|---|
| `name`, `notes` | The title of the results, the same at every date; anything worth remembering | The company's folder's name |
| `years` | How many years are projected | 10 |
| `blocks` | The blocks of business by name | Needed |
| `scenarios` | The economic scenarios, the base first | Needed |
| `income_tax` | Federal income tax ([its choices](#the-choices-of-each-group)); `false`: before tax | 21% |
| `imr_limits` | Limits on a negative interest maintenance reserve (IMR); `false`: none | NAIC INT 23-01, then SSAP 7 from 2028 |
| `rbc` | US risk-based capital | The NAIC's factors for the year |
| `bscr` | Bermuda's capital requirement | The Authority's factors for the year |
| `dividends` | What is held back, and what the dividends are worth | 8%, 10% and 12% |
| `investment_expenses`, `prepayment`, `sba_rules` | What managing assets costs, how borrowers prepay and issuers call, and what may back the Bermuda best estimate | The defaults of the asset engine |
| `what_ifs` | The changes to try with `--what-ifs` | Nine standard ones |

### A block

```json
"annuities": {"product": "myga", "model_points": "policies/annuities.csv", "assets": "assets/annuities.csv",
              "assumption_set": "../assumptions/annuities_2025", "cover": 1.05}
```

| Setting | What it is | Without it |
|---|---|---|
| `product` | `ltc`, `ci`, `whole_life`, `myga` or `prt` | Needed |
| `model_points` | The policies: a `.csv`, `.parquet` or `.xlsx` file, or a folder with a `manifest.json` that names one: `{"model_points_file": "in_force.parquet"}`; relative to the `company.json` | Needed |
| `assets` | The opening assets, one row a holding ([columns](../../docs/data-dictionary.md#asset-inputs)): a file of the same kinds. Holdings open at their `book_value` and `market_value` where the file has them | Needed |
| `assumption_set` | One of the company's sets, relative to the `company.json`: `../assumptions/annuities_2025`. Or one that ships, by name: `illustrative` (long-term care, critical illness), `life`, `annuity`, `group_annuity` | `illustrative` |
| `cover` | The assets are scaled to this multiple of the statutory reserve, for a block whose real assets are not known | The assets as the file has them |
| `multipliers` | Multiples of best estimate assumptions: `{"mortality": 1.05, "lapse": 0.9}`. The names are those of [what-ifs](#what-ifs) | None |
| `policy_expense` | What it costs to look after a policy: `per_policy`, `inflation`, `share_of_premium`, `share_of_claims` … (`amw.core.PolicyExpense`) | The assumption set's |
| `prior_year_premium`, `prior_year_claims` | The Annual Statement's figures for last year, which business risk and long-term care are charged on | The projection's estimates |
| `opening_imr`, `opening_imr_months` | The interest maintenance reserve at the valuation date, net of tax as the Annual Statement has it (negative: an asset), and the months it is released over in equal parts | None; 60 |
| `opening_acquisition_expense` | What the block's tax returns capitalized as acquisition expense in each past year: `{"2024": 1200000, "2025": 900000}` | An estimate from the premiums its policies have paid |
| `notes` | Anything worth remembering | |

Each block takes its own mortality, lapse and claim tables from its assumption set.

### Scenarios

Today's Treasury curve with every rate moved evenly over the first `over_months` (at least 1), and a stored scenario's credit spreads and
default rates:

```json
"scenarios": {"treasury_month": "2026-11", "credit_set": "illustrative", "credit_scenario": "base",
              "shifts": {"level": 0.0, "up 3%": 0.03, "down 2%": -0.02}, "over_months": 24, "floor": 0.0025}
```

or a stored set as it is: `{"set": "illustrative", "names": ["base", "rates_up"]}`. The Bermuda best estimate is solved on the first
scenario's curve today.

### What-ifs

```json
"what_ifs": [
  {"name": "pensioners live longer", "assumptions": {"mortality": 0.9}, "blocks": ["pensions"]},
  {"name": "twice the whole life", "size": 2.0, "blocks": ["whole life"]},
  {"name": "rates fall 1% and defaults double", "market": {"rate_shift": -0.01, "default_multiplier": 2.0}},
  {"name": "350% target", "rbc": {"target_ratio": 7.0}}
]
```

`assumptions` are multiples of `mortality`, `lapse`, `incidence`, `claim_recovery`, `claim_mortality`, `continuance`, `recovery`, `reclaim`
or `partial_withdrawal`. `mortality_improvement` (faster by this much a year), `expenses` (a multiple), `expense_inflation` (added), `size`
and `cover` also apply to the `blocks` named, or to all of them. `market` moves every economic scenario at once: `rate_shift`,
`spread_shift`, `default_multiplier` or `term_shift`. Any of the company's own settings above can be given beside them.

### The choices of each group

A group is given in braces, with only what differs from its last column: `"rbc": {"issuers": 250, "target_ratio": 7.0}`.
The `Input map` sheet of each [workbook](../../docs/guide.md#excel-workbooks) goes by the names in the first column.

| Setting | What it is | Without it |
|---|---|---|
| `income_tax.rate` | The corporate income tax rate | 0.21 |
| `income_tax.stand_alone` | `true`: each block files a return on its own, and its operating losses are carried forward. `false`: a loss lowers the company's other tax at once | `false` |
| `income_tax.capital_losses_at_once` | `true` when the company always has other gains to use capital losses against | `false` |
| `income_tax.capital_default_classes` | The asset classes whose losses on default are capital losses | `["bond", "clo"]` |
| `income_tax.exempt_interest_excluded` | The share of interest on a tax-exempt bond left out of income | 0.7 |
| `imr_limits.admitted_share` | The most of surplus that a negative IMR can count for | 0.1 |
| `imr_limits.min_rbc_ratio` | The ratio to the authorized control level above which it counts | 3.0 |
| `imr_limits.liquidity_losses_to_income_from` | The date from which losses on sales go straight to income; `null`: never | `"2028-01-01"` |
| `rbc.year` | The year-end whose factors apply throughout | The valuation's |
| `rbc.issuers` | How many issuers the bonds come from | Counted from the asset files' `issuer`; without that column, the NAIC's factor for an unknown number |
| `rbc.pricing_flexibility` | `true` when life insurance premiums or charges can be changed enough within five years, which lowers the mortality factors | `false` |
| `rbc.asset_adequacy_opinion` | `true` when the actuarial opinion on asset adequacy is unqualified, which takes a third off the interest rate risk factors | `true` |
| `rbc.company_amount_at_risk`, `rbc.company_longevity_reserve` | The whole company's net amount at risk and payout annuity reserves, when it has more than these blocks | These blocks' own |
| `rbc.target_ratio` | The capital to hold, as a multiple of the authorized control level: 8 is 400% of company action level | 8.0 |
| `rbc.tax_rate` | The tax rate that comes off the charges, whether or not the run pays tax | 0.21 |
| `bscr.year` | The year-end whose factors apply throughout; the phase-in goes by each date's own year | The valuation's |
| `bscr.fully_phased_in` | `true`: the new formula alone, at every date | `false` |
| `bscr.issuers` | How many issuers the bonds and loans come from, all of one size | Each `issuer` in the asset files, and each holding without one |
| `bscr.cash_rating` | The credit rating of the bank that holds the cash | `"A"` |
| `bscr.operational_risk` | Operational risk as a share of the rest, from the company's own assessment: 0.01 to 0.20 | 0.05 |
| `bscr.alm_credit` | What good asset and liability management takes off the old interest rate charge: up to 0.5 | 0 |
| `bscr.adjustable_premiums` | `true` when premiums or charges can be changed enough to matter, which halves the mortality and critical illness factors | `false` |
| `bscr.premium_guarantee_years` | Long-term care: how many years premiums are guaranteed for | 1 |
| `bscr.retail` | `false` for business sold to institutions, which has higher mass lapse floors | `true` |
| `bscr.tax_rate` | The rate for deferred tax and for what the charge saves in tax | `income_tax.rate` |
| `bscr.deferred_tax_asset_supported` | `true` when future profits support a net deferred tax asset, which then counts as capital | `false` |
| `bscr.minimum_margin` | The minimum margin of solvency ($) | The Authority's floor for a company of this size |
| `dividends.bermuda_target` | Bermuda: the capital to hold, as a multiple of the enhanced capital requirement | The Authority's target, 1.2 |
| `dividends.statutory_floor` | Bermuda: the statutory surplus that no dividend may go below ($); `null`: none | 0 |
| `dividends.owner_adds_capital` | `true`: in a year short of capital the owner puts in the difference. `false`: nothing is paid until capital is back at the target | `true` |
| `dividends.discount_rates` | The rates the dividends are valued at | `[0.08, 0.10, 0.12]` |
| `dividends.tolerance` | How close to the target capital must come at every date, as a share of the opening reserve | 0.00001 |
| `dividends.max_passes` | The most times the run is repeated to get there | 15 |
| `investment_expenses.rates` | The cost a year of managing each asset class, as a share of book value: `bond`, `mbs`, `cmo`, `cmbs`, `abs`, `clo`, `mortgage_loan`, `cash` | 0.05% to 0.30% by class |
| `prepayment.call_threshold` | The saving at which an issuer calls a bond, as a share of the call price | 0.01 |
| `prepayment.mortgage_rate_tenor_months`, `prepayment.mortgage_rate_spread` | The rate that borrowers can refinance at: the risk-free rate of this term, and what is added to it | 120, 0.0175 |
| `prepayment.turnover_cpr`, `prepayment.seasoning_months` | Residential loans repaid each year because the home is sold, and the months a new pool takes to get there | 0.06, 30 |
| `prepayment.refi_max_cpr`, `prepayment.refi_midpoint`, `prepayment.refi_width` | Residential refinancing: the most a year, the saving at which it is half of that, and how quickly it rises | 0.45, 0.0075, 0.0025 |
| `prepayment.burnout_rate` | How much refinancing slows for each year that borrowers could have saved 1% | 0.3 |
| `prepayment.lock_in_slope`, `prepayment.lock_in_floor` | How much fewer homes are sold for each 1% that loans are below today's rate, and the least that is left | 0.2, 0.4 |
| `prepayment.loan_turnover_cpr` | Commercial loans repaid each year because the property is sold | 0.02 |
| `prepayment.loan_refi_max_cpr`, `prepayment.loan_refi_midpoint`, `prepayment.loan_refi_width` | Commercial refinancing, as for residential loans | 0.3, 0.01, 0.003 |
| `prepayment.structured_cpr` | What other structured assets repay early each year, by class, when a holding has no `prepay_cpr` | `{"cmbs": 0.0, "abs": 0.18, "clo": 0.2}` |
| `sba_rules.investment_grade`, `sba_rules.limited_basis_ratings` | The ratings that back the Bermuda best estimate in full, and those that do on a limited basis | AAA to BBB, agency, CM1 and CM2; BB, B and CM3 to CM5 |
| `sba_rules.approval_types`, `sba_rules.approved_types` | The types of asset that need the Authority's approval, and those it has approved | [Listed in the methods](../../docs/methods.md#bermuda-best-estimate); all of them |
| `sba_rules.limited_basis_approved` | `false` without approval to use assets on a limited basis at all | `true` |
| `sba_rules.sellable_types` | The types that may be sold to meet a shortfall | `["public_bond"]` |
| `sba_rules.limited_basis_limit`, `sba_rules.limited_basis_max_average_size` | The most that limited basis assets can make up, and what the average one can, as shares of the assets | 0.10, 0.005 |
| `sba_rules.reinvest_in_limited_basis`, `sba_rules.reinvest_only_held_types` | Whether cash is reinvested in limited basis assets, and only in types already held | `false`, `true` |
