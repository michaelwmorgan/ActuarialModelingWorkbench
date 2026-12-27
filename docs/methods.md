# Methods

What is modelled, the conventions, and what is left out. The formulas are in the [formula map](formula-map.md), step by step.

- [Conventions](#conventions) · [Assumptions](#assumptions)
- Liabilities: [Long-term care](#long-term-care-and-critical-illness) · [Whole life](#whole-life) · [Deferred annuities](#deferred-annuities) ·
  [Pensions](#pensions)
- [Assets](#assets) · [Assets and liabilities together](#assets-and-liabilities-together) · [Federal income tax](#federal-income-tax)
- [US risk-based capital](#us-risk-based-capital) · [Bermuda best estimate](#bermuda-best-estimate) · [Bermuda capital](#bermuda-capital)
- [Dividends and value](#dividends-and-value) · [The company](#the-company) · [What it leaves out](#what-it-leaves-out)

## Conventions

- **Months.** Month 0 is the month after the valuation date. A month's cash flows fall at its start, and its reserves are taken just before them.
  The day of the month counts once, in the whole months from issue to the valuation date.
- **Two bases in one run.** Cash flows are on the best estimate. Statutory reserves are held for the lives that are left and stay locked in: a
  change of best estimate moves cash flows and lives, not the reserve on each of them.
- **Everything is on unless left out:** expenses, federal income tax, defaults, investment expenses and capital.
- **Interest rates.** Scenarios start from a month's Treasury curve and move from there. Products whose owners react to rates are projected once a
  scenario.

## Assumptions

| Set | For | Published | Illustrative |
|---|---|---|---|
| `illustrative` | Long-term care, critical illness | | Everything |
| `life` | Whole life | Mortality, valuation rates, expenses | Lapses |
| `annuity` | Deferred annuities | Mortality, valuation rates; lapses, withdrawals and expenses that VM-22 prescribes | |
| `group_annuity` | Pensions | Mortality, valuation rates, expenses | Interest rate for early retirement factors |

A yearly rate is its base table times its factor tables, at most 1 after each, and becomes monthly as `1 − (1 − q)^(1/12)`. An age past the end
of a table takes its last row; any other combination that is missing stops the run.

## Long-term care and critical illness

Active lives pay premium and leave by death, lapse or claim. Claims are followed by the month they began, because the chance that a claim ends
depends on how long it has lasted. A claim pays between the end of its elimination period and the end of its benefit period; premium is waived
meanwhile. Those who recover pay premium again and may claim again, with the benefit period reduced by the average already used. Critical
illness pays a lump sum and ends the policy.

**Reserves.** One-year full preliminary term on active lives, from a table of claim costs, and the present value of what is still to be paid on
open claims. The net premium is fixed at issue.

## Whole life

| Issued | Mortality | Reserve |
|---|---|---|
| Through 2019 | 2001 CSO | CRVM, with a deficiency reserve where the gross premium is below the net |
| From 2020 | 2017 CSO | VM-20's net premium reserve; CRVM for a company with the Life PBR Exemption |

Valuation interest is the published maximum for the year of issue. Reserves between anniversaries are mean reserves, with the deferred premium
asset beside them. Cash values are the Model #808 minimum.

## Deferred annuities

A single premium credited a rate guaranteed for 3 to 10 years. Renewal rates, surrenders and the market value adjustment follow the scenario's
curves. Surrenders and withdrawals follow VM-22's standard projection, with required minimum distributions for tax-qualified contracts.

**Reserve.** CARVM: the greatest present value over every anniversary the owner could leave on, with and without the free withdrawals before it.
Contracts issued from 2029 fall under VM-22 and are refused.

## Pensions

A row is a certificate: who is paid, how much, since when and in what form (for life, with a certain period, or joint and survivor). Best estimate
mortality is Pri-2012 with Scale MP-2021. Members not yet retired take the PBGC's expected retirement ages.

**Reserve.** The present value of the guaranteed pensions on the 1994 GAR at the NAIC's VM-V rate for the date of purchase. No published rule says
when a member not yet retired is taken to retire: the default is the month with the greatest value (`deferred_retirement_age`).

## Assets

| Class | Cash flows |
|---|---|
| Bonds | Coupons; bullet, sinking fund or level principal; called when the issuer can refinance below the coupon |
| Agency pools and CMO tranches | Prepayments that follow mortgage rates; a tranche takes its slice of the collateral's principal |
| CMBS, ABS, CLOs | A slice of the collateral at a constant prepayment rate; losses reach it through its subordination |
| Commercial mortgages | Level payments with a balloon; lockout, yield maintenance, then rate-driven prepayment |

- **Values.** Book value is amortized cost. Market value discounts each holding on the scenario's curve plus its rating's spread, or the spread
  solved from the market value in the asset file.
- **Defaults** remove a share of every position each month by rating, and return the recovery rate.
- **Cash.** A surplus buys the reinvestment mix at par, at that month's rates. A shortfall sells holdings at market value; when nothing is left to
  sell, cash is borrowed.
- **Interest maintenance reserve.** Gains and losses on sales go to the IMR and are released over the life of what was sold.

## Assets and liabilities together

The block's premiums less benefits and expenses are paid into its assets each month. Surplus is assets at book value less reserves, IMR and tax
owed, plus the deferred tax that counts, and rolls forward with net income in every scenario.

## Federal income tax

- **Reserves.** The tax reserve is the greater of the surrender value and 92.81% of the statutory reserve, and never more than the statutory one
  (Section 807).
- **Acquisition expense.** A share of premium is added to income and deducted over 15 years (Section 848).
- **Losses.** Operating losses lower the company's other tax at once, or carry forward (`income_tax.stand_alone`). Capital losses offset capital
  gains only.
- **What counts in surplus.** Deferred tax within SSAP 101's limits, and a negative IMR up to 10% of surplus (INT 23-01).

## US risk-based capital

The NAIC's life formula at the valuation date and each December 31, on the factors for year-ends 2023 to 2026:

```
RBC = C-4a + √((C-1 + C-3a)² + C-2²)          authorized control level = (RBC + operational risk) / 2
```

The target is 400% of company action level, which is 8 times the authorized control level. A run applies one year-end's factors throughout.
[Sources](../inputs/tables/naic/README.md).

## Bermuda best estimate

On the scenario-based approach the best estimate is the market value of the assets that pay the block's cash flows when due, without borrowing,
under the most demanding of nine interest rate scenarios.

1. **Which assets count.** Investment-grade public bonds and cash do. Private placements, structured securities and commercial mortgages need the
   Authority's approval, assumed held unless `sba_rules.approved_types` says otherwise. BB, B and CM3 to CM5 count up to 10% of the portfolio.
   CCC and below, and unrated assets, do not count. Only investment-grade public bonds are sold to meet a shortfall.
2. **What each scenario needs.** The smallest multiple of that portfolio whose cash account never goes below zero.
3. **The best estimate** is the largest of the nine.

Taking CM1 and CM2 as investment grade is this model's choice. Left out: the Authority's default and downgrade cost floors, transaction costs,
spread caps, and the lapse cost.

## Bermuda capital

The BSCR at the valuation date and each December 31: fixed income, concentration, interest rate, mortality, longevity, morbidity, lapse, expense
and operational risk, combined with the Authority's correlations. The 2019 formula is phased in to 2028, and the lapse and expense charges to
2033; `bscr.fully_phased_in` shows the end point. Capital is assets at market value less the best estimate, risk margin and tax.

The best estimate is solved in full at the valuation date. At later dates the cash flows are discounted at today's spread over the risk-free
curve, which is an estimate. [Sources](../inputs/tables/bma/README.md).

## Dividends and value

Each December 31 a block or the company pays out what it holds above its target, or its owner puts in what is missing. The dividend leaves the
assets, so the run is repeated until capital after each one is at the target. What the dividends are worth at a chosen return is the appraisal
value. The legal limit on ordinary dividends is reported, not applied.

## The company

A company is charged on the sum of what its blocks are charged on, so risks that offset are counted once. **Diversification** compares what blocks
need alone and together: by block, by pair, by source of risk and by size. A block's share of the company's requirement is its average addition
over every order in which the blocks could be put together.

## What it leaves out

- **Business:** new business, reinsurance, separate accounts, debt, holding companies, and currencies other than the US dollar.
- **Reserves:** VM-20's deterministic and stochastic reserves, VM-22, and US GAAP.
- **Assets:** floating coupons (CLO tranches have a fixed one), equities, real estate, derivatives and full deal structures. The asset valuation
  reserve is part of surplus.
- **Capital and tax:** C-3 cash flow testing; Bermuda's equity, currency and credit risk modules and tiers of capital; the corporate alternative
  minimum tax and state income taxes.
- **Products:** premium rate increases and partial benefits on long-term care; policy loans, policyholder dividends and riders on whole life;
  annuitization and bonus rates on annuities; cash refunds and disabled lives on pensions.
