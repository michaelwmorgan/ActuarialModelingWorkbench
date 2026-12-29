# Glossary

The symbols, abbreviations and terms of the code and the guides. The [formula map](formula-map.md) has the formulas they are used in, and
the [data dictionary](data-dictionary.md) every column.

- [Symbols: long-term care, life insurance and annuities](#symbols-long-term-care-life-insurance-and-annuities) ·
  [pensions](#pension-symbols) · [assets](#asset-symbols)
- [Abbreviations](#abbreviations)
- Terms: [projections and assumptions](#projections-and-assumptions) · [claims](#claims) · [reserves](#reserves) · [life insurance and
  annuities](#life-insurance-and-annuities) · [pensions](#pensions) · [assets](#assets) · [mortgages and structured
  securities](#mortgages-and-structured-securities) · [assets and liabilities together](#assets-and-liabilities-together) · [tax](#tax) ·
  [US capital](#us-capital) · [Bermuda](#bermuda) · [dividends and value](#dividends-and-value) · [a company](#a-company)

---

## Symbols: long-term care, life insurance and annuities

Rates are monthly unless said otherwise. Arrays are (policies x months).

| Symbol | In the code | Meaning |
|--------|------|---------|
| `q` | `mortality` | Rate of death of an active life. |
| `w` | `lapse` | Rate of lapse or surrender. |
| `i` | `incidence` | Rate of becoming disabled: new claims per active life. Not interest. |
| `A[t]` | `active` | Active lives at the start of month `t`. |
| `inc[s]` | `new_claims` | Claims that begin in month `s`: `A[s] × i[s]`. |
| `cont[d]` | `continuance` | Share of claims still open `d` months after they began. |
| `d`, `s`, `t` | `claim_duration`, –, `month` | Months a claim has lasted, the month it began, and the projection month: `t = s + d`. |
| `v(t)` | `discount_factor` | Value at the valuation date of 1 paid at the start of month `t`. |
| `K` | `term_months` | Months of preliminary term. |
| `AV`, `CSV` | `account_value`, `cash_value` | Account value and cash surrender value of a policy at the start of a month. |
| `SC`, `NF` | `surrender_charge`, `nonforfeiture` | Surrender charge rate; minimum nonforfeiture amount (Model #805). |
| `c` | `credited_rate` | Credited rate, a year. |
| `tV`, `π` | `terminal`, `net_premium` | Terminal reserve at anniversary `t`; net premium of policy year `t + 1`. |
| `α`, `β` | – | Net premium of the first year, and of the years after it. |
| `i/δ` | `immediate_claims_factor` | Factor on a death benefit paid when the death happens instead of at the end of the year; `δ = ln(1 + i)`, `i` here the interest rate. |
| `P'`, `E` | `adjusted_premium`, `expense_allowance` | Model #808: the adjusted premium and the first-year expense allowance. |
| `G` | `gross_premium` | Gross premium a year per 1 of face amount. |
| `M` | `premium_mode` | Premium payments a year: 1, 2, 4 or 12. |

## Pension symbols

| Symbol | In the code | Meaning |
|--------|------|---------|
| `D2`, `D1` | `waiting_both`, `waiting_single` | Certificates not yet in payment, with a living spouse and without. |
| `R2`, `R1`, `S`, `C` | `both`, `member`, `survivor`, `certain` | Certificates in payment: member and joint annuitant alive, member alone, survivor, and the rest of a certain period. |
| `qx`, `qy`, `qz` | `_LifeRates` | Death rates of the member, of the joint annuitant while the member lives, and of the survivor. |
| `a2`, `a1`, `as`, `ac` | `_PaymentValues` | Value of 1 a month to a certificate in state `R2`, `R1`, `S` or `C`. |

## Asset symbols

| Symbol | In the code | Meaning |
|--------|------|---------|
| `cf[t]` | `coupons + principal + prepayment + premium` | Cash paid in month `t` per dollar held at the start, before defaults. |
| `y` | `y_m` | Book yield, monthly: the rate at which the cash flows are worth the book value. |
| `B[t]` | `book` | Book value (amortized cost) at the end of month `t`. |
| `MV[t]` | `mv` | Market value at the end of month `t`. |
| `q_m` | `monthly_default_rate` | Monthly default rate of a rating. |
| `surv[t]` | `surv` | Share not in default by the end of month `t`. |
| `held`, `sale_factor` | the same | Share of an opening holding, and of a template's purchases, not yet sold. |
| `SB[s]`, `C[s]` | [`pools.py`](../src/amw/assets/pools.py) | A pool's scheduled balance and collateral balance per dollar. |
| `DF[k]` | – | Discount factor for `k` months at the month's curve plus spread. |
| `i_m` | – | Monthly rate on the cash account: the short rate, plus the borrowing spread when cash is negative. |

---

## Abbreviations

| | |
|------|---------|
| **A/E** | Actual to expected: events observed over events expected. |
| **ACL, CAL** | Authorized control level and company action level (US capital). CAL is twice ACL. |
| **ALM** | Asset and liability management. An ALM run projects a block and its assets together. |
| **ALR** | Active-life reserve: held for claims not yet begun. |
| **AVR** | Asset valuation reserve: the US statutory reserve for credit losses. |
| **BEL** | Best estimate liability (Bermuda). |
| **BMA** | Bermuda Monetary Authority. |
| **BP, EP** | Benefit period and elimination period of a claim, in months. |
| **BSCR, ECR, MSM** | Bermuda Solvency Capital Requirement, enhanced capital requirement, minimum margin of solvency. |
| **CARVM** | Commissioners Annuity Reserve Valuation Method (Model #820 Section 5a, Actuarial Guideline 33). |
| **CI** | Critical illness. |
| **CMBS, ABS, CLO, CMO** | Securities backed by commercial mortgages, consumer loans, leveraged loans, and residential mortgages. |
| **CMT** | Constant maturity Treasury yield (Federal Reserve H.15). |
| **COLA** | Cost-of-living adjustment: a yearly increase in a pension. |
| **CPR, SMM, PSA** | Prepayment rates: a year, a month, and the standard ramp. |
| **CRVM** | Commissioners Reserve Valuation Method (Model #820 Section 5). |
| **CSO, VBT** | Commissioners Standard Ordinary valuation tables (2001, 2017), and the 2015 Valuation Basic Table, best estimate. |
| **DAC tax** | The tax law's spreading of acquisition expense over 15 years (Internal Revenue Code Section 848). |
| **DLR** | Disabled-life reserve: held for open claims. |
| **DPA** | Deferred premium asset: net premiums of the policy year not yet due. |
| **DTA, DTL** | Deferred tax asset and liability. |
| **EBS** | Economic balance sheet (Bermuda). |
| **FPT, NLP** | Full preliminary term and net level premium reserves. |
| **GAR, GAM** | 1994 Group Annuity Reserving table, and the 1994 Group Annuity Mortality table it projects. |
| **GMIR** | Guaranteed minimum interest rate: the least a contract may credit. |
| **GPV** | Gross premium valuation. |
| **IAM, IAR** | 2012 Individual Annuity Mortality table, and the Individual Annuity Reserving table it is projected to. |
| **IMR** | Interest maintenance reserve. |
| **LTC** | Long-term care. |
| **LTV, DSCR** | Loan to value, and debt service coverage. |
| **MBS** | Mortgage-backed security. |
| **MVA** | Market value adjustment. |
| **MYGA** | Multi-year guaranteed annuity. |
| **NAIC** | National Association of Insurance Commissioners. |
| **NPR, DR, SR** | VM-20's net premium, deterministic and stochastic reserves. The last two are not modelled. |
| **PAC** | Planned amortization class of a CMO. |
| **PBGC** | Pension Benefit Guaranty Corporation. |
| **PBR** | Principle-based reserving (the Valuation Manual). |
| **PRT** | Pension risk transfer. |
| **RBC** | Risk-based capital. |
| **RMD** | Required minimum distribution from a tax-qualified contract. |
| **RPU, ETI** | Reduced paid-up and extended term insurance. |
| **SBA** | The BMA's scenario-based approach to the best estimate liability. |
| **SSAP** | Statement of Statutory Accounting Principles. |
| **TAC** | Total adjusted capital. |
| **VM-20, VM-22, VM-V** | Parts of the Valuation Manual: life reserves, non-variable annuity reserves, and the interest rates of income annuities. |
| **WAC, WAM, WALA, WAL** | A pool's average note rate, remaining term and loan age; and weighted average life. |
| **WL** | Whole life. |
| **XTbML** | The format the SOA publishes its tables in. |

---

## Projections and assumptions

- **Model point** — a row of a policy file: one policy, or `count` identical ones.
- **Block** — policies of one product, with the assets behind them.
- **Basis** — everything a reserve or a cash flow is worked out on: assumptions, reserve method, interest. A run has two, statutory and best
  estimate ([`core/basis.py`](../src/amw/core/basis.py)).
- **Statutory basis, best estimate** — the tables, interest and method the regulator prescribes; and what is expected to happen, with
  nothing added for safety.
- **Decrement** — a rate that takes active lives: death, lapse, a new claim.
- **Assumption set** — a folder of tables with a manifest that says which basis uses each ([assumptions
  guide](guide.md#your-own-assumptions)).
- **Modifier** — a factor on a rate by something else about the policy: sex, underwriting class, policy year.
- **Multiple, overlay** — one factor on a whole assumption: an A/E result, a stress, a what-if. A company's block sets it in `multipliers`.
- **Maturity age** — the age at which lives still active leave and every claim ends: the policy's own, or a year past the end of the
  mortality table.
- **Months in force** — whole months from issue to the valuation date. Each projection month adds one.
- **Select and ultimate** — mortality by issue age and policy year for the first years, by age reached after them.
- **Generational table** — a base table with a calendar year's improvement applied: `q(x, Y) = q(x, base) × ∏ (1 − MI(x, y))`.
- **Longevity stress** — deaths below the table's, by a level share or by faster improvement.

## Claims

- **Incidence** — the rate at which active lives go on claim.
- **Continuance** — the share of claims still open by months since they began.
- **Claim termination** — the end of a claim, by death or by recovery. Each has its own table where the assumption set splits them.
- **Recovery** — a claim that ends with the life active again, who then pays premium and can lapse, die or claim again (Step 4).
- **Open claim** — a policy already on claim at the valuation date: `status` `claim`, with the months it has lasted.
- **Benefit pool** — the benefit period as a lifetime maximum: what one claim used, the next cannot (Step 4b).
- **Restoration of benefits** — a provision that gives the whole benefit period back after a time off claim, often 180 days.
- **Tabular claim cost** — a table of expected claim cost a month for each active life, which a statutory reserve may be based on instead of
  incidence and continuance (Step 6c).

## Reserves

- **Net premium** — the premium that pays for the benefits on the valuation basis. It is fixed at issue.
- **Preliminary term** — a net premium reserve that starts after the first `K` months, so that first-year expenses are covered. The reserve
  at month `K` is zero.
- **CRVM** — for life insurance: full preliminary term, with the renewal net premium no more than that of a 19-pay life (Step 6d).
- **CARVM** — for deferred annuities: the greatest present value over every way of leaving, never below the surrender value (Step 6e).
- **Curtate reserve** — worked out a year at a time at policy anniversaries, then held between them.
- **Mean reserve** — the average of the year's opening reserve with its net premium and its closing one, `(tV + π + t+1V) / 2`. The
  **mid-terminal** and **interpolated** reserves are the other ways to hold it between anniversaries.
- **Deficiency reserve** — what is held on top when the gross premium is below the net premium (Step 6h).
- **Net premium reserve (VM-20)** — for whole life issued from 2020: CRVM on the 2017 CSO, with claims paid at once, never below the cash
  value (Step 6i).
- **Gross premium valuation** — benefits and expenses less the actual premiums, on best estimate assumptions.
- **Valuation standard by year of issue** — a policy is valued all its life on the table and interest rate of its year of issue (Step 1d).

## Life insurance and annuities

- **Minimum cash value** — the least a life policy may pay on surrender (Model #808, Step 6g).
- **Nonforfeiture interest rate** — the rate that minimum is worked out at: 125% of the valuation rate, rounded to the nearer quarter of 1%.
- **Minimum nonforfeiture amount** — the least a deferred annuity may pay: 87.5% of premium at a rate set from the five-year Treasury yield
  (Model #805, Step 6j).
- **Guarantee period** — the years a credited rate is fixed for. In the **expiry window**, the 30 days after it, a contract may leave with
  no charge and no adjustment.
- **Shock lapse** — surrenders when a guarantee or the surrender charges end.
- **Dynamic lapse** — a lapse rate that moves with the gap between a competitor's rate and the credited one.
- **Market value adjustment** — a change in the surrender value for the move in rates since issue: `((1 + I)/(1 + J + k))^n − 1`.
- **Plan type** — Model #820's class of an annuity by how its funds may be withdrawn, which sets its valuation rate: A, B or C.
- **Life PBR exemption** — a small company's option to hold CRVM reserves instead of VM-20's.

## Pensions

- **Certificate** — one member's share of a group annuity contract.
- **Buy-out, buy-in** — members get certificates from the insurer; or the plan keeps the contract as an asset.
- **Deferred member** — one whose pension has not begun. The **normal retirement age** is the latest it starts, the **unreduced age** the
  earliest with no reduction, and the **earliest age** the first the plan allows.
- **Early retirement reduction** — how much less a pension pays for starting early: a percentage a year, or what makes it worth the same on
  the plan's own basis (**actuarially equivalent**).
- **Joint and survivor, certain period** — a pension that goes on to a joint annuitant at a set percentage; payments for a number of years
  whoever is alive.
- **Pre-retirement survivor annuity** — the pension to the spouse of a member who dies before retiring.
- **Collar** — blue (hourly or union) or white (salaried). Blue-collar members die at higher rates.
- **Segment rates** — the three corporate bond rates the IRS publishes for the least a lump sum may be.
- **Reference period, valuation rate bucket** — what decides a contract's VM-V interest rate (Step P8).

## Assets

- **Book value** — amortized cost: it earns the book yield and falls with each payment, and is par at maturity.
- **Market value** — the payments still to come at the month's curve plus the spread for the rating.
- **Spot curve, tenor** — yearly rates by time to payment, and that time.
- **Forward curve** — the later curves today's curve implies.
- **Spread, spread adjustment** — yield over the risk-free curve for a rating, and what one holding earns beyond it.
- **Default, recovery** — a share of each holding lost each month by rating, and the part of its par that comes back.
- **Reinvestment strategy, purchase template** — what spare cash buys: a mix of templates, each an asset by class, rating and term. A
  month's purchases are a **cohort**.
- **Bought at par** — with the coupon that makes the asset worth its par (Step A8).
- **Investment expenses** — the cost of managing the assets, a yearly rate on book value by class.
- **IMR** — defers the gain or loss that interest rates made on an asset sold, and releases it over the asset's remaining life. A **negative
  IMR** is a loss not yet released.
- **Callable bond** — one the issuer may repay early, at the **call price**. A **make-whole** call pays its full value.
- **Sinking fund** — principal repaid in parts before maturity.
- **NAIC designation** — the NAIC's credit quality for a bond, `1.A` to `6`.
- **Sellable** — whether an asset may be sold to meet a shortfall. One that may not be is held to maturity.

## Mortgages and structured securities

- **Pass-through** — pays the interest and principal of a pool of mortgages, less servicing.
- **CPR, SMM, PSA** — the share of a balance prepaid in a year and in a month, `SMM = 1 − (1 − CPR)^(1/12)`; 100 PSA rises 0.2% a month to
  6% a year at month 30.
- **Refinancing incentive, burnout, seasoning, lock-in** — the note rate less the current one; fewer refinancings once those who would have
  done it have gone; the slow start of a new pool; fewer moves when loans are below market.
- **Negative convexity** — losing more when rates rise than is gained when they fall, as falling rates bring the cash back early.
- **Tranche** — a slice of a pool's cash flows. **Sequential** tranches take principal in turn. A **PAC** keeps to a schedule while
  prepayments stay inside its bands, and its **support** tranche takes the rest.
- **Attachment, detachment** — the losses at which a tranche starts and finishes losing principal.
- **Lockout, yield maintenance, balloon** — on a commercial loan: no prepayment allowed; the penalty that keeps the lender whole; the
  balance at maturity.
- **CM category** — the NAIC's risk category for a commercial mortgage, `CM1` to `CM5`.

## Assets and liabilities together

- **ALM run** — a block's cash flow paid into its assets each month under an economic scenario, with the statutory balance sheet beside it.
- **Operating cash flow** — premium less benefits, commissions, premium taxes and expenses.
- **Statutory surplus** — assets at book value less the reserve, the IMR and the tax liabilities.
- **Statutory profit before tax** — operating cash flow, investment income and default losses, less the increase in the reserve.
- **Cover** — opening assets at book value over the opening reserve: 1.10 is the reserve and 10% more.

## Tax

- **Tax reserve** — what a life insurer may deduct: the greater of the surrender value and 92.81% of the statutory reserve, never more than
  that reserve (Step T1).
- **Current tax** — the tax on the year's return.
- **Deferred tax** — the tax on differences between the statutory statement and the return that later returns will reverse.
- **Admitted deferred tax** — the part of a deferred tax asset that surplus may count (SSAP 101, Step T7).
- **Tax basis** — what an asset cost for tax.
- **Net income** — statutory profit less current tax.

## US capital

- **Risk-based capital** — the NAIC's formula for the least capital a life insurer may hold: asset risk (C-1), insurance risk (C-2),
  interest rate risk (C-3) and business risk (C-4).
- **Covariance** — the step of the formula that combines the risks as if they do not all strike together. It is where most US
  diversification comes from.
- **Authorized control level** — half of the formula's result. The **RBC ratio** here is total adjusted capital over it: 800% is 400% of
  company action level.
- **Total adjusted capital** — statutory surplus and the AVR; here, surplus.
- **Net amount at risk** — what a death costs beyond the reserve.

## Bermuda

- **Economic balance sheet** — assets at market value against the best estimate liability and the risk margin.
- **Best estimate liability** — on the scenario-based approach, the assets the worst of nine interest rate scenarios needs to pay the
  block's cash flows (Step S6). That scenario is the **biting** one, and what it needs over the base scenario is the **cost of mismatch**.
- **Risk margin** — what another insurer would ask for holding the block's capital until it has run off: 6% a year of it, discounted.
- **BSCR** — the formula for what a company would lose, on average, in the worst 1% of years: market, credit, insurance and operational
  risk.
- **Enhanced capital requirement** — the larger of the BSCR and the minimum margin of solvency. The **target capital level** is 120% of it,
  and the **BSCR ratio** is capital over it.
- **Phase-in** — the weights that move the requirement from the BMA's old formula to its new one.
- **Mass lapse** — a year in which many policies leave at once.
- **Limited basis, prior approval** — the BMA's conditions on assets behind a scenario-based best estimate
  ([guide](methods.md#bermuda-best-estimate)).

## Dividends and value

- **Distributable earnings** — what can be paid to the owner in a year with capital still at its target. Negative when the owner has to add
  money.
- **Statutory floor** — in Bermuda, the statutory surplus a dividend may not take the company below. The economic balance sheet counts
  future profit as capital, so without it more than the surplus could be paid.
- **Cost of capital** — what the owner gives up by leaving money in the block: the return they want on it less what it earns there after
  tax, as a present value.
- **Value of the business** — the present value of the profit less the cost of capital. With the opening surplus it is the **appraisal
  value**.
- **Ordinary dividend** — one that needs no approval from the regulator (Step D6).

## A company

- **What a block needs alone, and what it adds** — its requirement as a company of its own, and the rise in the others' requirement when it
  joins them.
- **Diversification benefit** — the blocks' requirements apart less the company's together. A block's share of it is averaged over every
  order the blocks could come in (the Shapley value, Step V1), so that the shares add up.
- **What-if** — the company run again with something changed, beside the original: a size, an assumption, a spread.
