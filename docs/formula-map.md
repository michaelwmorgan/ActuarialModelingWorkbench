# Formula map — back-tracing the calculation

Every calculation step, from the input files to a figure in a report. Each step gives its **formula**, the **inputs** it reads (defined in
the [data dictionary](data-dictionary.md)), the **code** that works it out and its **output**.

**To trace a figure**, find its column in the data dictionary, read the step that makes it here, and follow the step's **Anchor** or **Code**
link to the line that does it. That line carries the same step number in a comment (`# FORMULA-MAP: Step 3 — …`). To see the arithmetic
cell by cell, write the [Excel workbook](guide.md) for that part of the calculation: its sheets have the step numbers too.

| Steps | What they work out | Code |
|---|---|---|
| [0–9](#step-0--the-timing-grid) | Long-term care and critical illness: rates, lives, claims, cash flows, reserves | `amw.projection` |
| [1b–6j](#life-and-annuity-products--steps-1b6j) | What whole life and deferred annuities add: exit benefits, account values, statutory reserves | `amw.projection` |
| [P1–P9](#payout-annuities--steps-p1p9) | Pension risk transfer: lives, pensions, lump sums, reserves | `amw.projection` |
| [A1–A12](#asset-side--steps-a1a12) | Assets month by month: cash flows, values, purchases, sales, curves | `amw.assets` |
| [S0–S3](#alm-run--steps-s0s3) | A block and its assets together: balance sheet and earnings | `amw.runner` |
| [T1–T9](#after-tax--steps-t1t9) | Federal income tax, deferred tax, and what of it and of a negative IMR surplus may count | `amw.runner`, `amw.assets` |
| [R1–R7](#us-life-risk-based-capital--steps-r1r7) | US risk-based capital | `amw.runner`, `amw.assets` |
| [S4–S7](#bermuda-best-estimate--steps-s4s7) | Bermuda's scenario-based best estimate liability | `amw.runner`, `amw.assets` |
| [B1–B8](#bermuda-solvency-capital--steps-b1b8) | Bermuda's solvency capital requirement and economic balance sheet | `amw.runner`, `amw.assets` |
| [D1–D7](#distributable-earnings--steps-d1d7) | What can be paid to the owner each year, and what that is worth | `amw.runner` |
| [C1–C5](#a-company--steps-c1c5) | Several blocks as one company | `amw.runner` |
| [F1–F4](#statements--steps-f1f4) | Balance sheet, income statement and capital by year, in either regime | `amw.runner` |
| [V1–V4](#diversification--steps-v1v4) | What holding the blocks together saves, and which blocks do it | `amw.runner` |
| [W1–W2](#what-ifs--steps-w1w2) | The company again with something changed | `amw.runner` |

Calculations run for all policies and months at once, in tables of (policies x months), so a step is one formula applied to a whole table
rather than a loop over policies. `tests/test_formula_map.py` fails when a link no longer lands on its line, or when a step in the code is
not described here; `python tests/test_formula_map.py` puts the line numbers right after code has moved.

`ProjectionEngine.project` ([`projection/engine/runner.py`](../src/amw/projection/engine/runner.py)) loads the policies, cuts them into
batches and hands each to its product's steps. Long-term care and critical illness go through Steps 0–9 below, in the order of
`_project_morbidity_batch` ([`projection/engine/morbidity.py:78`](../src/amw/projection/engine/morbidity.py#L78)). Results do not depend on how the policies are
batched.

```
policies ──▶ Step 0  timing: ages and policy years by month
                │
assumptions ▶ Step 1  monthly rates of death, lapse and claim
                │
             Step 2  active lives, claims incurred ◀─────────────┐
                │                                                │ lives who recover
             Step 3  claims: benefits, lives on claim ──▶ Step 4 ┘
                │
             Step 5  premium, expenses, net cash flow
                │
             Step 6  reserves on the reserve basis: active-life + claim   (discounting: Step 7)
                │
             Step 8  interest on the reserve, its increase
                │
             Step 9  one row a policy a month ──▶ totals, reports
```

---

## Step 0 — The timing grid

**Anchors.** [`projection/engine/morbidity.py:55`](../src/amw/projection/engine/morbidity.py#L55), [`core/model_point.py:207`](../src/amw/core/model_point.py#L207) (months in force) and
[`projection/engine/morbidity_streams.py:62`](../src/amw/projection/engine/morbidity_streams.py#L62) (months projected)

**What.** Each policy's age, policy year and months since its anniversary in every projection month: where the rate tables are read.

**Formula.** Months in force at the valuation date `s = 12 (Yv − Yi) + (Mv − Mi)`, less 1 when `min(Di, days in month Mv) > Dv` (the issue
day, or the month's last day when it is shorter, has not been reached), never below 0; without both dates `s = duration_months`. From there
one month at a time: completed policy years `c = ⌊(s + t)/12⌋`, `attained_age = issue_age + c`, `policy_year = c + 1`, months since the
anniversary `(s + t) mod 12`. The day of the month is not read again after month 0.

A reserve is the value of every premium and claim still to come, so policies are projected until their coverage has ended, however few
months the run reports: `months projected = max(horizon, months to the last maturity age) + 1`. Without a maturity age (a basis with no
mortality table by age) coverage is taken to end with the horizon.

**Inputs.** `issue_age`, `issue_date`, `valuation_date`, `duration_months`, `maturity_age`; `ProjectionEngine(horizon_months=...)`, by
default the end of the last policy's coverage.

**Code.** `months_in_force` ([`core/model_point.py:213`](../src/amw/core/model_point.py#L213)), which counts with
`whole_months_between` ([`core/model_point.py:199`](../src/amw/core/model_point.py#L199)), then `duration_grid` ([`core/model_point.py:242`](../src/amw/core/model_point.py#L242));
`_months_to_run_off` ([`projection/engine/morbidity_streams.py:53`](../src/amw/projection/engine/morbidity_streams.py#L53)). Built once for a batch and used by every later step.

**Output.** `attained_age`, `policy_year`, `completed_policy_years`, `months_since_anniversary` and `policy_duration_months`, each (policies
x months).

**Ties back.** `tests/test_monthly_timing.py`: every month is one after the last for every issue day and month-end valuation, each modal
premium is paid, and at a month end the issue day changes nothing in whole life, long-term care or annuity results.

---

## Step 1 — Rates of death, lapse and claim: q, w, i

**Anchors.** [`assumptions/providers.py:77`](../src/amw/assumptions/providers.py#L77) (annual to monthly), [`projection/engine/active.py:143`](../src/amw/projection/engine/active.py#L143) (the three rates),
[`projection/engine/active.py:103`](../src/amw/projection/engine/active.py#L103) (longevity stress) and [`core/basis.py:301`](../src/amw/core/basis.py#L301) (stresses)

**What.** The monthly rates at which an active life dies, lapses or goes on claim, for every policy and month.

**Formula.**
```
annual  = base table × modifier 1 × modifier 2 × …          at most 1 after each: select, sex, underwriting, elimination and benefit period
monthly = 1 − (1 − annual)^(1/12)
rate    = monthly × stress multiple
q[t]    = q[t] × (1 − extra improvement a year)^(t/12)      longevity stress
q ≤ 1,   i ≤ 1 − q,   w ≤ 1 − q − i                         a month never takes more lives than there are
```
A base table is read at each policy's own labels. An age past its last row takes the last row's rate; any other label it lacks is an error. A
modifier gives 1 for a label it lacks, and one by a column that the policies do not have is left out: `python -m amw.runner <company>
--review` lists those.

**Inputs.** The set's `incidence`, `mortality` and `lapse` tables and their modifiers; Step 0;
`Basis.overlays` and `Basis.mortality_improvement`.

**Code.** `rate_grid` ([`assumptions/providers.py:69`](../src/amw/assumptions/providers.py#L69)) and `annual_rate_grid` ([`assumptions/providers.py:81`](../src/amw/assumptions/providers.py#L81));
`annual_to_monthly_rate` ([`core/rate_table.py:34`](../src/amw/core/rate_table.py#L34));
`_build_decrement_arrays` ([`projection/engine/active.py:135`](../src/amw/projection/engine/active.py#L135)). A stress on a stressed basis multiplies the two: `Basis.stressed`.

**Output.** `q`, `w` and `i`, each (policies x months).

---

## Step 2 — Active lives

**Anchors.** [`projection/engine/active.py:191`](../src/amw/projection/engine/active.py#L191) and [`projection/engine/active.py:174`](../src/amw/projection/engine/active.py#L174) (maturity)

**What.** Walk the active (healthy) lives forward and record the claims they incur.

**Formula.** With active lives $A_t$ at the start of month $t$ ($A_0 = \text{count}$, or $A_0 = 0$ for a policy already on claim at the
valuation date, Step 3c):

$$
\mathrm{inc}_t = A_t\, i_t, \qquad A_{t+1} = A_t\,(1 - q_t - w_t - i_t)
$$

Deaths and lapses to date count the months before $t$:

$$
\mathrm{dead}_t = \sum_{u<t} A_u\, q_u, \qquad \mathrm{lapsed}_t = \sum_{u<t} A_u\, w_u
$$

**Maturity.** On the policy anniversary at which the attained age $x_t$ reaches the maturity age $x_m$, the lives still active leave as
maturities, with no benefit paid. With $m_t = 1$ when $x_t \ge x_m$ and $\tilde A_t$ the active lives before it:

$$
A_t = (1 - m_t)\,\tilde A_t, \qquad \mathrm{matured}_t = \sum_{u \le t} m_u\,\tilde A_u
$$

so no active lives remain from that month on. $x_m$ is the policy's `maturity_age`, or else one year past the last attained age on the
basis's mortality table (121 for the tables that come with the library, which end at 120). Every claim ends at the maturity age too (Step 3).
The lives balance every month: $\text{count} = A_t + \sum_{u<t} \mathrm{inc}_u + \mathrm{dead}_t + \mathrm{lapsed}_t + \mathrm{matured}_t$
without recovery (`tests/test_maturity.py`).

**Inputs.** `count`, `status`, `maturity_age`; Steps 0 and 1.

**Code.** `_roll_forward_active_lives` ([`projection/engine/active.py:179`](../src/amw/projection/engine/active.py#L179));
`_maturity_ages` ([`projection/engine/active.py:72`](../src/amw/projection/engine/active.py#L72)) and `_maturity_grid` ([`projection/engine/active.py:86`](../src/amw/projection/engine/active.py#L86)).

**Output.** `inforce_active`, `decrement_lapsed`, `decrement_dead`, `decrement_matured`, and the claims incurred that Step 3 pays.

---

## Step 3 — Claims: benefits and lives on claim

**Anchors.** [`projection/engine/claims.py:183`](../src/amw/projection/engine/claims.py#L183) and [`projection/engine/claims.py:48`](../src/amw/projection/engine/claims.py#L48) (claims end at the maturity age)

**What.** Pay each month's new claims for as long as they last. A claim incurred in month $s$ is at claim duration $d = t - s$ in month $t$.

**Formula.** With $b$ the monthly benefit, $\mathrm{cont}_d$ the share of claims still open at duration $d$ (Step 3a), $EP$ the elimination
period and $BP$ the benefit period, both in months:

$$
\mathrm{benefit}_t = \sum_{s \le t} \mathrm{inc}_s \cdot \mathrm{cont}_{\,t-s}\cdot b \cdot \mathrm{infl}_t \cdot \mathbf{1}\!\left[\mathrm{EP} \le t-s < \mathrm{EP}+\mathrm{BP}\right]
$$

$$
\mathrm{onclaim}_t = (1 - m_t)\sum_{s < t} \mathrm{inc}_s \cdot \mathrm{cont}_{\,t-s}\cdot \mathbf{1}\!\left[t-s < \mathrm{EP}+\mathrm{BP}\right], \qquad \mathrm{infl}_t = (1 + \text{inflation rider})^{\text{completed years}_t}\,(1 - m_t)
$$

Lives on claim are counted at the start of the month, like active lives, so the two add up to the policies in force. A life that goes on
claim during month $t$ is still active at its start and on claim from month $t + 1$; the first benefit may come before that, in month $t$
itself, when there is no elimination period.

**Claims end at the maturity age.** From the month the policy reaches it ($m_t = 1$, Step 2) nobody is on claim and nothing is paid,
whenever the claim began: the payment factor $\mathrm{infl}_t$ is nil from then on. The reserves value every payment with the same factor
(Step 6), so the claim reserve plus the present value of claims still to be incurred equals the present value of every projected benefit
through and past it (`test_reserves_tie_to_the_projected_benefits_across_the_maturity_age`).

**Inputs.** Claims incurred (Step 2 or 4); `benefit_monthly`, `elimination_period_months`, `benefit_period_months` (blank: for life),
`inflation_rider`.

**Code.** `_project_claim_cashflows` ([`projection/engine/claims.py:168`](../src/amw/projection/engine/claims.py#L168));
`_build_benefit_design` ([`projection/engine/claims.py:43`](../src/amw/projection/engine/claims.py#L43)).

**Output.** `benefit`, `inforce_claim`.

### Step 3a — The curves claims run off along

**Anchors.** [`core/claim_tables.py:117`](../src/amw/core/claim_tables.py#L117) (from the two rates), [`core/claim_tables.py:136`](../src/amw/core/claim_tables.py#L136) (stressed) and
[`projection/claim_curves.py:123`](../src/amw/projection/claim_curves.py#L123) (each policy's own)

**What.** How long claims last and how they end. An assumption set gives **claim recovery** and **claim mortality** as two tables of monthly
rates by claim month, or one continuance table with the share of terminations that are recoveries.

**Formula.** With $r_d$ and $m_d$ the chances that a life on claim recovers or dies in claim month $d$, each with the other cause at work:
```
continuance[0]    = 1
continuance[d+1]  = continuance[d] × (1 − r[d] − m[d])          a claim still open after the last month of the table ends there
recovery share[d] = r[d] / (r[d] + m[d])
stressed          : r' = f_r × r,  m' = f_m × m,  together at most 1, and the curves they imply
```
Each policy reads its own cell by any of the disabled age (in bands named by their lowest age), sex, elimination period and benefit period.
A period the table lacks takes the nearest one it has (the lower of a tie), and a benefit period for life the longest. A stress on
`continuance` multiplies payments and lives on claim and leaves recoveries as they are.

**Inputs.** The set's `claim_recovery` and `claim_mortality`, or `continuance` and `recovery`; the overlays of the same names.

**Code.** `claim_tables_from_rates` ([`core/claim_tables.py:87`](../src/amw/core/claim_tables.py#L87)), `restressed` ([`core/claim_tables.py:127`](../src/amw/core/claim_tables.py#L127)),
`build_claim_curves` ([`projection/claim_curves.py:119`](../src/amw/projection/claim_curves.py#L119)).

**Output.** `ClaimCurves`: continuance and recovery share by cell, disabled-age band and claim duration.

**Ties back.** `tests/test_claim_rates.py`.

### Step 3b — A lump sum when the claim begins

A product with `benefit_kind="lump_sum"` (critical illness) pays once: `benefit[t] = inc[t] × benefit_lump_sum × infl[t]`. Same function
as Step 3. Nobody stays on claim, so there is no claim reserve.

### Step 3c — Claims open at the valuation date

**Anchor.** [`projection/engine/claims.py:138`](../src/amw/projection/engine/claims.py#L138)

**What.** A policy with `status = "claim"` holds `count` lives who became disabled `claim_duration_months` ($d_0$) months before the
valuation date. They start on claim, pay no premium (it is waived from the month a claim starts), and carry on along the continuance curve
of their age at disablement from duration $d_0$. The elimination and benefit periods count from disablement, as for every claim: one still
inside its elimination period starts paying when it ends, and one at or past `EP + BP` pays nothing more.

**Formula** (projection month `t`, claim duration `d = d0 + t`).
```
still_open[t] = count × cont[d0 + t] / cont[d0]
on_claim[t]   = still_open[t] × 1[d < EP + BP] × (1 − m[t])
benefit[t]    = still_open[t] × 1[EP ≤ d < EP + BP] × benefit_monthly × infl[t]
recoveries[t] = (still_open[t] − still_open[t+1]) × 1[d < EP + BP] × recovery share[d] × (1 − m[t])
```
These are added to Step 3's. Lives who recover are active from month `t + 1` and from then on pay premium, lapse and claim like any other;
those who recover after benefits began have used part of their benefit pool (Step 4b).

**Inputs.** `status`, `claim_duration_months`, `count`; Steps 0 and 3a.

**Code.** `_open_claim_arrays` ([`projection/engine/claims.py:121`](../src/amw/projection/engine/claims.py#L121)), with the curves of
`of_disabled_age` ([`projection/claim_curves.py:76`](../src/amw/projection/claim_curves.py#L76)); `_active_at_start` ([`projection/engine/active.py:61`](../src/amw/projection/engine/active.py#L61));
`_check_open_claims` ([`projection/engine/claims.py:99`](../src/amw/projection/engine/claims.py#L99)) refuses a claim on a product that pays no continuing benefit, or
one older than its policy. Before any of this, `policies_in_force` ([`core/model_point.py:183`](../src/amw/core/model_point.py#L183)) leaves out
`lapsed` and `dead` policies with a warning.

**Output.** Part of `benefit` and `inforce_claim`, and of the claim reserve (Step 6a).

**Ties back.** `tests/test_open_claims.py`.

---

## Step 4 — Lives who recover

**Anchor.** [`projection/engine/recovery.py:339`](../src/amw/projection/engine/recovery.py#L339)

**What.** A life who recovers is active again: it pays premium, can lapse or die, and can claim again. So active lives and claims are worked
out together, month by month: each month's new claims add the lives who will recover from them to the months they will come back in.

**Formula.** For a claim incurred in disabled-age band $b$, with $S_b(d) = \mathrm{cont}_b(d)/\mathrm{cont}_b(0)$ the share still on claim at
duration $d$, the share of a life that recovers between durations $d$ and $d+1$ is

$$
\mathrm{density}_b(d) = S_b(d)\cdot\left(1 - \frac{\mathrm{cont}_b(d+1)}{\mathrm{cont}_b(d)}\right)\cdot \mathrm{recovery\ share}_b(d)
$$

With the active lives split into the groups $g$ of Step 4b:
```
new_g[t]           = A_g[t] × i[t] × m_g                    m_g = 1 for FIRST, the RECLAIM multiple for the others
recovered_h[t + d] += new_g[t] × density_band(t)[d] × route_g→h[d]     for d = 0, 1, …
A_g[t+1]           = A_g[t] × (1 − q − w − i × m_g) + recovered_g[t]
A[t] = Σ_g A_g[t]          inc[t] = Σ_g new_g[t]            benefit, on_claim = Step 3 on inc, and Step 4c
```
Timing is that of Steps 2 and 3: a life whose claim begins in month `s` is on claim from month `s + 1`, first paid in month
`s + elimination period`, and a life recovering during month `t` is active from month `t + 1`. From the month a policy reaches its maturity
age every active life leaves and every claim ends, so nobody recovers. Every claim pays exactly as long as its own curve says, with or
without recoveries.

**Inputs.** Steps 1 and 3a; the `RECLAIM` overlay; the benefit pool terms (Step 4b).

**Code.** `_roll_forward_with_recovery` ([`projection/engine/recovery.py:307`](../src/amw/projection/engine/recovery.py#L307)) with
`_recovery_density` ([`projection/engine/recovery.py:47`](../src/amw/projection/engine/recovery.py#L47)), chosen by
`_roll_forward_states` ([`projection/engine/recovery.py:415`](../src/amw/projection/engine/recovery.py#L415)) when the basis has recoveries; without them Steps 2 and 3 are enough.

**Output.** The same columns as Steps 2 and 3.

**Ties back.** `tests/test_recovery.py`: with no recoveries it gives Steps 2 and 3; when every claim has its own full benefit period it
matches, month for month, a separate calculation that carries every open claim by duration (`tests/recovery_reference.py`).

### Step 4b — The benefit pool after a recovery

**Anchor.** [`projection/engine/recovery.py:183`](../src/amw/projection/engine/recovery.py#L183)

**What.** A recovered life who claims again pays under the policy's benefit pool terms, so those lives are kept apart from lives who have
never claimed:

| Group | Who | A claim pays while |
|---|---|---|
| `FIRST` | never claimed, or recovered before benefits began | `EP ≤ d < EP + BP` |
| `REDUCED` | recovered after benefits began | `EP' ≤ d < EP' + BP − months used` |
| `FULL` | recovered, full benefit period back | `EP' ≤ d < EP' + BP` |

`EP' = 0` when `elimination_once_per_lifetime` is 1 (the elimination period is served once), else `EP`. Lives in `REDUCED` and `FULL` claim
at the `RECLAIM` multiple of the incidence rate (default 1).

**Formula** (where a claim recovering between durations `d` and `d + 1` goes).
```
first claim:  d < EP                                   → FIRST     (as if it never happened)
              EP ≤ d and d − EP + 1 < BP               → REDUCED   (d − EP + 1 months paid)
              d − EP + 1 = BP                          → leaves    (pool used up: the policy ends)
REDUCED claim: still inside its window, pool left      → REDUCED   (pool used up → leaves)
FULL claim:   d < EP'  → FULL;   after benefits began  → REDUCED
benefit_restoration_months = R ≥ 1:  REDUCED lives off claim for R months → FULL
benefit_restoration_months = 0:      every claim separate: all recoveries → FULL, pool never runs out
blank (default):                     never restored
```
Each policy's `REDUCED` pool is reduced by its **average months used**, the months its first claims are expected to have paid when they
recover:
```
months used = Σ_b w_b Σ_d density_b[d] × (d − EP + 1) × 1[to REDUCED]  /  Σ_b w_b Σ_d density_b[d] × 1[to REDUCED]
```
with `w_b` the first claims a projection without recoveries incurs in each disabled-age band. It counts only recoveries early enough to
claim again before the policy's coverage ends. For a policy on claim at the valuation date it is the months its open claim will have paid.
The window can end partway through a month: that month pays the fraction left. A group that pays exactly like another merges into it.

**Inputs.** `elimination_once_per_lifetime`, `benefit_restoration_months`, the `RECLAIM` overlay; Step 4's densities.

**Code.** `_recovery_routes` ([`projection/engine/recovery.py:151`](../src/amw/projection/engine/recovery.py#L151)),
`_RecoveryRoutes` ([`projection/engine/recovery.py:88`](../src/amw/projection/engine/recovery.py#L88)).

**Ties back.** Against a calculation that tracks every recovered life by the months it has used, the average keeps the present value of
benefits within a few hundredths of a percent with recoveries at 3 times the best estimate, and captures 85–100% of the pool's effect
(`test_reduced_pool_stays_close_to_exact_months_used`, `test_reduced_pool_captures_most_of_the_exact_pool_effect`).

### Step 4c — The payment windows of claims made again

**Anchor.** [`projection/engine/claims.py:204`](../src/amw/projection/engine/claims.py#L204)

**What.** Step 3 runs every claim over the first-claim window. A `REDUCED` or `FULL` claim's window differs only at a few durations: the
months a reduced pool no longer pays, the end of a part month, and the elimination months a once-per-lifetime period no longer waits. A
`ClaimWindowAdjustment` holds the group's claims and the difference at those durations.

**Formula** (durations `d` where the windows differ).
```
benefit[t]  += Σ_s new_g[s] × cont_band(s)[d] × (pay_g(d) − pay_FIRST(d)) × b × infl[t]       d = t − s
on_claim[t] += Σ_s new_g[s] × cont_band(s)[d] × (covered_g(d) − covered_FIRST(d))     for d ≥ 1
```
The reserves (Steps 6a and 6b) add the same differences, so they tie to the benefits (`test_reserves_tie_to_projected_benefits_with_pool_rules`).

**Code.** `window_adjustments` ([`projection/engine/recovery.py:120`](../src/amw/projection/engine/recovery.py#L120)) builds them;
`cohorts` ([`projection/claim_curves.py:105`](../src/amw/projection/claim_curves.py#L105)) gives every calculation the same claims at each duration.

---

## Step 5 — Premium, expenses and net cash flow

**Anchors.** [`projection/engine/cashflows.py:90`](../src/amw/projection/engine/cashflows.py#L90), [`projection/engine/cashflows.py:71`](../src/amw/projection/engine/cashflows.py#L71) (the yearly expense)
and [`projection/engine/cashflows.py:100`](../src/amw/projection/engine/cashflows.py#L100) (the share of the account value)

**Formula.**
```
premium[t]     = A[t] × annual_premium × share due[t]                                       Step 5b
commission[t]  = share_of_premium × premium[t]                                              renewal commissions and premium taxes
maintenance[t] = (A[t] + on_claim[t]) × per_policy / 12 × (1 + inflation)^years[t]
                 + A[t] × account value[t] × share_of_account_value / 12                    a deferred annuity
claim expense[t] = share_of_claims × benefit[t]
net[t]         = premium[t] − benefit[t] − commission[t] − maintenance[t] − claim expense[t]
years[t]       = ⌊t / 12⌋, and from the expense's base_year to the valuation year when it gives one
```
Premium is waived on claim. Life and annuity products take their exit benefits off the net cash flow in Step 2b, and pension risk transfer
works out its expenses in Step P9.

**Inputs.** Steps 2 to 4; `annual_premium`; the assumption set's `policy_expense` (`PolicyExpense`).

**Code.** `_project_premium_and_expenses` ([`projection/engine/cashflows.py:75`](../src/amw/projection/engine/cashflows.py#L75)),
`_policy_expense_monthly` ([`projection/engine/cashflows.py:64`](../src/amw/projection/engine/cashflows.py#L64)).

**Output.** `premium`, `commission`, `maint_expense`, `claim_expense`, `net_cash_flow`.

### Step 5b — Modal premiums

**Anchors.** [`projection/engine/cashflows.py:56`](../src/amw/projection/engine/cashflows.py#L56), [`core/model_point.py:177`](../src/amw/core/model_point.py#L177) (paid-up policies)

**What.** A policy pays its premium `premium_mode` times a year: 1 (annual), 2, 4 or 12 (monthly, the default).

**Formula.** With $M$ payments a year, `share due[t]` is $1/M$ in each month whose months since the anniversary are a multiple of $12/M$,
while the completed policy years are fewer than `premium_paying_years`; otherwise 0. A policy with `status` `paid_up` (a reduced paid-up
policy, say) is read as active, with its premium-paying years ended after the whole years since issue: no more premiums, and its reserve is
the net single premium for the benefits left.

**Inputs.** `premium_mode`, `premium_paying_years`, `status`; Step 0.

**Code.** `_premium_due` ([`projection/engine/cashflows.py:52`](../src/amw/projection/engine/cashflows.py#L52)),
`_premium_mode` ([`projection/engine/cashflows.py:42`](../src/amw/projection/engine/cashflows.py#L42)), `_paid_up_as_active` ([`core/model_point.py:171`](../src/amw/core/model_point.py#L171)).

**Ties back.** `tests/test_whole_life.py`: each mode's premiums fall in its months and add up to the annual premium in a policy year; a
paid-up policy pays none and holds the net single premium. `tests/test_table_files.py`: so does a paid-up long-term care policy.

---

## Step 6 — Reserves: active lives and open claims

**Anchors.** [`projection/engine/reserving.py:60`](../src/amw/projection/engine/reserving.py#L60), [`projection/reserves.py:641`](../src/amw/projection/reserves.py#L641) (held for the run's lives) and
[`projection/engine/life.py:659`](../src/amw/projection/engine/life.py#L659) (a gross premium valuation of a life or annuity product)

**What.** The reserve a run holds: an **active-life reserve** (ALR) for claims not yet incurred and a **claim reserve** (disabled-life
reserve, DLR) for those already incurred. It is valued on the **reserve basis** (`basis.reserve_basis`, or the run's own without one). A
best-estimate run holds statutory reserves on a locked statutory basis, so they do not move when a best-estimate assumption does.

**Formula.** The reserve basis says what is held for each life and each open claim; the run says how many of each there are:

$$
\mathrm{ALR}_t = \frac{\mathrm{ALR}^{\text{valuation}}_t}{A^{\text{valuation}}_t}\,A_t, \qquad
\mathrm{DLR}_t = \sum_{\text{open claims}} \text{lives still on the claim} \times \text{value of its remaining payments}, \qquad
\mathrm{total}_t = \mathrm{ALR}_t + \mathrm{DLR}_t
$$

The valuation's own streams are Steps 1 to 5 run again on the reserve basis. Every policy is projected until its coverage ends (Step 0), so
the reserve does not depend on how many months the run reports.

**Code.** `_reserve_columns` ([`projection/engine/reserving.py:49`](../src/amw/projection/engine/reserving.py#L49)),
`_reserve_valuation_inputs` ([`projection/engine/reserving.py:76`](../src/amw/projection/engine/reserving.py#L76)), `_held_lives` ([`projection/engine/reserving.py:169`](../src/amw/projection/engine/reserving.py#L169)),
`compute_reserves` ([`projection/reserves.py:590`](../src/amw/projection/reserves.py#L590)).

**Output.** `active_life_reserve`, `disabled_life_reserve`, `total_reserve`.

### Step 6a — The claim reserve (DLR)

**Anchors.** [`projection/reserves.py:314`](../src/amw/projection/reserves.py#L314) and [`projection/reserves.py:348`](../src/amw/projection/reserves.py#L348) (claims open at the valuation date)

**Formula.** A claim incurred in month $s$ and still open at duration $d$ is held at the present value of its remaining payments, along the
valuation's continuance curve from there ($b(u)$ is the monthly benefit times Step 3's $\mathrm{infl}_u$):

$$
\mathrm{value}_{s,d} = \sum_{\substack{e \ge d \\ EP \le e < EP + BP}} \frac{\mathrm{cont}_e}{\mathrm{cont}_d}\; b(s+e)\;\frac{v(s+e)}{v(s+d)},
\qquad \mathrm{DLR}_t = \sum_{s < t} \mathrm{open}_{s,\,t-s}\;\mathrm{value}_{s,\,t-s}
$$

with $\mathrm{open}_{s,d}$ the run's claims from month $s$ still open $d$ months later. Claims open at the valuation date were incurred
before every projection month: each month also holds the present value of their payments from that month on, for the lives still on them.
Claims made again add their payment window's difference (Step 4c). A method that holds no contract reserve holds no claim reserve either.

**Code.** `disabled_life_reserve` ([`projection/reserves.py:287`](../src/amw/projection/reserves.py#L287)). It works back from the longest claim duration, so one
pass over the durations values every month.

**Ties back.** `test_claims_end_at_the_maturity_age_with_the_active_lives`; `tests/test_open_claims.py`: with recoveries off, an open claim's
reserve rolls forward as $\mathrm{DLR}_{t+1}\,v(t+1) = \mathrm{DLR}_t\,v(t) - \mathrm{benefit}_t\,v(t)$.

### Step 6b — The active-life reserve (ALR)

**Anchors.** [`projection/reserves.py:468`](../src/amw/projection/reserves.py#L468) and [`projection/engine/reserving.py:100`](../src/amw/projection/engine/reserving.py#L100) (policies already in force)

**Formula.** The present value of benefits on claims not yet incurred, less that of the valuation premiums still to come:

$$
\mathrm{ALR}^{\text{valuation}}_t = \mathrm{PV}_t[\text{benefits on claims incurred from } t \text{ on}] - \mathrm{PV}_t[\text{valuation premium}]
$$

The valuation premium depends on the policy's method (`valuation_method` on the policy, else the basis's):

- **Net level premium, one-year and two-year preliminary term.** $\alpha$ for the first $K$ months and $\beta$ after ($K$ = 0, 12 or 24), so
  that the reserve is 0 at issue *and* at month $K$:

$$
\beta = \frac{\mathrm{PV}_K[\text{benefits}]}{\mathrm{PV}_K[\text{annuity}]}, \qquad
\alpha = \frac{\mathrm{PV}_0[\text{benefits}] - \beta\,\mathrm{PV}_0[\text{annuity}_{\ge K}]}{\mathrm{PV}_0[\text{annuity}_{< K}]}
$$

  **Month 0 here is the policy's issue date.** A policy already in force at the valuation date is projected again **from issue** on the
  reserve basis, with the same issue age and benefits, to the end of its coverage; $\alpha$ and $\beta$ are solved from that projection and
  then held. The reserve on the valuation date is prospective with them, so it opens at the reserve built up since issue, and the policy pays
  $\alpha$ only while it is still inside its first $K$ policy months.
- **Gross premium valuation.** The present value of benefits and expenses less that of the gross premiums. It can be negative early.
- **None.** No reserve: a run for cash flows only.

**Code.** `PreliminaryTermReserve` ([`projection/reserves.py:424`](../src/amw/projection/reserves.py#L424)),
`GrossPremiumReserve` ([`projection/reserves.py:525`](../src/amw/projection/reserves.py#L525)), `NoReserve` ([`projection/reserves.py:543`](../src/amw/projection/reserves.py#L543));
`future_incurred_benefit_pv` ([`projection/reserves.py:358`](../src/amw/projection/reserves.py#L358)); `_issue_model_points` ([`projection/engine/reserving.py:192`](../src/amw/projection/engine/reserving.py#L192)).

**Ties back.** `test_in_force_reserve_equals_the_policy_valued_from_issue`; `test_in_force_reserves_do_not_depend_on_the_batch`.

### Step 6c — The tabular claim cost reserve

**Anchor.** [`projection/engine/reserving.py:163`](../src/amw/projection/engine/reserving.py#L163)

**What.** A set whose statutory basis has a `claim_cost` table (the `illustrative` set) values claims not yet incurred from it instead of from
incidence and continuance: `outgo[t] = A[t] × claim cost[t] × monthly benefit × infl[t]`. A policy takes the elimination and benefit period
nearest to its own, as in Step 3a. The claim reserve is still Step 6a's. Nothing is counted twice: the ALR covers claims incurred from each
valuation month on, the DLR those before it. A claim cost table does not know that claims end at the maturity age, so near that age it values
claims that the projection cuts short. A lump sum (critical illness) is valued from incidence whether or not there is a table.

The `illustrative` claim cost is a month's new claims times the months of benefit each is paid, on the statutory incidence and claim tables.
It neither discounts a claim's payments nor lets the benefit grow while they last. On the sample policies the reserve is within half a
percent of the one built up from incidence, and between 6% below it (benefits for life growing 5% a year) and 14% above (benefits for life
that do not grow).

**Ties back.** `test_claim_costs_are_what_the_statutory_claim_tables_come_to`;
`test_a_claim_cost_reserve_is_near_the_one_built_up_from_the_same_tables`; the workbook `amw.audit.ltc_reserve`.

**Code.** `_claim_cost_outgo` ([`projection/engine/reserving.py:159`](../src/amw/projection/engine/reserving.py#L159)).

---

## Step 7 — Present value

**Anchor.** [`projection/reserves.py:256`](../src/amw/projection/reserves.py#L256)

**Formula.** The value at each month $t$ of the cash flows from month $t$ on, with $v(t)$ the discount factor from the valuation date:

$$
\mathrm{PV}_t[\mathrm{cf}] = \frac{1}{v(t)}\sum_{u \ge t} \mathrm{cf}_u\, v(u)
$$

$v(t) = (1 + j)^{-t/12}$ at the basis's flat yearly rate, or from its rates by term.

**Code.** `pv_curve_2d` ([`projection/reserves.py:253`](../src/amw/projection/reserves.py#L253)); `DiscountCurve` ([`core/discount.py:31`](../src/amw/core/discount.py#L31)).

---

## Step 8 — Interest on the reserve and its increase

**Anchor.** [`projection/reserves.py:650`](../src/amw/projection/reserves.py#L650)

**Formula.**
```
investment_income[t] = total[t] × (v(t) / v(t+1) − 1)          the month's rate on the valuation curve
reserve_increase[t]  = total[t+1] − total[t]
```
This is the valuation interest on the liability's own. With assets behind the block, Step S3 has what they earn instead.

**Code.** `compute_reserves` ([`projection/reserves.py:590`](../src/amw/projection/reserves.py#L590)). **Output.** `investment_income`, `reserve_increase`.

---

## Step 9 — The result

**Anchor.** [`projection/engine/frame.py:27`](../src/amw/projection/engine/frame.py#L27)

- **A row a policy a month.** `_assemble_frame` ([`projection/engine/frame.py:25`](../src/amw/projection/engine/frame.py#L25)) lays the columns of every product out in rows:
  `ProjectionResult.frame`.
- **Totals.** `ProjectionResult.aggregate(by=[...])` ([`core/result.py`](../src/amw/core/result.py)). For a large block,
  `ProjectionEngine.project_segments` works batch by batch and keeps only the totals, over as many processor cores as asked for.
- **Reports.** `amw.reporting`: `annual_summary` (cash flows added up over the year, reserves at its end) and
  `present_values` ([`reporting/summary.py`](../src/amw/reporting/summary.py)). For a block of a company, Step C5 has them by year and by the features of its policies.

---

## Seeing the arithmetic

- **One policy, month by month:** `explain_projection_report` ([`projection/explain.py`](../src/amw/projection/explain.py)) lays the rates,
  new claims, recoveries and present values beside the engine's results for a long-term care or critical illness policy, and works out
  several figures again another way.
- **In Excel:** the [workbooks](guide.md) do the calculation again in live formulas from the inputs up: long-term care projections, the
  statutory reserve of a policy of any product, bond values, capital, statements and dividends.

---

# Life and annuity products — Steps 1b–6j

Whole life and deferred annuities go through the same Steps 0–9 with a few more, in the order of
`_project_life_batch` ([`projection/engine/life.py:744`](../src/amw/projection/engine/life.py#L744)): mortality from the SOA's published tables (Step 1b), chosen with the valuation interest by
the policy's year of issue (Step 1d); a benefit paid on every exit, and account values (Steps 2b and 2c); interest rates that move what
policyholders do (Step 1c); and statutory reserves valued a year at a time, CRVM for life insurance and CARVM for annuities (Steps 6d and 6e).
Whole life adds the Model #808 minimum cash value (Step 6g), the deficiency reserve (Step 6h) and VM-20's net premium reserve (Step 6i).
Deferred annuities add guarantee periods and renewals (Step 1e), VM-22's lapse formula (Step 1f), partial withdrawals with required minimum
distributions (Step 2d) and the Model #805 minimum rate (Step 6j). A product turns them on through its `PolicyValueTerms`.

## Step 1b — Select-and-ultimate and generational mortality

**Anchors.** [`core/mortality.py:112`](../src/amw/core/mortality.py#L112) (select and
ultimate) and [`core/mortality.py:233`](../src/amw/core/mortality.py#L233) (generational).

**What.** Look mortality up in the SOA's published tables, kept unchanged as XTbML files
under `inputs/tables/soa/` (`catalog.json` lists them): the 2017 CSO and the 2015 VBT
(select and ultimate), the 2012 IAR (the 2012 IAM Period table with Scale G2), the 1994 GAR
(the 1994 GAM Static table with Scale AA), Pri-2012 and Scale MP-2021.

**Formula.** A select-and-ultimate table with select period $S$ (25 years for the 2017 CSO
and the 2015 VBT), issue age $x$, policy year $k$:

$$
q = \begin{cases} q^{\text{sel}}_{[x]+k-1} & k \le S \\ q^{\text{ult}}_{x+k-1} & k > S \end{cases}
$$

with the ultimate rate also used for an issue age the select block does not cover, or a select
cell the table leaves blank; an age below the table's first is an error (the CSO tables by smoking
leave out children, who are valued on the composite one). A generational table projects a base table for year $B$ to
calendar year $Y$ with improvement rates $MI$ by age (Scale G2, Scale AA) or by age and year
(Scale MP-2021, its last year's rates held after 2037):

$$
q_x^{Y} = q_x^{B} \prod_{y=B+1}^{Y} \bigl(1 - MI_{x,y}\bigr)
$$

(the reciprocal product before $B$). The 2012 IAR rounds each $q_x^{2012+n}$ to three decimals
per 1,000, computed from the 2012 rate every year (VM-M Section 1.J: male 30 gives 0.741,
0.734, 0.726, not 0.727). The calendar year is the year of the valuation date plus the month
(`calendar_year_grid`), built only when a generational table asks for it; a valuation that
steps a year at a time uses the year each policy year starts in (`policy_year_grid`). Issue
age is read on the table's own age basis (ANB or ALB, as `catalog.json` records). A class
the table lacks (a gender of `U`, say) is an error, not a zero rate.

**Inputs.** `issue_age`, `policy_year`, `attained_age`, `valuation_date`, and the class
columns the set's manifest splits by (`gender`, `smoker_status`).

**Code.** `read_xtbml` and `SoaTableLibrary`
([`assumptions/soa.py`](../src/amw/assumptions/soa.py)) build `SelectUltimateTable`,
`ImprovementScale` and `GenerationalTable` ([`core/mortality.py`](../src/amw/core/mortality.py));
a manifest names them with a `"soa"` entry, which `BaseTableLibrary` reads
([`assumptions/tables.py`](../src/amw/assumptions/tables.py)). The `life` set uses the 2017 CSO
and 2015 VBT, the `annuity` set the 2012 IAR and the 2012 IAM Basic with Scale G2.
`provider.annual_rate_grid` serves the annual rates (before Step 1's monthly conversion).

**Output.** The annual mortality rate Step 1 converts to monthly `q`.

**Check.** `tests/test_life_mortality.py`: the rates equal the files' own text, the 2012 IAR
reproduces VM-M's worked example, and a generational table equals the base rate times the
improvement factors multiplied out by hand.

## Step 1c — Interest rates that move the credited rate, lapses and surrender value

**Anchors.** [`projection/engine/rate_sensitive.py:98`](../src/amw/projection/engine/rate_sensitive.py#L98)
(renewal crediting), [`projection/engine/rate_sensitive.py:161`](../src/amw/projection/engine/rate_sensitive.py#L161)
(market value adjustment) and [`projection/engine/rate_sensitive.py:199`](../src/amw/projection/engine/rate_sensitive.py#L199)
(dynamic lapse).

**What.** A deferred annuity's credited rate after its guarantee, its lapses and its
surrender value respond to market interest rates. The rates come from the basis's `market`
path (`MarketRates`, annual rates by month and tenor), which `amw.runner.market_rates` builds
from an economic scenario (Step S0). The rates drive the liability; nothing flows back.

**Formula.** With $M_t(\tau)$ the market rate at tenor $\tau$ years in month $t$ (straight line
between the quoted tenors, flat beyond them and after the last month):

- **Renewal crediting** (`RenewalCrediting`): the policy's `credited_rate` to the end of the
  guarantee in force; then, where each later guarantee starts (Step 1e),
  $c = \max(\text{min},\ M_t(\tau) - s)$, held to the end of that guarantee. $\tau$ is the rule's
  tenor for a contract renewing a year at a time, and the guarantee's length for one renewing
  for the same term.
- **Dynamic lapse** (`DynamicLapse`): with the gap $g_t = M_t(\tau) + s_c - c_t$ between the
  competitor's rate and the credited rate, $w_t \leftarrow w_t \times \min(\max(f(g_t), \text{floor}), \text{cap})$,
  $f$ the straight lines through the given (gap, factor) points; optionally only once the
  surrender charges have run off.
- **Market value adjustment** (`MarketValueAdjustment`): with $n$ the years left in the
  guarantee, $I$ the policy's `market_rate_at_issue` and $J = M_t(n)$ (or a fixed tenor),
  $MVA_t = \bigl((1 + I)/(1 + J + k)\bigr)^{n} - 1$ while $n > 0$, else 0, and 0 in an expiry
  window (Step 1e) and on a contract whose `has_mva` is 0. A new guarantee of the same length
  takes $I$ from the market when it starts; a rate declared for a year has none. It multiplies
  the account value in the cash surrender value (Step 2c), which never falls below the
  nonforfeiture minimum. CARVM (Step 6e) values the adjustment at each later anniversary
  with the market rates held at their values on the anniversary it is valued at.

A product with any of these terms and a basis with no market path is an error.

**Inputs.** `Basis.market`; `credited_rate`, `minimum_credited_rate`,
`guarantee_period_years`, `renewal`, `market_rate_at_issue`, `has_mva`.

**Code.** `_credited_rates_by_year`, `_dynamic_lapse_factor`, `_market_value_adjustment_grid`,
`_carvm_adjustment_by_year` ([`engine/rate_sensitive.py`](../src/amw/projection/engine/rate_sensitive.py));
the terms in [`engine/terms.py`](../src/amw/projection/engine/terms.py); `MarketRates`
([`core/market.py`](../src/amw/core/market.py)).

**Output.** The credited rate Step 2c credits, the lapse rate Step 2 uses, the adjustment in
`cash_surrender_value`.

**Check.** `tests/test_rate_sensitive.py`: the renewed rate is the market rate less the spread,
floored and held for the year; each lapse is the base rate times the factor for its gap; the
cash value carries the adjustment during the guarantee and none after; CARVM is smaller when
rates are higher.

## Step 1d — The valuation standard by year of issue

**Anchors.** [`core/mortality.py:287`](../src/amw/core/mortality.py#L287) (the table for the
issue year), [`assumptions/soa.py:251`](../src/amw/assumptions/soa.py#L251) (a manifest's
`"by_issue_year"` entry), [`assumptions/valuation_interest.py:36`](../src/amw/assumptions/valuation_interest.py#L36)
(the interest rate), [`projection/engine/life.py:338`](../src/amw/projection/engine/life.py#L338)
(VM-20 from its first issue year), [`projection/engine/life.py:357`](../src/amw/projection/engine/life.py#L357)
(VM-22 from its own) and [`core/model_point.py:296`](../src/amw/core/model_point.py#L296) (the month of issue).

**What.** A policy is valued all its life on the standard of its year of issue: the
mortality table, the valuation and nonforfeiture interest rates, and whether VM-20 (life) or
VM-22 (annuities) applies.

**Formula.** The issue year is the year of the policy's `issue_date`, else of its `valuation_date` less
its `duration_months`. The `life` set's statutory mortality is the 2001 CSO (select and ultimate,
ANB) for issues through 2019 and the 2017 CSO from 2020, when it became mandatory (VM-20
Section 3.C.1, VM-02 Section 4.A); `composite` takes each table's composite (unismoke) rates.
Each band's table is read only at the policies it covers. The valuation rate is the policy's
`valuation_interest_rate`, else the set's `interest_by_issue_year.csv` row for its issue year
whose `max_guarantee_years` is the shortest at least the guarantee duration (the years to
maturity), else the basis's flat rate; the nonforfeiture rate likewise from
`nonforfeiture_rate` (Step 6g). The method: a policy whose `valuation_method` is the basis's
default CRVM, issued in or after the basis's `vm20_from_issue_year` (the `life` set: 2020), is
valued under VM-20 (Step 6i), unless the basis sets `life_pbr_exempt` (the Life PBR Exemption,
Valuation Manual Section II, Subsection 1.G) or the model point names its own
`valuation_method`.

A deferred annuity's rate comes from the `annuity` set's table (New York DFS, Table D: issue
year basis, cash settlement options), by issue year, guarantee duration (its
`guarantee_period_years`) and plan type (Model #820 Section 4b.C(1)(c)(v)). The plan type is
its `valuation_plan_type`; else B with a market value adjustment, which ends with the
guarantee, and C with a fixed surrender charge only. The rate is not set again when a
guarantee renews. AG 33 Section 4 sets a rate for each benefit: here the surrender benefit's
rate values the whole stream, which holds more for the death benefits, whose plan type A
rate is higher.

An annuity issued in or after the basis's `vm22_from_issue_year` (the `annuity` set: 2029, when
the Valuation Manual's three-year transition ends; 2026 for a company that adopts VM-22 early)
is valued under VM-22, whose stochastic reserve is not built, so it is an error unless CARVM
still applies: the basis's `annuity_pbr_exempt` (Section II, Subsection 2.D) or
`vm22_exclusion_test_passed` (VM-22 Section 7), or a model point's own `valuation_method`. A
payout group annuity (Steps P1–P9) is checked the same way for its own formula reserve. Its
group needs the stochastic exclusion ratio or demonstration test: VM-22 Section 7.B does not
allow an actuary's certification for pension risk transfer business.

**Inputs.** `issue_date` or `valuation_date` and `duration_months`; `valuation_interest_rate`,
`nonforfeiture_rate`, `valuation_method`, `valuation_plan_type`, `has_mva`,
`guarantee_period_years`; the manifest's `"by_issue_year"` mortality,
`"interest_by_issue_year"`, `"vm20_from_issue_year"`, `"life_pbr_exempt"`,
`"vm22_from_issue_year"`, `"annuity_pbr_exempt"` and `"vm22_exclusion_test_passed"`.

**Code.** `issue_years` ([`core/model_point.py`](../src/amw/core/model_point.py)),
`IssueYearTable` ([`core/mortality.py`](../src/amw/core/mortality.py)), `SoaTableLibrary.from_spec`
([`assumptions/soa.py`](../src/amw/assumptions/soa.py)), `interest_by_issue_year` and
`rate_by_issue_year` ([`assumptions/providers.py`](../src/amw/assumptions/providers.py),
[`assumptions/valuation_interest.py`](../src/amw/assumptions/valuation_interest.py));
`_valuation_rate`, `_guarantee_duration`, `_plan_type`, `_vm20_methods`, `_under_vm22` ([`engine/life.py`](../src/amw/projection/engine/life.py)).

**Output.** The mortality Step 1 reads, the rate Steps 6d and 6g discount at, the method Step 6
holds.

**Check.** `tests/test_whole_life.py`: the `life` set's rates equal the 2001 CSO file for a
2016 issue and the 2017 CSO file for a 2021 issue; the rates by issue year and guarantee
duration; the method switches to VM-20 at 2020, but not under the exemption or a named method.
`tests/test_myga.py`: the plan type follows the contract; VM-22 issues
are refused without a flag.

## Step 1e — Guarantee periods, renewals and surrender charges

**Anchor.** [`projection/engine/guarantee_periods.py:111`](../src/amw/projection/engine/guarantee_periods.py#L111)

**What.** Which guarantee a deferred annuity is in each policy year, and the surrender charge
that year.

**Formula.** With $G$ the contract's `guarantee_period_years` and $c$ its completed policy
years:

- `renewal` = `"annual"` (the default): one guarantee of $G$ years, then a rate declared for a
  year at a time. The charge is the schedule's year $c + 1$, and does not start again.
- `renewal` = `"same_term"`: guarantee $k = \lfloor c/G \rfloor$ runs from year $kG$ to $(k+1)G$,
  and the charge is the schedule's year $c - kG + 1$: the charges, the credited rate and the
  market value adjustment (Step 1c) start again.

The product's `surrender_charges` are one schedule, or one for each guarantee period. With
`expiry_window`, a surrender in the first month after a guarantee expires, or in the last month
before, pays the whole account value, with no charge and no adjustment (the 30-day window; a
contract renewing a year at a time has it once, after its first guarantee).

**Inputs.** `guarantee_period_years`, `renewal`; the product's `surrender_charges` and
`expiry_window`.

**Code.** `_guarantee_periods`, `_surrender_charge_grid`
([`engine/guarantee_periods.py`](../src/amw/projection/engine/guarantee_periods.py)).

**Output.** The guarantee, charge and window by policy year, which Steps 1c, 1f, 2c, 2d and 6e read.

**Check.** `tests/test_myga.py`: the periods, charges and windows of each design by hand; the
cash value equals the account value in the window and carries the new charge the month after.

## Step 1f — VM-22's standard projection lapses

**Anchors.** [`projection/engine/rate_sensitive.py:218`](../src/amw/projection/engine/rate_sensitive.py#L218)
(where a month falls in the table), [`projection/engine/rate_sensitive.py:255`](../src/amw/projection/engine/rate_sensitive.py#L255)
(the formula) and [`projection/engine/rate_sensitive.py:289`](../src/amw/projection/engine/rate_sensitive.py#L289)
(the year after an expiry).

**What.** The full surrender rate of a fixed deferred annuity without living benefits
(Valuation Manual VM-22 Section 6.C.5), for a product whose `dynamic_lapse` is
`StandardProjectionLapse`.

**Formula.** A year,

$$
w = \min\Bigl(90\%,\ \max\bigl(0.5\%,\ b \times g + R \times \max(0,\ 1 - 5(1 - CSV/AV))\bigr)\Bigr)
$$

- $b$ is Table 6.5's base rate (the `annuity` set's `lapse.csv`), by policy years since the
  surrender charges ended and by the guarantee: a year or less, longer and still running, or
  just expired. The year after an expiry is placed by the schedule that ended with it.
- $g$ is 1.25, 1.00 or 0.70 for a guaranteed minimum rate up to 1%, up to 2.5%, or above.
- $R = \pm 1.25\,\Delta^{X}/100$ with $\Delta$ in percentage points: up by how far the credited
  rate is below the competitor's less 50 basis points, down by how far it is above the
  competitor's; $X$ = 2 during the surrender charges and 2.5 after. $R = 0$ while a market
  value adjustment applies.
- The competitor pays the Treasury rate at 5, 7 or 10 years, for a guarantee under 5, under 7,
  or 7 years and over, plus 0.65% (the corporate spread, an assumption: half A, half AA); under
  2 years, the 3-month rate if that is higher.

A month's rate is $1 - (1 - w)^{1/12}$. The year after a guarantee longer than a year expires
has its whole rate in its first month, when the window is open, and none in the other eleven.
A stress on lapses scales the result.

**Inputs.** The basis's `lapse` table and `market`; `minimum_credited_rate`; Step 1c's credited
rate, Step 1e's guarantees, Step 2c's $CSV/AV$ at the end of the month.

**Code.** `_lapse_table_axes`, `standard_projection_surrender_rate`,
`_standard_projection_lapse` ([`engine/rate_sensitive.py`](../src/amw/projection/engine/rate_sensitive.py)).

**Output.** The lapse rate Step 2 uses.

**Check.** `tests/test_myga.py`: the base rates equal the Valuation Manual's Examples 1 and 2
for contract years 1 to 7; each factor, the buffer, both powers, the loss at surrender and the
two limits by hand. Its Example 3 (a 1-year guarantee, 3-year charges, then a 2-year guarantee)
has no counterpart among the two renewal designs.

## Step 1g — A stress on lapses from a given month

**What.** The lapse stresses of the Bermuda capital requirement (Step B5), on a basis with a
`lapse_stress` (`LapseStress`; none by default). It works on the annual base rate, so VM-22's
formula (Step 1f) adds what interest rates do on top of the stressed rate. An overlay
(`Basis.stressed`) scales the monthly rate after the formula instead.

**Formula.** From the stress's first month on, the annual lapse rate and the share of the account
value withdrawn become

$$
w' = \min(w \times \text{multiple},\ 100\%)
$$

With a mass lapse, the lapse rate for 12 months is $\min(\max(3w,\ \text{floor}),\ 100\%)$ in place of
the policy's own, whatever interest rates do; the policies left then go back to their own rates.
A month's rate is $1 - (1 - w')^{1/12}$. A required minimum distribution is not stressed.

**Inputs.** `Basis.lapse_stress`; the model point's `mass_lapse_floor` (0 when blank).

**Code.** [`projection/engine/active.py:110`](../src/amw/projection/engine/active.py#L110) and [`projection/engine/active.py:129`](../src/amw/projection/engine/active.py#L129), used by
Steps 1, 1f and 2d.

**Output.** The lapse rate Step 2 uses, and the withdrawals of Step 2d.

**Check.** `tests/test_bscr.py`: the stressed rates by hand, before and after the stress begins, with
the floor on both sides; an annuity's lapses move by less than 40% where the market adds to them.

## Step 2b — The benefit paid on each exit

**Anchors.** [`projection/engine/policy_values.py:388`](../src/amw/projection/engine/policy_values.py#L388)
(exit benefits) and [`projection/engine/life.py:187`](../src/amw/projection/engine/life.py#L187)
(net cash flow).

**What.** Pay each life that leaves the benefit its contract gives: the death benefit, the
cash surrender value on a lapse, and the maturity benefit to the lives still in force at
the maturity age; partial withdrawals come out of the account value.

**Formula.** With $A_t$ the lives in force at the start of month $t$ (Step 2), $q_t$ and
$w_t$ the monthly mortality and lapse rates, and per-policy values from Step 2c:

$$
\mathrm{DB}^{\$}_{t+1} = A_t\,q_t\,DB_{t+1}, \qquad
\mathrm{SB}^{\$}_{t+1} = A_t\,w_t\,CSV_{t+1}, \qquad
\mathrm{MB}^{\$}_{t} = M_t\,MB_t, \qquad
\mathrm{PW}^{\$}_t = A_t\,PW_t
$$

so a death or lapse during month $t$ is paid at its end, the start of month $t+1$, at that
month's values (a lapse in the last month before the maturity age, at the value at that age); $M_t$ are the lives maturing at the start of month $t$ (Step 2). $DB$ is the
face amount, the account value, or the greater of the two; $MB$ the face amount (an
endowment), the account value, or nothing (`PolicyValueTerms`). Exits in the last month are
paid after the projection ends. Then

$$
\text{net}_t = \text{premium}_t - \mathrm{DB}^{\$}_t - \mathrm{SB}^{\$}_t - \mathrm{MB}^{\$}_t - \mathrm{PW}^{\$}_t - \text{expenses}_t
$$

where premium includes each new policy's `single_premium` at month 0.

**Inputs.** `face_amount`, `single_premium`, `annual_premium`, `premium_paying_years`,
`maturity_age`; Step 2's $A$, $q$, $w$ and maturities; Step 2c's values.

**Code.** `_exit_benefits` ([`engine/policy_values.py`](../src/amw/projection/engine/policy_values.py));
`_life_streams` and `_project_life_batch` ([`engine/life.py`](../src/amw/projection/engine/life.py)),
which `ProjectionEngine._project_chunk` calls for a product with `policy_terms`.

**Output.** `death_benefit`, `surrender_benefit`, `maturity_benefit`, `partial_withdrawal`,
`net_cash_flow`.

**Check.** `tests/test_life_annuity.py`: each benefit lands a month after the exits it pays
for, and maturities pay every life left at the maturity age.

## Step 2c — Account values and cash surrender values

**Anchors.** [`projection/engine/policy_values.py:317`](../src/amw/projection/engine/policy_values.py#L317)
(account value) and [`projection/engine/policy_values.py:349`](../src/amw/projection/engine/policy_values.py#L349)
(cash surrender value).

**What.** Roll each policy's account value forward month by month, and work out what a
surrender pays.

**Formula.** Per policy, with deposits $d_t$ (premium, and the single premium at issue),
partial withdrawals $PW_t$ (Step 2d) and annual credited rate $c_t$ (the policy's
`credited_rate`, never below its `minimum_credited_rate`; Step 1c when the credited rate
renews):

$$
AV_{t+1} = (AV_t + d_t - PW_t)\,(1 + c_t)^{1/12}
$$

Interest credited is $(AV_t + d_t - PW_t)\bigl((1 + c_t)^{1/12} - 1\bigr)$. Then

$$
CSV_t = \max\bigl(AV_t\,(1 - SC_t)\,(1 + MVA_t),\; NF_t,\; 0\bigr)
$$

with $SC_t$ the surrender charge of the policy year month $t$ falls in (Step 1e), $MVA_t$ the market
value adjustment (Step 1c) and $NF_t$ the Model #805 minimum nonforfeiture amount, when the
product applies it: 87.5% of each premium, less partial withdrawals and $50 at the start of
each contract year, accumulated at the Model #805 rate (Step 6j). For a policy already in
force with no `nonforfeiture_amount`, the amount is built up from its `single_premium` since
issue, with no withdrawals. A product with a cash value table pays
$CSV_t = \text{face} \times (cv_c + (cv_{c+1} - cv_c)\,m/12)$ instead, a straight line between
the values per 1 of face at the anniversaries ($c$ completed policy years, $m$ months since
the last; $cv_0 = 0$).

**Inputs.** `account_value` (each policy in force at the valuation date needs one),
`single_premium`, `credited_rate`, `minimum_credited_rate`, `nonforfeiture_rate`,
`nonforfeiture_amount`, `face_amount`; the product's `surrender_charges`, `free_withdrawal`,
`nonforfeiture_minimum`, `cash_values`.

**Code.** `_project_policy_values` ([`engine/policy_values.py`](../src/amw/projection/engine/policy_values.py)).

**Output.** `account_value`, `cash_surrender_value` (balances of the policies in force at the
start of each month, before its premium) and `interest_credited`.

**Check.** `tests/test_life_annuity.py`: the account value rolls forward,
$AV_{t+1} = AV_t + \text{premium}_t + \text{interest}_t - PW_t - \mathrm{DB}^{\$}_{t+1} - \mathrm{SB}^{\$}_{t+1} - \mathrm{MB}^{\$}_{t+1}$
when every benefit is the account value; the cash value carries each year's charge and never
falls below the nonforfeiture minimum. `tests/test_myga.py`: the sample block's account values
roll forward to the cent.

## Step 2d — Partial withdrawals and required minimum distributions

**Anchors.** [`projection/engine/policy_values.py:146`](../src/amw/projection/engine/policy_values.py#L146) (the
withdrawal share) and [`assumptions/required_distributions.py:43`](../src/amw/assumptions/required_distributions.py#L43)
(the required distribution).

**What.** What an annuity owner takes out each month without surrendering.

**Formula.** With $r$ the basis's `partial_withdrawal` rate (a share of the account value a year,
times any multiple of it; none without that table), $f$ the free withdrawal share and $T$ the IRS Uniform Lifetime
distribution period at the attained age $x$,

$$
a_t = \max\bigl(\min(r, f),\ 1/T(x)\bigr), \qquad PW_t = (AV_t + d_t)\,\bigl(1 - (1 - a_t)^{1/12}\bigr)
$$

The cap $f$ applies in the months a surrender would pay a charge or a market value adjustment.
The second term applies to a `tax_qualified` contract from the age its owner's distributions
must start: 72 for births through 1950, 73 for 1951-1959, 75 from 1960 (26 CFR 1.401(a)(9)-2).
It bears no charge. The `annuity` set's rates are VM-22's Tables 6.2 and 6.3, by attained age
and tax status, for contracts without living benefits.

**Simplifications.** The distribution is a twelfth part each month of the account value then, not
of the value at the prior year end; the owner is the annuitant, and the spouse is not more than
10 years younger. The rule for births in 1959 is the one the IRS proposed in July 2024.

**Inputs.** `tax_qualified`; `date_of_birth`, else the year of issue less `issue_age`; the
assumption set's `partial_withdrawal` and `"uniform_lifetime"` tables; `free_withdrawal`.

**Code.** `_withdrawal_share_grid` ([`engine/policy_values.py`](../src/amw/projection/engine/policy_values.py));
`required_distribution_share` ([`assumptions/required_distributions.py`](../src/amw/assumptions/required_distributions.py)).

**Output.** `partial_withdrawal`; the account value Step 2c rolls forward.

**Check.** `tests/test_myga.py`: the withdrawal is the table's rate, or the required
distribution when it is more; the free share caps the first and not the second; the starting age
by year of birth.

## Step 6d — Curtate life reserves: net level premium, preliminary term, CRVM

**Anchors.** [`projection/statutory.py:218`](../src/amw/projection/statutory.py#L218)
(preliminary term), [`projection/statutory.py:225`](../src/amw/projection/statutory.py#L225)
(CRVM), [`projection/statutory.py:445`](../src/amw/projection/statutory.py#L445)
(held between anniversaries) and [`projection/statutory.py:481`](../src/amw/projection/statutory.py#L481)
(deferred premium asset).

**What.** The statutory reserve for life insurance, valued a year at a time from issue
(Standard Valuation Law, Model #820 Section 5), per 1 of face.

**Formula.** On the reserve basis's annual mortality $q_k$ for policy year $k+1$ (Steps 1b and
1d; no lapses), the policy's valuation interest rate $i$ ($v = 1/(1+i)$; Step 1d), $n$ years to
maturity and $m$ premium years: $A_t = v(c\,q_t + p_t A_{t+1})$ with $A_n$ the endowment, and
$\ddot a_t = 1 + v p_t \ddot a_{t+1}$ while premiums are due. $c = i/\delta$, $\delta = \ln(1+i)$,
values each death benefit as paid when the death happens rather than at the end of the year
(deaths spread evenly through the year): the basis's `immediate_payment_of_claims` (on by
default; VM-20 Section 3.C.4 requires it in the net premium reserve), else $c = 1$. Net premiums:

- net level premium: $\beta = A_0/\ddot a_0$;
- $k$-year preliminary term: $c\,v q_j$ in years $j < k$, then $\beta = A_k/\ddot a_k$;
- CRVM: $E = \max\bigl(\min(A_1/\ddot a_1,\ \beta^{19}_{x+1}) - c\,v q_0,\ 0\bigr)$, where $A_1/\ddot a_1$ is the
  full preliminary term renewal premium and $\beta^{19}_{x+1}$ the 19-pay whole life net premium
  at the issue age plus one (select from that age); $\beta^* = (A_0 + E)/\ddot a_0$ each year, with
  $\beta^* - E$ in the first. Uncapped, CRVM is full preliminary term.

Terminal reserves $_tV = \max(A_t - PVP_t, 0)$, with $PVP_t$ the value of the net premiums
still due. Each month the basis's `reserve_timing` holds, at the start of the month before
that month's premium, with $c$ completed policy years, $f$ the share of the year gone, and
the policy's `premium_mode` $M$ (payments a year, Step 5b):

| timing | reserve per 1 of face |
| --- | --- |
| `mean` (default) | $\tfrac12(_cV + \pi_{c+1} + {}_{c+1}V)$ |
| `mid_terminal` | $\tfrac12(_cV + {}_{c+1}V) + \text{UPR}$ |
| `interpolated` | $(1-f)\,{}_cV + f\,{}_{c+1}V + \text{UPR}$ |

$\text{UPR} = \tfrac{\pi_{c+1}}{M}\cdot\tfrac{k - r}{k}$ is the unearned part of the last modal net
premium, $k = 12/M$ months to a modal period and $r$ months into it ($\text{UPR} = 0$ when
$r = 0$: the premium due that month is not yet paid). Beside a mean reserve, which counts the
whole year's net premium as paid, the **deferred premium asset** holds the net premiums of the
policy year still to come:

$$
\text{DPA}_t = \frac{\pi'_{c+1}}{M}\,\Bigl(M - \Bigl\lceil \tfrac{m}{k} \Bigr\rceil\Bigr) \times \text{face} \times A_t
$$

with $m$ months since the anniversary and $\pi' = \min(\pi, G)$, never more than the gross
premium $G$ per 1 of face (Step 6h); `mid_terminal` and `interpolated` hold none.
$\text{ALR}_t = \text{reserve per 1} \times \text{face} \times A_t$. The life products' claim
reserve is the exit benefits due and paid at the start of the month (deaths and surrenders of
the month before, and maturities), so each death is reserved for in the month it happens:
$\text{DLR}_t = \mathrm{DB}^{\$}_t + \mathrm{SB}^{\$}_t + \mathrm{MB}^{\$}_t$. The total is
$\text{ALR} + \text{DLR} + \text{deficiency}$ (Step 6h). Investment income and the reserve
increase run on the reserve net of the deferred premium asset, $V = \text{total} - \text{DPA}$:
$V_t\,((1+i)^{1/12} - 1)$ and $V_{t+1} - V_t$.

**Inputs.** The reserve basis's mortality and `valuation_method` (`life` set: CRVM),
`reserve_timing` and `immediate_payment_of_claims`; the valuation interest rate (Step 1d),
`face_amount`, `annual_premium`, `premium_mode`, `premium_paying_years`, `maturity_age`.

**Code.** `curtate_life_reserves`, `insurance_and_annuity`, `immediate_claims_factor`,
`held_between_anniversaries` and `deferred_premium`
([`projection/statutory.py`](../src/amw/projection/statutory.py)); `_valuation_reserves`,
`_curtate_life_held` and `_life_reserve_columns` ([`engine/life.py`](../src/amw/projection/engine/life.py)).

**Output.** `active_life_reserve`, `disabled_life_reserve`, `deficiency_reserve`,
`total_reserve`, `deferred_premium_asset`, `investment_income`, `reserve_increase`.

**Check.** `tests/test_life_annuity.py`: every method satisfies
$(_tV + \pi_{t+1})(1+i) = q_t + p_t\,{}_{t+1}V$ year by year; CRVM equals full preliminary term
until the 19-pay cap binds (10-pay life), and then has the capped allowance; the timings and the
deferred premium asset by mode on hand-worked cases; the projection's reserve is the mean
reserve per 1 times face times lives, and its items tie to the reserve net of the deferred
premium asset. `tests/test_whole_life.py`: with no maturity benefit every method's reserve
scales by $i/\delta$.

## Step 6e — CARVM for deferred annuities

**Anchors.** [`projection/statutory.py:358`](../src/amw/projection/statutory.py#L358) (the walk) and
[`projection/engine/life.py:589`](../src/amw/projection/engine/life.py#L589) (the reserve held).

**What.** The statutory reserve for a deferred annuity (Model #820 Section 5a, AG 33): the
greatest present value of the guaranteed benefits, over every year the policyholder could
surrender in and every blend with the free partial withdrawals.

**Formula.** At an anniversary $j$, from the account value then, the guaranteed values run a
year at a time: $AV_{s+1} = AV_s(1 + g_s)$ at the rate credited at $j$ to the end of the
guarantee in force, then the `minimum_credited_rate`. A surrender pays
$X_s = (1 - SC_s)(1 + MVA_s)$ of the account value; the share $f$ the contract lets out free
bears neither, so when $X_s < 1$

$$
CSV_s = \max\bigl(AV_s\,[X_s + f\,(1 - X_s)],\ NF_s,\ 0\bigr), \qquad NF_{s+1} = (NF_s - 50)(1 + r_s)
$$

Later guarantees have the contract's charges and no adjustment, and each expiry window is a year
the whole account value can be taken (Step 1e). Backwards from maturity, with $K$ the value of
keeping the contract,

$$
R_{\text{mat}} = AV_{\text{mat}}, \qquad K_s = v\,(q_s\,DB_{s+1} + p_s\,R_{s+1}), \qquad
R_s = \max\bigl(CSV_s,\ K_s,\ f\,AV_s + (1 - f)\,K_s\bigr), \qquad \text{CARVM}_j = R_j
$$

with death benefits valued on the valuation mortality $q$ (as AG 33 requires) and no lapses.
The values are in proportion to the account value while the nonforfeiture minimum does not
bind, so this is the largest present value over every blend of free withdrawals and a surrender.
No further premiums are valued. As a share of the account
value, $F_j = \text{CARVM}_j / AV_j$, it is held between anniversaries by the reserve timing
(with no net premium, `mean` and `mid_terminal` both give $\tfrac12(F_c + F_{c+1})$; where a new
guarantee starts at $c + 1$, $F_{c+1}$ is taken without its rate, which was not yet promised), and

$$
\text{ALR}_t = \max\bigl(F \times \text{the account value in force},\ \text{the cash surrender value in force}\bigr)
$$

since a surrender on the valuation date is one of the choices. A policy in force partway through
a policy year at the valuation date has its first anniversary's value computed on its account
value at the valuation date. The claim reserve, investment income and reserve increase are as in
Step 6d.

**Inputs.** The reserve basis's mortality (`annuity` set: the 2012 IAR) and `valuation_method`
(CARVM); the valuation rate (Step 1d), `credited_rate`, `minimum_credited_rate`,
`guarantee_period_years`, `renewal`, `maturity_age`; Step 1e's charges and windows, Step 2c's
account values, Step 6j's rate.

**Code.** `carvm_reserve` ([`projection/statutory.py`](../src/amw/projection/statutory.py));
`_carvm_alr` ([`engine/life.py`](../src/amw/projection/engine/life.py)).

**Output.** The reserve columns, as Step 6d.

**Check.** `tests/test_life_annuity.py`: the backward walk equals the greatest present value over
surrender at each anniversary, found by brute force; once the guarantee ends with the minimum
rate below the valuation rate, the reserve is the account value. `tests/test_myga.py`: with free
withdrawals it equals the greatest value over every blend of a withdrawal or none each year and a
surrender, by brute force; the reserve is never below the cash surrender value.

## Step 6g — Minimum cash values (Model #808)

**Anchors.** [`projection/statutory.py:303`](../src/amw/projection/statutory.py#L303) (the
adjusted premium method) and [`projection/statutory.py:99`](../src/amw/projection/statutory.py#L99)
(the nonforfeiture interest rate).

**What.** The cash value a `"nonforfeiture_minimum"` surrender value pays on a lapse: the
minimum of the Standard Nonforfeiture Law for Life Insurance, by the adjusted premium method.

**Formula.** Per 1 of face, on the statutory mortality (Step 1d) and the nonforfeiture interest
rate, deaths paid at the end of the year (Section 7), $A_t$ and $\ddot a_t$ as in Step 6d with
$c = 1$:

$$
P^{NF} = \frac{A_0}{\ddot a_0}, \qquad
E = 0.01 + 1.25\,\min(P^{NF},\ 0.04), \qquad
P' = \frac{A_0 + E}{\ddot a_0}, \qquad
CV_t = \max(A_t - P'\,\ddot a_t,\ 0)
$$

(Sections 5c-A and 3A): the present value of the adjusted premiums is the present value of the
benefits plus the first-year expense allowance. Once premiums are paid up $\ddot a_t = 0$ and
$CV_t = A_t$ (Section 3D). Between anniversaries the cash value runs in a straight line, times
`face_amount`. The nonforfeiture rate is the policy's `nonforfeiture_rate`, else the set's
table by issue year (Step 1d), else 125% of the valuation rate rounded to the nearer 1/4 of 1%
(an exact halfway up), never below 4% for issues before 2017 (Model #808 Section 5c-I(1)) nor,
from 2017, below the Section 7702 accumulation test minimum rate when given (VM-02 Section 3).
The minimum is figured on the basis itself, or its reserve basis, whichever is statutory. A
product's own `cash_values` table is checked against it, with a warning where it falls short.

**Inputs.** The statutory mortality; `nonforfeiture_rate` or the set's table; `face_amount`,
`premium_paying_years`, `maturity_age`.

**Code.** `minimum_cash_values` and `nonforfeiture_interest_rate`
([`projection/statutory.py`](../src/amw/projection/statutory.py)); `_minimum_cash_values`,
`_nonforfeiture_interest`, `_check_cash_value_table` ([`engine/life.py`](../src/amw/projection/engine/life.py));
`_anniversary_value_grid` ([`engine/policy_values.py`](../src/amw/projection/engine/policy_values.py)).

**Output.** `cash_surrender_value`, and the `surrender_benefit` it pays.

**Check.** `tests/test_whole_life.py`: $P'\,\ddot a_0 = A_0 + E$; the cash value rolls forward,
$(CV_t + P')(1+i) = q_t + p_t\,CV_{t+1}$; a paid-up policy's cash value is the net single
premium; the projection pays it on each lapse; the published New York nonforfeiture rates from
1982 follow from the valuation rates.

## Step 6h — Deficiency reserves

**Anchors.** [`projection/statutory.py:259`](../src/amw/projection/statutory.py#L259) (quantity A)
and [`projection/engine/life.py:490`](../src/amw/projection/engine/life.py#L490) (the reserve held).

**What.** The reserve a policy needs on top of its basic reserve when its gross premium is less
than the valuation net premium (Model #820 Section 8; Model #830 Section 5B).

**Formula.** With $G$ the `annual_premium` per 1 of face, quantity A is the basic reserve
recalculated with $\pi'_k = \min(\pi_k, G)$ in place of each year's net premium, on the same
mortality, interest and benefits: $_tV' = \max(A_t - PVP'_t, 0)$. Held by the same timing, the
deficiency reserve is

$$
\text{deficiency}_t = \max(\text{held}'_t - \text{held}_t,\ 0) \times \text{face} \times A_t
$$

for net level premium, preliminary term and CRVM; for a level net premium above $G$ every year,
$_tV' - {}_tV = (\pi - G)\,\ddot a_t$. Not covered: Model #830's X factors (the deficiency is
figured on 100% of the valuation mortality) and excluding a level policy fee from $G$
(Section 5D). A policy with no `annual_premium` (a single premium) holds none; VM-20's net
premium reserve holds none (Step 6i).

**Inputs.** `annual_premium`, `face_amount`; Step 6d's reserves.

**Code.** `gross_premium_reserves` ([`projection/statutory.py`](../src/amw/projection/statutory.py));
`_curtate_life_held` ([`engine/life.py`](../src/amw/projection/engine/life.py)).

**Output.** `deficiency_reserve` (in `total_reserve`).

**Check.** `tests/test_whole_life.py`: the deficiency is $(\pi - G)\,\ddot a_t$ and equals a
brute-force sum of the shortfalls; a premium above the net premium needs none; the projection
holds quantity A less the basic reserve.

## Step 6i — VM-20's net premium reserve

**Anchors.** [`projection/engine/life.py:479`](../src/amw/projection/engine/life.py#L479) (the
NPR and its floor).

**What.** The minimum reserve of a whole life policy issued under VM-20 (Step 1d), when the
group passes the exclusion tests.

**Formula.** VM-20's "all other" category values whole life by the VM-A/VM-C basic reserve on
the VM-20 mortality (Section 3.B.6): CRVM on the 2017 CSO at the valuation rate, with immediate
payment of claims always on (Section 3.C.4). Held by the basis's timing, per policy, it is never
less than the greater of the cash surrender value and the cost of insurance to the next paid-to
date (Section 3.D.1), compared net of the deferred premium asset:

$$
\text{NPR}_t = \text{DPA} + \max\bigl(\text{held} - \text{DPA},\ CV_t,\ \text{face}\cdot q_{c+1}/M\bigr)
$$

times the lives in force; no deficiency reserve. Not covered: the exclusion tests (Section 6) and
the deterministic and stochastic reserves (Sections 4 and 5).

**Inputs.** As Step 6d; `cash_surrender_value` (Step 6g); `annual_premium`, `count`.

**Code.** `_curtate_life_held` ([`engine/life.py`](../src/amw/projection/engine/life.py)).

**Output.** `active_life_reserve` for the VM-20 policies.

**Check.** `tests/test_whole_life.py`: the NPR is the cash value plus the deferred premium
asset when a cash value of the whole face binds, and never below the cash value otherwise.

## Step 6j — The Model #805 minimum rate

**Anchor.** [`projection/statutory.py:79`](../src/amw/projection/statutory.py#L79)

**What.** The interest rate a deferred annuity's minimum nonforfeiture amount accumulates at
(Model #805 Section 4B), and the default for its guaranteed minimum credited rate.

**Formula.** With $T_5$ the 5-year Treasury constant maturity yield in the month before issue,

$$
r = \min\bigl(3\%,\ \max(\ell,\ \mathrm{round}_{0.05\%}(T_5) - 1.25\%)\bigr)
$$

$\ell$ = 0.15% from 2021 and 1% before. A contract that renews for the same term sets it again when
each new guarantee starts: from the past yields up to the valuation date, from the scenario's
`market` path after it. CARVM (Step 6e) uses 0.15% after the guarantee in force, the least
such a contract promises. The policy's `nonforfeiture_rate` replaces all of this when given; a
blank `minimum_credited_rate` takes the rate at issue.

**Inputs.** `issue_date`, or `valuation_date` and `duration_months`; `nonforfeiture_rate`,
`minimum_credited_rate`, `renewal`; `inputs/economic/history/treasury_constant_maturity.csv`
(a month up to 15 months past its end takes its last yield, as Section 4B allows).

**Code.** `annuity_nonforfeiture_rate` ([`projection/statutory.py`](../src/amw/projection/statutory.py));
`_nonforfeiture_rates_by_year`, `_with_minimum_rate`
([`engine/policy_values.py`](../src/amw/projection/engine/policy_values.py)); `treasury_rate`
([`assumptions/treasury.py`](../src/amw/assumptions/treasury.py)).

**Output.** The nonforfeiture amount in Step 2c's cash value and Step 6e's reserve.

**Check.** `tests/test_myga.py`: the rounding, the cap and both floors; a 2021 issue's rate is
the 0.15% floor and its 2024 renewal's the 3% cap.

---

# Payout annuities — Steps P1–P9

A product with `Product.payout_terms` (pension risk transfer, `prt`) pays an income to a
census of members, one row a certificate. It has no account value and nothing to surrender,
so it runs its own steps, numbered **P1–P9**, in place of Steps 1–6.
`_project_payout_batch` ([`projection/engine/payout.py:170`](../src/amw/projection/engine/payout.py#L170)) runs them in order.
[`payout_census.py`](../src/amw/projection/engine/payout_census.py) holds P1–P3,
[`payout_streams.py`](../src/amw/projection/engine/payout_streams.py) P4–P6 and P9, and
[`payout_reserves.py`](../src/amw/projection/engine/payout_reserves.py) P7–P8.
Arrays are (months x certificates), so `x[t]` in the code is $x_t$ in the formula. Every step
is worked out to the end of the last life whatever the horizon, so a short projection holds
the same reserves as a long one. The [methods](methods.md#pensions)
explains the choices.

```
census row ──▶ P1 ages, first payment, certain period
                 │
               P2 expected retirement age (deferred members)
                 │
               P3 early retirement factors, yearly increases
                 │
               P4 lives in each state ──▶ P5 pensions ──▶ P6 lump sums ──▶ P9 expenses
                 │                                                          │
               P8 valuation interest rate ──▶ P7 reserve ◀──────────────────┘
```

## Step P1 — The census and when payments fall

**Anchors.** [`projection/engine/payout_census.py:148`](../src/amw/projection/engine/payout_census.py#L148) (ages) and
[`projection/engine/payout_census.py:269`](../src/amw/projection/engine/payout_census.py#L269) (payment dates).

**What.** Who is paid how much, in what form, and from which month.

**Formula.** Ages count in whole months from the date of birth to the valuation date, the
count Step 0 uses for policies ($x$ for the member, $y$ for the joint annuitant). The payment
of month $t$ is due on the first of the month on or after the valuation date plus $t$ months:
at a December 31 valuation, month 0 is January 1's. With $s$ the whole months from the
valuation date to `benefit_start_date` (negative once payments have begun), $n$ certain months
run to month $s + n - 1$, so 36 of 120 are left when 84 have been paid. `member_status` says
who the row is:

| `member_status` | Who | Mortality (Pri-2012) |
|---|---|---|
| `retired` | a member who has retired; paid now, or from a later `benefit_start_date` | retiree |
| `deferred` | a member not yet retired: Step P2 says when payments start | employee, then retiree |
| `beneficiary` | the survivor of a member who has died, paid for life | contingent survivor |
| `certain_only` | whoever is paid the rest of a certain period once no life is left | none |

A second life counts under a survivor form, and before a deferred member retires, when a spouse
is paid if the member dies. A deferred record that names a joint annuitant or has a survivor form
has a spouse for certain; any other has one with probability `married`, 80% when blank. A spouse
with no birth date is three years older than a wife or younger than a husband
(`PayoutAnnuityTerms`; both figures are assumptions of this library, not published ones).

**Inputs.** `valuation_date`, `date_of_birth`, `gender`, `member_status`, `collar`,
`benefit_monthly`, `benefit_start_date`, `certain_period_years`, `survivor_percentage`,
`joint_date_of_birth`, `joint_gender`, `married`, `count`
([Data dictionary](data-dictionary.md#pension-risk-transfer)).

**Code.** `_certificates` ([`projection/engine/payout_census.py:275`](../src/amw/projection/engine/payout_census.py#L275)),
`whole_months_between` ([`core/model_point.py:199`](../src/amw/core/model_point.py#L199)).

**Output.** `_Certificates`.

**Check.** `tests/test_prt.py`: months between dates count both ways; retirements at 60 for
births on the 1st, 15th, 29th, 30th and 31st at month-end and mid-month valuations; certain
payments already made; every record the engine cannot value is named in the error.

## Step P2 — When a deferred member is expected to retire

**Anchors.** [`assumptions/pension.py:92`](../src/amw/assumptions/pension.py#L92) (the PBGC's tables),
[`projection/engine/payout_census.py:223`](../src/amw/projection/engine/payout_census.py#L223) (their arguments) and
[`projection/engine/payout_census.py:258`](../src/amw/projection/engine/payout_census.py#L258) (the month).

**What.** One retirement age a member, for the best estimate.

**Formula.** The record's `expected_retirement_age`, else the PBGC's expected retirement age
(29 CFR 4044.55 to 4044.58). The monthly pension at the unreduced age and the year the member
reaches it give a low, medium or high category (Table I), whose table (II-A, II-B or II-C) is
read at the earliest age and the unreduced age. The earliest age is the plan's or the member's
age now, nearest birthday, whichever is later. The pension starts in the month that age is
reached, no earlier than the earliest retirement age and no later than the normal one, and at
once for a member already past it. A `benefit_start_date` settles the month instead.

**Inputs.** `benefit_monthly`, `earliest_retirement_age`, `unreduced_retirement_age`,
`normal_retirement_age`, `expected_retirement_age`; `inputs/tables/pbgc/`.

**Code.** `expected_retirement_age` ([`assumptions/pension.py:72`](../src/amw/assumptions/pension.py#L72)),
`_expected_ages` and `_start_months` ([`payout_census.py`](../src/amw/projection/engine/payout_census.py)).

**Output.** `_Certificates.first_month`, with the `earliest` and `latest` months for Step P7.

**Check.** `tests/test_prt.py`: ages 61, 60 and 58 on $500, $2,000 and $6,000 a month for a
member who can retire from 55 and with no reduction at 65; never before today or after the
unreduced age.

## Step P3 — The pension payable: early retirement and yearly increases

**Anchors.** [`projection/engine/payout_census.py:197`](../src/amw/projection/engine/payout_census.py#L197) (early retirement factor),
[`projection/engine/payout_census.py:271`](../src/amw/projection/engine/payout_census.py#L271) (increases) and
[`projection/engine/payout_census.py:86`](../src/amw/projection/engine/payout_census.py#L86) (the pension).

**What.** The monthly pension in every month, for whichever month it starts in.

**Formula.** Starting $m$ months before the unreduced age $U$, at age $a$, a pension is
multiplied by the plan's stated reduction $\rho$ a year, taken by month, or, where none is
stated, by the actuarially equivalent factor on the plan's own basis (the manifest's
`plan_basis`: interest $i_p$ and the IRS unisex table, with no deaths assumed between the two
ages):

$$
f = \max\!\left(1 - \rho\,\tfrac{m}{12},\ 0\right)
\qquad\text{or}\qquad
f = (1+i_p)^{-m/12}\;\frac{\ddot a_U}{\ddot a_a}
$$

Pensions in payment rise by $g$ every January 1, in full however recently they began; a
deferred pension does not rise until it starts. With $Y_t$ the calendar year month $t$'s
payment is due in, $Y$ the valuation date's and $r$ the month a deferred pension starts:

$$
B_t = B\,(1+g)^{Y_t - Y}
\qquad\text{or}\qquad
B_t = B\, f_r\,(1+g)^{Y_t - Y_r}
$$

**Inputs.** `benefit_monthly` ($B$: the pension on the valuation date, or what a deferred one
pays at the unreduced age in the record's form), `early_retirement_reduction`,
`benefit_increase_rate`, the retirement ages; the manifest's `plan_basis`.

**Code.** `_early_factors`, `_annuity_values_by_age` and `_Certificates.pension`
([`payout_census.py`](../src/amw/projection/engine/payout_census.py)).

**Output.** `_Certificates.early_factor` by starting month, and the pension $B_t$.

**Check.** `tests/test_prt.py`: an equivalent pension from 55, 58¼ or 65 is worth the same on
the plan basis; increases come with the January payment at December, June and February
valuations and at one on January 1.

## Step P4 — The lives in each state

**Anchors.** [`projection/engine/payout_streams.py:78`](../src/amw/projection/engine/payout_streams.py#L78) (death rates),
[`projection/engine/payout_streams.py:144`](../src/amw/projection/engine/payout_streams.py#L144) (before retirement) and
[`projection/engine/payout_streams.py:158`](../src/amw/projection/engine/payout_streams.py#L158) (in payment).

**What.** Certificates at the start of each month: waiting, with a living spouse ($D^2$) or
without ($D^1$); in payment, with a living joint annuitant ($R^2$) or without ($R^1$); paying
the survivor ($S$); and paying the rest of a certain period to nobody's life ($C$).

**Formula.** $q^x$ is the member's monthly death rate (employee rates before retirement,
retiree after), $q^y$ the joint annuitant's while the member lives (retiree) and $q^z$ after
the member's death (contingent survivor), each at the completed age and calendar year of the
month, times the basis's stresses (Step 1), and 1 past the table's last age.

$$
\begin{aligned}
D^2_{t+1} &= D^2_t(1-q^x)(1-q^y) & D^1_{t+1} &= D^1_t(1-q^x) + D^2_t(1-q^x)q^y\\
R^2_{t+1} &= R^2_t(1-q^x)(1-q^y) & R^1_{t+1} &= R^1_t(1-q^x) + R^2_t(1-q^x)q^y\\
S_{t+1} &= S_t(1-q^z) + R^2_t q^x(1-q^y) & C_{t+1} &= C_t + R^1_t q^x + R^2_t q^x q^y + S_t q^z
\end{aligned}
$$

In the expected retirement month the waiting move to $R$, less those who take a lump sum
(Step P6). $C$ empties when the certain period ends. A member who dies waiting with a living
spouse leaves a widow or widower, $D^2_t q^x (1-q^y)$, who is paid their own pension (Step P5).

**Inputs.** Step P1; the `mortality` table by `gender`, `annuitant_type` and `collar`.

**Code.** `_life_rates` ([`projection/engine/payout_streams.py:65`](../src/amw/projection/engine/payout_streams.py#L65)),
`_project_payout_lives` ([`projection/engine/payout_streams.py:112`](../src/amw/projection/engine/payout_streams.py#L112)).

**Output.** `inforce_deferred`, `inforce_in_payment` ($R^2 + R^1$), `inforce_survivor` (spouses,
beneficiaries and certain payments), their sum `inforce_active`, `decrement_dead` and
`decrement_lapsed` (lump sums taken).

**Check.** `tests/test_prt.py`: in force + dead + lump sums = the count every month; the 16
annuity values printed in the SOA's MP-2021 report, to four decimals.

## Step P5 — Pensions paid

**Anchors.** [`projection/engine/payout_streams.py:193`](../src/amw/projection/engine/payout_streams.py#L193) (all payments) and
[`projection/engine/payout_streams.py:152`](../src/amw/projection/engine/payout_streams.py#L152) (a spouse widowed before retirement).

**What.** The month's payments, made at its start.

**Formula.** With $\sigma$ the survivor's share, and $\sigma_t = 1$ while payments are certain:

$$
\mathrm{pay}_t = B_t\,\bigl(R^2_t + R^1_t + \sigma_t S_t + C_t\bigr) + W_t
$$

$W_t$ is what is paid to spouses widowed before the member retired. Each gets a share (50%, the
least US law allows, unless the record says otherwise) of the pension the member would have had
from the later of the month after the death and the earliest retirement age, with that month's
early retirement factor and no further reduction, for life.

**Inputs.** Steps P3 and P4; `survivor_percentage`, `preretirement_survivor_percentage`.

**Code.** `_annuity_payments` ([`payout_streams.py`](../src/amw/projection/engine/payout_streams.py)).

**Output.** `annuity_payment`.

**Check.** `tests/test_prt.py`: every form, in payment and deferred, against a separate sum over
every month the member could die in; a joint annuity to both is $a_x + a_y - a_{xy}$; a certain
period is an annuity-certain and then a deferred life annuity.

## Step P6 — Lump sums at retirement

**Anchor.** [`projection/engine/payout_streams.py:231`](../src/amw/projection/engine/payout_streams.py#L231).

**What.** Members with a `lump_sum_share` take a lump sum instead of the pension, where the
contract offers one: the least a US plan may pay (Internal Revenue Code Section 417(e)(3)).

**Formula.** The pension from the retirement month $r$, in the record's own form, on the IRS
unisex table and the three segment rates: $j_1$ for payments in the first 5 years, $j_2$ for
the next 15 and $j_3$ after.

$$
L_r = \sum_{k \ge 0} B_{r+k}\;\Pr(\text{paid at } r+k)\;(1+j_{(k)})^{-k/12}
$$

The pension's yearly increases (Step P3) count as far as the IRS's table goes, which can be further
than the run's own. The segment rates are those of November 2026 (the manifest's `plan_basis`), moved by the change
in the basis's `market` rates at 2.5, 12.5 and 30 years from the valuation date to month $r$;
with no `market` they stay level.

**Inputs.** `lump_sum_share`; the manifest's `plan_basis`; `inputs/tables/irs/`; `Basis.market`.

**Code.** `_lump_sums` ([`payout_streams.py`](../src/amw/projection/engine/payout_streams.py)),
`PlanBasis` and `irs_unisex_mortality` ([`assumptions/pension.py`](../src/amw/assumptions/pension.py)).

**Output.** `lump_sum`; the members leave through `decrement_lapsed`.

**Check.** `tests/test_prt.py`: both a single and a joint member's lump sum, added up month by
month, with rates level and down 2%; and one with yearly increases, on a run whose own table ends at 66.

## Step P7 — The reserve

**Anchors.** [`projection/engine/payout_reserves.py:197`](../src/amw/projection/engine/payout_reserves.py#L197) (the reserve),
[`projection/engine/payout_reserves.py:99`](../src/amw/projection/engine/payout_reserves.py#L99) (in payment),
[`projection/engine/payout_reserves.py:136`](../src/amw/projection/engine/payout_reserves.py#L136) (at each retirement month),
[`projection/engine/payout_reserves.py:180`](../src/amw/projection/engine/payout_reserves.py#L180) (deferred),
[`projection/engine/payout.py:118`](../src/amw/projection/engine/payout.py#L118) (gross premium valuation) and
[`projection/engine/payout.py:129`](../src/amw/projection/engine/payout.py#L129) (interest).

**What.** The present value of future guaranteed benefits, before the month's payment. CARVM
excludes a group annuity bought under a retirement plan (Model #820 Section 5a.A); Section
5.C(2) asks for a method consistent with CRVM, which for one premium at purchase is this. It is
worked out month by month, because payments are monthly and there are no premiums to average.

**Formula.** On the statutory table, with $j_t = v\,(1+g)^{Y_{t+1}-Y_t}$ (a month's interest at
the certificate's locked rate, Step P8, less the pension's increase), the value at month $t$ of
1 a month then, by who is alive (primes are month $t+1$'s; $1$ while payments are certain in
place of $\sigma$):

$$
\begin{aligned}
a^{C} &= 1 + j\,a^{C\prime} \quad(\text{0 once the certain period ends}) &
a^{S} &= \sigma_t + j\,[(1-q^z)a^{S\prime} + q^z a^{C\prime}]\\
a^{1} &= 1 + j\,[(1-q^x)a^{1\prime} + q^x a^{C\prime}] & &\\
a^{2} &= 1 + j\,\bigl[(1-q^x)\bigl((1-q^y)a^{2\prime} + q^y a^{1\prime}\bigr) + q^x\bigl((1-q^y)a^{S\prime} + q^y a^{C\prime}\bigr)\bigr] & &
\end{aligned}
$$

A pension that has not begun could start in any month $r$ from the earliest to the normal
retirement age. Its certain period moves with $r$, so $G^2_r$ and $G^1_r$ (a joint annuitant
living at $r$, or not) are an annuity-certain for $n$ months plus, at $r+n$, the chance of each
state times its life value; then, working back,

$$
V^2_t = \max\Bigl(B f_t\,G^2_t,\ \ v\bigl[(1-q^x)\bigl((1-q^y)V^{2}_{t+1} + q^y V^{1}_{t+1}\bigr) + q^x(1-q^y)\,V^{W}_{t+1}\bigr]\Bigr),
\qquad V^1_t = \max\bigl(B f_t\,G^1_t,\ v(1-q^x)V^1_{t+1}\bigr)
$$

with $V^W$ the value of a widowed spouse's pension. The maximum is taken only in the months the
basis's `deferred_retirement_age` allows: from the earliest to the normal age (`"greatest"`, the
default), or the `"normal"` or `"expected"` one alone. **No published rule says which.** The
reserve is each state's certificates (the run basis's) times its value; lump sums due at the
start of the month are added as `disabled_life_reserve`, and the option to take one is not
valued. A certificate bought this month holds nothing before its premium.

`gross_premium_valuation` (the best estimate) is instead the present value of Steps P5, P6 and
P9 on the reserve basis's curve, less premium. Either way the month's `investment_income` is
interest on the reserve left after the payments at the start of the month, so with one basis for
the run and the reserve, `reserve[t+1] = (reserve[t] − paid[t]) × (1+i)^(1/12)` exactly.

**Inputs.** Steps P1–P5 and P8; the statutory `mortality` table (1994 GAR); `valuation_method`,
`deferred_retirement_age`.

**Code.** `_statutory_reserve` ([`projection/engine/payout_reserves.py:189`](../src/amw/projection/engine/payout_reserves.py#L189)) with
`_values_in_payment`, `_values_at_retirement` and `_values_waiting`;
`_payout_reserve_columns` ([`projection/engine/payout.py:88`](../src/amw/projection/engine/payout.py#L88)).

**Output.** `active_life_reserve`, `disabled_life_reserve`, `total_reserve`, `reserve_increase`,
`investment_income`.

**Check.** `tests/test_prt.py`: the opening reserve is the present value of the payments
projected; the roll-forward above, for every status and form; the greatest value is the best of
the 121 months a single member could retire in; retiring in any other month only releases
reserve; months certain count in full from the latest age the reserve allows; a certificate bought
today gains its premium less its reserve.

## Step P8 — The valuation interest rate (VM-V)

**Anchors.** [`projection/engine/payout_reserves.py:63`](../src/amw/projection/engine/payout_reserves.py#L63) (reference period),
[`assumptions/income_annuity.py:60`](../src/amw/assumptions/income_annuity.py#L60) (bucket) and
[`assumptions/income_annuity.py:73`](../src/amw/assumptions/income_annuity.py#L73) (rate).

**What.** The rate a certificate bought since 2018 is valued at for life: the maximum the NAIC
publishes for its valuation rate bucket (Valuation Manual VM-V Section 1).

**Formula.** The record's `valuation_interest_rate` where given. Otherwise the bucket comes from
the age last birthday at purchase (the younger life's, for a joint form) and the reference
period: the years from purchase, to the nearest, to the last payment that does not depend on a
life or the first that does, whichever is earlier. For a pension in payment that is the end of
its certain period. For a deferred one it is the first payment (at the normal retirement age when
no date is known): even a certain period starts only if the member lives to retire.

| Age at purchase | up to 5 years | to 10 | to 15 | longer |
|---|---|---|---|---|
| 90 and over, or no life contingency | A | B | C | D |
| 80 to 89 | B | B | C | D |
| 70 to 79 | C | C | C | D |
| under 70 | D | D | D | D |

The rate is the bucket's for the calendar quarter of `premium_date` (else `issue_date`), or for
the day itself when `contract_premium` is $250 million or more. A purchase before 2018, or past
the end of the files, needs the rate on the record, and so does a member who has retired since
the purchase: the rate set then, on the contract's normal form, does not change (Section 1.C.10).

**Inputs.** `premium_date`, `issue_date`, `contract_premium`, `valuation_interest_rate`, and
Step P1's; `inputs/tables/naic/`.

**Code.** `_valuation_interest` ([`projection/engine/payout_reserves.py:47`](../src/amw/projection/engine/payout_reserves.py#L47)),
`income_annuity_valuation_rate` and `valuation_rate_bucket`
([`assumptions/income_annuity.py`](../src/amw/assumptions/income_annuity.py)).

**Output.** The rate in Step P7.

**Check.** `tests/test_prt.py`: every cell of the table above; the fourth quarter of 2026 by
bucket; daily against quarterly at $250 million; five certificates valued on the published rate
and on the same rate typed in.

## Step P9 — Administration expenses

**Anchor.** [`projection/engine/payout_streams.py:248`](../src/amw/projection/engine/payout_streams.py#L248).

**What.** What it costs to keep paying. The `group_annuity` set has VM-22's standard projection amounts (Section 6.C.2).

**Formula.** With $N_t$ the certificates in force, $e_t$ a certificate's monthly expense (Step 5: $50 a year in 2015 dollars growing 2.5%
a year, so $65.60 in 2026), $s$ the share of future benefits charged each year (0.07%) and $\mathrm{PV}_t$ the present value of the
payments and lump sums from month $t$ on:

$$
\mathrm{exp}_t = N_t\,e_t + \tfrac{s}{12}\,\mathrm{PV}_t
$$

VM-22 takes $\mathrm{PV}_t$ on its own mortality and discount rate; here it is on the basis's own.

**Inputs.** The manifest's `policy_expense` (`PolicyExpense`): `per_policy`, `base_year`, `inflation`, `share_of_future_benefits`.

**Code.** `_payout_expenses` ([`projection/engine/payout_streams.py:239`](../src/amw/projection/engine/payout_streams.py#L239)), `PolicyExpense` ([`core/basis.py:152`](../src/amw/core/basis.py#L152)).

**Output.** `maint_expense`, which the ALM pays from the assets (Step S2) with the pensions.

**Check.** `tests/test_prt.py`: every month against the formula.

---

# Asset side — Steps A1–A12

The asset engine (`amw.assets`, [`assets/engine/`](../src/amw/assets/engine/)) has its own steps, **A1–A12**.
`AssetProjectionEngine.project` ([`assets/engine/runner.py`](../src/amw/assets/engine/runner.py)) runs A1–A11 in order; A12 is the curves
the scenarios are made of and the durations. One module for each group of steps:
[`holdings.py`](../src/amw/assets/engine/holdings.py) (A1–A5), [`purchases.py`](../src/amw/assets/engine/purchases.py) (A6, A8),
[`month_loop.py`](../src/amw/assets/engine/month_loop.py) (A7 and the walk through A5–A9),
[`income_tax.py`](../src/amw/assets/engine/income_tax.py) (the tax on each month's income, Steps T4–T6),
[`sales.py`](../src/amw/assets/engine/sales.py) (A9–A10) and [`frame.py`](../src/amw/assets/engine/frame.py) (A11).

Steps A1–A4 are (holdings x months) tables worked out before the walk through the months: a sale or a default scales a position down
without changing the shape of what is left, so nothing in them depends on what is bought or sold. Steps A5–A9 go month by month, because
this month's purchases earn next month's income. Cash flows land during month `t` (from month 1 on); balances are at the end of month `t`;
month 0 is the opening position. [Methods](methods.md#assets) has the conventions.

```
asset inventory ──▶ A1 cash flows to full maturity (bonds + calls, pools + prepayments, tranches)
                      │
                    A2 book yield, book value path    A3 market value path    A4 default survival
                      │
        ┌─────── month loop, t = 1 .. N-1 ──────────────────────────────┐
        │  A5 holdings: expenses, defaults, flows, accrual income       │
        │  A6 purchase cohorts: the same                                │
        │  A7 cash account: interest + receipts − expenses + feed       │
        │  A8 cash above target → buy at par                            │
        │  A9 cash below target → sell at market value                  │
        └───────────────────────────────────────────────────────────────┘
                      │
                    A10 IMR: sale gains and losses deferred, released over the remaining life
                      │
                    A11 result frame: one row per asset per month ──▶ AssetResult
```

---

## Step A1 — Cash flows to full maturity

**What.** Each holding's cash flows under the scenario, per $ of the position, carried to
its final payment even when that is past the horizon: coupons or interest, scheduled
principal, prepayments, call premium or yield maintenance, and the balance outstanding.

**Formula.**
```
bonds (A1a)    coupon[s] = coupon_rate × months since the coupon before / 12 × par outstanding,
                   on coupon dates and at maturity; the first since the valuation date
               principal by amortization: bullet | sinking_fund | level
               called on the first eligible coupon date where
                   MV(remaining flows at curve + spread) > call price × par × (1 + call_threshold)
pools (A1b)    C[s] = SB[s] × Π_{u ≤ s} (1 − SMM[u])                        collateral balance
               scheduled principal[s] = C[s−1] × (1 − SB[s] / SB[s−1])
               prepayment[s]          = C[s−1] × (SB[s] / SB[s−1]) × SMM[s],   SMM = 1 − (1 − CPR)^(1/12)
tranches (A1c) a slice of C: sequential = max(0, end − max(1 − C, start)); PAC / support split
```

**Inputs.** Inventory columns `coupon_rate`, `maturity_months`, `coupon_interval_months`,
`amortization`, call terms, `wac`, `amortization_months`, `age_months`, prepayment and
tranche terms; the scenario's curves and spreads; `PrepaymentAssumptions`.

**Code.** [`assets/engine/holdings.py:148`](../src/amw/assets/engine/holdings.py#L148) in `_project_holdings`. Bonds:
`_project_bonds` ([`assets/engine/holdings.py:204`](../src/amw/assets/engine/holdings.py#L204)) with `bond_schedule` ([`assets/bonds.py:80`](../src/amw/assets/bonds.py#L80)),
`call_months` ([`assets/bonds.py:299`](../src/amw/assets/bonds.py#L299)) and `apply_calls` ([`assets/bonds.py:333`](../src/amw/assets/bonds.py#L333)). Pools, loans and
tranches: `project_pools` ([`assets/pools.py:301`](../src/amw/assets/pools.py#L301)).

**Output.** `_HoldingGrids.coupons`, `principal`, `prepayment`, `premium`, `balance`.

**Ties back.** `test_a_bond_earns_interest_every_month_to_maturity` (`tests/test_assets.py`);
`TestBondSchedules`, `TestCalls`, `TestAgencyMBS`, `TestCMOTranches`
(sequential slices add up to the pass-through), `TestCommercialMortgageLoans`
(`tests/test_asset_classes.py`).

---

## Step A2 — Book yield and book value

**What.** The single monthly yield at which the holding's projected cash flows are worth
its book value, and the constant-yield (amortized cost) book value path it implies.

**Formula.**
```
y:      Σ_s cf[s] × (1 + y)^−s = book_value           (a given purchase_yield is used only
                                                        when the flows cannot change with the scenario)
B[t] = B[t−1] × (1 + y) − cf[t]       computed backward from the final payment: B[t−1] = (B[t] + cf[t]) / (1 + y)
accrual income[t] = B[t−1] × y
```

**Inputs.** Step A1's flows; `book_value`, `purchase_yield`.

**Code.** [`assets/engine/holdings.py:167`](../src/amw/assets/engine/holdings.py#L167);
`solve_purchase_yield_monthly` ([`assets/bonds.py:151`](../src/amw/assets/bonds.py#L151)), `book_value_path` ([`assets/bonds.py:181`](../src/amw/assets/bonds.py#L181)).

**Output.** `_HoldingGrids.y_m`, `book`.

**Ties back.** `test_book_value_amortizes_to_zero_at_maturity`,
`test_solved_yield_reprices_book_and_orders_with_price` (`tests/test_assets.py`);
`test_premium_amortizes_to_the_call_price`.

---

## Step A3 — Market value

**What.** Each month's market value of the flows still to come, at that month's spot curve
plus the holding's rating spread (and `spread_adjustment`).

**Formula.**
```
MV[t] = Σ_{s > t} cf[s] × (1 + spot(t, s − t) + spread(t, rating) + adj)^−((s − t) / 12)
callable bond: min(held to maturity, called on each remaining call date)       price-to-worst
agency MBS / CMO: the pool re-projected from month t at that month's mortgage rate held flat
a holding with a market_value of its own:  solve MV[0](adj) = market_value for adj, −5% .. 25%, on the base scenario's curve
```

**Inputs.** Step A1's flows; the scenario's curve and spreads by month; `market_value` where the asset file gives it.

**Code.** [`assets/engine/holdings.py:229`](../src/amw/assets/engine/holdings.py#L229) in `_project_bonds`;
`market_value_path` ([`assets/bonds.py:217`](../src/amw/assets/bonds.py#L217)), `price_to_worst_path` ([`assets/bonds.py:365`](../src/amw/assets/bonds.py#L365)); pools in
`project_pools` ([`assets/pools.py:301`](../src/amw/assets/pools.py#L301)). A holding's own market value:
[`assets/opening.py:78`](../src/amw/assets/opening.py#L78) in `match_market_values` ([`assets/opening.py:63`](../src/amw/assets/opening.py#L63)), with
`false_position` ([`core/solve.py:26`](../src/amw/core/solve.py#L26)); a company does it when it is put together.

**Output.** `_HoldingGrids.mv`.

**Ties back.** `test_market_value_equals_book_when_market_rate_is_purchase_yield`
(`tests/test_assets.py`); `test_market_value_never_exceeds_the_same_bond_without_the_call`,
`test_level_rate_market_value_equals_pv_of_the_projected_flows`
(`tests/test_asset_classes.py`); `test_every_class_opens_at_its_own_market_value`,
`test_the_spread_is_solved_once` (`tests/test_opening_values.py`).

---

## Step A4 — Default survival

**What.** The share of each position surviving default, a monthly decrement by rating
(like mortality); a structured tranche with a `collateral_rating` is written down through
its subordination instead.

**Formula.**
```
q_m[t]  = 1 − (1 − annual default rate(t, rating))^(1/12)
surv[t] = surv[t−1] × (1 − q_m[t−1]),   surv[0] = 1,   level from the final payment on
tranche write-down = clip((collateral loss − attachment) / (detachment − attachment), 0, 1)
```

**Inputs.** `rating` (or `collateral_rating`, `attachment`, `detachment`); the scenario's
default and recovery tables.

**Code.** [`assets/engine/holdings.py:180`](../src/amw/assets/engine/holdings.py#L180); `default_survival_grid` ([`assets/bonds.py:430`](../src/amw/assets/bonds.py#L430)).

**Output.** `_HoldingGrids.surv`, `recovery`, `final`.

**Ties back.** `TestDefaults` (`tests/test_asset_engine.py`),
`test_default_survival_compounds_the_monthly_decrement` (`tests/test_assets.py`),
`TestStructuredTranches` (`tests/test_asset_classes.py`).

---

## Step A5 — Holdings in the month

**What.** Month `t` for each opening holding, on the share surviving default and not yet
sold (`held`): expenses on last month's book, then defaults at the start of the month, then
the month's flows and accrual income.

**Formula.**
```
expense[t]      = B[t−1] × surv[t−1] × held × rate(class) / 12
defaulted       = (surv[t−1] − surv[t]) × held
recovery[t]     = recovery rate × par[t−1] × defaulted
default_loss[t] = B[t−1] × defaulted − recovery[t]
flow[t]         = cf_A1[t] × surv[t] × held            (coupon, principal, prepayment, premium)
income[t]       = B[t−1] × y × surv[t] × held
```

**Inputs.** Steps A1–A4; `held` after last month's sales; `InvestmentExpenses` (by default a rate for each asset class: 10 basis points a
year for bonds, 30 for mortgage loans).

**Code.** [`assets/engine/holdings.py:340`](../src/amw/assets/engine/holdings.py#L340) in `_holding_flows` ([`assets/engine/holdings.py:332`](../src/amw/assets/engine/holdings.py#L332)).

**Output.** `_HoldingRows.flows`, month `t`.

**Ties back.** `test_holding_book_rolls_by_income_minus_receipts_minus_writeoffs`
(`tests/test_asset_engine.py`), `test_every_holding_book_rolls_forward`
(`tests/test_asset_classes.py`), `test_expense_is_the_class_rate_on_prior_book`.

---

## Step A6 — Purchase cohorts in the month

**What.** Month `t` for every cohort bought so far. A plain bullet template runs in closed
form; every other template adds up its cohorts' unit projections (the holdings' Steps
A1–A5 per $1, from the purchase month on), each weighted by its purchase amount.

**Formula.**
```
plain bullet:  par[b] ← par[b] × (1 − q_m),    coupon[t] = Σ_b par[b] × c[b] / 12  (= accrual income, bought at par)
               principal[t] = par of the cohort maturing at t
other:         flow[t] = sale_factor × Σ_b (amount[b] / sale_factor at b) × unit flow_b[t]
```

**Inputs.** Purchases to date (Step A8); the template's terms; the scenario seen from each
purchase month (`EconomicScenario.shifted`).

**Code.** [`assets/engine/purchases.py:203`](../src/amw/assets/engine/purchases.py#L203) in `_template_flows` ([`assets/engine/purchases.py:196`](../src/amw/assets/engine/purchases.py#L196));
unit projections [`assets/engine/purchases.py:274`](../src/amw/assets/engine/purchases.py#L274) in
`_cohort_block` ([`assets/engine/purchases.py:240`](../src/amw/assets/engine/purchases.py#L240)).

**Output.** `_TemplateRows.flows`, month `t`; `book`, `mv`, `par` at the month end.

**Ties back.** `test_general_cohort_path_reproduces_the_closed_form_ledger` (a bullet sent
through both paths agrees to 1e-9, sales included), `test_book_value_rolls_forward_on_every_row`
(`tests/test_asset_reinvestment.py`).

---

## Step A7 — The cash account

**What.** Cash earns the short rate (a negative balance pays the short rate plus the
strategy's `borrowing_spread`), takes in every row's receipts, pays the investment
expenses and the cash row's own expense, and takes the external feed.

**Formula.**
```
i_m       = (1 + short_rate(t−1) [+ borrowing_spread if cash < 0])^(1/12) − 1
cash[t]   = cash[t−1] × (1 + i_m) + Σ_rows (coupon + principal + recovery + prepayment + premium)
            − Σ_rows expense − max(cash[t−1], 0) × rate(cash) / 12 + external[t]
            − income tax paid[t]      (Step T6; zero without income tax)
```

**Inputs.** Steps A5–A6; the scenario's short rate; `external_cashflows` (the liability
feed, `operating_cash_flow` for an ALM run).

**Code.** [`assets/engine/month_loop.py:85`](../src/amw/assets/engine/month_loop.py#L85) in `_settle_cash` ([`assets/engine/month_loop.py:80`](../src/amw/assets/engine/month_loop.py#L80));
the walk itself is `_walk_months` ([`assets/engine/month_loop.py:96`](../src/amw/assets/engine/month_loop.py#L96)).

**Output.** `_CashAccount.balance`, `income`, `expense`.

**Ties back.** `test_cash_movement_equals_sum_of_net_cashflows`
(`tests/test_asset_engine.py`, `tests/test_asset_classes.py`) and
`test_cash_movement_equals_net_cashflows` (`tests/test_asset_reinvestment.py`).

---

## Step A8 — Buy at par

**What.** Cash above `target_cash` is split across the purchase templates by weight, and
each purchase is bought at par: at the coupon that makes its own market value (Step A3's
basis, that month) equal to par.

**Formula.**
```
purchase[j, t] = (cash[t] − target_cash) × weight[j]
plain bullet (A8a):  c = 12 × (1 − DF[T]) / Σ_{k=1..T} DF[k],   DF[k] = (1 + spot(t, k) + spread + adj)^(−k/12)
other (A8b):         solve value(coupon) = 1 per $1 by false position (`false_position`), between −5% and 60%
```

**Inputs.** Step A7's cash; `ReinvestmentStrategy` weights and templates.

**Code.** [`assets/engine/purchases.py:322`](../src/amw/assets/engine/purchases.py#L322) in `_buy` ([`assets/engine/purchases.py:319`](../src/amw/assets/engine/purchases.py#L319));
[`assets/engine/purchases.py:81`](../src/amw/assets/engine/purchases.py#L81) in `_CohortLedger.par_coupon` ([`assets/engine/purchases.py:76`](../src/amw/assets/engine/purchases.py#L76));
[`assets/engine/purchases.py:378`](../src/amw/assets/engine/purchases.py#L378) in `_solve_purchase_coupons` ([`assets/engine/purchases.py:366`](../src/amw/assets/engine/purchases.py#L366)).

**Output.** `purchase` on the template rows; new cohorts.

**Ties back.** `test_every_purchase_is_bought_at_par`, `TestCallablePurchases`,
`test_surplus_cash_is_invested_to_target` (`tests/test_asset_engine.py`).

---

## Step A9 — Forced sales

**What.** Cash below `target_cash` is raised by selling at market value: holdings first in
the strategy's `sale_order`, then an equal share of every purchase cohort. Only holdings
and templates marked `sellable` are sold (an unsellable one is held to maturity). Only when
everything sellable is sold does cash go negative.

**Formula.**
```
proceeds[t]    = share sold × MV[t]
realized G/L   = share sold × (MV[t] − B[t])
held          ← held × (1 − share sold)          (holdings)
sale_factor   ← sale_factor × (1 − share sold)   (cohorts other than plain bullets)
```

**Inputs.** The shortfall; Steps A3, A5, A6 values at month `t`; `sale_order`.

**Code.** `_sell` ([`assets/engine/sales.py:41`](../src/amw/assets/engine/sales.py#L41)); [`assets/engine/sales.py:83`](../src/amw/assets/engine/sales.py#L83) in
`_sell_holdings` ([`assets/engine/sales.py:59`](../src/amw/assets/engine/sales.py#L59)); `_sell_purchases` ([`assets/engine/sales.py:98`](../src/amw/assets/engine/sales.py#L98)).

**Output.** `sale_proceeds`, `realized_gain_loss`.

**Ties back.** `test_external_drain_forces_sales_with_rate_driven_loss`,
`test_shortest_first_sells_the_short_bond_only`,
`test_cash_goes_negative_only_when_everything_is_sold` (`tests/test_asset_engine.py`);
`test_an_unsellable_holding_is_never_sold_and_the_sellable_one_is_sold_instead`,
`test_an_unsellable_purchase_template_is_never_sold` (`tests/test_sba_assets.py`).

---

## Step A10 — Interest maintenance reserve

**What.** Each sale's gain or loss goes into the IMR and is released in equal monthly
amounts from the month after the sale to the final payment of what was sold (for cohorts,
their market-value-weighted remaining life). The opening IMR runs off over
`opening_imr_months` on the cash row.

**Formula.**
```
release per month = G/L / remaining months,  months sale+1 .. sale+remaining
IMR[t] = IMR[t−1] + realized G/L[t] − release[t]
         (G/L net of tax in a run with income tax; from 2028 losses can skip the IMR: Step T9)
statutory net investment income = investment_income − investment_expense + imr_amortization
```

**Inputs.** Step A9's realized gains and losses; `opening_imr`, `opening_imr_months`.

**Code.** [`assets/engine/sales.py:92`](../src/amw/assets/engine/sales.py#L92) in `_sell_holdings`;
[`assets/engine/sales.py:142`](../src/amw/assets/engine/sales.py#L142) in `_imr_balances` ([`assets/engine/sales.py:137`](../src/amw/assets/engine/sales.py#L137));
`schedule_release` ([`assets/statutory.py:106`](../src/amw/assets/statutory.py#L106)), `imr_columns` ([`assets/statutory.py:121`](../src/amw/assets/statutory.py#L121)).

**Output.** `imr`, `imr_amortization`.

**Ties back.** `TestIMR` (`tests/test_asset_reinvestment.py`): the balance is deferred less
released; one sale's gain is released evenly; the IMR never moves cash. Detail:

---

## Step A11 — The result frame

**What.** One row per asset per month: each opening holding (its grids × `surv × held`),
one row per purchase template, then the cash account. A row's `net_asset_cashflow` is what
it put into the cash account that month.

**Formula.**
```
net_asset_cashflow = coupon + principal + prepayment + prepayment_premium + recovery
                     + sale_proceeds − purchase − investment_expense          (cash row: income + external − expense)
```

**Inputs.** Everything above.

**Code.** `_assemble_frame` ([`assets/engine/frame.py:37`](../src/amw/assets/engine/frame.py#L37)); [`assets/engine/frame.py:66`](../src/amw/assets/engine/frame.py#L66) in
`_net_asset_cashflow` ([`assets/engine/frame.py:64`](../src/amw/assets/engine/frame.py#L64)); `detail="rating"` collapses holdings in
`_collapse_holdings_by_rating` ([`assets/engine/frame.py:165`](../src/amw/assets/engine/frame.py#L165)).

**Output.** `AssetResult.frame` — columns in the [Data dictionary](data-dictionary.md).

**Ties back.** Three identities: cash movement = Σ `net_asset_cashflow`; book value rolls forward on every row; IMR =
deferred − released. `test_rating_detail_matches_asset_detail_totals`.

---

## Step A12 — Curves

**Anchors.** [`assumptions/treasury.py:93`](../src/amw/assumptions/treasury.py#L93) and [`assumptions/treasury.py:96`](../src/amw/assumptions/treasury.py#L96) (par yields to spot rates),
[`assets/economics.py:214`](../src/amw/assets/economics.py#L214) (shifted scenarios) and [`assets/economics.py:288`](../src/amw/assets/economics.py#L288) (a shift by term)

**What.** The curves a scenario starts from and moves to.

**Formula.**
```
spot curve      from Treasury par yields, a bond at par at k half-years with coupon c:   1 = c/2 × (v[1] + … + v[k]) + v[k]
                v[k] = (1 − c/2 × (v[1] + … + v[k−1])) / (1 + c/2),   spot rate = v[k]^(−2/k) − 1;   under half a year (1 + yield/2)² − 1
shifted         spot[t, tenor] = max(today's spot[tenor] + shift × min(t / 24, 1), 0.25%)       a shift that takes two years, then stays

term shift      spot[t, tenor] += interp(tenor; key terms, shifts)   after adding the key terms
                to the tenor grid, so the moved curve is exactly the base plus the shift
```

**Inputs.** `inputs/economic/history/treasury_constant_maturity.csv`; the scenario's curve; `rate_shift`, `term_shift`.

**Code.** `treasury_spot_curve` ([`assumptions/treasury.py:102`](../src/amw/assumptions/treasury.py#L102)),
`shifted_scenarios` ([`assets/economics.py:194`](../src/amw/assets/economics.py#L194)), `_shift_curve` ([`assets/economics.py:271`](../src/amw/assets/economics.py#L271)).

**Output.** `EconomicScenario`.

**Ties back.** `tests/test_market_curves.py`.

---

# ALM run — Steps S0–S3

`project_alm` ([`runner/alm.py:229`](../src/amw/runner/alm.py#L229)) runs a liability block and the assets backing it together,
under each economic scenario. It is the one place the two engines meet: `amw.runner` is the
only layer allowed to import both. The liability is projected once (Steps 0–9) and the
assets once per scenario (Steps A1–A11); Steps S1–S3 join them. A liability whose cash flows
move with interest rates (Step 1c) is projected once per scenario first, on that scenario's
rates (Step S0).

**Timing.** Both engines count months from the valuation date, and the output `month`
column counts from 0 (month 0 is the first month after the valuation date). Liability month
`t`'s cash flows happen at its start, `t` months after the valuation date; the asset engine
books `external_cashflows[t]` at the same moment (month 0's goes into the opening cash). The
reserve for month `t` is valued at the start of the month, before that month's cash flows,
so the ALM balance sheet for month `t` is the asset values at asset month `t` less the cash
flow just paid in. Asset month `m` runs from `m − 1` to `m`, so the asset income earned
during ALM month `t` is the asset engine's month `t + 1`. An ALM run of `N` months
therefore uses an asset engine with `horizon_months = N + 1`, and reserves for months
`0..N`.

```
liability projection (Steps 0–9, to run-off) ──▶ operating cash flow and total_reserve by month
                      │
                    S1 size the opening assets to cover × reserve[0]            (optional)
                      │
                    S2 external_cashflows[t] = operating cash flow[t] ──▶ asset run per scenario (A1–A11)
                      │
                    S3 balance sheet at the start of each month, statutory earnings during it ──▶ AlmResult
```

## Step S0 — A liability per scenario

**Anchor.** [`runner/liability_scenarios.py:40`](../src/amw/runner/liability_scenarios.py#L40)

**What.** Project a rate-sensitive liability (Step 1c) on each economic scenario's own
interest rates, so each scenario's assets take that scenario's cash flow.

**Formula.** $M_t(\tau_k) = \text{spot}_t(\tau_k)$, plus the scenario's credit spread for a
rating when one is named (a corporate rather than a risk-free yield), with tenors
$\tau_k = $ `tenor_months` / 12. Each scenario's liability is the projection on the basis with
`market` $= M$; Step S2 then feeds scenario $s$'s assets the operating cash flow of liability
$s$, and Step S3 values it against liability $s$'s reserve.

**Code.** `market_rates` and `project_liability_scenarios`
([`runner/liability_scenarios.py`](../src/amw/runner/liability_scenarios.py)); `project_alm`
takes `{scenario name: projection}` ([`runner/alm.py`](../src/amw/runner/alm.py)).

**Output.** `{scenario name: ProjectionResult}`; `AlmResult.liability_by_scenario`.

**Check.** `tests/test_rate_sensitive.py`: a product with no rate-sensitive terms projects the
same in every scenario; with them the scenarios differ; each scenario's assets receive its own
liability's cash flow, and surplus still moves by exactly that month's statutory earnings.

## Step S1 — Size the opening assets

**What.** Scale the asset inventory so its opening book value is a chosen multiple of the
block's opening reserve (the reserve plus a surplus cushion), keeping the mix unchanged.

**Formula.**
```
factor = cover × total_reserve[0] / Σ opening book value       (book value = book_value, else par)
par, book_value, tax_basis ×= factor                            (every holding, and the cash)
a block that opens with no reserve (new business) keeps the assets as given: they are its opening surplus
```

**Inputs.** `size_to_reserve=` (the cover, e.g. 1.10); the reserve at month 0; the
inventory's `par` and `book_value`.

**Code.** `size_assets_to_reserve` ([`runner/alm.py:208`](../src/amw/runner/alm.py#L208)); [`runner/alm.py:217`](../src/amw/runner/alm.py#L217).

**Output.** `AlmResult.asset_inventory` — the opening assets as projected.

**Ties back.** `test_size_assets_to_reserve`; at a cover of 1.0,
`test_reserve_backed_at_the_valuation_rate_holds_zero_surplus` opens with zero surplus.

## Step S2 — The operating cash flow feed

**What.** The cash the block puts into (+) or takes out of (−) the assets each month.

**Formula.**
```
operating_cash_flow[t] = premium[t] − benefits[t] − commission[t]
                         − maint_expense[t] − claim_expense[t]          (summed over model points)
benefits[t]            = claims, exit benefits, withdrawals, annuity payments and lump sums
external_cashflows[t]  = operating_cash_flow[t],   t = 0 .. N           (month 0 into the opening cash)
total_reserve[t]       = total_reserve[t] − deferred_premium_asset[t]  (life insurance, Step 6d)
```
The liability side's own `investment_income` and `reserve_increase` are not fed: the assets
earn the real investment income, and the reserve is a balance, not cash. A life insurance
block's reserve is held net of its deferred premium asset, as the balance sheet shows it.

**Inputs.** The liability projection's cash-flow columns (Step 5) and reserves (Step 6).

**Code.** `liability_series` ([`runner/alm.py:173`](../src/amw/runner/alm.py#L173)); [`runner/alm.py:200`](../src/amw/runner/alm.py#L200) (the reserve net of the deferred premium asset); [`runner/alm.py:353`](../src/amw/runner/alm.py#L353) in `project_alm` ([`runner/alm.py:229`](../src/amw/runner/alm.py#L229)).

**Output.** `AlmResult.liability` — `operating_cash_flow`, `total_reserve`,
`active_life_reserve` and `disabled_life_reserve` by month; each asset run's
`external_cashflow` column.

**Ties back.** `test_assets_receive_the_operating_cash_flow_and_match_a_hand_wired_run`;
`test_the_alm_holds_the_reserve_net_of_the_deferred_premium_asset`.

## Step S3 — Statutory balance sheet and earnings

**What.** For each scenario and month: the statutory balance sheet at the start of the
month, and the statutory earnings during it.

**Formula.**
```
at the start of month t (before its cash flow), summed over every asset row, cash included:
  asset_book_value[t]   = book_value at asset month t − external_cashflow[t]
  asset_market_value[t] = market_value at asset month t − external_cashflow[t]
  surplus[t]            = asset_book_value[t] − imr_balance[t] − total_reserve[t]

during month t (the asset engine's month t + 1):
  net_investment_income[t] = investment_income − investment_expense + imr_amortization
  default_loss[t]          = default_loss
  reserve_increase[t]      = total_reserve[t + 1] − total_reserve[t]
  statutory_earnings[t]    = operating_cash_flow[t] + net_investment_income[t]
                             − default_loss[t] − reserve_increase[t]
```
Results after tax, and the limits on a negative IMR, are Steps T1–T9; risk-based capital is R1–R7.
Month `N` is the closing balance sheet at the horizon; its flows are blank (NaN).

**Inputs.** Each scenario's asset totals by month (Step A11); the liability series (S2).

**Code.** `_alm_rows` ([`runner/alm.py:438`](../src/amw/runner/alm.py#L438)); [`runner/alm.py:441`](../src/amw/runner/alm.py#L441).

**Output.** `AlmResult.frame` — one row per scenario and month; columns in the
[Data dictionary](data-dictionary.md).

**Ties back.** `surplus[t + 1] = surplus[t] + statutory_earnings[t]`, month by month, in
every scenario (`test_surplus_rolls_forward_by_statutory_earnings_in_every_scenario`). It
holds because the asset engine's accounting closes: book value less the IMR moves by net
investment income less default losses plus the feed (a sale's gain or loss goes into the IMR
and comes back through its amortization). And a claim reserve backed by par bonds equal to
it, earning exactly the valuation rate, holds zero surplus every month: the reserve rolls
forward as `(reserve − payments) × (1 + i)^(1/12)`, and so do the assets
(`test_reserve_backed_at_the_valuation_rate_holds_zero_surplus`).

---

# After tax — Steps T1–T9

Federal income tax for a block and its assets, and how much of deferred tax and of a negative IMR counts in surplus. All of it is on
unless it is left out: `build_basis` asks the liability for tax reserves (`Basis.tax_reserves`), and `project_alm` takes
`income_tax=IncomeTax()` and `imr_limits=ImrLimits()` without being told. `None` leaves one out. The choices are explained in
[Methods](methods.md#federal-income-tax).

```
liability projection ──▶ T1 tax reserve, contract by contract     T2 acquisition expense capitalized
                              │                                        │
                            T3 taxable income before investments ◀─────┘
                              │
asset run, each month ──▶ T4 taxable investment income, gains and default losses
                              │
                            T5 the year-to-date return ──▶ T6 the tax, paid from cash the month after
                              │
ALM rows ───────────────▶ T7 deferred tax and what is admitted ──▶ T8 surplus and net income after tax
                            T9 limits on a negative IMR
```

**Months and tax years.** Projection month 0 belongs to the calendar month most of it falls
in, so a December 31 valuation starts in January. The tax of ALM month `t` is worked out from
that month's income, owed at the start of month `t + 1`, and paid during it.

**Left out**, because they depend on the whole company: the cap on capitalized expenses at the
company's general deductions (Section 848(c)(1)), the 60-month rule for small companies
(Section 848(b)), the corporate alternative minimum tax, and state income and premium taxes.

---

## Step T1 — Tax reserve

**What.** The reserve the tax law allows a deduction for, contract by contract (Section
807(d)): the greater of the surrender value and 92.81% of the statutory reserve, never more
than the statutory reserve. The surrender value is before any market value adjustment
(807(e)(1)). Deficiency reserves are left out of the 92.81% but count in the cap; the deferred
premium asset comes off the reserve (807(d)(4)). For a deferred annuity, a rate guaranteed
above the valuation rate counts only to the end of the year (Section 811(d)).

**Formula.**
```
tax reserve   = max(0, min(max(surrender value, 92.81% × R'), R + deficiency reserve))
R             = statutory reserve − deferred premium asset
R'            = R; for a deferred annuity, CARVM with every rate guaranteed after the
                current calendar year = min(guaranteed rate, valuation rate)
LTC / CI      = 92.81% × active-life reserve + claim share × claim reserve   (claim share 92.81%, or 100%)
payout        = 92.81% × reserve + lump sums due at the start of the month
life, annuity = as above, contract by contract, + benefits due at the start of the month
```

**Inputs.** The statutory reserves (Steps 6, 6d–6i, P8), the surrender value (Step 6j's cash
value before the adjustment), `TaxReserveRules`. The reserve basis must be statutory and use a
formula method; a gross premium valuation is refused.

**Code.** `_contract_tax_reserve` ([`projection/engine/tax_items.py:55`](../src/amw/projection/engine/tax_items.py#L55)), [`projection/engine/tax_items.py:64`](../src/amw/projection/engine/tax_items.py#L64);
long-term care and critical illness [`projection/engine/reserving.py:70`](../src/amw/projection/engine/reserving.py#L70); payout annuities
[`projection/engine/payout.py:133`](../src/amw/projection/engine/payout.py#L133); the interest rule [`projection/engine/life.py:564`](../src/amw/projection/engine/life.py#L564) and benefits due
[`projection/engine/life.py:667`](../src/amw/projection/engine/life.py#L667).

**Output.** `tax_reserve`.

**Ties back.** The American Academy of Actuaries' life policy: (1,500 − 75) × 92.81% = 1,323
(`test_the_academys_life_policy`). Its guaranteed-interest annuity: CARVM 96,308.90, or
94,846.86 with the interest rule, × 92.81% = 88,027.37
(`test_the_academys_guaranteed_interest_annuity`). That example leaves out the surrender value,
91,787.28, which is higher, so the full rule gives 91,787. Every contract's tax reserve lies
between its surrender value and its statutory reserve
(`test_a_myga_holds_its_surrender_value_before_adjustment_or_92_81_percent`).

---

## Step T2 — Acquisition expense

**What.** A share of premium is treated as acquisition expense and deducted over 15 years
(Section 848): 2.09% for annuities, 2.45% for group life, 9.20% for everything else, over 180
months from July of the year of the premium. Pension plan contracts and IRAs are exempt. For
premiums of 2017 and earlier: 1.75%, 2.05% and 7.7%, over 120 months.

**Formula.**
```
capitalized[t]        = share × premium[t]
deducted in the year  = 6/180 × capitalized          (July to December)
deducted after        = capitalized / 180 a month, January of the next year to June of year + 15
undeducted[t]         = everything capitalized before t less everything deducted before t
```
What was capitalized before the valuation date is estimated from the premiums the policies in
force have paid, unless a block's `opening_acquisition_expense` gives it by year (`IncomeTax`
carries it to this step). The estimate is low: policies no longer in force left balances too.

**Inputs.** Premium (Step 5), the product's `acquisition_expense_class`, `tax_qualified`,
`issue_date`.

**Code.** `_acquisition_shares` ([`projection/engine/tax_items.py:72`](../src/amw/projection/engine/tax_items.py#L72)), [`projection/engine/tax_items.py:86`](../src/amw/projection/engine/tax_items.py#L86);
past years, `acquisition_expense_by_year` ([`projection/engine/tax_items.py:90`](../src/amw/projection/engine/tax_items.py#L90)), [`projection/engine/tax_items.py:113`](../src/amw/projection/engine/tax_items.py#L113);
the deductions, `_acquisition_expense` ([`runner/income_tax.py:104`](../src/amw/runner/income_tax.py#L104)), [`runner/income_tax.py:100`](../src/amw/runner/income_tax.py#L100).

**Output.** `acquisition_expense_capitalized`; `undeducted_acquisition_expense` and the return's
`acquisition_expense_deducted`.

**Ties back.** `test_acquisition_expense_is_deducted_over_fifteen_years_from_july`: a 209
premium expense gives 7 the first year and 14 a year after, as in the SOA's example; the
deductions add up to what was capitalized.

---

## Step T3 — Taxable income before investments

**What.** The block's ordinary income from everything but its assets.

**Formula.**
```
other income[t] = operating_cash_flow[t] − (tax_reserve[t+1] − tax_reserve[t])
                  + capitalized[t] − deducted[t]
```

**Inputs.** The liability series (Step S2) with Steps T1 and T2; the valuation date.

**Code.** `block_tax` ([`runner/income_tax.py:133`](../src/amw/runner/income_tax.py#L133)), [`runner/income_tax.py:142`](../src/amw/runner/income_tax.py#L142).

**Output.** `BlockTax.feed` (`TaxFeed`), one amount for each asset month.

**Ties back.** `test_the_return_by_year_adds_up_and_agrees_with_one_written_separately`: each
year's lines add up to its ordinary income.

---

## Step T4 — Taxable investment income and gains

**What.** Interest is taxed as it accrues, less investment expenses. A tax-exempt municipal
bond's interest is 70% exempt (Section 812 gives policyholders 30%). Gains and losses are taxed
in the month of the sale, not as the IMR releases them. A default is a capital loss on
corporate securities (bonds and CLO tranches, Section 165(g)) and an ordinary loss on mortgage
loans and other structured securities (Section 166); `IncomeTax(capital_default_classes=...)`
changes the split. A holding whose `tax_basis` differs from its book value has the difference
taxed as it is written off, repaid or sold.

**Formula.**
```
investment income = Σ interest accrued × (1, or 30% if tax-exempt) − investment expenses
                    + (book − tax basis) × share of opening par repaid
capital gains     = realized gains + (book − tax basis) × share of opening par sold
                    − defaults on capital classes
ordinary loss     = defaults on the other classes
```

**Inputs.** The month's flows (Steps A5–A9); the inventory's `tax_exempt` and `tax_basis`.

**Code.** `_assess_tax` ([`assets/engine/income_tax.py:111`](../src/amw/assets/engine/income_tax.py#L111)), [`assets/engine/income_tax.py:115`](../src/amw/assets/engine/income_tax.py#L115), [`assets/engine/income_tax.py:127`](../src/amw/assets/engine/income_tax.py#L127);
the basis difference, `_difference_taken` ([`assets/engine/income_tax.py:95`](../src/amw/assets/engine/income_tax.py#L95)), [`assets/engine/income_tax.py:102`](../src/amw/assets/engine/income_tax.py#L102).

**Output.** `AssetResult.income_tax`, one row for each month.

**Ties back.** `test_a_given_tax_basis_is_taxed_as_the_holding_runs_off`: the difference is all
there at the start and falls in step with the holding.

---

## Step T5 — The return

**What.** The tax for a year at 21%, worked out each month on the year to date.

**Formula.**
```
tax[month] = 21% × taxable income of the year to date − tax charged so far this year
capital losses: against the same year's gains, then the 3 years before (earliest first), then the next 5
operating losses: used at once against the company's other income; with stand_alone=True
                  carried forward, against at most 80% of a later year's income
```
Operating losses used at once assume the rest of the company has income to set them against.
Capital losses are kept apart because the rest of the company may have no gains
(`capital_losses_at_once=True` assumes it has).

**Inputs.** Steps T3 and T4; `IncomeTax`.

**Code.** `TaxReturn` ([`core/income_tax.py:106`](../src/amw/core/income_tax.py#L106)), [`core/income_tax.py:127`](../src/amw/core/income_tax.py#L127); capital losses
[`core/income_tax.py:139`](../src/amw/core/income_tax.py#L139); operating losses [`core/income_tax.py:157`](../src/amw/core/income_tax.py#L157).

**Output.** `current_tax`, `unused_capital_losses`, `unused_operating_losses`; by year,
`AssetResult.tax_years` and `AlmResult.tax_returns`.

**Ties back.** `test_the_annual_return_agrees_with_one_written_separately` and
`test_losses_are_used_only_as_the_law_lets_them`.

---

## Step T6 — Paying the tax

**What.** The month's tax leaves the cash account the month after, so the assets that would
have been bought with it are not, and later income is lower. A refund comes in the same way.

**Formula.** `cash[t + 1]` (Step A7) is reduced by the tax of month `t`.

**Inputs.** Step T5.

**Code.** [`assets/engine/income_tax.py:135`](../src/amw/assets/engine/income_tax.py#L135) in `_assess_tax` ([`assets/engine/income_tax.py:111`](../src/amw/assets/engine/income_tax.py#L111)).

**Output.** `income_tax_paid` on the cash row, inside `net_asset_cashflow`; `tax_paid` in the
ALM rows.

**Ties back.** `test_tax_paid_inside_the_loop_is_the_run_with_that_tax_as_an_outflow`: a run
without tax that takes the same amounts as an outflow holds the same assets every month.

---

## Step T7 — Deferred tax

**Anchors.** [`runner/income_tax.py:184`](../src/amw/runner/income_tax.py#L184), [`runner/income_tax.py:193`](../src/amw/runner/income_tax.py#L193) and
[`runner/admitted_assets.py:93`](../src/amw/runner/admitted_assets.py#L93) (what counts)

**What.** What past differences between the statutory statement and the tax return will be worth later, and how much of it surplus may count
(SSAP 101).

**Formula.**
```
deferred tax = 21% × (statutory − tax reserve + undeducted acquisition expense
                      − (book value − tax basis) + unused operating losses)
reversing    = 21% × (fall in the reserve difference + acquisition expense deducted
                      + fall in book value over tax basis + operating losses used)      within 3 years, or 1
admitted     = min(deferred tax, reversing within 3 years, 15% × surplus before it)     RBC ratio > 300%
               min(deferred tax, reversing within 1 year, 10% × surplus before it)      RBC ratio > 200%
               0                                                                        otherwise
```
A net liability is held in full. Unused capital losses carry no deferred tax. What reverses comes from the block's own projection as it runs
off. The RBC ratio is Step R7's; a run without `rbc` takes the `rbc_ratio` given, or 4.0.

**The limits belong to the company.** A block's run applies them to the block as if it stood alone; `combine_rbc` applies them again to the
blocks' totals (Step C3).

**Inputs.** Steps T1–T5; surplus before deferred tax; the RBC ratio (Step R7).

**Code.** `_deferred_tax` ([`runner/income_tax.py:178`](../src/amw/runner/income_tax.py#L178)), `_reversing` ([`runner/income_tax.py:169`](../src/amw/runner/income_tax.py#L169));
`admitted_deferred_tax` ([`runner/admitted_assets.py:86`](../src/amw/runner/admitted_assets.py#L86)).

**Output.** `deferred_tax_asset`, `admitted_deferred_tax`.

**Ties back.** The SOA's example (Norberg, 2019): deferred tax 126, admitted 59 (`test_the_soas_annuity`);
`test_deferred_tax_is_admitted_by_reversal_surplus_and_rbc`; `test_a_deferred_tax_liability_is_held_in_full`.

---

## Step T8 — Surplus and net income after tax

**Anchors.** [`runner/income_tax.py:220`](../src/amw/runner/income_tax.py#L220), [`runner/income_tax.py:230`](../src/amw/runner/income_tax.py#L230), [`runner/income_tax.py:257`](../src/amw/runner/income_tax.py#L257) (the
return by year) and [`runner/admitted_assets.py:121`](../src/amw/runner/admitted_assets.py#L121) (surplus)

**What.** Current tax goes through net income, except the tax on gains and losses held in the IMR, which goes into the IMR with them. A change
in deferred tax goes straight to surplus.

**Formula.**
```
tax owed[t]   = the tax of the month before, worked out and not yet paid (Step T6)
surplus[t]    = asset_book_value − imr_balance − nonadmitted_imr − total_reserve
                − current_tax_payable + admitted_deferred_tax
net_income[t] = statutory_earnings − current_tax + 21% × gains and losses taken to the IMR
```

**Inputs.** Step S3's rows; Steps T5–T7 and T9.

**Code.** `with_income_tax` ([`runner/income_tax.py:204`](../src/amw/runner/income_tax.py#L204)), `apply` ([`runner/admitted_assets.py:107`](../src/amw/runner/admitted_assets.py#L107)); by year,
`tax_return_table` ([`runner/income_tax.py:236`](../src/amw/runner/income_tax.py#L236)).

**Output.** The tax columns of `AlmResult.frame`; `AlmResult.tax_returns`.

**Ties back.**
```
surplus[t+1] − surplus[t]        = net_income[t] + change in admitted deferred tax − change in nonadmitted IMR
current tax − change in deferred = 21% × (pre-tax income, gains counted when made − exempt interest
                                          + change in unused capital losses)
```
Both hold every month (`test_surplus_rolls_forward_after_tax`,
`test_total_tax_is_21_percent_of_income_apart_from_exempt_interest_and_unused_losses`); the second breaks only in a January when a capital
loss passes its fifth year unused. A zero rate gives the results before tax (`test_a_zero_rate_gives_the_results_before_tax`).

---

## Step T9 — Limits on a negative IMR

**Anchors.** [`assets/statutory.py:102`](../src/amw/assets/statutory.py#L102) (what goes into the IMR), [`runner/alm.py:486`](../src/amw/runner/alm.py#L486) (a loss in income) and
[`runner/admitted_assets.py:81`](../src/amw/runner/admitted_assets.py#L81) (what counts)

**What.** Gains and losses enter the IMR net of 21% tax. `ImrLimits` has two statutory limits. A negative IMR counts only up to 10% of
surplus, and only with an RBC ratio above 300% (INT 23-01 through 2027, the revised SSAP 7 after). And from January 1, 2028 a loss on an
asset sold to raise cash goes to income at once, while gains are still deferred: every forced sale in the asset run is such a sale.

**Formula.**
```
into the IMR    = (gain or loss − loss taken to income) × (1 − tax rate)
nonadmitted_imr = negative IMR − min(negative IMR, 10% × (surplus − negative IMR))      RBC ratio > 300%
                = all of it                                                             otherwise
```
The surplus here is before deferred tax. Like Step T7's, the limit is the company's: a block's run applies it to the block, and
`combine_rbc` to the totals.

**Inputs.** Step A9's gains and losses; Step S3's surplus; the RBC ratio (Step R7); the valuation date.

**Code.** `deferred` ([`assets/statutory.py:100`](../src/amw/assets/statutory.py#L100)); `nonadmitted` ([`runner/admitted_assets.py:77`](../src/amw/runner/admitted_assets.py#L77)),
`AdmissionRules` ([`runner/admitted_assets.py:100`](../src/amw/runner/admitted_assets.py#L100)).

**Output.** `nonadmitted_imr`, `realized_loss_in_income`.

**Ties back.** `test_a_negative_imr_counts_up_to_ten_percent_of_surplus` (by hand);
`test_from_2028_liquidity_losses_go_to_income_and_gains_stay_deferred`: the assets do not change, and surplus still rolls forward.

---

# US life risk-based capital — Steps R1–R7

`project_alm` works out the NAIC's life RBC formula at the valuation date and every December 31 of a run (`rbc=RbcRules()`; `None` leaves
it out). The factors are in `inputs/tables/naic/life_rbc_factors.csv`, by year-end, before tax, with the share of the tax rate each is
relieved by (`rbc_factors` ([`assumptions/rbc.py:46`](../src/amw/assumptions/rbc.py#L46))). The guide, with sources and the choices made, is
[Methods](methods.md#us-risk-based-capital).

```
asset run ─────────▶ R1 charge on each asset, ten largest exposures, callable excess ─┐
liability ─────────▶ R2 net amount at risk, reserves by interest rate risk            │
                       ├──▶ R3 insurance risk (C-2)                                   │
                       └──▶ R4 interest rate and business risk (C-3a, C-4a)           │
                                         │                                            │
                       R5 asset risk (C-1o), covariance, authorized control level ◀───┘
                                         │
surplus before deferred tax ──▶ R7 the ratio that decides what counts ──▶ T9 negative IMR, T7 deferred tax
                                         │                                            │
                       R6 ratio, action level, trend test, capital needed ◀── surplus ┘
```

R7 feeds the tax steps and comes before R6 in the run. It changes only what counts in surplus:
no cash flow depends on it, so nothing is solved for.

---

## Step R1 — Charges on the assets

**What.** Book value times the NAIC's factor for the asset: by designation for bonds and
structured securities, by risk category for commercial mortgages, one rate for cash. US government
bonds carry none and agency mortgage securities the best designation's. Collateralized loan
obligations have their own factors from year-end 2026. The ten largest exposures are charged
again (LR010), and half of what a callable asset's book value is above its call price is interest
rate risk (LR027).

**Formula.**
```
charge            = max(book value, 0) × factor(designation or CM category)      by kind of asset, before tax
cash              = book value of the cash account − the cash flow just paid in (Step S3's timing)
ten largest       = issuers ranked by book value outside NAIC 1 and CM1; each one's holdings, NAIC 1
                    included, charged min(factor, 45% − factor) again; bonds and mortgages apart
callable excess   = 50% × max(book value − call price × par, 0)                  once callable
```
A blank `naic_designation` is the middle notch of the rating: AAA 1.A, AA 1.C, A 1.F, BBB 2.B,
BB 3.B, B 4.B, CCC 5.B.

**Inputs.** Step A11's result, one row per asset; the inventory's `naic_designation`, `issuer`,
`sector`, `rating` and call terms; the purchase templates. A purchase has no issuer: it is taken
as spread over many.

**Code.** `asset_risk` ([`assets/rbc.py:171`](../src/amw/assets/rbc.py#L171)), [`assets/rbc.py:188`](../src/amw/assets/rbc.py#L188);
`_largest_exposures` ([`assets/rbc.py:157`](../src/amw/assets/rbc.py#L157)), [`assets/rbc.py:163`](../src/amw/assets/rbc.py#L163);
`_callable_excess` ([`assets/rbc.py:130`](../src/amw/assets/rbc.py#L130)), [`assets/rbc.py:138`](../src/amw/assets/rbc.py#L138).

**Output.** `RbcResult.exposures`: `bond_charge`, `agency_charge`, `clo_charge`, `mortgage_charge`,
`cash_charge`, `tax_base`, `callable_excess`; `RbcResult.largest`.

**Ties back.** `test_each_asset_is_charged_its_factor`,
`test_the_ten_largest_exposures_are_charged_twice_up_to_45_percent` and
`test_an_asset_above_its_call_price_adds_half_the_difference`, all by hand;
`test_mortgage_categories_follow_the_naics_table` checks every edge of the category table.

---

## Step R2 — What each contract is charged on

**What.** A life policy's net amount at risk, and each annuity's reserve by what stops its owner
surrendering when rates rise. The reserve is the contract's own (Annual Statement Exhibit 5), so
deficiency reserves and benefits already due are left out.

**Formula.**
```
net amount at risk = face amount × lives in force − reserve
low risk           = the reserve while a market value adjustment applies; every payout annuity
                     and life insurance reserve
medium risk        = otherwise, while the surrender charge is 5% or more of the account value
high risk          = otherwise
```

**Inputs.** The reserve (Steps 6d–6i, P7); Step 1e's guarantee periods and charges; `Product.rbc_class`; `Basis.rbc_exposures`, which
`build_basis` sets.

Business risk is charged on the premium of the year before each date. For the valuation date the projection estimates it from the policies
in force: `annual premium × months it was paying premiums in that year / 12 + single premiums of contracts sold in it`.

**Code.** `premium_in_prior_year` ([`projection/engine/rbc_items.py:77`](../src/amw/projection/engine/rbc_items.py#L77)), [`projection/engine/rbc_items.py:87`](../src/amw/projection/engine/rbc_items.py#L87);
`_rbc_columns` ([`projection/engine/rbc_items.py:57`](../src/amw/projection/engine/rbc_items.py#L57)), [`projection/engine/rbc_items.py:63`](../src/amw/projection/engine/rbc_items.py#L63),
[`projection/engine/rbc_items.py:68`](../src/amw/projection/engine/rbc_items.py#L68).

**Output.** `net_amount_at_risk`, `low_interest_risk_reserve`, `medium_interest_risk_reserve`,
`high_interest_risk_reserve`.

**Ties back.** `test_every_reserve_is_in_one_class_and_nothing_else_moves`: the classes add up to
the reserve contract by contract, and no other column changes;
`test_an_annuity_changes_class_as_its_protection_ends`, month by month.

---

## Step R3 — Insurance risk (C-2)

**What.** The chance that more people die, live longer or claim than the reserves expect.
Mortality and longevity losses rarely come together, so they are added with a −25% correlation.
Long-term care is charged on premium, claims and claim reserves; critical illness on the factors
for specified disease coverage, which is our reading.

**Formula.** After 21% tax, except specified disease, which is not relieved:
```
mortality  = net amount at risk × average factor        .40% to $500m, .175% to $25bn, .12% above
                                                        (.22%, .105%, .08% with pricing flexibility)
longevity  = payout annuity reserve × average factor    1.71% to $250m, 1.08% to $500m, .95% to $1bn, .89%
LTC        = 12.67% × premium + 31.68% × claims charged + 6.3% × claim reserve
claims charged = premium × average of this year's and last year's (claims / premium)
disease    = 3.5% × premium + $50,000 + 5% × claim reserve
C-2        = √(mortality² + longevity² − 2 × 25% × mortality × longevity) + LTC + disease
```
The average factor is over the bands the whole company fills. LTC premium over $50m takes 3.78%
and claims over $35m 10.12%; with no premium, claims take 46.82% and 15.22%. Claims incurred are
benefits paid plus the increase in the claim reserve. Premium and claims are those of the 12 months before
each date. What came before the valuation date is the company's own figure (`RbcRules.prior_year_premium`,
`prior_year_claims`) or an estimate: Step R2's for premium, and as many claims as in the first 12 months projected.

**Inputs.** Step R2; the liability's premium, benefits and claim reserve by month.

**Code.** `liability_exposures` ([`runner/rbc.py:183`](../src/amw/runner/rbc.py#L183)), [`runner/rbc.py:221`](../src/amw/runner/rbc.py#L221);
`_insurance_risk` ([`runner/rbc.py:236`](../src/amw/runner/rbc.py#L236)), [`runner/rbc.py:241`](../src/amw/runner/rbc.py#L241);
`insurance_total` ([`runner/rbc.py:250`](../src/amw/runner/rbc.py#L250)), [`runner/rbc.py:252`](../src/amw/runner/rbc.py#L252);
`_health_risk` ([`runner/rbc.py:256`](../src/amw/runner/rbc.py#L256)), [`runner/rbc.py:264`](../src/amw/runner/rbc.py#L264), [`runner/rbc.py:267`](../src/amw/runner/rbc.py#L267).

**Output.** `mortality_risk`, `longevity_risk`, `insurance_risk`.

**Ties back.** `test_long_term_care_is_charged_on_two_years_loss_ratios` and
`test_mortality_and_longevity_offset_and_a_larger_company_pays_less`, by hand.

---

## Step R4 — Interest rate and business risk (C-3a, C-4a)

**What.** Interest rate risk on annuity and life insurance reserves by Step R2's class, and
business risk (guaranty fund assessments and litigation) on the year's premium.

**Formula.** After 21% tax:
```
C-3a = .63% × low + 1.27% × medium + 2.53% × high + callable excess (Step R1, already after tax)
       (.95%, 1.90%, 3.80% without an unqualified opinion on asset adequacy)
C-4a = 2.53% × life and annuity premium + .63% × health premium
```
Long-term care's active-life reserves carry no interest rate charge in the NAIC's formula.

**Code.** `_interest_and_business_risk` ([`runner/rbc.py:276`](../src/amw/runner/rbc.py#L276)),
[`runner/rbc.py:281`](../src/amw/runner/rbc.py#L281), [`runner/rbc.py:284`](../src/amw/runner/rbc.py#L284).

**Output.** `annuity_interest_risk`, `interest_rate_risk`, `business_risk`.

**Ties back.** `test_the_authorized_control_level_is_the_one_worked_out_separately`.

---

## Step R5 — Asset risk and the authorized control level

**What.** Step R1's charges after tax, with the charge for a short list of issuers and the ten
largest again, joined to the other risks by the covariance formula.

**Formula.**
```
C-1o      = Σ charge × (1 − tax share × 21%)                       tax share 80% bonds, 75% mortgages and cash
            + 79% × bond charge × (issuer factor − 1) + 79% × ten largest
issuer factor = average over the issuers of 2.40 (first 50), 1.53 (next 50), .85 (next 400), .82 (rest);
                2.40 when the number is not known
RBC       = C-4a + √((C-1o + C-3a)² + C-2²)
operational risk         = max(3% × RBC − C-4a, 0)
authorized control level = (RBC + operational risk) / 2
```

**Code.** `_asset_risk` ([`runner/rbc.py:291`](../src/amw/runner/rbc.py#L291)), [`runner/rbc.py:297`](../src/amw/runner/rbc.py#L297), [`runner/rbc.py:303`](../src/amw/runner/rbc.py#L303);
`control_level` ([`runner/rbc.py:314`](../src/amw/runner/rbc.py#L314)), [`runner/rbc.py:316`](../src/amw/runner/rbc.py#L316), [`runner/rbc.py:318`](../src/amw/runner/rbc.py#L318).

**Output.** `asset_risk` with `issuer_risk` and `concentration_risk` inside it,
`rbc_after_covariance`, `operational_risk`, `authorized_control_level`.

**Ties back.** `test_the_issuer_factor_matches_millimans_figures`: 100 issuers 1.965, 1,000 .947,
5,000 .845. `test_the_authorized_control_level_is_the_one_worked_out_separately` rebuilds a run's
level at every year-end from the holdings and the printed factors. Blocks added together
with `combine_rbc` ([`runner/rbc.py:424`](../src/amw/runner/rbc.py#L424)) give the formula on the summed exposures
(`test_combining_a_block_with_itself`).

---

## Step R6 — Capital against what is required

**What.** The run's surplus as total adjusted capital, its ratio to the authorized control level,
the level of action it calls for, the trend test (LR035), the test of whether annuities need cash
flow testing for C-3 (LR049), and the capital a target ratio needs.

**Formula.**
```
rbc_ratio     = total adjusted capital / authorized control level (ACL)
action level  = company ≤ 200%, regulatory ≤ 150%, authorized control ≤ 100%, mandatory control ≤ 70%
trend test    = below 300%: company action when capital − max(fall in margin over the year,
                fall over three years / 3) < 190% × ACL,        margin = capital − ACL
testing needed = C-3a / (C-1o + C-2 + C-3a + C-4a) > 40%, or
                capital < C-4a + √((C-1o + C-3a + 6.5 × annuities' C-3a)² + C-2²)
required capital = target ratio × ACL                            target 8.0 = 400% of company action level
```

**Inputs.** Steps S3 and T8's surplus; Step R5; `RbcRules.target_ratio`.

**Code.** `rbc_result` ([`runner/rbc.py:408`](../src/amw/runner/rbc.py#L408)), [`runner/rbc.py:342`](../src/amw/runner/rbc.py#L342);
`_with_capital` ([`runner/rbc.py:338`](../src/amw/runner/rbc.py#L338)), [`runner/rbc.py:347`](../src/amw/runner/rbc.py#L347), [`runner/rbc.py:351`](../src/amw/runner/rbc.py#L351),
[`runner/rbc.py:360`](../src/amw/runner/rbc.py#L360), [`runner/rbc.py:367`](../src/amw/runner/rbc.py#L367).

**Output.** `RbcResult.frame`: `total_adjusted_capital`, `rbc_ratio`, `rbc_ratio_before_deferred_tax`,
`capital_after_trend`, `action_level`, `interest_share`, `interest_stress_ratio`,
`cash_flow_testing_needed`, `required_capital`, `excess_capital`.

**Ties back.** `test_action_levels_trend_and_target`, by hand.

---

## Step R7 — The ratio that decides what counts

**What.** How much deferred tax (Step T7) and negative IMR (Step T9) surplus may count depends on
the RBC ratio. With `rbc` rules the run uses its own, at the latest year-end, until the next. A
`rbc_ratio` given to `project_alm` is used instead.

**Formula.**
```
ratio for the IMR limit   = (surplus − deferred tax asset − negative IMR) / ACL        INT 23-01
ratio for deferred tax    = (surplus − deferred tax asset) / ACL                       after Step T9
```

Both leave out the asset they limit, so nothing has to be solved for.

**Code.** `BlockRbc.ratio_by_month` ([`runner/rbc.py:386`](../src/amw/runner/rbc.py#L386)), [`runner/rbc.py:390`](../src/amw/runner/rbc.py#L390);
[`runner/admitted_assets.py:113`](../src/amw/runner/admitted_assets.py#L113).

**Ties back.** `test_the_calculated_ratio_decides_what_counts_year_by_year`: each month's figures are
those of a run given the ratio its year falls in, surplus still rolls forward by net income, and no
cash flow moves. `test_working_out_rbc_changes_nothing_else`.

---

# Bermuda best estimate — Steps S4–S7

The Bermuda Monetary Authority's scenario-based approach (SBA) sets the best estimate liability as the starting assets the block needs, under
the most demanding of nine interest rate scenarios, to pay its best estimate cash flows when due.
`sba_best_estimate` ([`runner/sba.py:393`](../src/amw/runner/sba.py#L393)) does Steps S4–S6. The BMA's rules behind S4 are in [Methods](methods.md#bermuda-best-estimate).

```
inventory ──▶ S4 eligible portfolio: category, approvals, 10% limit, sellable flags; purchase menu
                      │
liability (best estimate, to run-off) ──▶ feed[t] ──▶ S5 per scenario: smallest multiple k that never borrows
                      │
                    S6 BEL = max over the nine scenarios ──▶ S7 the one spread that gives it
```

## Step S4 — Assets that may back the BEL, and which may be sold

**What.** Each holding's SBA type and category; the portfolio that backs the BEL; which
holdings and purchases the projection may sell.

**Formula.**
```
type      bond → public_bond | private_placement (sector names "private"); otherwise by asset class
category  cash, or investment grade (AAA–BBB, AGENCY, CM1–CM2):
              acceptable                 public_bond, cash
              acceptable_with_approval   private_placement, agency MBS/CMO, CMBS, ABS, CLO, mortgage loans
          BB, B, CM3–CM5                 limited_basis
          anything else (CCC, NR, …)     not_acceptable          (an inventory sba_category overrides)
eligible  not not_acceptable, and any approval needed is held
limited basis cut:  share = min(1, L / (1 − L) × MV(other eligible) / MV(limited basis)),  L = 10%
                    so limited basis = exactly L of the portfolio when it was above
sellable  type in sellable_types (public_bond) and not limited basis, and not marked unsellable
menu      templates classified the same way; keep eligible, not limited basis, of a type held
```

**Inputs.** The inventory (`asset_class`, `sector`, `rating`, optional `sba_category`,
`sba_sellable`, `sellable`); `SbaAssetRules`; the base scenario's month-0 curve for the
market values.

**Code.** `classify_sba_assets` ([`assets/sba.py:154`](../src/amw/assets/sba.py#L154)); [`assets/sba.py:172`](../src/amw/assets/sba.py#L172). `sba_portfolio` ([`assets/sba.py:245`](../src/amw/assets/sba.py#L245)); [`assets/sba.py:260`](../src/amw/assets/sba.py#L260). `opening_market_values` ([`assets/opening.py:56`](../src/amw/assets/opening.py#L56));
`sba_reinvestment_strategy` ([`assets/sba.py:295`](../src/amw/assets/sba.py#L295)).

**Output.** `SbaPortfolio`: `inventory` (as it backs the BEL, `sellable` set),
`classification`, `checks`; the purchase menu and why each template was kept.

**Ties back.** `test_each_holding_gets_the_category_its_type_and_rating_call_for`,
`test_limited_basis_above_the_limit_is_cut_back_to_exactly_the_limit` (the limited-basis share
is 10% to machine precision), `test_opening_market_values_are_the_engines_month_zero_values`,
`test_purchase_menu_keeps_what_may_back_the_bel_of_types_already_held`
(`tests/test_sba_assets.py`).

## Step S5 — The starting assets a scenario needs

**Anchors.** [`runner/sba.py:144`](../src/amw/runner/sba.py#L144), [`runner/sba.py:173`](../src/amw/runner/sba.py#L173) and [`runner/sba.py:234`](../src/amw/runner/sba.py#L234)

**What.** The smallest multiple `k` of the eligible portfolio whose cash account never goes below zero while the block's cash flows are paid in:
no borrowing, shortfalls met only by selling what may be sold.

**Formula.**
```
acc[t]          = Π_{u=1..t} (1 + i_m(short_rate(u − 1)))         $1 rolled up in the cash account, acc[0] = 1
A[t] / acc[t]   = Σ_{s ≤ t} feed[s] / acc[s]                      the block's own cash flows, discounted and added up
cash-only need  = max_t (−A[t]/acc[t])   if positive;   else −A[N]/acc[N] (zero or below: flagged negative, no assets projected)
room(k)         = min_t (cash[t] + market value of what may be sold[t]) / acc[t]        from the asset run with k × the portfolio
k passes when its cash never goes below zero (room(k) ≥ 0)
required assets = k × MV0          MV0 = the portfolio's market value today, on the base scenario's curve
```
**How `k` is found.** The first trial has the market value of the cash-only need. Each later one is where the straight line between the
largest failing and the smallest passing multiple crosses zero room, an end that has not moved twice running counting for half (the Illinois
method), or halfway between them when that does not close in. It stops when the two are within `tolerance` of each other and takes the one
that passes.

**Inputs.** `feed` (Step S2, to run-off); Step S4's portfolio and menu; the scenario; the asset engine.

**Code.** `required_starting_assets` ([`runner/sba.py:194`](../src/amw/runner/sba.py#L194)),
`cash_only_requirement` ([`runner/sba.py:136`](../src/amw/runner/sba.py#L136)), `short_rate_accumulation` ([`runner/sba.py:126`](../src/amw/runner/sba.py#L126)),
`_room` ([`runner/sba.py:170`](../src/amw/runner/sba.py#L170)), `_next_multiple` ([`runner/sba.py:181`](../src/amw/runner/sba.py#L181)); `runoff_feed` ([`runner/sba.py:361`](../src/amw/runner/sba.py#L361)).

**Output.** `RequiredAssets`: `required_assets`, `scale`, `negative`, `trials`, `trace`, `asset_sales`, `purchases`, `lowest_cash`, and the
asset run at the solved multiple.

**Ties back.** `tests/test_sba.py`: `test_cash_only_requirement_is_the_closed_form` (cash only, earning the short rate: the solve lands on the
cash-only need); `test_at_the_solved_multiple_the_cash_never_goes_below_zero_and_fewer_assets_borrow`;
`test_a_block_that_never_needs_cash_is_flagged_with_minus_its_present_value`.

## Step S6 — The SBA best estimate liability

**What.** Step S5 under each of the nine scenarios; the largest requirement is the BEL. A liability
that moves with interest rates is projected in each scenario first (Step S0) and brings each its own
cash flows ([`runner/sba.py:446`](../src/amw/runner/sba.py#L446)).

**Formula.**
```
BEL = max over scenarios of required assets            biting scenario = the argmax
cost of mismatch = BEL − required assets in the base scenario
dispersion = standard deviation (and range) of the eight stressed requirements
asset sales as a share of the BEL = Σ sale proceeds / BEL     (per scenario)
```

**Inputs.** The scenarios (by default the stored `bma_sba` set); Steps S4–S5.

**Code.** `sba_best_estimate` ([`runner/sba.py:393`](../src/amw/runner/sba.py#L393)); [`runner/sba.py:462`](../src/amw/runner/sba.py#L462);
`solve_scenarios` ([`runner/sba.py:286`](../src/amw/runner/sba.py#L286)) runs one scenario per worker.

**Output.** `SbaBelResult`: `bel`, `biting_scenario`, `cost_of_mismatch`, `by_scenario`,
`portfolio`, `menu`, `assets`.

**Ties back.** `test_bel_is_the_largest_requirement_and_mismatch_is_measured_from_the_base`;
`test_assets_that_may_not_be_sold_or_may_not_back_the_bel_raise_the_requirement`;
`test_a_liability_that_has_not_run_off_or_a_short_asset_horizon_is_refused`
(`tests/test_sba.py`).

## Step S7 — The spread that gives the best estimate

**What.** The one spread over the risk-free curve at which the block's cash flows are worth its best estimate. Bermuda's capital
(Step B2) values each policy on it.

**Formula.**
```
PV = Σ_t −feed[t] × (1 + s(t) + z)^(−t/12),  z solved (bisection) so PV = BEL        s(t) = base month-0 spot for a term of t months
```

**Inputs.** The feed and the best estimate of Step S6; the base scenario's month-0 curve.

**Code.** `liability_pv` ([`runner/liability_spread.py:27`](../src/amw/runner/liability_spread.py#L27)); [`runner/liability_spread.py:32`](../src/amw/runner/liability_spread.py#L32).
`solve_liability_spread` ([`runner/liability_spread.py:37`](../src/amw/runner/liability_spread.py#L37)).

**Output.** `z`, for the best estimate and for the base scenario's requirement.

**Ties back.** `test_the_spread_that_gives_a_value_is_the_one_it_was_discounted_at` (`tests/test_sba.py`).

---

# Bermuda solvency capital — Steps B1–B8

The Bermuda Monetary Authority's (BMA) solvency capital requirement, the BSCR, for a block and its assets, at the valuation date and later
year-ends of a finished ALM run. `project_bscr` ([`runner/bscr.py:497`](../src/amw/runner/bscr.py#L497)) works it out and changes nothing in the run. The factors are
in `inputs/tables/bma/`; the guide is [Methods](methods.md#bermuda-capital).

```
B1 asset charges ─┐
B2 values by policy ─ B3 interest rates ─┤
                  ├─ B4 insurance ───────┼─ B6 the formula ─ B8 capital, tax and the ratio
                  └─ B5 lapse, expense ──┤                    │
                                         └─ B7 risk margin ───┘
```

## Step B1 — The charge on each asset

**What.** Market value times the factor for the kind of asset and its BSCR rating.

**Formula.**
```
BSCR rating   = 1 AAA, 2 AA and agencies, 3 A, 4 BBB, 5 BB, 6 B, 7 CCC, 8 lower or not rated
bonds         = 0.4, 0.8, 1.5, 3, 8, 15, 26.3, 35% by rating; US government 0
agency MBS, CMO    = 0.6, 1.2, 2, 4, 11, 25, 35, 35%
CMBS, ABS, CLO     = 0.5, 1, 1.8, 3.5, 10, 20, 30, 35%
mortgage loans     = 5%                cash = 0.1 to 9% by the bank's rating (A: 0.3%)
fixed income charge = Σ market value × factor
```

**Inputs.** Step A11's market values, less the cash flow just paid in (as in Step S3);
`BscrRules.cash_rating`.

**Code.** `bscr_assets` ([`assets/bscr.py:78`](../src/amw/assets/bscr.py#L78)), [`assets/bscr.py:98`](../src/amw/assets/bscr.py#L98).

**Output.** `BscrAssets`: the charge by date, and each counterparty's value and charge.

**Ties back.** `test_each_asset_is_charged_its_factor_and_the_ten_largest_names_twice`, by hand.

---

## Step B2 — Each policy's best estimate, at any date

**What.** The SBA best estimate (Step S6) is one figure for a block on one date. The charges need it
policy by policy and at later dates. So two spreads over today's risk-free curve are solved for: one
at which the block's cash flows are worth the best estimate, one at which they are worth what the
base scenario alone needs. Both are held for later dates.

**Formula.**
```
value[p, m] = Σ_t outgo[p, m+t] × (1 + s_m(t) + spread)^(−t/12)          outgo = benefits + expenses − premium
s_m(t)      = the ALM scenario's spot rate at month m for t months
spreads     : Σ_p value[p, 0] = best estimate,    or = base scenario's requirement
```
Cash flows that move with interest rates (credited rates, lapses, lump sums) follow the scenario's
own rates up to month `m` and that month's forward rates after it, which is the SBA's base scenario.

**Code.** `_BlockRun` ([`runner/bscr.py:547`](../src/amw/runner/bscr.py#L547)), [`runner/bscr.py:593`](../src/amw/runner/bscr.py#L593);
`outlook` ([`runner/bscr_liability.py:147`](../src/amw/runner/bscr_liability.py#L147)), [`runner/bscr_liability.py:173`](../src/amw/runner/bscr_liability.py#L173),
[`runner/bscr_liability.py:179`](../src/amw/runner/bscr_liability.py#L179).

**Output.** `best_estimate`, `base_requirement`; `BscrResult.spreads`.

**Ties back.** `test_policy_values_add_up_to_the_best_estimate`;
`test_the_outlook_at_the_valuation_date_is_the_sba_base_scenario`. Against solving the SBA again in
full at year-end 2031, with rates level, the sample's best estimates are 0.5% low for the annuities,
0.4% low for the pensions, 2.6% high for long-term care and 5.4% high for whole life.

---

## Step B3 — Interest rate risk

**What.** The new formula shocks the curve and takes what the assets lose less what the best estimate
falls. The old one charges 2% a year of duration mismatch.

**Formula.**
```
shock at term t   = the BMA's US dollar shocks: 5 years +1.45% / −1.17%, 10 years +1.85% / −1.59%, 30 years +2.09% / −1.90%
loss[up, down]    = fall in the assets − fall in the best estimate          at the base scenario's spread
before offset     = max(loss[up], loss[down], 0)
offset            = min(50% × (best estimate − base scenario's requirement), 75% × before offset)
interest          = before offset − offset
old interest      = 2% × max(|D_A × A − D_L × L| / A, 1) × A × (1 − ALM credit)       A = bonds and mortgages
```
The assets are projected again from the valuation date with the shift from month `m` on, so callable
bonds and pools respond. Cash flows that move with interest rates are projected again too.

**Code.** `_interest` ([`runner/bscr.py:300`](../src/amw/runner/bscr.py#L300)), [`runner/bscr.py:303`](../src/amw/runner/bscr.py#L303),
[`runner/bscr.py:306`](../src/amw/runner/bscr.py#L306), [`runner/bscr.py:311`](../src/amw/runner/bscr.py#L311), [`runner/bscr.py:669`](../src/amw/runner/bscr.py#L669).

**Output.** `interest`, `loss_rates_up`, `loss_rates_down`, `sba_offset`, `duration_mismatch`,
`interest_old`.

**Ties back.** `test_a_bond_that_pays_the_liability_leaves_no_interest_rate_risk`;
`test_the_assets_valued_again_with_no_shock_are_the_runs_own`.

---

## Step B4 — Insurance risk

**What.** What the block is charged on at a date and every year after it until it has run off.

**Formula.**
```
mortality  = 0.397% × net amount at risk to $1bn, less above        half with premiums that can be changed
             net amount at risk = Σ_p max(face × policies in force − best estimate, 0)
longevity  = best estimate × 2, 3, 4, 5, 6% in payment at ages to 55, 65, 70, 80, over
             or 2, 3, 4, 5, 6, 7% deferred, by the age payments start: to 55, 60, 65, 70, 75, over
morbidity  = long-term care: 7% × reserve on claims + 12, 20 or 30% × premium
             critical illness: 1.191% × net amount at risk to $1bn, less above
other      = best estimate × 2% life and health, 0.5% annuities and claims
```
A joint annuity takes the younger life's age. Payments certain carry no longevity charge.

**Inputs.** Step B2's values; `BscrRules.adjustable_premiums`, `premium_guarantee_years`.

**Code.** `insurance_by_year` ([`runner/bscr_liability.py:227`](../src/amw/runner/bscr_liability.py#L227)),
[`runner/bscr_liability.py:244`](../src/amw/runner/bscr_liability.py#L244), [`runner/bscr_liability.py:205`](../src/amw/runner/bscr_liability.py#L205),
[`runner/bscr_liability.py:222`](../src/amw/runner/bscr_liability.py#L222), [`runner/bscr_liability.py:257`](../src/amw/runner/bscr_liability.py#L257);
`insurance_charges` ([`runner/bscr.py:204`](../src/amw/runner/bscr.py#L204)), [`runner/bscr.py:209`](../src/amw/runner/bscr.py#L209).

**Output.** `BscrResult.by_year`; `mortality`, `morbidity`, `longevity`, `other`.

**Ties back.** `test_whole_life_is_charged_on_its_net_amount_at_risk`,
`test_longevity_is_charged_by_the_youngest_life_and_the_age_payments_start`,
`test_long_term_care_and_critical_illness_are_charged_for_morbidity`: each by hand.

---

## Step B5 — Lapse and expense risk

**What.** The block projected again from each date with lapses 40% higher for good, 40% lower for good,
and with a mass lapse for a year (Step 1g). Expenses 6% higher and growing a point faster.

**Formula.**
```
change[p]  = value with the stress − value                       at the best estimate's spread
up, down   = Σ_p max(change[p], 0)
mass       = ½ × [Σ_p max(change[p], 0) + max(Σ_p change[p], 0)]
lapse      = max(up, down, mass)
mass lapse rate = max(3 × annual base rate, floor)               floor 20% category A, 15% B, 5% D (institutions 60, 30, 10%)
expense    = Σ_t expense[t] × (1.06 × ((1 + i + 1%) / (1 + i))^years − 1) × discount factor
```
A fixed annuity is in category A when it credits less than the 10-year Treasury rate less 2%, else in
B, like whole life and critical illness. Long-term care is in D.

**Code.** [`runner/bscr_liability.py:311`](../src/amw/runner/bscr_liability.py#L311), [`runner/bscr_liability.py:299`](../src/amw/runner/bscr_liability.py#L299),
[`runner/bscr_liability.py:281`](../src/amw/runner/bscr_liability.py#L281); [`runner/bscr.py:211`](../src/amw/runner/bscr.py#L211).

**Output.** `lapse`, `expense`; `lapse_up`, `lapse_down`, `mass_lapse`, `mass_lapse_netted` in `by_year`.

**Ties back.** `test_the_expense_charge_equals_projecting_higher_expenses`;
`test_lapse_losses_later_in_a_run_come_from_projecting_again_from_that_date`.

---

## Step B6 — The formula

**What.** The charges joined by the BMA's correlations: market risks, then insurance risks, then the two
together. While the rules phase in, the old formula and the old insurance module keep a weight.

**Formula.**
```
concentration = the ten largest counterparties' charge again
market     = √(c'R c) of fixed income, interest, concentration       fixed income–interest 25%, or 0 when rates up is the worse
insurance  = w × √(c'R c) of mortality, morbidity, longevity, lapse, expense
             + (1 − w) × √(c'R c) of mortality, morbidity, longevity, other
basic BSCR = √(market² + insurance² + 2 × 12.5% × market × insurance)
new        = basic BSCR × (1 + operational)
old        = √(fixed income² + old interest² + concentration² + mortality² + morbidity² + longevity²
               − ½ × mortality × longevity + other²) × (1 + operational, at most 10%)
before tax relief = old + W × (new − old)                                   the BSCR is that less tax relief (Step B8)
             year-end 2026: W 80%, w 30%; 2027: 90%, 40%; 2028: 100%, 50%; … w 100% from 2033
```
Lapse and expense risk take the place of `other`, which stood for both.

**Code.** `_capital_requirement` ([`runner/bscr.py:317`](../src/amw/runner/bscr.py#L317)), [`runner/bscr.py:293`](../src/amw/runner/bscr.py#L293),
[`runner/bscr.py:242`](../src/amw/runner/bscr.py#L242), [`runner/bscr.py:224`](../src/amw/runner/bscr.py#L224), [`runner/bscr.py:254`](../src/amw/runner/bscr.py#L254),
[`runner/bscr.py:232`](../src/amw/runner/bscr.py#L232), [`runner/bscr.py:258`](../src/amw/runner/bscr.py#L258).

**Output.** `market_risk`, `insurance_risk`, `basic_bscr`, `operational_risk`, `new_formula`, `old_formula`, `bscr`.

**Ties back.** `test_the_requirement_is_the_one_worked_out_separately` rebuilds every date from the
exposures and the printed factors. Blocks added together with
`combine_bscr` ([`runner/bscr.py:757`](../src/amw/runner/bscr.py#L757)) give the formula on the summed exposures
(`test_combining_blocks_is_the_formula_on_their_sum`).

---

## Step B7 — The risk margin

**What.** What another insurer would ask for holding the capital that insurance and operational risk
need until the block has run off: 6% a year of it.

**Formula.**
```
risk margin = 6% × Σ_k capital[k] / (1 + r_{k+1})^(k+1)          r_n = risk-free spot rate for n years
capital[k]  = the formula on Step B4's and B5's charges k years on, with that year's phase-in weights
lapse[k]    = the date's lapse losses × policies in force in k years / policies in force now
```

**Code.** `risk_margin` ([`runner/bscr.py:263`](../src/amw/runner/bscr.py#L263)), [`runner/bscr.py:274`](../src/amw/runner/bscr.py#L274),
[`runner/bscr.py:684`](../src/amw/runner/bscr.py#L684).

**Output.** `risk_margin`.

**Ties back.** `test_the_risk_margin_is_six_percent_a_year_of_the_capital_to_come`, by hand.

---

## Step B8 — Capital, tax and the ratio

**What.** The balance sheet at market value and best estimate, the tax the charge would save, and capital
against the requirement.

**Formula.**
```
difference   = the statutory balance sheet's over the tax return (Step T7, before tax)
               + (best estimate − statutory reserve) − (market − book value of assets)
deferred tax = rate × (difference + risk margin)                       a net asset counts only if supported
capital      = market value − best estimate − risk margin − tax owed + deferred tax
tax relief   = min(rate × new, max(deferred tax liability + rate × risk margin, 0), 20% × new)
BSCR         = before tax relief − tax relief
requirement  = max(BSCR, minimum margin)        minimum margin $0.5m, $4m over $250m of assets, $8m over $500m
target       = 120% × requirement               ratio = capital / requirement
```

**Code.** `_with_capital` ([`runner/bscr.py:340`](../src/amw/runner/bscr.py#L340)), [`runner/bscr.py:344`](../src/amw/runner/bscr.py#L344),
[`runner/bscr.py:349`](../src/amw/runner/bscr.py#L349), [`runner/bscr.py:353`](../src/amw/runner/bscr.py#L353),
[`runner/bscr.py:359`](../src/amw/runner/bscr.py#L359),
[`runner/bscr.py:355`](../src/amw/runner/bscr.py#L355); `_tax_position` ([`runner/bscr.py:739`](../src/amw/runner/bscr.py#L739)),
[`runner/bscr.py:746`](../src/amw/runner/bscr.py#L746).

**Output.** `capital`, `deferred_tax`, `tax_relief`, `enhanced_capital_requirement`, `target_capital`,
`bscr_ratio`, `excess_capital`.

**Ties back.** `test_the_capital_is_the_alm_runs_on_the_economic_basis`: the run's surplus and IMR,
restated to market value and best estimate, give the same capital.

---

# Distributable earnings — Steps D1–D7

What a block can pay its owner each December 31 and still hold the capital it needs, and what that is worth.
`project_distributable_earnings` ([`runner/distributable.py:687`](../src/amw/runner/distributable.py#L687)) repeats a finished ALM run (Steps S1–S3, T1–T9) with the dividends paid out of
its assets, on US risk-based capital (R1–R7) or the Bermuda requirement (B1–B8). The guide is
[Methods](methods.md#dividends-and-value).

```
ALM run ─ D1 a dividend leaves the assets ─ capital (R6 or B8) ─ D2 what can be paid
              ▲                                                        │
              └──────────── D3 correct the dividends, repeat ◀──────── ┤ D7 blocks share one
                                                                       │    company's capital
                              D4 the year's account ─ D5 values        │
                                        └─ D6 the ordinary limit ◀─────┘ once settled
```

## Step D1 — A dividend in the ALM run

**What.** A dividend leaves the block's cash on December 31, just before the year-end balance sheet is
struck. A negative one is money the owner adds. Capital and surplus are measured after it.

**Formula.**
```
external cash flow[t] = operating cash flow[t] − dividend[t]
surplus[t+1]          = surplus[t] + earnings[t] − dividend[t+1]
```

**Inputs.** `project_alm(dividends={scenario: an amount for each month 0..N})`.

**Code.** [`runner/alm.py:360`](../src/amw/runner/alm.py#L360), [`runner/alm.py:490`](../src/amw/runner/alm.py#L490).

**Output.** `dividend_paid` in `AlmResult.frame`: on row `t`, what is paid at the end of month `t`.

**Ties back.** `test_a_dividend_leaves_just_before_the_balance_sheet`;
`test_dividends_of_zero_change_nothing`, to the last digit.

---

## Step D2 — What can be paid

**What.** Capital above the target. On the Bermuda basis there is a second limit: statutory surplus may not fall below a floor (zero unless
changed), because the economic balance sheet counts future profit as capital.

**Formula.**
```
US       can be paid = can leave(target ratio × authorized control level)              8 = 400% of company action level
Bermuda  can be paid = min(capital − 120% × enhanced capital requirement,  can leave(floor))

can leave(wanted)    = surplus before limits − the least surplus before limits with which `wanted` counts
```
What counts of a deferred tax asset and a negative IMR depends on surplus itself (Steps T7 and T9), so a dollar paid can cost more than a
dollar of surplus. The limits are therefore worked backwards. Each lets the lesser of an `asset` and a `share` of surplus count above an RBC
ratio. From the lowest ratio to the highest:
```
least = wanted                                                                                    with nothing counted
least = max(wanted − asset,  wanted / (1 + share),  passes)      where least > passes = ratio × authorized control level + tolerance
```
first for deferred tax (with `wanted` plus a deferred tax liability), then for the IMR with that result as `wanted`. What counts jumps where
surplus passes a ratio. When `wanted` falls within such a jump no surplus gives it exactly: `passes` is the least that meets it, more than
`wanted` counts, and the block or company holds more than its target.

In a company of several blocks the target, the limits on what counts and the floor are the company's, on either basis. One block may go
below the floor if the others are above.

**Inputs.** `required_capital` (Step R6); `capital` and `enhanced_capital_requirement` (Step B8); `RbcRules.target_ratio`,
`DividendRules.bermuda_target`, `DividendRules.statutory_floor`; what the limits look at, `RbcResult.exposures`.

**Code.** `_state` ([`runner/distributable.py:326`](../src/amw/runner/distributable.py#L326)), [`runner/distributable.py:348`](../src/amw/runner/distributable.py#L348),
[`runner/distributable.py:354`](../src/amw/runner/distributable.py#L354); `can_leave` ([`runner/rbc.py:154`](../src/amw/runner/rbc.py#L154)),
[`runner/rbc.py:158`](../src/amw/runner/rbc.py#L158); `needed_before` ([`runner/admitted_assets.py:125`](../src/amw/runner/admitted_assets.py#L125)),
[`runner/admitted_assets.py:136`](../src/amw/runner/admitted_assets.py#L136).

**Ties back.** `test_what_is_left_meets_both_bermuda_limits_and_one_exactly`;
`test_the_limits_backwards_give_the_least_surplus_with_which_an_amount_counts`, on 2,000 balance sheets;
`test_where_what_counts_jumps_the_most_is_paid_that_meets_the_target`.

---

## Step D3 — Repeating the run until the dividends settle

**What.** A dividend lowers what the assets earn, the capital charged on them and every later dividend, so it cannot be read off the run
without dividends. The run is repeated, correcting every dividend each time, until nothing more can be paid at any date (Step D2).

**Formula.** The room at a date is what is left over a limit of Step D2. With `slope[k, j]` what a dollar paid at date `j` does to the room
at date `k`, and the dates taken in turn:
```
left[k]       = room[k] + Σ_{j<k} slope[k, j] × change[j]
change[k]     = −left[k] / slope[k, k]
first slopes  : a dollar paid is gone at its date and, with what it would have earned after tax (Step D4), at every later one
after a pass  : slope[k, 0..k] += (change in room[k] − Σ_{j≤k} slope[k, j] × change[j]) × change[0..k] / Σ_{j≤k} change[j]²
```
The last line is Broyden's method: the smallest change in the slopes that explains what the pass did. In a company, `change` and `room` have
an entry for each block, and a dollar one block pays moves the room of all of them.

Two more rules decide how much. With the Bermuda floor the tighter limit, the company holds over its target what brings its statutory surplus
to the floor. With `owner_adds_capital=False` the company's dividend is never negative, and what it is short of the target is shared like the
requirement. Either way the room left to a block is not 0 but
```
room[k]       = share of the company's requirement (Step D7) × what the company holds over its target
```
The share depends on what every block would have to hold by itself, which answers the dividends of the dates before: a dividend is paid in cash,
so what is charged for at its own date is the same. By how much is known from each block's own dividends, settled first (`_relief`), and is
corrected with the other slopes.

Settled: every block's dividend, and the company's, within `tolerance` × opening reserve (0.001%) of what the limits leave.

On the Bermuda basis every pass values the assets again on the shocked curves (Step B3), which takes most of the time; the liability side is
worked out once.

**Code.** `_Scenario.settle` ([`runner/distributable.py:472`](../src/amw/runner/distributable.py#L472)), [`runner/distributable.py:487`](../src/amw/runner/distributable.py#L487);
`_Response` ([`runner/distributable.py:364`](../src/amw/runner/distributable.py#L364)), [`runner/distributable.py:391`](../src/amw/runner/distributable.py#L391);
`_correction` ([`runner/distributable.py:427`](../src/amw/runner/distributable.py#L427)), [`runner/distributable.py:432`](../src/amw/runner/distributable.py#L432);
`_more_to_pay` ([`runner/distributable.py:398`](../src/amw/runner/distributable.py#L398)), [`runner/distributable.py:408`](../src/amw/runner/distributable.py#L408),
[`runner/distributable.py:411`](../src/amw/runner/distributable.py#L411), [`runner/distributable.py:414`](../src/amw/runner/distributable.py#L414);
`repeat_bscr` ([`runner/bscr.py:534`](../src/amw/runner/bscr.py#L534)).

**Output.** `DistributableResult.alm`, the run with its dividends paid; `passes`.

**Ties back.** `test_what_is_left_is_the_us_target_at_every_year_end`: a fresh run with those dividends has an RBC ratio of 800% at every
date. The Bermuda test does the same with `project_bscr`.

---

## Step D4 — The account of each year

**What.** The owner's interest is the block's statutory surplus, on either basis. Each year's change in it is
split into what the surplus itself earned and what the business made.

**Formula.**
```
distributable earnings = net income + other changes in surplus − increase in the surplus held
income on surplus      = after-tax earned rate × surplus held at the start of the year
profit on the business = net income + other changes in surplus − income on surplus
after-tax earned rate  = Π over the year's months (1 + net investment income / book value × (1 − tax rate)) − 1
```
Other changes in surplus are the change in admitted deferred tax (Step T8) less the change in nonadmitted
IMR (Step T9). At the first date they are what the first payment does to those two, since both depend on
surplus.

**Code.** `_account` ([`runner/distributable.py:515`](../src/amw/runner/distributable.py#L515)), [`runner/distributable.py:523`](../src/amw/runner/distributable.py#L523),
[`runner/distributable.py:525`](../src/amw/runner/distributable.py#L525); [`runner/distributable.py:509`](../src/amw/runner/distributable.py#L509).

**Output.** `DistributableResult.frame`.

**Ties back.** `test_the_account_adds_up_and_its_parts_are_the_runs_own`.

---

## Step D5 — What it is worth

**What.** Present values at each discount rate, and what holding capital costs an owner who wants that rate.

**Formula.** With `v = 1 / (1 + rate)`, and `day one` the payment at the valuation date:
```
present value         = Σ distributable earnings after the valuation date × v^years + surplus released at the end × v^years
appraisal value       = day one + present value
cost of capital       = Σ (surplus held at the start of the year × rate − income on it) × v^years
value of the business = present value − surplus held = Σ profit on the business × v^years − cost of capital
appraisal value       = opening surplus + change in deferred tax on day one + value of the business
return on capital     : the rate at which the present value is the surplus held at the start
```

**Code.** `distributable_values` ([`runner/distributable.py:574`](../src/amw/runner/distributable.py#L574)), [`runner/distributable.py:593`](../src/amw/runner/distributable.py#L593),
[`runner/distributable.py:596`](../src/amw/runner/distributable.py#L596), [`runner/distributable.py:603`](../src/amw/runner/distributable.py#L603).

**Output.** `DistributableResult.values`.

**Ties back.** `test_values_worked_by_hand`;
`test_the_value_of_the_business_is_its_profit_less_the_cost_of_capital`, the identity in question 22 of the
Academy's embedded value practice note.

---

## Step D6 — The dividend that needs no approval

**What.** The most an insurer may pay in a year without asking first. It is reported, and changes nothing.

**Formula.**
```
US (Delaware and others)  max(10% × surplus at the last December 31, net gain from operations of the year before it)
Bermuda                   25% × statutory surplus at the last year-end
net gain from operations  = net income before default losses and losses on sales taken to income
```

**Code.** `_with_ordinary_limit` ([`runner/distributable.py:543`](../src/amw/runner/distributable.py#L543)), [`runner/distributable.py:546`](../src/amw/runner/distributable.py#L546);
[`runner/distributable.py:534`](../src/amw/runner/distributable.py#L534).

**Output.** `net_gain`, `ordinary_dividend_limit` (blank where it needs a year before the run), `over_ordinary_limit`.

**Ties back.** `test_the_dividend_that_needs_no_approval`.

---

## Step D7 — Several blocks in one company

**What.** The company's requirement, worked out on the blocks together, is less than theirs added up. Each block holds its share of it, and
the runs are repeated until the company's dividends settle.

**Formula.**
```
block's target  = company's target × block's own requirement / the blocks' requirements added up
block's surplus = its surplus before the limits of Steps T7 and T9 + deferred tax − its part of what the company cannot count
block's capital = US       that surplus
                  Bermuda  its own economic capital + the same share of (the company's − the blocks' added up)
```
The limits on deferred tax and a negative IMR in statutory surplus are the company's, on either basis. What does not count of them falls on
the blocks that have the deferred tax asset or the negative IMR, in proportion. On the economic balance sheet the risk margin and deferred
tax are worked out on the company together.

**Code.** `combine_distributable` ([`runner/distributable.py:724`](../src/amw/runner/distributable.py#L724)), `_state` ([`runner/distributable.py:326`](../src/amw/runner/distributable.py#L326)),
[`runner/distributable.py:301`](../src/amw/runner/distributable.py#L301); `_counted_capital` ([`runner/distributable.py:291`](../src/amw/runner/distributable.py#L291)),
[`runner/distributable.py:287`](../src/amw/runner/distributable.py#L287).

**Output.** A `DistributableResult` for the company, with each block's in `blocks`; what the blocks pay adds up to the company's dividend.
Its `statutory` is the company's risk-based capital, which has what counts in statutory surplus.

**Ties back.** `test_blocks_pay_what_their_company_pays`; `test_a_company_of_one_block_is_the_block`;
`test_the_formulas_tie_to_the_engine_in_bermuda`: a Bermuda company's surplus is what its own limits leave.

---

# A company — Steps C1–C5

`run_company` ([`runner/company.py:381`](../src/amw/runner/company.py#L381)) takes a company, read from a folder of files by
`read_company` ([`runner/company_files.py:260`](../src/amw/runner/company_files.py#L260)), and runs every
block of it in one or both regimes. How to use it is in the [guide](guide.md).

```
company.json, policies, assets ─▶ C1 each block: liability and assets in every scenario ─▶ C2 its Bermuda best estimate and requirement
                                                        │                                            │
                                  D1–D7 dividends ◀─────┴────────▶ C3 the company: blocks together ◀─┘
                                                                              │
           F1–F4 statements · V1–V4 diversification · W1–W2 what-ifs · C5 cash flows and assets by feature ─▶ C4 tables
```

## Step C1 — Each block with its assets

**What.** A block's policies are projected in every scenario on the best estimate basis, with its statutory reserves, and then with its
assets, after tax.

**Formula.**
```
liability[scenario] = Steps 0–9 or 1b–6j or P1–P9 on build_basis("best_estimate") with the scenario's interest rates
                      once for all scenarios when the block's cash flows do not move with interest rates
run[scenario]       = project_alm (Steps S0–S3, T1–T9, R1–R7) from the block's own opening position:
                      its assets as the file has them, or sized to cover × the opening reserve (Step S1),
                      at the market values the file gives (Step A3), its IMR (Step A10) and the acquisition
                      expense of its past tax returns (Step T2)
```
Blocks run at the same time, one in each worker process.

**Inputs.** `Company`: its blocks (policies, assets, assumption set, `cover`, opening balances), scenarios, years, tax and capital rules.

**Code.** `_BlockTask` ([`runner/company.py:293`](../src/amw/runner/company.py#L293)), `liability` ([`runner/company.py:318`](../src/amw/runner/company.py#L318)), [`runner/company.py:304`](../src/amw/runner/company.py#L304).

**Output.** `RegimeResult.alm[block]`, an `AlmResult`.

**Ties back.** `tests/test_company.py`: `test_the_lines_come_from_the_monthly_run`, a block's year added up from the months of its run;
`test_a_block_opens_with_its_own_balances`.

---

## Step C2 — A block's Bermuda best estimate and requirement

**What.** The same run on Bermuda's basis: the block's best estimate liability on the BMA's nine scenarios, then its capital requirement at
each year-end.

**Formula.**
```
best estimate = Step S6 on the nine SBA scenarios built from the first scenario's curve at the valuation date
requirement   = Steps B1–B8 at the valuation date and each December 31 of `bermuda_years` (every one unless given), in every scenario
```

**Code.** [`runner/company.py:310`](../src/amw/runner/company.py#L310); `sba_best_estimate` ([`runner/sba.py:393`](../src/amw/runner/sba.py#L393)), `project_bscr` ([`runner/bscr.py:497`](../src/amw/runner/bscr.py#L497)).

**Output.** `CompanyResult.best_estimates[block]`, an `SbaBelResult`; `RegimeResult.capital[block]`, a `BscrResult`.

**Ties back.** Step F4: the best estimate in the capital requirement is the one Step S6 gives.

---

## Step C3 — The company is its blocks together

**What.** The company is not run again: it is what its blocks are charged on, added up, with the capital formula applied to the total.
That is where their risks offset each other.

**Formula.**
```
company's exposure = Σ over blocks of exposure            each one of Steps R1–R4 or B1–B5, by scenario and date
company's capital  = Steps R3–R7 or B4–B8 on those totals, and on the balance sheets added up
block × size       = every exposure and balance × size, then the same formula          (what-ifs and Step V4)
```
Limits that belong to a company are applied to the totals: deferred tax and a negative IMR (Steps T7, T9), the ten largest exposures, the
factors that fall with size, the minimum margin. With dividends, each block's are worked out by itself, then the company's (Step D7).

**Code.** `_company_result` ([`runner/company.py:407`](../src/amw/runner/company.py#L407)), [`runner/company.py:409`](../src/amw/runner/company.py#L409);
`combine_rbc` ([`runner/rbc.py:424`](../src/amw/runner/rbc.py#L424)), `combine_bscr` ([`runner/bscr.py:757`](../src/amw/runner/bscr.py#L757)); `scale_rbc` ([`runner/rbc.py:458`](../src/amw/runner/rbc.py#L458)),
[`runner/rbc.py:464`](../src/amw/runner/rbc.py#L464); `scale_bscr` ([`runner/bscr.py:791`](../src/amw/runner/bscr.py#L791)), [`runner/bscr.py:796`](../src/amw/runner/bscr.py#L796).

**Output.** `RegimeResult.capital["company"]`.

**Ties back.** `test_the_company_is_its_blocks_with_the_formula_on_the_total`; `test_a_block_at_other_sizes`: a block at twice its size is
charged on twice as much.

---

## Step C4 — Results as tables

**What.** Every statement line, check, diversification figure, what-if and dividend, and the cash flows and assets of Step C5, in a folder of
tables, `output/companies/<name>-<valuation date>/`. It calculates nothing of its own: the dashboard and other programs read them.

**Code.** `write_company` ([`runner/company_tables.py:104`](../src/amw/runner/company_tables.py#L104)), `statements_table` ([`runner/company_tables.py:63`](../src/amw/runner/company_tables.py#L63)),
`diversification_tables` ([`runner/company_tables.py:78`](../src/amw/runner/company_tables.py#L78)), `what_if_table` ([`runner/company_tables.py:89`](../src/amw/runner/company_tables.py#L89)).

---

## Step C5 — Cash flows and assets by feature

**What.** Each block's cash flows, reserves and lives by year, added up by the features of its policies: sex, issue age in tens, plan (one
with no premiums left to pay is `paid up`), and any column of words in the policy file, such as a region. Its assets the same way by where
they came from (held at the start, bought since, cash), class, rating and sector. The dashboard's Projection and Assets pages filter these.

**Formula.**
```
flow at a date      = Σ over the months since the date before                    the dates are the valuation date and each December 31
balance at a date   = the balance that month
present value       = Σ over months t   cash flow[t] × v(t)                          v at the basis's discount rate (Step 7)
cash                = cash account − that month's liability cash flow, which comes after the balance sheet (Step F1)
```
Policies are projected once more, to the end of the block; the assets are the run's. A feature needs 2 to 12 levels, and one that would
make more than 3,000 combinations is left out.

**Code.** `policies_by_feature` ([`runner/by_feature.py:120`](../src/amw/runner/by_feature.py#L120)), `assets_by_feature` ([`runner/by_feature.py:149`](../src/amw/runner/by_feature.py#L149)),
[`runner/by_feature.py:84`](../src/amw/runner/by_feature.py#L84), [`runner/by_feature.py:111`](../src/amw/runner/by_feature.py#L111), [`runner/by_feature.py:137`](../src/amw/runner/by_feature.py#L137).

**Output.** `policies.parquet` and `assets.parquet` ([data dictionary](data-dictionary.md#company-tables)).

**Ties back.** `tests/test_by_feature.py`: any feature adds up to the block, and the block to the statements of a company that pays no
dividends.

---

# Statements — Steps F1–F4

`financial_statements` ([`runner/statements.py:344`](../src/amw/runner/statements.py#L344)) lays out the balance sheet, income statement,
movement in surplus and capital requirement of a block or of the company, one column for each December 31. Every line comes from the runs
above; nothing is projected here.

## Step F1 — From months to years

**What.** Balances are those at each December 31, and flows the sum of the year's months.

**Formula.**
```
flow of a year    = Σ over the ALM months since the date before          the assets' ALM month t is asset month t + 1
balance           = the ALM row at December 31
cash              = cash account − that month's liability cash flow, which comes after the balance sheet
company's line    = Σ over blocks, except what is worked out on the company as a whole:
                    deferred tax and negative IMR that count, risk margin, requirement
```
The first column, the valuation date, closes no year, so it has balances and no flows. A run that leaves year-ends out (`bermuda_years`) has
columns of several years, which are headed with all of them, such as "2028-2031" (`years_covered`):
```
first year covered = the date's year + 1 − the years since the date before, rounded up
```

**Code.** `run_by_year` ([`runner/statements.py:197`](../src/amw/runner/statements.py#L197)), [`runner/statements.py:204`](../src/amw/runner/statements.py#L204),
[`runner/statements.py:220`](../src/amw/runner/statements.py#L220); `_together` ([`runner/statements.py:230`](../src/amw/runner/statements.py#L230)),
[`runner/statements.py:238`](../src/amw/runner/statements.py#L238); `years_covered` ([`runner/statements.py:146`](../src/amw/runner/statements.py#L146)), [`runner/statements.py:149`](../src/amw/runner/statements.py#L149).

---

## Step F2 — US statutory statements

**What.** The balance sheet at book value and statutory reserves, and the income statement in the order of the annual statement.

**Formula.**
```
total assets      = invested assets at book + deferred premiums + deferred tax asset and negative IMR that count
surplus           = total assets − reserves − IMR − tax owed − deferred tax liability
net gain          = premium + investment income − investment expense + IMR released
                    − benefits − reserve increase − expenses − tax on operations
net income        = net gain − default losses − losses on sales that do not go to the IMR
surplus at end    = surplus at start + net income + change in deferred tax that counts
                    − increase in negative IMR that does not count − dividends
company action    = RBC ratio to the authorized control level / 2
```

**Code.** `_us` ([`runner/statements.py:246`](../src/amw/runner/statements.py#L246)), [`runner/statements.py:255`](../src/amw/runner/statements.py#L255), [`runner/statements.py:260`](../src/amw/runner/statements.py#L260),
[`runner/statements.py:265`](../src/amw/runner/statements.py#L265), [`runner/statements.py:277`](../src/amw/runner/statements.py#L277),
[`runner/statements.py:288`](../src/amw/runner/statements.py#L288).

---

## Step F3 — Bermuda economic balance sheet

**What.** Assets at market value against the best estimate and the risk margin, and an income statement that explains the change in capital
from one year-end to the next.

**Formula.**
```
capital           = market value − best estimate − risk margin − tax owed − deferred tax liability (+ a supported asset)
net income        = premium + investment income − investment expense + realized gains + change in unrealized gains − default losses
                    − benefits − expenses − increase in best estimate − increase in risk margin
                    − current tax − increase in deferred tax liability
capital at end    = capital at start + net income − dividends
lapse, expense    = charge × its phase-in weight;   other insurance risk = charge × (1 − that weight)          as they enter Step B6
```

**Code.** `_bermuda` ([`runner/statements.py:297`](../src/amw/runner/statements.py#L297)), [`runner/statements.py:305`](../src/amw/runner/statements.py#L305),
[`runner/statements.py:313`](../src/amw/runner/statements.py#L313), [`runner/statements.py:324`](../src/amw/runner/statements.py#L324), [`runner/statements.py:333`](../src/amw/runner/statements.py#L333).

---

## Step F4 — Do they reconcile?

**What.** Every statement is checked against the runs it came from: assets less liabilities against the capital of Step R6 or B8, each year's
movement against the next balance sheet, assets by class, reserves by kind and tax owed against the runs' totals, the opening best estimate
against Step S6's.

**Formula.** `reconciles = largest difference ≤ 0.00001% of the assets` (0.0001% for the best estimate, which Step B2 solves for).

**Code.** `reconcile` ([`runner/statements.py:378`](../src/amw/runner/statements.py#L378)), [`runner/statements.py:387`](../src/amw/runner/statements.py#L387).

**Output.** A table with one row for each check, block and scenario. `python -m amw.runner` prints how many hold.

**Ties back.** `test_statements_reconcile_in_both_regimes`; `test_a_statement_as_a_table`. The statements workbook
([Excel workbooks](guide.md)) works out every line again in Excel.

---

# Diversification — Steps V1–V4

How much less capital the blocks need together than apart, in either regime, which blocks bring it about, and from what.
`diversification` ([`runner/diversification.py:110`](../src/amw/runner/diversification.py#L110)) works from the exposures of Step C3 and projects nothing.
Capital here is what the target takes: `required_capital` (Step R6) or `target_capital` (Step B8), with Bermuda's risk margin beside it.

## Step V1 — What each block adds

**What.** The requirement of every combination of blocks, and from those what each block needs alone, what it adds to the others, and a fair
share of the company's requirement.

**Formula.** With `R(S)` the requirement of the blocks in `S` together (Step C3) and `n` blocks:
```
benefit of the company = Σ_b R({b}) − R(all)
alone(b)               = R({b})
adds last(b)           = R(all) − R(all but b)
average share(b)       = Σ over sets S of the other blocks   |S|! (n − |S| − 1)! / n! × (R(S and b) − R(S))
block's benefit        = alone(b) − average share(b)                     these add up to the company's
```
The average share is the block's added requirement averaged over every order the blocks could join in (Shapley's value). With more than ten
blocks only single blocks, pairs, all but one and all are worked out, and there is no average share.

**Code.** [`runner/diversification.py:116`](../src/amw/runner/diversification.py#L116); `_shapley` ([`runner/diversification.py:97`](../src/amw/runner/diversification.py#L97)),
[`runner/diversification.py:102`](../src/amw/runner/diversification.py#L102).

**Output.** `Diversification.company`, `Diversification.by_block`.

---

## Step V2 — Pairs of blocks

**What.** Which blocks offset each other: what two save if they were the only ones.

**Formula.** `benefit(a, b) = R({a}) + R({b}) − R({a, b})`.

**Code.** [`runner/diversification.py:132`](../src/amw/runner/diversification.py#L132).

**Output.** `Diversification.pairs`; `matrix()` lays them out block by block.

---

## Step V3 — Where the benefit comes from

**What.** The formula put together a step at a time, from the blocks' own requirements to the company's. What each step takes off is one
source of the benefit, and they add up to it.

**Formula.**
```
US       (1) blocks' own control levels added up   (2) their risks added up, then the covariance     asset and interest rate risk against insurance risk
         (3) with the company's asset risk: ten largest exposures and number of issuers              large exposures and issuers
         (4) with mortality against longevity                                                        mortality against longevity
         (5) with the factors for the company's size                                                 lower factors for size
Bermuda  (1) blocks' own added up (2) their market and insurance modules added up                    market against insurance risk
         (3) their charges added up, then the correlations                                           within market and within insurance risk
         (4) the company's interest rate charge: one block's gains against another's losses          interest rate netting
         (5) all the company's charges: size, ten largest names, lapses up against down              size, names and lapses
         less tax relief lost, and the minimum margin each block would have to meet by itself
source   = step before − step after, × the target multiple
```

**Code.** `_us_sources` ([`runner/diversification.py:151`](../src/amw/runner/diversification.py#L151)), [`runner/diversification.py:161`](../src/amw/runner/diversification.py#L161);
`_bermuda_sources` ([`runner/diversification.py:173`](../src/amw/runner/diversification.py#L173)), [`runner/diversification.py:186`](../src/amw/runner/diversification.py#L186),
[`runner/diversification.py:194`](../src/amw/runner/diversification.py#L194).

**Output.** `Diversification.sources`.

---

## Step V4 — More or less of a block

**What.** The company's requirement and the benefit with one block at other sizes, from none of it to three times: how much more of it the
company could write before it stops helping.

**Formula.** `benefit(x) = R(x × b) + R(others) − R(x × b and others)`, with `x × b` as in Step C3.

**Code.** `size_sensitivity` ([`runner/diversification.py:206`](../src/amw/runner/diversification.py#L206)), [`runner/diversification.py:228`](../src/amw/runner/diversification.py#L228).

**Ties back (V1–V4).** `test_the_average_share_by_hand`; `test_the_benefit_is_the_same_from_every_side`: blocks, pairs and sources give one
benefit; `test_a_block_at_other_sizes`.

---

# What-ifs — Steps W1–W2

`run_what_ifs` ([`runner/what_if.py:251`](../src/amw/runner/what_if.py#L251)) changes a company and runs it again beside the company as it stands.
Blocks a what-if does not touch are not run again. `standard_what_ifs` ([`runner/what_if.py:147`](../src/amw/runner/what_if.py#L147)) has nine to start from.

## Step W1 — Changing a company

**What.** A `WhatIf` can change the best estimate assumptions, the market from today on, a block's size or its assets, or any setting of the
company.

**Formula.**
```
assumption rate[t]  = base rate[t] × multiple                    mortality also × (1 − extra improvement)^(years from the valuation date)
expense[t]          = today's cost × multiple × (1 + inflation + what is added)^years          commissions and premium taxes stay
size x              : policies in force, par, book value, tax basis, last year's premium and claims × x
market shock        : every scenario's curve, spreads and default rates from today on (`AssetShock`)
```
A multiple comes on top of one the basis has already. Statutory reserves stay on their locked-in assumptions, so a change in best estimate
moves cash flows and the Bermuda best estimate, not the US reserve basis.

**Code.** `WhatIf` ([`runner/what_if.py:41`](../src/amw/runner/what_if.py#L41)), `apply` ([`runner/what_if.py:94`](../src/amw/runner/what_if.py#L94)), [`runner/what_if.py:103`](../src/amw/runner/what_if.py#L103),
[`runner/what_if.py:119`](../src/amw/runner/what_if.py#L119), [`runner/what_if.py:127`](../src/amw/runner/what_if.py#L127), [`runner/what_if.py:142`](../src/amw/runner/what_if.py#L142).

---

## Step W2 — What changes

**What.** For the company or a block, at each year-end: capital, requirement, ratio and what is above the requirement, net income so far, and
with dividends what has been paid and the value of the business.

**Formula.** `net income so far = Σ over the years since the valuation date`; `change = figure with the what-if − figure without it`. The
ratio is the RBC ratio to company action level, or the BSCR ratio.

**Code.** `WhatIfResults` ([`runner/what_if.py:215`](../src/amw/runner/what_if.py#L215)), `figures` ([`runner/what_if.py:221`](../src/amw/runner/what_if.py#L221)), [`runner/what_if.py:202`](../src/amw/runner/what_if.py#L202).

**Ties back (W1–W2).** `test_what_a_what_if_changes`; `test_a_what_if_runs_again_only_what_it_touches`.
