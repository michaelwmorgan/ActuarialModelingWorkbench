# Architecture

Why the workbench is built as it is. The [code map](code-map.md) says which file does what, the [visual code map](visual-code-map.md) draws a
run, and the [formula map](formula-map.md) says what each step works out.

- [Layers](#layers) · [What they hand each other](#what-they-hand-each-other)
- Decisions: [assumptions are data](#assumptions-are-data) · [two bases in one run](#two-bases-in-one-run) · [three ways through the
  liability projection](#three-ways-through-the-liability-projection) · [assets: everything about a holding
  first](#assets-everything-about-a-holding-first) · [one place where liabilities and assets
  meet](#one-place-where-liabilities-and-assets-meet) · [tax in the month loop](#tax-in-the-month-loop) · [capital in each
  regime](#capital-in-each-regime) · [a company is its blocks added up](#a-company-is-its-blocks-added-up) · [dividends repeat the
  run](#dividends-repeat-the-run) · [workbooks are a second calculation](#workbooks-are-a-second-calculation)
- [Large runs](#large-runs) · [What the tests hold in place](#what-the-tests-hold-in-place)

---

## Layers

One package, `amw`, in layers. A layer uses only the ones below it, which `lint-imports` checks on every change.

| Layer | Does |
|---|---|
| `amw.audit` | Excel workbooks that work the results out again |
| `amw.runner` | Assets and liabilities together, tax, capital in both regimes, dividends, companies, what-ifs |
| `amw.reporting` | Adds results up by month and year |
| `amw.projection` and `amw.assets` | The liability projection, and the asset projection |
| `amw.assumptions` | Tables and factors, put together into a basis |
| `amw.core` | Dates, discounting, results, the basis |

`amw.projection` and `amw.assets` sit side by side and neither uses the other. Each can be read, tested and replaced by itself, and there is
one place where they meet, `amw.runner.alm`. What both need, such as the rules of the tax return, is in `amw.core`.

The [dashboard](guide.md#dashboard) is outside the package. It reads files that runs have written, and works out nothing of its own.

## What they hand each other

| | Holds | Made by | Used by |
|---|---|---|---|
| Policy file | One row for each policy or cell | You | The projection |
| `Basis` | Rates, reserve method, interest, expenses, stresses | `build_basis` | The projection |
| `ProjectionResult` | A row for each policy and month: cash flows, reserves, lives, and what tax and capital are worked out on | `ProjectionEngine` | `project_alm`, reports |
| `EconomicScenario` | Curves, spreads, defaults and recoveries by month | A scenario folder, `AssetShock` | The assets, and liabilities that move with rates |
| `AssetResult` | A row for each asset and month: balances and flows | `AssetProjectionEngine` | `project_alm`, reports |
| `AlmResult` | A row for each scenario and month: balance sheet and income, after tax, with RBC | `project_alm` | Capital, dividends, statements |
| `RbcResult`, `BscrResult` | A row for each scenario and year-end: charges, requirement, ratio, and the exposures behind them | `project_alm`, `project_bscr` | Statements, diversification, dividends |
| `CompanyResult` | All of these for every block, and for the company, in each regime | `run_company` | Statements, what-ifs, dashboard, workbooks |

Each is a small object around plain tables, so any of them can be looked at or saved at any point.

---

## Assumptions are data

A manifest says which table serves which basis, and the columns of a table say what it is looked up by. The engine asks a provider for rates
and never opens a file, so a company's own tables need no change of code.

Tables hold yearly rates, as they are published. The projection turns them into monthly ones, `1 − (1 − q)^(1/12)`, after the factors that
apply to the year's rate. A stress multiplies the monthly rate.

## Two bases in one run

Cash flows run on the best estimate. The reserves beside them are statutory: valued on the statutory tables, interest and method, and held
for the lives that the best estimate still has (`Basis.reserve_basis`, which `build_basis("best_estimate")` fills in). So one projection
gives both sides of a statutory statement.

A net premium is fixed when a policy is issued. To find it for a policy already in force, the reserve basis is projected from the policy's
issue.

## Three ways through the liability projection

What decides a policy's payments differs by product, so there are three paths. The product's terms choose between them.

| | Products | What decides | Code |
|---|---|---|---|
| Morbidity | Long-term care, critical illness | How long each claim has lasted, so claims are followed by the month they began | [`engine/morbidity.py`](../src/amw/projection/engine/morbidity.py) |
| Life | Whole life, deferred annuities | The policy's own values, which come before the lives because lapses read them | [`engine/life.py`](../src/amw/projection/engine/life.py) |
| Payout | Pensions | Which of two people is alive, and whether payments have begun | [`engine/payout.py`](../src/amw/projection/engine/payout.py) |

All three give the same columns, and add their own. What comes after them (assets, tax, capital, reports) reads a result without asking
which product it is.

Within a path all policies are worked out at once, in arrays of (policies x months). A step is a function that takes the arrays of the steps
before it and returns its own, in the order of the formula map.

## Assets: everything about a holding first

Each holding is first projected to maturity under the scenario: its cash flows, with calls and prepayments, its book and market value, and
its defaults. The walk through the months then only does what depends on the month's cash: pays the block, buys with what is over, sells
when it is short and releases the IMR.

Assets bought later go through the same code as those held from the start, as holdings that begin in the month of purchase. Every purchase
is at par: its coupon is solved for on the same valuation. So book and market value start equal.

## One place where liabilities and assets meet

The assets take one thing from the liability each month: its operating cash flow (premium less benefits, commissions, premium taxes and
expenses). A liability whose crediting and lapses move with interest rates is projected once for each scenario first, on that scenario's
curves.

Both projections put a month's liability cash flow at its start, so month `t` of one is month `t` of the other, and in every scenario

```
surplus[t+1] = surplus[t] + profit[t]
```

## Tax in the month loop

Tax is on unless it is turned off, and the assets pay it. It depends on the month's investment income and gains, and what it takes cannot be
reinvested. So it is worked out inside the walk through the months, on the year to date, and paid the month after. No second run is needed.
The liability's part of the return (premium, benefits, tax reserves, acquisition expense) is worked out beforehand.

Deferred tax comes after the walk, and so does how much of it and of a negative IMR surplus may count: nothing in the assets depends on
either.

## Capital in each regime

**US.** Every charge is a factor on something already in the run, so RBC is read off it. The requirement does not depend on surplus, so it
comes first. The ratio before deferred tax then says how much deferred tax and negative IMR count, and the finished surplus is compared with
the requirement.

**Bermuda.** The charges are losses in value under shocks, so the block is projected again: under other lapses and rates, with the assets
valued on shifted curves from every year-end. That is a step of its own on a finished run. It also needs the scenario-based best estimate, a
search for the smallest portfolio that pays the block's cash flows. The search is made at the valuation date. At later dates the cash flows
still to come are valued at the spread that search implies ([how close that is](methods.md#bermuda-capital)).

The factors and correlations of both are data by year-end in `inputs/tables/`. A year they have not been checked for is refused.

## A company is its blocks added up

Each block is projected with its own assets, and nothing passes between blocks. A capital result keeps what each risk is charged on, before
any factor that depends on the size of the whole. So a company, any pair of its blocks, or a block at half its size can be worked out
without another projection:

- diversification applies the formula to every combination of blocks;
- a what-if projects only the blocks it touches;
- the statements put lines of the runs together, and add nothing to them.

## Dividends repeat the run

A dividend lowers what the assets earn, the capital charged on them and every later dividend. No formula gives the one that leaves capital
exactly at its target. So the run is repeated with the dividends corrected each time, until every year-end is within 0.001% of the opening
reserve.

A dividend changes neither the liability nor what each dollar of a month's purchases does, so a repeat keeps both and takes a fraction of
the first run's time.

## Workbooks are a second calculation

The Excel workbooks do not show the engine's results. They work them out again from the inputs, in formulas, and compare. The formulas
follow the formula map and share no code with the engine, so a mistake in one does not carry over to the other. The tests recalculate the
workbooks, change an input, and check that the engine makes the same change.

---

## Large runs

- **Policies.** `ProjectionEngine.project_segments` reads a policy file in pieces, projects them on several processes and keeps totals by
  month and segment. They are the totals of a full run.
- **Scenarios, dates and blocks.** `workers=` spreads them over processes, each of which keeps to one thread. The answer does not depend on
  how many there are, but for rounding in the last digits.

## What the tests hold in place

Each step has a test against figures worked out another way. Beside those:

- Surplus rolls forward, balance sheets balance and no cash goes missing, in every scenario and for every product.
- Published figures are matched where there are any, such as the SOA's annuity values and worked examples of tax reserves and deferred tax.
- Every workbook agrees with the engine, before and after an input is changed.
- The guides are tested too: links to code land on the line they name, every column is in the data dictionary, every file has its header,
  and the examples can be run.
- Code that nothing uses fails the build.
