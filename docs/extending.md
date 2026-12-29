# Extending the workbench

How to add the things that most often need adding. Each recipe names the files to touch.

| To add | Touch | Recipe |
|---|---|---|
| A company, a block, a scenario, a what-if | Files only | [Running a company](guide.md#your-own-company) |
| Another valuation date | Files only | [Each new valuation](guide.md#each-new-valuation) |
| A company's own tables, a factor by region or class | Files only | [1](#1-an-assumption-set-or-a-factor) |
| Next year's capital factors | CSV files, and one number | [2](#2-another-year-of-capital-factors) |
| A product | `projection/products.py` | [3](#3-a-product) |
| An assumption the engine does not know | `core/basis.py`, `assumptions/providers.py`, the step that uses it | [4](#4-an-assumption) |
| A reserve method | `core/basis.py`, `projection/reserves.py` | [5](#5-a-reserve-method) |
| A result column or a statement line | `core/result.py`, the step that makes it, `runner/statements.py` | [6](#6-a-result-column-or-a-statement-line) |
| Something else for spare cash to buy | Nothing, or `assets/strategy.py` | [7](#7-a-purchase-template) |
| An asset class | `assets/schema.py`, then `assets/pools.py` or `assets/engine/holdings.py` | [8](#8-an-asset-class) |
| An Excel workbook | `amw/audit/` | [9](#9-an-excel-workbook) |
| A dashboard page | `dashboard/pages/` | [10](#10-a-dashboard-page) |

Whatever you change, keep the trail: a comment `# FORMULA-MAP: Step …` on the line that calculates, an entry in the [formula
map](formula-map.md), a row in the [data dictionary](data-dictionary.md), and a test against a figure worked out another way. Then
`pytest` and `lint-imports`.

Some of the guides are kept in step by the tests, which can also put them right:

| After | Run |
|---|---|
| Moving code | `python tests/test_formula_map.py` and `python tests/test_visual_code_map.py`, for the line numbers of the formula map and the [visual code map](visual-code-map.md) |
| Adding a file, or changing what one is for | `python tests/test_docs.py`, for the [code map](code-map.md) |

---

## 1. An assumption set, or a factor

No code. A set is a folder with a `manifest.json` and CSV files.

1. Copy the set nearest to what you need: for a company, one of the sample's (`inputs/companies/sample/assumptions/`) to
   `inputs/companies/private/<company>/assumptions/<block>_<year>`. To ship one with the workbench, a set in `inputs/assumptions/` to another
   folder there.
2. Replace the files, keeping the names of the columns a rate is looked up by. A table may have more or fewer of them: the first columns are
   what it is by, the last is the rate.
3. Name it in a company's block: `"assumption_set": "../assumptions/<block>_<year>"`, or by name alone when it is in `inputs/assumptions/`.
   In Python, `build_basis("best_estimate", tables_dir=...)` takes the folder and `assumption_set=...` the name.

**A factor** multiplies a rate by something else about a policy. Any column of the policy file will do:

```json
"modifiers": {"incidence": [{"file": "incidence_region_factor.csv", "value_col": "factor"}]}
```

with a file of `region,factor`. A region that is not in the file multiplies by 1. When the policies have no `region` column the factor is
left out, and `--review` says so. The [data dictionary](data-dictionary.md#manifestjson) has the manifest in full.

---

## 2. Another year of capital factors

The factors are data, by the year-end they start from: [`life_rbc_factors.csv`](../inputs/tables/naic/life_rbc_factors.csv) (NAIC) and
[`bscr_factors.csv`](../inputs/tables/bma/bscr_factors.csv) (Bermuda Monetary Authority). A run whose valuation year has not been checked is
refused.

1. Go through the year's instructions. For each factor that changed add rows with the new `from_year`: all the bands of that `group` and
   `item`.
2. Move the last year of `RBC_YEARS` ([`assumptions/rbc.py`](../src/amw/assumptions/rbc.py)) or `BSCR_YEARS`
   ([`assumptions/bscr.py`](../src/amw/assumptions/bscr.py)).
3. If the formula itself changed, change its step: R1–R7 in [`runner/rbc.py`](../src/amw/runner/rbc.py), B1–B8 in
   [`runner/bscr.py`](../src/amw/runner/bscr.py), and the same step of the Excel workbook, which will otherwise stop tying.

Valuation rates, Treasury yields, retirement ages and mortality tables are files as well. The README in a folder of `inputs/tables/` says
where each comes from.

---

## 3. A product

A product says what its policies can be, what makes them leave, and what they pay. The engine reads only that.

**The same product with other terms** (a surrender charge schedule, free withdrawals, a crediting spread): a subclass with its own name.

```python
from dataclasses import replace

from amw.core import PRODUCT_REGISTRY
from amw.projection.products import MygaProduct


class OurAnnuity(MygaProduct):
    """Our five-year annuity: charges of 8% to 4%, 5% a year free."""

    name = "our_annuity"
    policy_terms = replace(MygaProduct.policy_terms, surrender_charges={5: (0.08, 0.07, 0.06, 0.05, 0.04)}, free_withdrawal=0.05)


PRODUCT_REGISTRY.register(OurAnnuity.name, OurAnnuity())
```

**Another kind of claim**: disability income, say, is long-term care's engine with its own tables and capital class.

```python
from amw.core import AssumptionType
from amw.projection.products import LTCProduct


class DisabilityIncome(LTCProduct):
    """Disability income: a monthly benefit while disabled."""

    name = "di"
    rbc_class = "long_term_care"                                 # until the formula has a class of its own for it

    def active_decrements(self):
        return (AssumptionType.MORTALITY, AssumptionType.LAPSE, AssumptionType.INCIDENCE)
```

| A product sets | To |
|---|---|
| `name` | What a policy file and a company name it by |
| `active_decrements()` | What takes active lives: mortality, lapse, new claims |
| `benefit_kind` | `continuance`, a benefit each month of a claim; `lump_sum`; `both`; `none` |
| `policy_terms` | Life and annuities: what each exit pays, charges, crediting, lapses (`PolicyValueTerms`, in [`engine/terms.py`](../src/amw/projection/engine/terms.py)) |
| `payout_terms` | Payout annuities (`PayoutAnnuityTerms`, in the same file) |
| `rbc_class`, `acquisition_expense_class` | Its line in the capital formula, and in the tax law |
| `policy_columns`, `amount_column` | The columns it reads with what a blank is taken as, and the one with the amount a policy is for: `--review` uses them |

Add a product that ships to `register_products()` in [`projection/products.py`](../src/amw/projection/products.py). Then its assumption set
(recipe 1) and its columns in the data dictionary.

---

## 4. An assumption

A new table for an assumption the engine has needs no code: recipe 1. For one it does not have:

1. A member of `AssumptionType` in [`core/basis.py`](../src/amw/core/basis.py): its value is its key in a manifest.
2. How it is served, in [`assumptions/providers.py`](../src/amw/assumptions/providers.py). A yearly rate by policy and month comes through
   `rate_grid` (monthly) or `annual_rate_grid`, factors and A/E included, with nothing to add. Claims run off through `claim_tables`.
3. Where it is used. One that takes active lives goes into `_build_decrement_arrays` and `_roll_forward_active_lives`
   ([`engine/active.py`](../src/amw/projection/engine/active.py)). Anything else goes into the step it belongs to.

A stress (`Basis.stressed`, or `multipliers` in a company's block) then works on it by name, if the step applies `basis.overlays`.

---

## 5. A reserve method

For long-term care and critical illness the active-life reserve is worked out by a small object for each `ValuationMethod`
([`projection/reserves.py`](../src/amw/projection/reserves.py), Step 6b). The claim reserve is the same whatever the method.

1. A member of `ValuationMethod` in [`core/basis.py`](../src/amw/core/basis.py).
2. A subclass of `ReserveMethod`: `outgo` (benefits, with expenses if the method counts them) and `premium_stream` (the premium the method
   takes credit for). `PreliminaryTermReserve` and `GrossPremiumReserve` show both. A premium fixed at issue sets `premium_fixed_at_issue =
   True`, and the engine then gives the method each policy projected from its issue (`inp.issue`).
3. `register_reserve_method(ValuationMethod.<yours>, <your class>())`.

It is used by a set whose manifest names it (`valuation_method`), or by a policy whose `valuation_method` column does. Life insurance and
annuity reserves are worked out a year at a time in [`projection/statutory.py`](../src/amw/projection/statutory.py) (Steps 6d–6j), and
pensions' in [`engine/payout_reserves.py`](../src/amw/projection/engine/payout_reserves.py) (Step P7).

---

## 6. A result column, or a statement line

1. Its name in the enum it belongs to in [`core/result.py`](../src/amw/core/result.py): `CashFlow`, `ReserveItem`, `Occupancy`,
   `PolicyValue`, `TaxItem` or `RbcItem`. Totals, the results store and the dashboard's tables take it from there.
2. Its values, a (policies x months) array, in the step that works it out, added to the columns that step hands to `_assemble_frame`
   ([`engine/frame.py`](../src/amw/projection/engine/frame.py)).
3. A benefit goes into `BENEFIT_COLUMNS` as well, so that an ALM run pays it from the assets.
4. To show it on a statement, a `Line` in `LINES` and its value in `_us` or `_bermuda`
   ([`runner/statements.py`](../src/amw/runner/statements.py)). The checks of Step F4 fail when a line is left out of a total.

---

## 7. A purchase template

What spare cash buys. A template is an inventory row not bought yet: any class, with any of the inventory's terms counted from the month of
purchase. The coupon is set at purchase so that the asset is worth par (Step A8).

```python
from amw.assets import PurchaseTemplate, ReinvestmentStrategy

strategy = ReinvestmentStrategy(
    name="with callable bonds",
    templates=(
        PurchaseTemplate("corp_a_10y", rating="A", maturity_months=120, weight=0.6),
        PurchaseTemplate("callable_a_10y", rating="A", maturity_months=120, weight=0.2,
                         terms={"call_type": "fixed", "first_call_months": 60, "call_price": 1.0}),
        PurchaseTemplate("agency_mbs_30y", asset_class="mbs", maturity_months=360, weight=0.2),
    ),
)
```

Weights are shares of each month's spare cash, in proportion. `TEMPLATE_TERMS` lists the terms a template can have. A plain bullet bond runs
in closed form, and anything else on the holdings' own code, which is slower. Use one with `project_alm(strategy=strategy)`, or for a block
of a company in Python with `company.with_block("annuities", strategy=strategy)`; without one it is `default_strategy()`.

---

## 8. An asset class

First ask whether it needs one:

- **A fixed schedule that a bond row can describe** (a municipal bond, a private placement, a zero): no. Use `asset_class="bond"` with its
  `amortization`, call terms, `sector` and `spread_adjustment`.
- **A loan or pool that prepays**: a new member of the pools, which reuses their projection.
- **Something else** (a floating rate note, say): its own cash flows and market value.

A class differs from the others only in Steps A1–A4: cash flows, book value, market value and defaults, month by month to maturity. The walk
through the months, sales, the IMR and the result read only those.

1. [`assets/schema.py`](../src/amw/assets/schema.py): a member of `AssetClass`, the groups it belongs to (`POOL_CLASSES` and the others),
   its default rating and sector, any new column in `AssetSchema.OPTIONAL` (an `AssetColumn` says what a blank is taken as) and its checks
   in `coerce_assets`.
2. A pool: its prepayment rate in `_smm_grid`, and its market value in `project_pools` and `pool_value_at_start`
   ([`assets/pools.py`](../src/amw/assets/pools.py)). Anything else: a branch in `_project_holdings`
   ([`assets/engine/holdings.py`](../src/amw/assets/engine/holdings.py)), as `_project_bonds` is for bonds, and in `values_when_bought`
   ([`assets/engine/purchases.py`](../src/amw/assets/engine/purchases.py)), so that it can be bought at par.
3. Every rating it uses needs a spread, a default rate and a recovery rate in each [economic scenario
   set](data-dictionary.md#economic-scenarios).
4. What it is charged: its expense rate (`InvestmentExpenses`, [`assets/statutory.py`](../src/amw/assets/statutory.py)), and its risk
   charges in [`assets/rbc.py`](../src/amw/assets/rbc.py) (Step R1), [`assets/bscr.py`](../src/amw/assets/bscr.py) (Step B1) and
   [`assets/sba.py`](../src/amw/assets/sba.py) (Step S4).
5. Its line on the balance sheet, in [`runner/statements.py`](../src/amw/runner/statements.py).
6. Tests: its cash flows against a calculation by hand, and a row in `mixed_portfolio()` (`tests/test_asset_classes.py`), so that the tests
   of cash and book value cover it.

---

## 9. An Excel workbook

A module of [`amw/audit/`](../src/amw/audit) that writes the inputs, the formulas and a `Check` sheet with what
[`sheets.py`](../src/amw/audit/sheets.py) gives it: `Book`, `Grid` for the references, `Comparison` for each figure beside the engine's.
[`bonds.py`](../src/amw/audit/bonds.py), which has all its sheets in one module, is a good one to start from. For the reserve of a product
start from [`whole_life_reserve.py`](../src/amw/audit/whole_life_reserve.py), whose rate tables, choice of a policy and comparison by month
come from [`table_sheets.py`](../src/amw/audit/table_sheets.py) and [`policy_sheets.py`](../src/amw/audit/policy_sheets.py). Every number
that is worked out is a formula, one step in a cell; what comes from the engine is grey and only compared. Each input needs an entry that
says where it is set and which line of the engine reads it. Test the workbook with `recalculate(path)`, which works the formulas out without
Excel, and with an input changed.

- **One step in a cell**, at most 160 characters and four brackets deep, with a name for each input. A test keeps every workbook to it.
- **A heading and a few words for each step** that tell it from every other one on the `Formula list`, which the same test checks.
- **An entry for each input** in `amw.audit.input_map_policies` or `amw.audit.input_map_company`: a workbook is not written without.
- **The rest**: export the writer from `amw/audit/__init__.py`, and add its kind to `amw/audit/__main__.py`.

---

## 10. A dashboard page

1. Write the functions that make its tables, in [`block_data.py`](../dashboard/block_data.py),
   [`company_data.py`](../dashboard/company_data.py) or a new module.
2. Write `dashboard/pages/<name>.py` with what [`pages/base.py`](../dashboard/pages/base.py) asks of a page: a key, an address, a name, a
   heading, its status and its layout. Start the id of every component with the key, since all pages share one application.
3. Put it in `PAGES` in [`pages/__init__.py`](../dashboard/pages/__init__.py). The navigation bar and the first page follow from there.
4. Test its tables against the figures they come from. `tests/test_dashboard_app.py` checks the rest: that ids and addresses are unique, that
   every choice on the page is connected to something, and that it opens.
