# Guide

- [Install](#install) · [Run the sample company](#run-the-sample-company) · [Your own company](#your-own-company) · [Your own
  assumptions](#your-own-assumptions) · [Each new valuation](#each-new-valuation) · [What-ifs](#what-ifs)
- [Dashboard](#dashboard) · [Excel workbooks](#excel-workbooks) · [Results in Python](#results-in-python) · [Tracing a number](#tracing-a-number)

## Install

From the folder with `README.md`, with Python 3.10 or later:

```bash
python -m venv .venv
.venv\Scripts\activate                        # Windows; elsewhere: source .venv/bin/activate
pip install -e ".[all]"
```

`pip install -e .` is enough to run a company. The extras add to it: `dashboard`, `audit` (Excel workbooks, and policy and asset files in
Excel) and `dev` (the tests).

## Run the sample company

`sample` has four blocks: annuities, pensions, whole life and long-term care, each with assets of 105% of its statutory reserve. It has files
for two valuation dates, December 31, 2025 and 2026.

```bash
python -m amw.runner sample --regimes us                             # US only
python -m amw.runner sample                                          # both regimes
python -m amw.runner sample/2025-12-31                               # the valuation before
python -m amw.runner sample --regimes us --what-ifs                  # and what changes if something is different
python -m amw.runner sample --regimes us --years 30 --dividends      # and what it can pay its owner
```

`sample` alone is the latest valuation date the company has files for. The main figures are printed, and the tables go to
`output/companies/<company>-<valuation date>/`, where the dashboard reads them: every valuation that has been run is on its list. Bermuda takes
most of the time, because every stress projects the policies again at every year-end: `--bermuda-years 2031` works it out at the valuation date
and that year-end only. With `--what-ifs` it does all of that again for each change, so begin with `--regimes us`. `--help` lists every option.

## Your own company

The sample's folder is the layout to copy. What belongs to one valuation date is in that date's folder. The assumption sets are beside them,
because a set is often used at more than one date:

```text
inputs/companies/<name>/
  assumptions/                 the company's assumption sets, a folder each, named by what it is for and the year it was set
    whole_life_2025/
    whole_life_2026/
  2025-12-31/                  a folder a valuation date
    company.json               the blocks, scenarios, opening balances and choices at that date
    policies/whole_life.csv    a file a block
    assets/whole_life.csv      a file a block
  2026-12-31/
    company.json
    policies/whole_life.csv
    assets/whole_life.csv
```

1. **Copy** `inputs/companies/sample` to `inputs/companies/private/<name>`, keep one date and rename it to yours. Git ignores everything in
   `private/`.
2. **Policies**, in `policies/`. One file a block (`.csv`, `.parquet` or `.xlsx`): a row a policy, or a row for `count` policies alike. The
   columns are in the [data dictionary](data-dictionary.md#model-point-inputs). Keep a policy's `model_point_id` the same at every date, so
   that two valuations can be compared. A policy issued in the month before the valuation date is taken as issued on it, with its first
   premium still to come: leave the `account_value` of such an annuity blank, or its premium is counted twice.
3. **Assets**, in `assets/`. One file a block, [a row a holding](data-dictionary.md#asset-inputs), with `book_value`, `market_value`,
   `naic_designation` and `issuer` where you have them.
4. **Assumptions**, in `assumptions/`. [A set a block](#your-own-assumptions). `multipliers` on a block scale a whole assumption.
5. **`company.json`.** The blocks, their opening balances, the economic scenarios and the choices of each regime. [Every
   setting](../inputs/companies/README.md) is listed with its default. Take out `cover`, which scales the sample's assets to its reserves.
6. **Review** what was read before running it:

   ```bash
   python -m amw.runner inputs/companies/private/<name> --review
   ```

It shows each block's policies, amounts, opening reserve and assets to tie to your own totals, and the columns nothing reads. A cell or a
setting that cannot be right stops the run with one sentence that says where it is.

## Your own assumptions

An assumption set is a folder with a [`manifest.json`](data-dictionary.md#manifestjson) and the CSV files it names. A table has a column for each
thing the rate depends on, and the rate last. The sample company's sets are the ones to copy:
[`whole_life_2026`](../inputs/companies/sample/assumptions/whole_life_2026/manifest.json), for example, has its own lapses and factors on
mortality by sex and smoker status, to fill in from a study, and takes the rest from the shipped `life`.

1. **Copy** the set nearest to what you need to `<company>/assumptions/<block>_<year>`.
2. **Replace** the files that you have better figures for. For a table you do not have, name a shipped set's: `"lapse": "life/lapse.csv"`. A
   name is looked for in the set's own folder, then under `inputs/assumptions/`.
3. **Change the manifest** where a file, an interest rate or an expense is different, and its `_note`, which is for you: say where each table
   comes from.
4. **Name it** in a block of `company.json`, relative to that file: `"assumption_set": "../assumptions/<block>_<year>"`. In Python give the
   folder: `build_basis("best_estimate", tables_dir="inputs/companies/<name>/assumptions/<block>_<year>")`.

A set for several companies can go in `inputs/assumptions/private_<name>`, which git ignores, and is named without a path:
`"assumption_set": "private_<name>"`.

## Each new valuation

Leave the last date's folder as it is, so that its results can be made again, and add one beside it:

1. **Copy** `<name>/2026-12-31` to `<name>/2027-12-31`.
2. **Replace every file** in `policies/` and `assets/` with the extract at the new date. `valuation_date` in the policy files has to be the
   folder's: a file left from the last valuation stops the run. In the asset files `maturity_months` counts from the valuation date, so it is
   12 less than a year ago. Nothing in one date's files can show that it was not updated: the comparison below does.
3. **Update `company.json`:**

   | Setting | At the new date |
   |---|---|
   | `treasury_month` | The month of the curve the valuation is on. Add new months to `inputs/economic/history/treasury_constant_maturity.csv` |
   | `prior_year_premium`, `prior_year_claims` | From the Annual Statement of the year that ended |
   | `opening_imr`, `opening_imr_months` | The balance at the new date |
   | `opening_acquisition_expense` | Add the year that ended |
   | `rbc`, `bscr` | The factors go by the new year, and a year whose factors are not held stops the run. To run on last year's, give `"year": 2026` in each |
   | `assumption_set` | The set to use, when a block has a new one |

4. **Assumptions that changed** go in a new set beside the old one, such as `whole_life_2027`, and the new `company.json` names it. Do not
   change a set that an earlier valuation used. A block whose assumptions stand names the same set as before: in the sample, annuities and
   long-term care are on their 2025 sets at both dates. Pensions need a new set each year for the IRS `segment_rates`.
5. **Review, compare, run:**

   ```bash
   python -m amw.runner inputs/companies/private/<name> --review
   python examples/compare_two_dates.py inputs/companies/private/<name> 2026-12-31 2027-12-31
   python -m amw.runner inputs/companies/private/<name>
   ```

   [`examples/compare_two_dates.py`](../examples/compare_two_dates.py) projects the policies of the last date to the new one and sets that beside
   the new files, by block: how many policies and how much reserve were expected and are there, what is new, which holdings were bought and which
   are gone, and any that is not as much nearer its maturity as it should be. Without a company it compares the sample's two dates.

A valuation in the middle of a year is a date like any other, such as `2027-06-30`.

## What-ifs

List them in `company.json` ([how](../inputs/companies/README.md#what-ifs)) and add `--what-ifs`; without a list, nine standard ones are tried.
A change of assumption moves cash flows, tax, best estimate and capital, and leaves statutory reserves locked in. A change of market moves
every scenario from the valuation date on.

## Dashboard

```bash
python dashboard/app.py                       # http://127.0.0.1:8050
```

| Page | Shows | Needs |
|---|---|---|
| Company | Statements, capital, diversification, what-ifs, checks | A run; `--what-ifs` for the what-ifs |
| Dividends | What can be paid each year, and what the business is worth | A run with `--dividends` |
| Projection | A block's cash flows, reserves, profit and lives, by any feature of its policies | A run |
| Assets | What is behind a block, what it earns and loses, and how it compares with the reserve | A run |

A page whose data is not there says what to run.

## Excel workbooks

[`workbooks/`](../workbooks/README.md) has one of each kind for the sample company. To write them yourself:

```bash
python -m amw.audit sample                                           # every workbook but dividends, in both regimes
python -m amw.audit sample --only whole_life annuity pension         # the reserves of these products
python -m amw.audit sample --only dividends --regimes us
```

They go to `output/companies/<company>-<valuation date>/excel/`. With Excel installed, the command has it work each file out and says whether it
ties to the engine. Running it again writes the files again, so save one you have changed under another name.

**How to read one.** It opens on `Read me`, `Input map` (where each input is set, and the line of the engine that reads it), `Formula list` and
`Engine steps`. Then come the results, the inputs (blue on yellow: change any of them), the calculation (black, all formulas) and `Check`,
which puts the workbook's results beside the engine's. After you change an input, `Check` shows what the change does.

A formula does one step, and stays the same down its column or along its row, so reading one cell is reading them all. The engine and the
workbooks share inputs and no calculation: agreement means two separate workings came to the same figure.

## Results in Python

```python
from amw.runner import COMPANY, WhatIf, diversification, financial_statements, read_company, run_company, run_what_ifs

if __name__ == "__main__":                                           # needed on Windows with more than one worker
    result = run_company(read_company("sample"), regimes=("us",), workers=-1)
    us = result["us"]
    us.capital[COMPANY].frame                                        # risk-based capital, a row for each scenario and year-end
    us.alm["annuities"].frame                                        # a block's months: assets, reserve, surplus, earnings, tax
    financial_statements(result, "us").table("balance sheet", "level", 1e6)
    diversification(result, "us").at("pairs", "level", 2026)

    tried = run_what_ifs(result, [WhatIf("pensioners live longer", {"mortality": 0.9}, blocks=["pensions"])], workers=-1)
    tried.changes("us", "level", 2031, unit=1e6)
```

## Tracing a number

| You have | Go to |
|---|---|
| A column or a statement line | The [data dictionary](data-dictionary.md): what it is, and the step that makes it |
| A step | The [formula map](formula-map.md): its formula, inputs, code and test |
| A step of a run, or a file | The [visual code map](visual-code-map.md), which draws a run and what flows into each object; the [code map](code-map.md), which has every file |
| A term | The [glossary](glossary.md) |
| A line of code | The comment above it, `# FORMULA-MAP: Step …`; the top of its file says what comes before and after it |
| A result to check by hand | Its [workbook](#excel-workbooks), or `amw.explain_projection_report` for one long-term care policy month by month |

`amw.runner.reconcile(result)` checks every statement against figures worked out another way, and each run prints how many of the checks hold.
