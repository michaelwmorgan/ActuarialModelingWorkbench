# Actuarial Modeling Workbench

An open-source proof of concept in Python: a life insurer's blocks of business and the assets behind them, projected together and shown as
US statutory statements with risk-based capital, and as a Bermuda economic balance sheet with the BSCR. Every number traces to a formula and
a line of code, and the main calculations are worked out again in Excel.

> **A proof of concept, not a filing tool.** The policies, the assets and the sample company are synthetic. Mortality, valuation rates and
> capital factors come from published tables; long-term care, lapse, credit spread and default assumptions are illustrative. Validate it
> independently before relying on a result. It is not affiliated with or endorsed by any organization whose tables it reads.

## What it does

| | |
|---|---|
| **Products** | Long-term care, critical illness, whole life, multi-year guaranteed annuities, pension risk transfer |
| **Assets** | Bonds, agency mortgage securities, CMBS, ABS, CLOs, commercial mortgages and cash, with reinvestment and sales |
| **United States** | Statutory reserves (CRVM, CARVM, VM-20 net premium reserve), federal income tax, risk-based capital |
| **Bermuda** | Best estimate on the scenario-based approach, risk margin, solvency capital requirement (BSCR) |
| **Company** | Statements, dividends and value, what blocks save each other in capital, what-ifs |
| **Checks** | Excel workbooks in live formulas, statements that reconcile, and a formula map from each figure to its line of code |

## Start here

You need Python 3.10 or later.

```bash
pip install -e ".[all]"                       # once, from this folder

python -m amw.runner sample --regimes us      # the sample company on US terms: under a minute
python dashboard/app.py                       # look at it, at http://127.0.0.1:8050
python -m amw.runner sample                   # both regimes: about 3 minutes on 20 cores
```

It prints the company's capital by year, and what its four blocks save each other by being one company:

```
Capital at the target each block needs alone and in the company, 2026

                 alone  adds_last  average_share  benefit  benefit_share
annuities       10.429      8.302          8.881    1.548          0.148
pensions         9.160      7.283          7.919    1.241          0.135
whole life       3.671      2.169          2.718    0.953          0.260
long-term care   5.916      3.889          4.688    1.228          0.208
```

**No Python?** Open a file in [`workbooks/`](workbooks/README.md). Each one works a result out from its inputs in formulas you can follow and
change, beside the engine's own figure.

## One block in Python

```python
import pandas as pd
from amw import ProjectionEngine, build_basis

policies = pd.DataFrame([{
    "model_point_id": "cell_1", "product": "ltc", "issue_age": 60, "gender": "Female", "count": 1000.0,
    "annual_premium": 2400.0, "benefit_monthly": 4500.0, "benefit_period_months": 60, "elimination_period_months": 3,
}])
result = ProjectionEngine().project(policies, build_basis("best_estimate"))
print(result.total_by_month(["premium", "benefit", "net_cash_flow", "total_reserve"]).head())
```

[`examples/project_a_block.py`](examples/project_a_block.py) goes on from here,
[`examples/run_a_company.py`](examples/run_a_company.py) runs the whole company, and
[`examples/compare_two_dates.py`](examples/compare_two_dates.py) sets one valuation beside the next.

## Your own data

[`inputs/companies/sample/`](inputs/companies/README.md) has the layout for a company of your own: its assumption sets, and a folder for each
valuation date with the policies, the assets and a `company.json`. The guide goes through [setting one up](docs/guide.md#your-own-company) and
[each new valuation](docs/guide.md#each-new-valuation).

## How it fits together

```mermaid
flowchart LR
    ASM["amw.assumptions<br/>tables, interest, expenses"] --> PRJ["amw.projection<br/>lives, cash flows, reserves"]
    POL["Policies"] --> PRJ
    ECO["Economic scenarios"] --> AST["amw.assets<br/>income, values, trades"]
    HLD["Holdings"] --> AST
    PRJ --> RUN["amw.runner<br/>tax, capital, dividends,<br/>statements, what-ifs"]
    AST --> RUN
    RUN --> DSH["Dashboard"]
    RUN --> AUD["amw.audit<br/>Excel workbooks"]
```

| Folder | Holds |
|---|---|
| `src/amw/` | The package. A layer uses only the ones before it: `core`, `assumptions`, `projection` and `assets`, `reporting`, `runner`, `audit` |
| `inputs/` | The sample company at two valuation dates, assumption sets, economic scenarios and published tables |
| `workbooks/` | Sample Excel workbooks |
| `dashboard/` | The dashboard |
| `examples/`, `tests/` | Three scripts to learn from, and what is proved |

## Documentation

To use it:

- [**Guide**](docs/guide.md): run a company, set up your own, read the dashboard and the workbooks.
- [**Methods**](docs/methods.md): what is modelled, the conventions, and what is left out.
- [**Glossary**](docs/glossary.md): the symbols, abbreviations and terms.

To follow a figure or the code:

- [**Visual code map**](docs/visual-code-map.md): a company run in three diagrams, with which file calls which, how the data moves and in what
  order. A name in a diagram opens its code.
- [**Formula map**](docs/formula-map.md): every calculation step with its formula, code and test.
- [**Data dictionary**](docs/data-dictionary.md): every input and output column.
- [**Code map**](docs/code-map.md): what each file is for, and which to read for a question.

To change it:

- [**Architecture**](docs/architecture.md): the layers, what they hand each other, and why it is built this way.
- [**Extending**](docs/extending.md): how to add assumptions, a product, a reserve method, an asset class, a year of capital factors or a
  workbook.

## Tests

```bash
pytest            # every test
lint-imports      # each layer uses only the ones before it
```

## License

The code is under the [MIT License](LICENSE). The published tables under [`inputs/tables/`](inputs/tables), and the published rates in the
assumption sets and `inputs/economic/`, belong to their publishers (Society of Actuaries, NAIC, Bermuda Monetary Authority, New York DFS, IRS,
PBGC, Federal Reserve). A folder's README or manifest, or the data dictionary, gives the source, and the license does not cover them.
