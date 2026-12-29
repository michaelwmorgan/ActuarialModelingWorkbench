# Visual code map: a company run

What happens, file by file and call by call, when a company is run from its folder:

```
python -m amw.runner sample
```

The map is centered on one file, [`runner/company.py`](../src/amw/runner/company.py), because every full run goes through it. It takes each
block of business through the liability and asset engines, then adds the blocks up into a company. The two engines are run by files called
`runner.py`, one for [liabilities](../src/amw/projection/engine/runner.py) and one for [assets](../src/amw/assets/engine/runner.py), and
both are on the map.

For every file in the package, see the [code map](code-map.md). For the formula behind a number, see the [formula map](formula-map.md).

1. [Modules and what they pass each other](#1-modules-and-what-they-pass-each-other)
2. [How the data moves](#2-how-the-data-moves)
3. [A run, step by step](#3-a-run-step-by-step)
4. [The functions to read, in order](#4-the-functions-to-read-in-order)

The first chart says who calls whom, the second what the data becomes, and the third, in ten parts, in what order. The step numbers, 1 to 12,
are the same in all of them.

**A name in a diagram opens its code.** On GitHub, and in Markdown Preview Enhanced, it opens the line on GitHub. In VS Code's own preview
(`Ctrl+Shift+P`, then `Markdown: Open Preview`) it opens your own copy of the file. Point at a diagram for its zoom buttons. The file names
in the tables are links too.

`tests/test_visual_code_map.py` fails when a link no longer lands on its function; `python tests/test_visual_code_map.py` puts the line
numbers right after code has moved.

---

## 1. Modules and what they pass each other

An arrow is a call, from the file that makes it to the file that does the work. **in** is what is passed and **out** is what comes back.
The boxes with a thick orange border are the four functions of `company.py` that do the run.

The files are also [listed as links](#the-same-files-as-links) under the diagram.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 18, "rankSpacing": 38}}}%%
graph TD
    subgraph ENTRY["Entry points"]
        MAIN["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/__main__.py#L55' target='_blank' data-href='../src/amw/runner/__main__.py#L55'>runner/__main__.py</a><br/>1: python -m amw.runner"]
        DASH["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/dashboard/app.py' target='_blank' data-href='../dashboard/app.py'>dashboard/app.py</a><br/>shows a finished run"]
    end

    subgraph IO["Files in and out, and utilities"]
        INPUTS[("<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/inputs/companies/README.md' target='_blank' data-href='../inputs/companies/README.md'>inputs/companies/</a><br/>company.json, policies, assets")]
        FILES["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L260' target='_blank' data-href='../src/amw/runner/company_files.py#L260'>runner/company_files.py</a><br/>2: reads the folder"]
        PROVIDERS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assumptions/providers.py#L240' target='_blank' data-href='../src/amw/assumptions/providers.py#L240'>assumptions/providers.py</a><br/>reads an assumption set"]
        PARALLEL["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/parallel.py#L72' target='_blank' data-href='../src/amw/core/parallel.py#L72'>core/parallel.py</a><br/>worker processes"]
        TABLES["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_tables.py#L104' target='_blank' data-href='../src/amw/runner/company_tables.py#L104'>runner/company_tables.py</a><br/>12: writes the results, with<br/>statements.py and<br/>diversification.py"]
        OUTPUTS[("output/companies/<br/>about.json and .parquet tables")]
    end

    subgraph DATA["Data models"]
        POINTS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/model_point.py#L52' target='_blank' data-href='../src/amw/core/model_point.py#L52'>core/model_point.py</a><br/>ModelPointSchema"]
        HOLDINGS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/schema.py#L110' target='_blank' data-href='../src/amw/assets/schema.py#L110'>assets/schema.py</a><br/>AssetSchema"]
        BASIS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/basis.py#L222' target='_blank' data-href='../src/amw/core/basis.py#L222'>core/basis.py</a><br/>Basis"]
        ECON["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43' target='_blank' data-href='../src/amw/assets/economics.py#L43'>assets/economics.py</a><br/>EconomicScenario"]
    end

    subgraph FOCUS["In focus: runner/company.py"]
        RUN["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L353' target='_blank' data-href='../src/amw/runner/company.py#L353'>run_companies()</a><br/>3: shares the blocks out"]
        TASK["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L302' target='_blank' data-href='../src/amw/runner/company.py#L302'>_BlockTask.run()</a><br/>4: one block, start to finish"]
        TOTAL["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L407' target='_blank' data-href='../src/amw/runner/company.py#L407'>_company_result()</a><br/>10: adds the blocks up"]
        PAY["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L442' target='_blank' data-href='../src/amw/runner/company.py#L442'>pay_dividends()</a><br/>11: only with --dividends"]
    end

    subgraph BLOCK["Core logic: one block with its assets"]
        LIAB["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/liability_scenarios.py#L57' target='_blank' data-href='../src/amw/runner/liability_scenarios.py#L57'>runner/liability_scenarios.py</a><br/>liability in each scenario"]
        ALM["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L229' target='_blank' data-href='../src/amw/runner/alm.py#L229'>runner/alm.py</a><br/>6: balance sheet by month"]
        TAX["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L133' target='_blank' data-href='../src/amw/runner/income_tax.py#L133'>runner/income_tax.py</a><br/>federal income tax"]
        RBC["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L424' target='_blank' data-href='../src/amw/runner/rbc.py#L424'>runner/rbc.py</a><br/>US capital"]
        SBA["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L393' target='_blank' data-href='../src/amw/runner/sba.py#L393'>runner/sba.py</a><br/>8: Bermuda best estimate"]
        BSCR["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L497' target='_blank' data-href='../src/amw/runner/bscr.py#L497'>runner/bscr.py</a><br/>9: Bermuda capital"]
        STRESS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr_liability.py#L111' target='_blank' data-href='../src/amw/runner/bscr_liability.py#L111'>runner/bscr_liability.py</a><br/>cash flows under stress"]
        DIST["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/distributable.py#L687' target='_blank' data-href='../src/amw/runner/distributable.py#L687'>runner/distributable.py</a><br/>dividends"]
    end

    subgraph ENGINES["Core engines: month by month"]
        PROJ["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/runner.py#L129' target='_blank' data-href='../src/amw/projection/engine/runner.py#L129'>projection/engine/runner.py</a><br/>5: ProjectionEngine"]
        LIFE["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/life.py#L744' target='_blank' data-href='../src/amw/projection/engine/life.py#L744'>engine/life.py</a><br/>life, deferred annuities"]
        PAYOUT["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/payout.py#L170' target='_blank' data-href='../src/amw/projection/engine/payout.py#L170'>engine/payout.py</a><br/>pensions"]
        MORB["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/morbidity.py#L78' target='_blank' data-href='../src/amw/projection/engine/morbidity.py#L78'>engine/morbidity.py</a><br/>long-term care"]
        ASSETS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/runner.py#L45' target='_blank' data-href='../src/amw/assets/engine/runner.py#L45'>assets/engine/runner.py</a><br/>7: AssetProjectionEngine"]
        MONTHS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/month_loop.py#L96' target='_blank' data-href='../src/amw/assets/engine/month_loop.py#L96'>engine/month_loop.py</a><br/>income, purchases, sales"]
    end

    subgraph REPORTS["Reports on the finished run"]
        WHATIF["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/what_if.py#L251' target='_blank' data-href='../src/amw/runner/what_if.py#L251'>runner/what_if.py</a><br/>only with --what-ifs"]
        STATE["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/statements.py#L344' target='_blank' data-href='../src/amw/runner/statements.py#L344'>runner/statements.py</a><br/>balance sheet, income"]
        DIVERS["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/diversification.py#L110' target='_blank' data-href='../src/amw/runner/diversification.py#L110'>runner/diversification.py</a><br/>what blocks save each other"]
    end

    MAIN -->|"in: folder name<br/>out: Company"| FILES
    FILES -->|"out: company.json settings"| INPUTS
    FILES -->|"in: policy file<br/>out: model points"| POINTS
    FILES -->|"in: asset file<br/>out: holdings"| HOLDINGS
    FILES -->|"in: assumption set<br/>out: Basis"| PROVIDERS
    FILES -->|"in: scenario set<br/>out: EconomicScenarios"| ECON
    PROVIDERS -->|"builds a Basis"| BASIS

    MAIN -->|"in: Company, regimes<br/>out: CompanyResult"| RUN
    RUN -->|"in: _BlockTasks<br/>out: _BlockRuns"| PARALLEL
    PARALLEL -->|"runs each task"| TASK
    RUN -->|"in: _BlockRuns<br/>out: CompanyResult"| TOTAL
    RUN -->|"in: CompanyResult<br/>out: the same, after dividends"| PAY

    TASK -->|"in: model points, Basis, scenarios<br/>out: totals by month"| LIAB
    TASK -->|"in: totals, holdings,<br/>scenarios<br/>out: AlmResult"| ALM
    TASK -->|"in: totals, holdings,<br/>9 scenarios<br/>out: SbaBelResult"| SBA
    TASK -->|"in: AlmResult,<br/>SbaBelResult<br/>out: BscrResult"| BSCR
    TOTAL -->|"in: RbcResult of each block<br/>out: the company's"| RBC
    TOTAL -->|"in: BscrResult of each block<br/>out: the company's"| BSCR
    PAY --->|"in: AlmResult, DividendRules<br/>out: DistributableResult"| DIST

    LIAB -->|"in: model points, Basis with MarketRates<br/>out: totals by month"| PROJ
    ALM -->|"in: totals by month<br/>out: BlockTax"| TAX
    ALM -->|"in: asset and liability exposures<br/>out: RbcResult"| RBC
    ALM -->|"in: holdings, cash flows, tax<br/>out: AssetResult"| ASSETS
    SBA -->|"in: holdings at a trial size, cash flows<br/>out: AssetResult"| ASSETS
    BSCR -->|"in: Block, rates, stress<br/>out: PolicyFlows"| STRESS
    STRESS -->|"in: model points, stressed Basis<br/>out: ProjectionResult"| PROJ
    DIST -->|"in: dividends by month<br/>out: AlmResult again"| ALM

    PROJ -->|"in: a batch of policies<br/>out: columns by month"| LIFE
    PROJ -->|"in: a batch of policies<br/>out: columns by month"| PAYOUT
    PROJ -->|"in: a batch of policies<br/>out: columns by month"| MORB
    ASSETS -->|"in: holdings, cash account, strategy<br/>out: every month filled in"| MONTHS

    MAIN -->|"in: CompanyResult,<br/>WhatIf list<br/>out: WhatIfResults"| WHATIF
    WHATIF -->|"in: changed Companies<br/>out: CompanyResults"| RUN
    MAIN -->|"in: CompanyResult<br/>out: Statements, checks"| STATE
    MAIN -->|"in: CompanyResult<br/>out: Diversification"| DIVERS
    MAIN -->|"in: CompanyResult,<br/>WhatIfResults<br/>out: folder written"| TABLES
    TABLES -->|"writes"| OUTPUTS
    DASH -->|"reads the tables"| OUTPUTS

    click MAIN "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/__main__.py#L55" "Open main() in runner/__main__.py" _blank
    click DASH "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/dashboard/app.py" "Open dashboard/app.py" _blank
    click INPUTS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/inputs/companies/README.md" "Open the guide to a company's folder" _blank
    click FILES "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L260" "Open read_company() in runner/company_files.py" _blank
    click PROVIDERS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assumptions/providers.py#L240" "Open build_basis() in assumptions/providers.py" _blank
    click PARALLEL "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/parallel.py#L72" "Open Workers in core/parallel.py" _blank
    click TABLES "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_tables.py#L104" "Open write_company() in runner/company_tables.py" _blank
    click POINTS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/model_point.py#L52" "Open ModelPointSchema in core/model_point.py" _blank
    click HOLDINGS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/schema.py#L110" "Open AssetSchema in assets/schema.py" _blank
    click BASIS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/basis.py#L222" "Open Basis in core/basis.py" _blank
    click ECON "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43" "Open EconomicScenario in assets/economics.py" _blank
    click RUN "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L353" "Open run_companies() in runner/company.py" _blank
    click TASK "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L302" "Open _BlockTask.run() in runner/company.py" _blank
    click TOTAL "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L407" "Open _company_result() in runner/company.py" _blank
    click PAY "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L442" "Open pay_dividends() in runner/company.py" _blank
    click LIAB "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/liability_scenarios.py#L57" "Open project_liability_scenarios() in runner/liability_scenarios.py" _blank
    click ALM "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L229" "Open project_alm() in runner/alm.py" _blank
    click TAX "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L133" "Open block_tax() in runner/income_tax.py" _blank
    click RBC "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L424" "Open combine_rbc() in runner/rbc.py" _blank
    click SBA "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L393" "Open sba_best_estimate() in runner/sba.py" _blank
    click BSCR "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L497" "Open project_bscr() in runner/bscr.py" _blank
    click STRESS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr_liability.py#L111" "Open project_flows() in runner/bscr_liability.py" _blank
    click DIST "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/distributable.py#L687" "Open project_distributable_earnings() in runner/distributable.py" _blank
    click PROJ "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/runner.py#L129" "Open ProjectionEngine in projection/engine/runner.py" _blank
    click LIFE "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/life.py#L744" "Open _project_life_batch() in projection/engine/life.py" _blank
    click PAYOUT "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/payout.py#L170" "Open _project_payout_batch() in projection/engine/payout.py" _blank
    click MORB "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/morbidity.py#L78" "Open _project_morbidity_batch() in projection/engine/morbidity.py" _blank
    click ASSETS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/runner.py#L45" "Open AssetProjectionEngine in assets/engine/runner.py" _blank
    click MONTHS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/month_loop.py#L96" "Open _walk_months() in assets/engine/month_loop.py" _blank
    click WHATIF "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/what_if.py#L251" "Open run_what_ifs() in runner/what_if.py" _blank
    click STATE "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/statements.py#L344" "Open financial_statements() in runner/statements.py" _blank
    click DIVERS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/diversification.py#L110" "Open diversification() in runner/diversification.py" _blank

    classDef focus stroke:#e67e22,stroke-width:4px
    class RUN,TASK,TOTAL,PAY focus
```

### The same files as links

| Group | Files |
|---|---|
| Entry points | [`runner/__main__.py`](../src/amw/runner/__main__.py#L55), [`dashboard/app.py`](../dashboard/app.py) |
| Files in and out, and utilities | [`inputs/companies/`](../inputs/companies/README.md), [`company_files.py`](../src/amw/runner/company_files.py#L260), [`providers.py`](../src/amw/assumptions/providers.py#L240), [`parallel.py`](../src/amw/core/parallel.py#L72), [`company_tables.py`](../src/amw/runner/company_tables.py#L104) |
| Data models | [`model_point.py`](../src/amw/core/model_point.py#L52), [`schema.py`](../src/amw/assets/schema.py#L110), [`basis.py`](../src/amw/core/basis.py#L222), [`economics.py`](../src/amw/assets/economics.py#L43) |
| In focus: `runner/company.py` | [`run_companies()`](../src/amw/runner/company.py#L353), [`_BlockTask.run()`](../src/amw/runner/company.py#L302), [`_company_result()`](../src/amw/runner/company.py#L407), [`pay_dividends()`](../src/amw/runner/company.py#L442) |
| Core logic: one block with its assets | [`liability_scenarios.py`](../src/amw/runner/liability_scenarios.py#L57), [`alm.py`](../src/amw/runner/alm.py#L229), [`income_tax.py`](../src/amw/runner/income_tax.py#L133), [`rbc.py`](../src/amw/runner/rbc.py#L424), [`sba.py`](../src/amw/runner/sba.py#L393), [`bscr.py`](../src/amw/runner/bscr.py#L497), [`bscr_liability.py`](../src/amw/runner/bscr_liability.py#L111), [`distributable.py`](../src/amw/runner/distributable.py#L687) |
| Core engines: month by month | [`projection/engine/runner.py`](../src/amw/projection/engine/runner.py#L129), [`life.py`](../src/amw/projection/engine/life.py#L744), [`payout.py`](../src/amw/projection/engine/payout.py#L170), [`morbidity.py`](../src/amw/projection/engine/morbidity.py#L78), [`assets/engine/runner.py`](../src/amw/assets/engine/runner.py#L45), [`month_loop.py`](../src/amw/assets/engine/month_loop.py#L96) |
| Reports on the finished run | [`what_if.py`](../src/amw/runner/what_if.py#L251), [`statements.py`](../src/amw/runner/statements.py#L344), [`diversification.py`](../src/amw/runner/diversification.py#L110) |

---

## 2. How the data moves

The same run, following the data instead of the calls. **Every arrow points the way the data goes**: from a file or a rounded box, into the
step that uses it, and out to what that step makes. Read it from the top down, in the order of the step numbers.

- **Square boxes are steps.** Each has its number, its function, the *file it is in*, and on the `in:` line everything that flows into it.
  The numbers are those of the [functions to read](#4-the-functions-to-read-in-order), and a letter marks one part of a step.
- **Rounded boxes with a blue border are data.** A name that is a link is a class, with the *file it is defined in*. The others are plain
  tables with no class of their own, so they have the file of the step that makes them.
- **Drums** are files on disk, and **dashed arrows** are followed only with `--dividends`.

The rules have no arrows, to keep the drawing readable: a step that uses one names it on its `in:` line. Steps 1, 3 and 4 are not here. They
start the run and hand each block to a worker, and leave the data as it is. Each block goes through steps 5 to 9 by itself, and step 10 is
where the blocks meet.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 22, "rankSpacing": 30, "wrappingWidth": 360}}}%%
graph TD
    subgraph READ["Step 2, read_company(): the company's folder"]
        F_SET[("assumption set<br/>a folder of rate tables")]
        F_POLICIES[("policy file<br/>policies/*.csv")]
        F_ASSETS[("asset file<br/>assets/*.csv")]
        F_YIELDS[("inputs/economic/<br/>Treasury yields, spreads,<br/>default rates")]
        F_JSON[("company.json<br/>settings and rules")]
        S2A["2a · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assumptions/providers.py#L240' target='_blank' data-href='../src/amw/assumptions/providers.py#L240'>build_basis()</a><br/><i>assumptions/providers.py</i><br/>in: assumption set"]
        S2B["2b · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/model_point.py#L143' target='_blank' data-href='../src/amw/core/model_point.py#L143'>coerce_model_points()</a><br/><i>core/model_point.py</i><br/>in: policy file"]
        S2C["2c · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/schema.py#L266' target='_blank' data-href='../src/amw/assets/schema.py#L266'>coerce_assets()</a><br/><i>assets/schema.py</i><br/>in: asset file"]
        S2D["2d · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L213' target='_blank' data-href='../src/amw/runner/company_files.py#L213'>read_scenarios()</a><br/><i>runner/company_files.py</i><br/>in: inputs/economic/, company.json"]
        S2E["2e · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L149' target='_blank' data-href='../src/amw/runner/company_files.py#L149'>read_rules()</a><br/><i>runner/company_files.py</i><br/>in: company.json"]
    end

    subgraph COMPANY["Company, in runner/company.py, holds all of these. Basis, model points and holdings make up a Block, one for each block of business"]
        D_BASIS(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/basis.py#L222' target='_blank' data-href='../src/amw/core/basis.py#L222'>Basis</a><br/><i>core/basis.py</i><br/>rates and reserve method"])
        D_POINTS(["Model points<br/><i>table from core/model_point.py</i><br/>a row for each policy"])
        D_HOLDINGS(["Holdings<br/><i>table from assets/schema.py</i><br/>a row for each asset"])
        D_SCENARIOS(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43' target='_blank' data-href='../src/amw/assets/economics.py#L43'>EconomicScenario</a><br/><i>assets/economics.py</i><br/>one for each scenario"])
        D_RULES(["Rules<br/><i>IncomeTax, ImrLimits, RbcRules,<br/>BscrRules, DividendRules</i><br/>named by the steps that use them"])
    end

    subgraph LIABILITY["Step 5, for each block: the liability"]
        S5["5 · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/runner.py#L234' target='_blank' data-href='../src/amw/projection/engine/runner.py#L234'>ProjectionEngine.project_segments()</a><br/><i>projection/engine/runner.py</i><br/>in: model points, Basis, EconomicScenario"]
        D_TOTALS(["Liability totals<br/><i>table from projection/engine/runner.py</i><br/>premiums, benefits,<br/>expenses, reserves"])
    end

    subgraph BACKING["Steps 6 and 7, for each block: the assets behind it, tax and US capital"]
        S6A["6a · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L173' target='_blank' data-href='../src/amw/runner/alm.py#L173'>liability_series()</a><br/><i>runner/alm.py</i><br/>in: liability totals"]
        D_FLOW(["Cash flow and reserve<br/><i>table from runner/alm.py</i><br/>a row for each month"])
        S6B["6b · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L133' target='_blank' data-href='../src/amw/runner/income_tax.py#L133'>block_tax()</a><br/><i>runner/income_tax.py</i><br/>in: cash flow and reserve, IncomeTax"]
        D_TAX(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L124' target='_blank' data-href='../src/amw/runner/income_tax.py#L124'>BlockTax</a><br/><i>runner/income_tax.py</i><br/>taxable income before assets"])
        S6C["6c · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L208' target='_blank' data-href='../src/amw/runner/alm.py#L208'>size_assets_to_reserve()</a><br/><i>runner/alm.py</i><br/>in: holdings, cash flow and reserve"]
        D_OPENING(["Opening assets<br/><i>table from runner/alm.py</i><br/>such as 105% of the reserve"])
        S7["7 · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/runner.py#L72' target='_blank' data-href='../src/amw/assets/engine/runner.py#L72'>AssetProjectionEngine.project()</a><br/><i>assets/engine/runner.py</i><br/>in: opening assets,<br/>cash flow and reserve, BlockTax,<br/>EconomicScenario"]
        D_ASSETS(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/result.py#L66' target='_blank' data-href='../src/amw/assets/result.py#L66'>AssetResult</a><br/><i>assets/result.py</i><br/>each asset, month by month"])
        S6D["6d · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L395' target='_blank' data-href='../src/amw/runner/rbc.py#L395'>block_rbc()</a><br/><i>runner/rbc.py</i><br/>in: AssetResult, opening assets,<br/>liability totals, RbcRules"]
        D_CHARGES(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L378' target='_blank' data-href='../src/amw/runner/rbc.py#L378'>BlockRbc</a><br/><i>runner/rbc.py</i><br/>US capital charges"])
        S6E["6e · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L438' target='_blank' data-href='../src/amw/runner/alm.py#L438'>_alm_rows()</a><br/><i>runner/alm.py</i><br/>then tax, limits and capital<br/>in: AssetResult, cash flow and reserve,<br/>BlockTax, BlockRbc, ImrLimits"]
        D_ALM(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L105' target='_blank' data-href='../src/amw/runner/alm.py#L105'>AlmResult</a><br/><i>runner/alm.py</i><br/>balance sheet, earnings,<br/>US capital"])
    end

    subgraph BERMUDA["Steps 8 and 9, for each block: Bermuda"]
        S8A["8a · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L380' target='_blank' data-href='../src/amw/assets/economics.py#L380'>bma_sba_scenarios()</a><br/><i>assets/economics.py</i><br/>in: EconomicScenario"]
        D_NINE(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43' target='_blank' data-href='../src/amw/assets/economics.py#L43'>EconomicScenario</a><br/><i>assets/economics.py</i><br/>nine, from today's curve"])
        S8B["8b · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L393' target='_blank' data-href='../src/amw/runner/sba.py#L393'>sba_best_estimate()</a><br/><i>runner/sba.py</i><br/>repeats step 7 at trial sizes<br/>in: liability totals, holdings,<br/>nine scenarios"]
        D_BEST(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L309' target='_blank' data-href='../src/amw/runner/sba.py#L309'>SbaBelResult</a><br/><i>runner/sba.py</i><br/>Bermuda best estimate"])
        S9["9 · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L497' target='_blank' data-href='../src/amw/runner/bscr.py#L497'>project_bscr()</a><br/><i>runner/bscr.py</i><br/>projects the policies again, stressed<br/>in: AlmResult, SbaBelResult,<br/>model points, Basis, BscrRules"]
        D_BSCR(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L164' target='_blank' data-href='../src/amw/runner/bscr.py#L164'>BscrResult</a><br/><i>runner/bscr.py</i><br/>Bermuda capital"])
    end

    subgraph TOGETHER["Steps 10 and 11: every block together"]
        S10["10 · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L407' target='_blank' data-href='../src/amw/runner/company.py#L407'>_company_result()</a><br/><i>runner/company.py</i><br/>in: AlmResult, SbaBelResult, BscrResult,<br/>RbcRules, BscrRules"]
        D_RESULT(["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L257' target='_blank' data-href='../src/amw/runner/company.py#L257'>CompanyResult</a><br/><i>runner/company.py</i><br/>every block, and the company"])
        S11["11 · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L442' target='_blank' data-href='../src/amw/runner/company.py#L442'>pay_dividends()</a><br/><i>runner/company.py</i><br/>in: CompanyResult, DividendRules"]
    end

    subgraph WRITE["Step 12, write_company(): the saved results"]
        S12A["12a · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/statements.py#L344' target='_blank' data-href='../src/amw/runner/statements.py#L344'>financial_statements()</a><br/><i>runner/statements.py</i><br/>in: CompanyResult"]
        S12B["12b · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/by_feature.py#L120' target='_blank' data-href='../src/amw/runner/by_feature.py#L120'>policies_by_feature()</a><br/><i>runner/by_feature.py</i><br/>projects the policies again<br/>in: CompanyResult"]
        S12C["12c · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/by_feature.py#L149' target='_blank' data-href='../src/amw/runner/by_feature.py#L149'>assets_by_feature()</a><br/><i>runner/by_feature.py</i><br/>in: CompanyResult"]
        S12D["12d · <a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/diversification.py#L110' target='_blank' data-href='../src/amw/runner/diversification.py#L110'>diversification()</a><br/><i>runner/diversification.py</i><br/>in: CompanyResult"]
        F_STATEMENTS[("statements.parquet<br/>checks.parquet")]
        F_FEATURES[("policies.parquet")]
        F_HELD[("assets.parquet")]
        F_SAVED[("diversification_*.parquet")]
    end

    PAGES["<a href='https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/dashboard/company_data.py' target='_blank' data-href='../dashboard/company_data.py'>dashboard/company_data.py</a><br/>reads them for the dashboard"]

    F_SET --> S2A
    S2A --> D_BASIS
    F_POLICIES --> S2B
    S2B --> D_POINTS
    F_ASSETS --> S2C
    S2C --> D_HOLDINGS
    F_YIELDS --> S2D
    F_JSON --> S2D
    S2D --> D_SCENARIOS
    F_JSON --> S2E
    S2E --> D_RULES
    D_POINTS --> S5
    D_BASIS --> S5
    D_SCENARIOS --> S5
    S5 --> D_TOTALS
    D_TOTALS --> S6A
    S6A --> D_FLOW
    D_FLOW --> S6B
    S6B --> D_TAX
    D_HOLDINGS --> S6C
    D_FLOW --> S6C
    S6C --> D_OPENING
    D_OPENING --> S7
    D_FLOW --> S7
    D_TAX --> S7
    D_SCENARIOS --> S7
    S7 --> D_ASSETS
    D_ASSETS --> S6D
    D_OPENING --> S6D
    D_TOTALS --> S6D
    S6D --> D_CHARGES
    D_ASSETS --> S6E
    D_FLOW --> S6E
    D_TAX --> S6E
    D_CHARGES --> S6E
    S6E --> D_ALM
    D_SCENARIOS --> S8A
    S8A --> D_NINE
    D_TOTALS --> S8B
    D_HOLDINGS --> S8B
    D_NINE --> S8B
    S8B --> D_BEST
    D_ALM --> S9
    D_BEST --> S9
    D_POINTS --> S9
    D_BASIS --> S9
    S9 --> D_BSCR
    D_ALM --> S10
    D_BEST --> S10
    D_BSCR --> S10
    S10 --> D_RESULT
    D_RESULT -.-> S11
    S11 -.->|"dividends by month,<br/>until they settle"| S7
    S11 -.->|"the same, after dividends"| D_RESULT
    D_RESULT --> S12A
    S12A --> F_STATEMENTS
    D_RESULT --> S12B
    S12B --> F_FEATURES
    D_RESULT --> S12C
    S12C --> F_HELD
    D_RESULT --> S12D
    S12D --> F_SAVED
    F_STATEMENTS --> PAGES
    F_FEATURES --> PAGES
    F_HELD --> PAGES
    F_SAVED --> PAGES

    click S2A "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assumptions/providers.py#L240" "Open build_basis() in assumptions/providers.py" _blank
    click S2B "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/model_point.py#L143" "Open coerce_model_points() in core/model_point.py" _blank
    click S2C "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/schema.py#L266" "Open coerce_assets() in assets/schema.py" _blank
    click S2D "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L213" "Open read_scenarios() in runner/company_files.py" _blank
    click S2E "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company_files.py#L149" "Open read_rules() in runner/company_files.py" _blank
    click S5 "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/projection/engine/runner.py#L234" "Open ProjectionEngine.project_segments() in projection/engine/runner.py" _blank
    click S6A "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L173" "Open liability_series() in runner/alm.py" _blank
    click S6B "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L133" "Open block_tax() in runner/income_tax.py" _blank
    click S6C "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L208" "Open size_assets_to_reserve() in runner/alm.py" _blank
    click S7 "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/engine/runner.py#L72" "Open AssetProjectionEngine.project() in assets/engine/runner.py" _blank
    click S6D "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L395" "Open block_rbc() in runner/rbc.py" _blank
    click S6E "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L438" "Open _alm_rows() in runner/alm.py" _blank
    click S8A "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L380" "Open bma_sba_scenarios() in assets/economics.py" _blank
    click S8B "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L393" "Open sba_best_estimate() in runner/sba.py" _blank
    click S9 "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L497" "Open project_bscr() in runner/bscr.py" _blank
    click S10 "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L407" "Open _company_result() in runner/company.py" _blank
    click S11 "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L442" "Open pay_dividends() in runner/company.py" _blank
    click S12A "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/statements.py#L344" "Open financial_statements() in runner/statements.py" _blank
    click S12B "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/by_feature.py#L120" "Open policies_by_feature() in runner/by_feature.py" _blank
    click S12C "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/by_feature.py#L149" "Open assets_by_feature() in runner/by_feature.py" _blank
    click S12D "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/diversification.py#L110" "Open diversification() in runner/diversification.py" _blank
    click D_BASIS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/core/basis.py#L222" "Open Basis in core/basis.py" _blank
    click D_SCENARIOS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43" "Open EconomicScenario in assets/economics.py" _blank
    click D_TAX "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/income_tax.py#L124" "Open BlockTax in runner/income_tax.py" _blank
    click D_ASSETS "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/result.py#L66" "Open AssetResult in assets/result.py" _blank
    click D_CHARGES "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/rbc.py#L378" "Open BlockRbc in runner/rbc.py" _blank
    click D_ALM "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/alm.py#L105" "Open AlmResult in runner/alm.py" _blank
    click D_NINE "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/assets/economics.py#L43" "Open EconomicScenario in assets/economics.py" _blank
    click D_BEST "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/sba.py#L309" "Open SbaBelResult in runner/sba.py" _blank
    click D_BSCR "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/bscr.py#L164" "Open BscrResult in runner/bscr.py" _blank
    click D_RESULT "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/src/amw/runner/company.py#L257" "Open CompanyResult in runner/company.py" _blank
    click PAGES "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/dashboard/company_data.py" "Open dashboard/company_data.py" _blank

    classDef data stroke:#2e86c1,stroke-width:3px
    class D_BASIS,D_POINTS,D_HOLDINGS,D_SCENARIOS,D_RULES,D_TOTALS,D_FLOW,D_TAX,D_OPENING,D_ASSETS,D_CHARGES,D_ALM,D_NINE,D_BEST,D_BSCR,D_RESULT data
```

### What flows into each object

Every object in the drawing, in the order it is made: what goes into it, with the file each piece comes from. The file names open the code.

| Step | Object | What flows into it | Made by | What it holds | Flows on to |
|---|---|---|---|---|---|
| 2a | `Basis` in [core/basis.py](../src/amw/core/basis.py#L222) | The assumption set's folder | `build_basis()` in [assumptions/providers.py](../src/amw/assumptions/providers.py#L240) | Best estimate rates, expenses and discount curve, and the statutory basis that reserves are held on | `Block` |
| 2b | Model points<br/>(a plain table; its columns are listed by `ModelPointSchema` in [core/model_point.py](../src/amw/core/model_point.py#L52)) | The policy file | `coerce_model_points()` in [core/model_point.py](../src/amw/core/model_point.py#L143) | Age, sex, plan and amounts of each policy, or of a cell of identical ones | `Block` |
| 2c | Holdings<br/>(a plain table; its columns are listed by `AssetSchema` in [assets/schema.py](../src/amw/assets/schema.py#L110)) | The asset file | `coerce_assets()` in [assets/schema.py](../src/amw/assets/schema.py#L266) | Par, book value, coupon, rating and maturity of each asset | `Block` |
| 2a to 2c | `Block` in [runner/company.py](../src/amw/runner/company.py#L75) | `Basis` in [core/basis.py](../src/amw/core/basis.py#L222)<br/>Model points, from `coerce_model_points()` in [core/model_point.py](../src/amw/core/model_point.py#L143)<br/>Holdings, from `coerce_assets()` in [assets/schema.py](../src/amw/assets/schema.py#L266) | `read_block()` in [runner/company_files.py](../src/amw/runner/company_files.py#L185) | One block of business. The steps take it apart again | `Company`, 5, 6c, 8b, 9 |
| 2d | `EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43) | `inputs/economic/`<br/>`company.json` | `read_scenarios()` in [runner/company_files.py](../src/amw/runner/company_files.py#L213) | Yield curve, credit spreads, default and recovery rates, month by month | `Company` |
| 2e | The rules:<br/>`IncomeTax` in [core/income_tax.py](../src/amw/core/income_tax.py#L40)<br/>`ImrLimits` in [runner/admitted_assets.py](../src/amw/runner/admitted_assets.py#L52)<br/>`RbcRules` in [runner/rbc.py](../src/amw/runner/rbc.py#L72)<br/>`BscrRules` in [runner/bscr.py](../src/amw/runner/bscr.py#L94)<br/>`DividendRules` in [runner/distributable.py](../src/amw/runner/distributable.py#L92) | `company.json`; what it leaves out keeps the default in `Company` | `read_rules()` in [runner/company_files.py](../src/amw/runner/company_files.py#L149) | Settings for tax, the interest maintenance reserve, US capital, Bermuda capital and dividends | `Company` |
| 2 | `Company` in [runner/company.py](../src/amw/runner/company.py#L121) | A `Block` in [runner/company.py](../src/amw/runner/company.py#L75) for each block of business<br/>An `EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43) for each scenario<br/>The rules of step 2e | `read_company()` in [runner/company_files.py](../src/amw/runner/company_files.py#L260) | Everything a run is given | 5, 6b to 6e, 7, 8a, 8b, 9, 10 |
| 5 | Liability totals<br/>(a plain table) | Model points, from `coerce_model_points()` in [core/model_point.py](../src/amw/core/model_point.py#L143)<br/>`Basis` in [core/basis.py](../src/amw/core/basis.py#L222)<br/>`EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43)<br/>The basis is given each scenario's yields, as `MarketRates` in [core/market.py](../src/amw/core/market.py#L28) | `ProjectionEngine.project_segments()` in [projection/engine/runner.py](../src/amw/projection/engine/runner.py#L234) | A row for each month, added up over the policies: premiums, benefits, expenses and reserves | 6a, 6d, 8b |
| 6a | Cash flow and reserve<br/>(a plain table) | Liability totals, from `ProjectionEngine.project_segments()` in [projection/engine/runner.py](../src/amw/projection/engine/runner.py#L234) | `liability_series()` in [runner/alm.py](../src/amw/runner/alm.py#L173) | A row for each month: `operating_cash_flow` (premiums less benefits and expenses), which the assets are paid or pay out, and `total_reserve` | 6b, 6c, 7, 6e |
| 6b | `BlockTax` in [runner/income_tax.py](../src/amw/runner/income_tax.py#L124) | Cash flow and reserve, from `liability_series()` in [runner/alm.py](../src/amw/runner/alm.py#L173)<br/>`IncomeTax` in [core/income_tax.py](../src/amw/core/income_tax.py#L40) | `block_tax()` in [runner/income_tax.py](../src/amw/runner/income_tax.py#L133) | By month, taxable income from everything but the assets, and the tax reserve. Step 7 is given the part of it called `TaxFeed` | 7, 6e |
| 6c | Opening assets<br/>(a plain table) | Holdings, from `coerce_assets()` in [assets/schema.py](../src/amw/assets/schema.py#L266)<br/>Cash flow and reserve, from `liability_series()` in [runner/alm.py](../src/amw/runner/alm.py#L173) | `size_assets_to_reserve()` in [runner/alm.py](../src/amw/runner/alm.py#L208) | The holdings, scaled to the share of the opening reserve that the block's `cover` asks for | 7, 6d |
| 7 | `AssetResult` in [assets/result.py](../src/amw/assets/result.py#L66) | Opening assets, from `size_assets_to_reserve()` in [runner/alm.py](../src/amw/runner/alm.py#L208)<br/>Cash flow and reserve, from `liability_series()` in [runner/alm.py](../src/amw/runner/alm.py#L173)<br/>`TaxFeed` in [core/income_tax.py](../src/amw/core/income_tax.py#L83), from the `BlockTax` of step 6b<br/>`EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43) | `AssetProjectionEngine.project()` in [assets/engine/runner.py](../src/amw/assets/engine/runner.py#L72) | A row for each asset and month: book and market value, income, defaults, purchases and sales | 6d, 6e |
| 6d | `BlockRbc` in [runner/rbc.py](../src/amw/runner/rbc.py#L378) | `AssetResult` in [assets/result.py](../src/amw/assets/result.py#L66)<br/>Opening assets, from `size_assets_to_reserve()` in [runner/alm.py](../src/amw/runner/alm.py#L208)<br/>Liability totals, from `ProjectionEngine.project_segments()` in [projection/engine/runner.py](../src/amw/projection/engine/runner.py#L234)<br/>`RbcRules` in [runner/rbc.py](../src/amw/runner/rbc.py#L72)<br/>The first two reach it as `AssetRisk` in [assets/rbc.py](../src/amw/assets/rbc.py#L53) | `block_rbc()` in [runner/rbc.py](../src/amw/runner/rbc.py#L395) | At each year-end, the amounts that US capital is charged on | 6e |
| 6e | `AlmResult` in [runner/alm.py](../src/amw/runner/alm.py#L105) | `AssetResult` in [assets/result.py](../src/amw/assets/result.py#L66)<br/>Cash flow and reserve, from `liability_series()` in [runner/alm.py](../src/amw/runner/alm.py#L173)<br/>`BlockTax` in [runner/income_tax.py](../src/amw/runner/income_tax.py#L124)<br/>`BlockRbc` in [runner/rbc.py](../src/amw/runner/rbc.py#L378)<br/>`ImrLimits` in [runner/admitted_assets.py](../src/amw/runner/admitted_assets.py#L52) | `_alm_rows()` in [runner/alm.py](../src/amw/runner/alm.py#L438)<br/>and the rest of `project_alm()` in [runner/alm.py](../src/amw/runner/alm.py#L229) | A row for each scenario and month: reserve, assets, surplus and earnings after tax, with US capital at each year-end | 9, 10 |
| 8a | Nine scenarios, each an `EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43) | `EconomicScenario` in [assets/economics.py](../src/amw/assets/economics.py#L43) | `bma_sba_scenarios()` in [assets/economics.py](../src/amw/assets/economics.py#L380) | The nine interest rate scenarios of the Bermuda best estimate | 8b, and 5 again |
| 8b | `SbaBelResult` in [runner/sba.py](../src/amw/runner/sba.py#L309) | Liability totals, from `ProjectionEngine.project_segments()` in [projection/engine/runner.py](../src/amw/projection/engine/runner.py#L234)<br/>Holdings, from `coerce_assets()` in [assets/schema.py](../src/amw/assets/schema.py#L266)<br/>The nine scenarios, from `bma_sba_scenarios()` in [assets/economics.py](../src/amw/assets/economics.py#L380) | `sba_best_estimate()` in [runner/sba.py](../src/amw/runner/sba.py#L393) | The starting assets that each of the nine scenarios needs. The largest is the best estimate | 9, 10 |
| 9 | `BscrResult` in [runner/bscr.py](../src/amw/runner/bscr.py#L164) | `AlmResult` in [runner/alm.py](../src/amw/runner/alm.py#L105)<br/>`SbaBelResult` in [runner/sba.py](../src/amw/runner/sba.py#L309)<br/>Model points, from `coerce_model_points()` in [core/model_point.py](../src/amw/core/model_point.py#L143)<br/>`Basis` in [core/basis.py](../src/amw/core/basis.py#L222)<br/>`BscrRules` in [runner/bscr.py](../src/amw/runner/bscr.py#L94) | `project_bscr()` in [runner/bscr.py](../src/amw/runner/bscr.py#L497) | A row for each scenario and year-end: the Bermuda balance sheet and capital requirement | 10 |
| 4 | `_BlockRun` in [runner/company.py](../src/amw/runner/company.py#L284) | `AlmResult` in [runner/alm.py](../src/amw/runner/alm.py#L105)<br/>`SbaBelResult` in [runner/sba.py](../src/amw/runner/sba.py#L309)<br/>`BscrResult` in [runner/bscr.py](../src/amw/runner/bscr.py#L164) | `_BlockTask.run()` in [runner/company.py](../src/amw/runner/company.py#L302) | One block's results. The last two are there only in a Bermuda run | 10 |
| 10 | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257) | A `_BlockRun` in [runner/company.py](../src/amw/runner/company.py#L284) for each block of business<br/>`Company` in [runner/company.py](../src/amw/runner/company.py#L121)<br/>`RbcRules` in [runner/rbc.py](../src/amw/runner/rbc.py#L72)<br/>`BscrRules` in [runner/bscr.py](../src/amw/runner/bscr.py#L94) | `_company_result()` in [runner/company.py](../src/amw/runner/company.py#L407) | Every block's results and the company's, under US and Bermuda rules | 11, 12a to 12d |
| 11 | `CompanyResult` again, after dividends | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257)<br/>`DividendRules` in [runner/distributable.py](../src/amw/runner/distributable.py#L92) | `pay_dividends()` in [runner/company.py](../src/amw/runner/company.py#L442) | The same, with the dividends paid out of the assets. Steps 6 and 7 are repeated until they settle | 12a to 12d |
| 12a | `statements.parquet`, `checks.parquet` | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257) | `financial_statements()` in [runner/statements.py](../src/amw/runner/statements.py#L344) | The lines of the balance sheet, income and capital, first put together as `Statements` in [runner/statements.py](../src/amw/runner/statements.py#L155) | The dashboard, through [dashboard/company_data.py](../dashboard/company_data.py) |
| 12b | `policies.parquet` | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257) | `policies_by_feature()` in [runner/by_feature.py](../src/amw/runner/by_feature.py#L120) | The liability by sex, age, plan and year | The dashboard |
| 12c | `assets.parquet` | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257) | `assets_by_feature()` in [runner/by_feature.py](../src/amw/runner/by_feature.py#L149) | The assets by class, rating, sector and year, before any dividends | The dashboard |
| 12d | `diversification_*.parquet` | `CompanyResult` in [runner/company.py](../src/amw/runner/company.py#L257) | `diversification()` in [runner/diversification.py](../src/amw/runner/diversification.py#L110) | What the blocks save each other in capital, first put together as `Diversification` in [runner/diversification.py](../src/amw/runner/diversification.py#L56) | The dashboard |

Two turns are left out of the drawing. When a block's cash flows move with interest rates, step 5 is run again on the nine scenarios of step
8a. With `--what-ifs`, a changed company goes through steps 3 to 10 again, and its figures are saved in `what_ifs.parquet`.

---

## 3. A run, step by step

The same run in time order, from the command to the tables it leaves, with the same step numbers. Read down the page: a solid arrow is a
call and a dashed one is what comes back. The options that change the path (`--review`, `--regimes`, `--dividends`, `--what-ifs`) are the
`alt` boxes.

It is in ten parts, each with only the columns it uses, so their names stay in sight. The names are at the top of each part and again at
the bottom, and keep the same order from left to right throughout.

1. [Read the company](#part-1-read-the-company): steps 1 and 2
2. [Share out its blocks](#part-2-share-out-its-blocks): step 3
3. [One block, its liability](#part-3-one-block-its-liability): steps 4 and 5
4. [One block, its assets](#part-4-one-block-its-assets): steps 6 and 7
5. [One block, US capital](#part-5-one-block-us-capital): the rest of step 6
6. [One block, Bermuda](#part-6-one-block-bermuda): steps 8 and 9
7. [The blocks as one company](#part-7-the-blocks-as-one-company): step 10
8. [Dividends](#part-8-dividends): step 11
9. [What-ifs](#part-9-what-ifs): the run again, with something changed
10. [Statements and tables](#part-10-statements-and-tables): step 12

Parts 3 to 6 are done for every block, spread over the worker processes by `Workers.run()`.

### Part 1: read the company

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    actor User
    participant Main as runner/__main__.py
    participant Files as runner/company_files.py
    participant Co as runner/company.py

    User->>Main: 1 · main()<br/>folder, options
    alt --review
        Note over Main: review_company() in review.py<br/>says what the files hold.<br/>Nothing after this is run.
    else a run
        Main->>Files: 2 · read_company()<br/>folder
        loop each block
            Files->>Files: 2a to 2c · read_block()
        end
        Files->>Files: 2d · read_scenarios()
        Files-->>Main: Company
        Main->>Co: check_run()<br/>Company, regimes
        Co-->>Main: an error now if it could not finish
    end
```

### Part 2: share out its blocks

A block that is unchanged since an earlier result, as many are in a what-if, takes its figures from there.

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Main as runner/__main__.py
    participant Co as runner/company.py

    Main->>Co: run_company()<br/>Company, regimes, workers
    Co->>Co: 3 · run_companies()
    loop each block
        alt unchanged
            Co->>Co: _taken_from()
        else to be run
            Note over Co: makes a _BlockTask
        end
    end
```

### Part 3: one block, its liability

Only the first scenario is projected when the policies' cash flows do not move with interest rates.

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Co as runner/company.py
    participant BT as _BlockTask<br/>runner/company.py
    participant LS as runner/liability_scenarios.py
    participant PE as ProjectionEngine<br/>projection/engine/runner.py

    Co->>BT: 4 · run()<br/>one Block
    Note over BT,PE: Step C1: the liability, then the assets behind it
    BT->>LS: project_liability_scenarios()<br/>model points, Basis, scenarios
    loop each scenario, or only the first
        LS->>LS: market_rates()
        LS->>PE: 5 · project_segments()<br/>model points, Basis
        loop each batch of policies
            alt policy_terms
                Note over PE: _project_life_batch()<br/>in life.py
            else payout_terms
                Note over PE: _project_payout_batch()<br/>in payout.py
            else neither
                Note over PE: _project_morbidity_batch()<br/>in morbidity.py
            end
        end
        PE-->>LS: totals by month
    end
    LS-->>BT: totals by month, by scenario
```

### Part 4: one block, its assets

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant BT as _BlockTask<br/>runner/company.py
    participant AE as AssetProjectionEngine<br/>assets/engine/runner.py
    participant ALM as runner/alm.py

    BT->>ALM: 6 · project_alm()<br/>totals by month, holdings, scenarios
    ALM->>ALM: 6a · liability_series()
    alt a liability for each scenario, or dividends to pay
        loop each scenario
            ALM->>AE: 7 · project()<br/>holdings, cash flows
            AE-->>ALM: AssetResult
        end
    else one liability for all scenarios
        ALM->>AE: 7 · project_scenarios()<br/>holdings, cash flows
        AE-->>ALM: AssetResult by scenario
    end
    Note over AE: _walk_months()<br/>in month_loop.py:<br/>buys with spare cash,<br/>sells when short
```

### Part 5: one block, US capital

Still inside `project_alm()`, which began in part 4.

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant BT as _BlockTask<br/>runner/company.py
    participant ALM as runner/alm.py
    participant RBC as runner/rbc.py

    loop each scenario
        ALM->>RBC: 6d · block_rbc()<br/>exposures
        RBC-->>ALM: BlockRbc
        ALM->>ALM: 6e · _alm_rows()
    end
    ALM->>RBC: rbc_result()<br/>BlockRbc by scenario
    RBC-->>ALM: RbcResult
    ALM-->>BT: AlmResult
```

### Part 6: one block, Bermuda

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Co as runner/company.py
    participant BT as _BlockTask<br/>runner/company.py
    participant SBA as runner/sba.py
    participant AE as AssetProjectionEngine<br/>assets/engine/runner.py
    participant BSCR as runner/bscr.py

    alt Bermuda is one of the regimes
        Note over BT,BSCR: Step C2: the best estimate, then the capital
        BT->>SBA: 8 · sba_best_estimate()<br/>totals by month, holdings,<br/>nine scenarios
        loop each of the nine scenarios
            loop until the starting assets are just enough
                SBA->>AE: 7 again · project()<br/>holdings at a trial size
                AE-->>SBA: AssetResult
            end
        end
        SBA-->>BT: SbaBelResult
        BT->>BSCR: 9 · project_bscr()<br/>AlmResult, SbaBelResult, Block
        BSCR-->>BT: BscrResult
        BT-->>Co: _BlockRun with both regimes
    else US only
        BT-->>Co: _BlockRun with the AlmResult
    end
```

### Part 7: the blocks as one company

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Co as runner/company.py
    participant RBC as runner/rbc.py
    participant BSCR as runner/bscr.py

    Note over Co,BSCR: Step C3: the blocks as one company
    Co->>Co: 10 · _company_result()
    loop each regime
        alt US
            Co->>RBC: combine_rbc()<br/>RbcResult of each block
            RBC-->>Co: RbcResult of the company
        else Bermuda
            Co->>BSCR: combine_bscr()<br/>BscrResult of each block
            BSCR-->>Co: BscrResult of the company
        end
    end
```

### Part 8: dividends

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Main as runner/__main__.py
    participant Co as runner/company.py
    participant ALM as runner/alm.py
    participant DIST as runner/distributable.py

    alt --dividends
        Co->>Co: 11 · pay_dividends()
        loop each regime
            loop each block
                Co->>DIST: project_distributable_earnings()<br/>AlmResult, DividendRules
                loop until capital after the dividend is at the target
                    DIST->>ALM: 6 and 7 again · project_alm()<br/>dividends
                    ALM-->>DIST: AlmResult
                end
                DIST-->>Co: DistributableResult of the block
            end
            Co->>DIST: combine_distributable()<br/>DistributableResult of each block
            DIST-->>Co: DistributableResult of the company
        end
    else no dividends
        Note over Co: surplus builds up
    end
    Co-->>Main: CompanyResult
```

### Part 9: what-ifs

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    participant Main as runner/__main__.py
    participant Co as runner/company.py
    participant WI as runner/what_if.py

    alt --what-ifs
        Main->>WI: run_what_ifs()<br/>CompanyResult, WhatIf list
        WI->>Co: run_companies()<br/>changed Companies, with the<br/>CompanyResult to reuse
        Co-->>WI: CompanyResult by what-if
        WI-->>Main: WhatIfResults
    else none
        Note over Main: the company as it stands
    end
```

### Part 10: statements and tables

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 150, "height": 48, "boxMargin": 6, "messageMargin": 16, "noteMargin": 7}}}%%
sequenceDiagram
    actor User
    participant Main as runner/__main__.py
    participant ST as runner/statements.py
    participant TAB as runner/company_tables.py

    loop each regime
        Main->>ST: financial_statements()<br/>CompanyResult
        ST-->>Main: Statements
        Note over Main: diversification()<br/>in diversification.py gives<br/>what the blocks<br/>save each other
    end
    Main->>ST: reconcile()<br/>CompanyResult
    ST-->>Main: which checks hold
    Main->>TAB: 12 · write_company()<br/>CompanyResult, WhatIfResults
    TAB-->>Main: folder of about.json<br/>and .parquet tables
    Main-->>User: main figures,<br/>and the folder
```

---

## 4. The functions to read, in order

| # | Function | Inputs | Outputs | What it does |
|---|---|---|---|---|
| 1 | [`main()`](../src/amw/runner/__main__.py#L55) | Command-line arguments: a company's folder and options | Figures on screen and a folder of tables | Reads the company, refuses a run that could not finish, then runs it, prints the main figures and writes the tables. |
| 2 | [`read_company()`](../src/amw/runner/company_files.py#L260) | Folder path or name | `Company` | Turns `company.json` and the files it names into checked blocks, economic scenarios and the choices for each regime. |
| 3 | [`run_companies()`](../src/amw/runner/company.py#L353) | Companies by name, regimes, `dividends`, `workers`, an earlier result to `reuse` | `CompanyResult` by name | Makes a task for each block that has changed, shares them out over the worker processes, and puts the results together; [`run_company()`](../src/amw/runner/company.py#L381) is the same for one company. |
| 4 | [`_BlockTask.run()`](../src/amw/runner/company.py#L302) | One `Block`, the scenarios, whether Bermuda is wanted | `_BlockRun`: `AlmResult`, `BscrResult`, `SbaBelResult` | Takes one block from policies to capital: liability, assets with tax and US capital, then the Bermuda best estimate and capital. |
| 5 | [`ProjectionEngine.project_segments()`](../src/amw/projection/engine/runner.py#L234) | Model points, `Basis`, `Product` | Cash flows and reserves added up by month | Projects policies a batch at a time through their product's own steps, and keeps only the totals. |
| 6 | [`project_alm()`](../src/amw/runner/alm.py#L229) | Liability by month, holdings, scenarios, tax and capital rules, any dividends | `AlmResult` | Pays the liability's cash flows into the assets and sets the statutory balance sheet, earnings, tax and capital side by side for each month. |
| 7 | [`AssetProjectionEngine.project()`](../src/amw/assets/engine/runner.py#L72) | Holdings, one `EconomicScenario`, `ReinvestmentStrategy`, cash paid in or out by month | `AssetResult` | Works out every holding's income and values, then goes month by month, buying with spare cash and selling when short. |
| 8 | [`sba_best_estimate()`](../src/amw/runner/sba.py#L393) | Liability by month, holdings, the nine Bermuda scenarios, asset rules | `SbaBelResult` | Finds the least starting assets that pay the block's cash flows in each scenario; the largest of the nine is the best estimate. |
| 9 | [`project_bscr()`](../src/amw/runner/bscr.py#L497) | `AlmResult`, `SbaBelResult`, `Block`, valuation date | `BscrResult` | Projects the block again under the Bermuda stresses and works out its capital requirement at each year-end. |
| 10 | [`_company_result()`](../src/amw/runner/company.py#L407) | `_BlockRun` by block, regimes | `CompanyResult` | Adds up what the blocks are charged on and applies each regime's formula to the total, so that risks offset between blocks. |
| 11 | [`pay_dividends()`](../src/amw/runner/company.py#L442) | `CompanyResult` without dividends | `CompanyResult` after dividends | Repeats the runs until every December 31's dividend leaves each block, and the company, with the capital it has to hold. |
| 12 | [`write_company()`](../src/amw/runner/company_tables.py#L104) | `CompanyResult`, `WhatIfResults`, folder | Path of the folder | Lays every statement, check, saving, what-if and dividend out as tables, and saves them for the dashboard and Excel. |
