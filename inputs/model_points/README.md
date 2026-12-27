# Policies

A block's policies are one table, a row a policy, or a row for `count` policies alike. The columns are in the [data
dictionary](../../docs/data-dictionary.md#model-point-inputs). The table is a `.csv`, `.parquet` or `.xlsx` file, on its own or in a folder
that says what it is:

```text
<block>/<valuation date>/
  manifest.json          valuation_date, model_points_file and assumption_set; anything else is a note
  model_points.csv
```

A company's `company.json` names a file or folder for each block, and `amw.core.read_valuation_run("<block>/<valuation date>")` reads a folder in
Python.

Every policy here is synthetic. The sample company reads all four blocks:

| Folder | What it is |
|---|---|
| `examples/ltc/2026-12-31` | 1,000 long-term care policies issued 2004–2022, 36 of them on claim |
| `examples/whole_life/2026-12-31` | 1,000 whole life policies issued 2009–2026 |
| `examples/myga/2026-12-31` | 1,000 multi-year guaranteed annuities issued 2016–2026, with guarantees of 3 to 10 years |
| `examples/prt/2026-12-31` | 1,000 certificates of ten group annuity contracts bought 2018–2026 |
