"""
amw.audit
=========
**Excel workbooks that work out the engine's results again, with formulas an actuary can follow.**

Inputs : what the engine takes (policies and assumptions, bonds and economic scenarios), or a company's results.
Calc   : in Excel. Each workbook holds its inputs as cells that can be changed and every step as a formula.
           - `write_ltc_projection`: long-term care cash flows policy by policy and month by month, with
             separate claim recovery and claim mortality rates.
           - `write_ltc_reserve`: the statutory reserve of one long-term care policy at a time, on active lives and
             on open claims.
           - `write_whole_life_reserve`: the statutory reserve of one whole life policy at a time, with its deficiency reserve, deferred
             premium asset and minimum cash value.
           - `write_annuity_reserve`: the CARVM reserve of one deferred annuity at a time under each economic scenario, with its account value,
             market value adjustment and lapses.
           - `write_pension_reserve`: the reserve of one pension certificate at a time, with its lives, payments and lump sums.
           - `write_bond_values`: the market value of each bond at any month under any scenario.
           - `write_statements`: the balance sheet, income statement and surplus account of each block and the company
             in one regime, carried forward month by month with the federal income tax.
           - `write_us_capital`, `write_bermuda_capital`: risk-based capital, and Bermuda solvency capital with the
             economic balance sheet, for each block, the company and what the blocks save each other.
           - `write_dividends`: what each block and the company can pay their owner every year in one regime, and
             what that is worth.
Outputs: .xlsx files. Each says where its inputs are set and enter the engine, and lists its formulas by step. Its
         `Check` sheet compares its results with the engine's, and `recalculate` has the formulas worked out again and reads it.

Upstream  : `amw.projection`, `amw.assets` and `amw.runner` (the figures compared with).
Downstream: `python -m amw.audit <company>` writes them for a company; an actuary with Excel.
Back-trace: `docs/guide.md` (every input).
"""

from .annuity_reserve import write_annuity_reserve
from .bermuda_capital import write_bermuda_capital
from .bonds import write_bond_values
from .dividends import write_dividends
from .ltc import write_ltc_projection
from .ltc_reserve import write_ltc_reserve
from .pension_reserve import write_pension_reserve
from .recalculate import Recalculated, excel_is_installed, recalculate
from .sheets import Book, Comparison, Grid, NotCovered
from .statements import write_statements
from .us_capital import write_us_capital
from .whole_life_reserve import write_whole_life_reserve

__all__ = ["Book", "Comparison", "Grid", "NotCovered", "Recalculated", "excel_is_installed", "recalculate", "write_annuity_reserve",
           "write_bermuda_capital", "write_bond_values", "write_dividends", "write_ltc_projection", "write_ltc_reserve", "write_pension_reserve",
           "write_statements", "write_us_capital", "write_whole_life_reserve"]
