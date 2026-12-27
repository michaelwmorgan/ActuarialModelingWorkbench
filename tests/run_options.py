"""
Switches for tests that check one part of a run by hand and leave the rest out.

A run charges investment expenses, pays income tax, limits a negative IMR and works out
risk-based capital unless told not to. `NO_EXPENSES` goes to `AssetProjectionEngine` and
`BEFORE_TAX` to `project_alm`.
"""

from amw.assets import InvestmentExpenses

NO_EXPENSES = {"investment_expenses": InvestmentExpenses.none()}
BEFORE_TAX = {"income_tax": None, "imr_limits": None, "rbc": None}
