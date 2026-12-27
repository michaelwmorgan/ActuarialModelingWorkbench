"""
amw.assets.engine.base
======================
**Names that every step of the asset projection shares.**

Inputs : nothing.
Calc   : none.
Outputs: the `asset_id` of the two kinds of result row that are not opening holdings, and the amount below which a balance counts as
         zero.

Upstream  : nothing.
Downstream: the other modules of this package; `rbc`, `bscr` and `amw.runner.sba`, which tell the kinds of row apart.
Back-trace: `docs/formula-map.md` Step A11.
"""

from __future__ import annotations

#: `asset_id` of the cash account's result row
CASH_ROW_ID = "cash"
#: a purchase template's result row is `purchase_<template name>`
PURCHASE_ROW_PREFIX = "purchase_"

#: numbers smaller than this are treated as zero when deciding to buy or sell
_EPS = 1e-9
