"""
dashboard.pages
===============
**The dashboard's pages, in the order of the navigation bar.**

Inputs : the page modules of this folder.
Calc   : none.
Outputs: `PAGES`, which the navigation bar, the addresses and the Overview page are made from, and `page_for`.

To add a page, write a module with what `pages/base.py` asks of one, and put it in `PAGES`.

Upstream  : each page's module.
Downstream: `app`; `home`.
Back-trace: `docs/guide.md` (adding a page).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Optional, Tuple

# The pages import their data modules and `theme` from the dashboard's folder, however the app was started.
_FOLDER = str(Path(__file__).resolve().parent.parent)
if _FOLDER not in sys.path:
    sys.path.insert(0, _FOLDER)

from . import company, dividends, home, investments, projection  # noqa: E402
from .base import DataStatus  # noqa: E402

PAGES: Tuple[ModuleType, ...] = (home, company, dividends, projection, investments)


def page_for(pathname: Optional[str]) -> Optional[ModuleType]:
    """The page at an address, or `None`. A slash at the end makes no difference."""
    path = (pathname or "/").rstrip("/") or "/"
    return next((page for page in PAGES if page.PATH == path), None)


__all__ = ["PAGES", "DataStatus", "page_for"]
