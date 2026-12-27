"""
dashboard.pages.home
====================
**The Overview page: what each page shows, whether its data is there, and what to run when it is not.**

Inputs : every page's `data_status()`.
Calc   : none.
Outputs: a card for each page.

Upstream  : the other pages, through `PAGES`.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

from dash import dcc, html

from .base import DataStatus, build_steps, page_header

KEY = "home"
PATH = "/"
NAV_LABEL = "Overview"
TITLE = "Actuarial Modeling Workbench"
DESCRIPTION = ("Life, annuity and long-term care blocks with the assets behind them: financial statements, capital and dividends under US and "
               "Bermuda rules.")


def data_status() -> DataStatus:
    return DataStatus(ready=True, detail="Always there.")


def _page_card(page) -> html.Div:
    status: DataStatus = page.data_status()
    badge = html.Span("ready" if status.ready else "no data yet", className="badge " + ("badge-ok" if status.ready else "badge-missing"))
    body = [
        html.Div(className="page-card-head", children=[dcc.Link(page.NAV_LABEL, href=page.PATH, className="page-card-title"), badge]),
        html.P(page.DESCRIPTION),
        html.P(status.detail, className="note"),
        html.Div("To make or refresh it", className="ctl-label", style={"marginTop": "8px"}),
        build_steps(status.build),
    ]
    return html.Div(className="card page-card", children=body)


def layout() -> html.Div:
    from . import PAGES                                    # which imports this module, so not at the top

    return html.Div(className="wrap", children=[
        page_header(TITLE, DESCRIPTION),
        html.Div(className="page-grid", children=[_page_card(p) for p in PAGES if p.KEY != KEY]),
        html.P("Run the commands from the project's folder. Every page reads what they write under output/, and shows it on the next visit. The "
               "sample company is synthetic: docs/guide.md says how to set up a company of your own.",
               className="note"),
    ])
