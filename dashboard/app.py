"""
dashboard.app
=============
**The dashboard: a page for each part of the platform.**

Inputs : the files that the runs write under `output/`; the port and address given on the command line.
Calc   : none: shows the page at the address the browser asks for.
Outputs: a web page at http://127.0.0.1:8050 with, in the order of the navigation bar,
           - Overview: what each page shows, and whether its data is there;
           - Company: statements, capital in both regimes, diversification between blocks, what-ifs;
           - Dividends: what can be paid to the owner, and what the business is worth;
           - Projection: cash flows and reserves by any grouping of the policies;
           - Assets: the assets behind a block under economic scenarios.

    python dashboard/app.py                         # http://127.0.0.1:8050
    python dashboard/app.py --port 8060 --debug     # reloads when a file of the dashboard changes

A page whose data is not there says what to run, so the dashboard always starts.

Upstream  : `pages`, whose `PAGES` is the list of pages.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dash import ALL, Dash, Input, Output, dcc, html

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pages  # noqa: E402  (importing registers every page's callbacks)

#: Components appear only when their page is shown, so callbacks may name ids that are not there yet.
app = Dash(__name__, title="Actuarial Modeling Workbench", suppress_callback_exceptions=True)


def nav_bar() -> html.Nav:
    links = [dcc.Link(p.NAV_LABEL, href=p.PATH, id={"type": "nav-link", "path": p.PATH}, className="nav-link") for p in pages.PAGES]
    return html.Nav(className="nav", children=[
        html.Div(className="nav-inner", children=[
        dcc.Link("Actuarial Modeling Workbench", href="/", className="nav-brand"), html.Div(links, className="nav-links")])])


def not_found(pathname: str) -> html.Div:
    return html.Div(className="wrap", children=[
        html.H2("Page not found"), html.P(f"There is no page at {pathname}."), dcc.Link("← Back to the overview", href="/")])


app.layout = html.Div([dcc.Location(id="url"), nav_bar(), html.Main(id="page-content")])


@app.callback(Output("page-content", "children"), Output({"type": "nav-link", "path": ALL}, "className"), Input("url", "pathname"))
def render_page(pathname):
    """The page at an address, with its name lit up in the navigation bar."""
    page = pages.page_for(pathname)
    classes = ["nav-link nav-link-active" if p is page else "nav-link" for p in pages.PAGES]
    return (not_found(pathname) if page is None else page.layout()), classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the dashboard.")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1", help="the address to serve; the default can be reached from this computer only")
    parser.add_argument("--debug", action="store_true", help="reload when a file of the dashboard changes, and show errors in the browser")
    args = parser.parse_args()
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
