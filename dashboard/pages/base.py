"""
dashboard.pages.base
====================
**What every page has: whether its data is there, a heading, and what to run when it is not.**

Inputs : nothing.
Calc   : none.
Outputs: `DataStatus`, `page_header` and `missing_data_panel`.

A page is a module of this package with

  - `KEY`: a short name. The id of every component on the page starts with `KEY-`, so that no two pages have the same one;
  - `PATH` and `NAV_LABEL`: its address and its name in the navigation bar;
  - `TITLE` and `DESCRIPTION`: its heading, and a line on what it shows;
  - `data_status()`: whether its data is there, and how to make it;
  - `layout()`: its body. It is called on every visit, so new data shows on the next one;

and callbacks registered with `dash.callback` when it is imported.

Upstream  : nothing.
Downstream: every page; `home`, which shows the status of each.
Back-trace: `docs/guide.md` (adding a page).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

from dash import dcc, html


@dataclass(frozen=True)
class DataStatus:
    """Whether a page's data is there, in one line, and the commands that make it."""

    ready: bool
    detail: str
    build: Tuple[str, ...] = field(default_factory=tuple)


def page_header(title: str, subtitle: str = "") -> html.Div:
    children = [html.H2(title)]
    if subtitle:
        children.append(html.P(subtitle, className="subtitle"))
    return html.Div(className="page-header", children=children)


def build_steps(commands: Sequence[str]) -> html.Pre:
    return html.Pre("\n".join(commands), className="build-steps")


def missing_data_panel(title: str, subtitle: str, status: DataStatus) -> html.Div:
    """What is shown in place of a page whose data is not there."""
    return html.Div(className="wrap", children=[
        page_header(title, subtitle),
        html.Div(className="card", children=[
            html.H4("No data yet", style={"marginTop": 0}),
            html.P(status.detail),
            html.P("Run this from the project's folder, then load this page again:"),
            build_steps(status.build),
            dcc.Link("← Back to the overview", href="/"),
        ]),
    ])


__all__ = ["DataStatus", "page_header", "build_steps", "missing_data_panel"]
