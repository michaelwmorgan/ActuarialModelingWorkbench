"""
dashboard.theme
===============
**The look that every page shares.**

Inputs : nothing.
Calc   : none.
Outputs: colours, charts with nothing in them yet and what is drawn on them, tables, money and percentages as text, and small pieces of layout
         (labelled controls, a place for a chart, cards with a figure).

The eight series colours are told apart by colour-blind readers when they are used in this order. A chart has one scale of values: two
measures that need different scales are two charts.

Upstream  : nothing.
Downstream: every page.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Mapping, Sequence, Tuple, Union

import pandas as pd
import plotly.graph_objects as go
from dash import dash_table, dcc, html
from dash.dash_table import FormatTemplate
from dash.dash_table.Format import Format, Group, Scheme

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
#: Series colours, in the order to use them.
PALETTE: Tuple[str, ...] = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)
#: Text, secondary text, what is there for context only, grid lines, and the page behind a chart.
INK, GREY, SILVER, GRID, SURFACE = "#191919", "#666666", "#b5b5b5", "#e7e7e7", "#ffffff"
#: From little to much, and from less through none to more.
SEQUENTIAL = [[0.0, "#e9f2fd"], [0.25, "#9dc8f7"], [0.5, "#519ced"], [0.75, "#2370cd"], [1.0, "#0e3d7e"]]
DIVERGING = [[0.0, "#1b64be"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f2a3a3"], [1.0, "#c93536"]]

#: What is behind every chart, and its letters.
BACKGROUND = dict(plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, font=dict(family="system-ui, 'Segoe UI', sans-serif", size=12, color=GREY))
#: Shared by the charts that start from `figure`.
_PLOT_LAYOUT = dict(
    BACKGROUND, height=450, margin=dict(l=72, r=28, t=48, b=52), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    hovermode="x unified", bargap=0.4, barcornerradius=4,
)
MONEY_AXIS = dict(tickformat="$~s", gridcolor=GRID, zerolinecolor="#c2c2c2", zeroline=True)
SHARE_AXIS = dict(MONEY_AXIS, tickformat=".0%")
COUNT_AXIS = dict(MONEY_AXIS, tickformat="~s")


def series_color(i: int) -> str:
    """The colour of the `i`th series; what comes after the eighth is there for context only."""
    return PALETTE[i] if i < len(PALETTE) else SILVER


def figure(value: str, x: str = "", axis: dict = MONEY_AXIS, **more: Any) -> go.Figure:
    """An empty chart: the names of its axes, and how its values are written (`MONEY_AXIS`, `SHARE_AXIS`)."""
    return go.Figure(layout={**_PLOT_LAYOUT, "xaxis": dict(title=x, showgrid=False), "yaxis": {**axis, "title": value}, **more})


def line(fig: go.Figure, x, y, name: str, color: str, **more: Any) -> None:
    """Add a line to a chart."""
    fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2), **more)


def bars(fig: go.Figure, x, y, name: str, color: str, **more: Any) -> None:
    """Add bars to a chart, with a gap between stacked ones."""
    fig.add_bar(x=x, y=y, name=name, marker=dict(color=color, line=dict(color=SURFACE, width=1.5)), **more)


def stack(fig: go.Figure, frame: pd.DataFrame, levels: Iterable) -> None:
    """Add stacked bars: a column of `frame` for each of `levels`, each with its own colour whether or not the others are there. Levels after the
    eighth are added up as "others"."""
    levels = list(levels)
    for i, level in enumerate(levels[:len(PALETTE)]):
        if level in frame:
            bars(fig, frame.index, frame[level], str(level), PALETTE[i])
    rest = [level for level in levels[len(PALETTE):] if level in frame]
    if rest:
        bars(fig, frame.index, frame[rest].sum(axis=1), "others", SILVER)


def heatmap(frame: pd.DataFrame, written: Callable, most: float = 0.0, **more: Any) -> go.Figure:
    """A table as squares, darker for more (to `most`, or the largest there is), and from blue to red where it goes below zero.
    Up to a dozen columns have room for their figures; narrower ones show them under the pointer."""
    largest = max(most, float(frame.abs().max().max()), 1e-9)
    below = bool((frame < -1e-9 * largest).any().any())
    text = frame.map(lambda v: "" if v != v else written(v)).to_numpy()
    fig = go.Figure(go.Heatmap(
        z=frame.to_numpy(), x=[str(c) for c in frame.columns], y=[str(i) for i in frame.index], text=text, colorscale=DIVERGING if below
        else SEQUENTIAL, zmin=-largest if below else 0.0, zmax=largest, showscale=False, xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="%{y}, %{x}<br>%{text}<extra></extra>",
        texttemplate="%{text}" if frame.shape[1] <= 12 else None, textfont=dict(size=14)))
    fig.update_layout(height=90 + max(28, 64 - 4 * len(frame)) * len(frame), margin=dict(l=110, r=10, t=10, b=48),
                      xaxis={"showgrid": False, **more.get("xaxis", {})}, yaxis=dict(autorange="reversed", showgrid=False, type="category"),
                      **BACKGROUND)
    return fig


def limit(fig: go.Figure, x, y, name: str) -> None:
    """Add a limit or target to a chart: a dashed line in grey."""
    fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=GREY, width=1.5, dash="6px,4px"))


def empty_figure(msg: str) -> go.Figure:
    """What a chart shows when there is nothing for the selection: a message."""
    fig = go.Figure(layout={**_PLOT_LAYOUT, "height": 140, "xaxis": dict(visible=False), "yaxis": dict(visible=False)})
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=GREY))
    return fig


# ---------------------------------------------------------------------------
# Figures as text
# ---------------------------------------------------------------------------

def fmt_money(v) -> str:
    """Money in a few characters: $1.23M, -$3.4K, $120. A dash where there is none."""
    if v is None or v != v:
        return "—"
    sign, a = "-" if v < 0 and round(abs(v)) > 0 else "", abs(v)
    for size, letter, digits in ((1e9, "B", 2), (1e6, "M", 2), (1e3, "K", 1)):
        if a >= size:
            return f"{sign}${a / size:.{digits}f}{letter}"
    return f"{sign}${a:,.0f}"


def fmt_pct(v, digits: int = 1) -> str:
    """A share as a percentage. A dash where there is none."""
    return "—" if v is None or v != v else f"{v:.{digits}%}"


# ---------------------------------------------------------------------------
# Pieces of a page
# ---------------------------------------------------------------------------

_CELL = {"fontFamily": "system-ui", "fontSize": "13px", "padding": "6px", "fontVariantNumeric": "tabular-nums"}
_HEADER = {"fontWeight": "600", "backgroundColor": "#f4f6fb"}


def control(label: str, component, min_width: str = "") -> html.Div:
    """A control with its label above it."""
    return html.Div(style={"minWidth": min_width} if min_width else {}, children=[html.Label(label, className="ctl-label"), component])


def options(names: Union[Mapping[Any, str], Iterable]) -> List[dict]:
    """The choices of a dropdown: named as they are, or by a mapping's labels."""
    labels = names if isinstance(names, Mapping) else {name: str(name).replace("_", " ") for name in names}
    return [{"label": label, "value": name} for name, label in labels.items()]


def graph(id_: str) -> dcc.Graph:
    """A place for a chart, with a button to save it as a picture."""
    return dcc.Graph(id=id_, config={"displaylogo": False, "modeBarButtons": [["toImage", "resetScale2d"]]})


def card(*children) -> html.Div:
    return html.Div(className="card", children=list(children))


def note(text: str = "", **more: Any) -> html.P:
    """A line or two that say what a chart shows."""
    return html.P(text, className="note", **more)


def kpi_card_row(figures: Sequence[Tuple[str, str]]) -> List[html.Div]:
    """Cards from pairs of a name and a figure."""
    return [html.Div(className="kpi", children=[html.Div(title, className="kpi-title"), html.Div(value, className="kpi-value")])
            for title, value in figures]


def columns(frame: pd.DataFrame, labels: dict = {}, shares: Iterable[str] = (), counts: Iterable[str] = ()) -> List[dict]:
    """The columns of a table: numbers are money, unless they are among `shares` (percentages) or `counts`."""
    out = []
    for name in frame.columns:
        one = {"name": labels.get(name, str(name).replace("_", " ")), "id": str(name), "type": "text"}
        if frame[name].dtype.kind in "fi":
            one.update(type="numeric", format=FormatTemplate.percentage(1) if name in shares else
                       Format(precision=0, scheme=Scheme.fixed, group=Group.yes) if name in counts else FormatTemplate.money(0))
        out.append(one)
    return out


def table(id_: str, page_size: int = 40, **more: Any) -> dash_table.DataTable:
    """An empty table, to be filled by a callback."""
    words = [{"if": {"column_type": "text"}, "textAlign": "left"}]
    return dash_table.DataTable(id=id_, page_size=page_size, sort_action="native", style_table={"overflowX": "auto", "marginTop": "10px"},
                                style_cell=_CELL, style_header=_HEADER, style_data_conditional=words, style_header_conditional=words, **more)


__all__ = [
    "AQUA", "BACKGROUND", "BLUE", "COUNT_AXIS", "DIVERGING", "GREEN", "GREY", "GRID", "INK", "MAGENTA", "MONEY_AXIS", "ORANGE", "PALETTE", "RED",
    "SEQUENTIAL", "SHARE_AXIS", "SILVER", "SURFACE", "VIOLET", "YELLOW", "bars", "card", "columns", "control", "empty_figure", "figure", "fmt_money",
    "fmt_pct", "graph", "heatmap", "kpi_card_row", "limit", "line", "note", "options", "series_color", "stack", "table",
]
