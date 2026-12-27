"""
dashboard.pages.company
=======================
**The Company page: statements, capital, what the blocks save each other, and what-ifs, in each regime.**

Inputs : a company's folder of results, through `company_data`; the company, regime, block, economic scenario and date chosen on the page.
Calc   : none: each chart is drawn from a small table by a function of its own, which `tests/test_company_dashboard.py` calls.
Outputs: headline figures of the year, and tabs with
           - Over time: capital against the target, the ratio in every scenario, and net income;
           - Statements: the balance sheet, income statement, surplus account and capital, in millions, to export to Excel;
           - Diversification: what the blocks save together in each regime, which pairs save it, where it comes from, how it is shared, and
             what it would be with a block at another size;
           - What if: how far each change moves a figure, and every figure of every change;
           - Checks: whether the statements reconcile.

Upstream  : `company_data`; `python -m amw.runner <company>`.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`; `docs/formula-map.md` Steps F1-F4, V1-V4 and W1-W2.
"""

from __future__ import annotations

from typing import Any, List

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Group, Scheme

import company_data as cd
from amw.runner import COMPANY
from theme import (
    BLUE, INK, MONEY_AXIS, ORANGE, SHARE_AXIS, SILVER, bars, card, columns, control, empty_figure, figure, fmt_money, fmt_pct, graph, heatmap,
    kpi_card_row,
    limit, line, note, options, series_color, table,
)

from .base import DataStatus, missing_data_panel, page_header

KEY = "company"
PATH = "/company"
NAV_LABEL = "Company"
TITLE = "Company"
DESCRIPTION = ("Financial statements and capital under US and Bermuda rules, which blocks save each other capital, and what changes if experience, "
               "markets or the mix of business do.")
BUILD_STEPS = ("# US only: a minute or two", "python -m amw.runner sample --regimes us --what-ifs",
               "# both regimes: about ten minutes, with Bermuda at two dates", "python -m amw.runner sample --what-ifs --bermuda-years 2031")

STATEMENTS = ("balance sheet", "income statement", "surplus account", "capital")
_NOTHING = "Nothing for this selection"
_YEAR = dict(title="December 31", type="category", showgrid=False)
_MILLIONS = Format(precision=2, scheme=Scheme.fixed, group=Group.yes)


# ---------------------------------------------------------------------------
# Charts: each from its own small table
# ---------------------------------------------------------------------------

def capital_figure(rows: pd.DataFrame) -> go.Figure:
    """Capital by year, against what the target asks for."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Capital", xaxis=_YEAR)
    line(fig, rows["date"], rows["held"], "Capital held", BLUE)
    limit(fig, rows["date"], rows["needed"], "Capital at the target")
    return fig


def ratio_figure(rows: pd.DataFrame, chosen: str) -> go.Figure:
    """The capital ratio in every scenario, the chosen one in colour. Each has its name at the end, moved up where it would cover another's."""
    if rows.empty:
        return empty_figure(_NOTHING)
    if (rows["ratio"] / rows["target"] - 1).abs().max() < 0.005:
        return empty_figure(f"The capital ratio is {rows['target'].iloc[0]:.0%} in every scenario and year: what is above the target is paid out")
    fig = figure("Capital ratio", axis=dict(SHARE_AXIS, rangemode="tozero"), xaxis=_YEAR)
    for name in sorted(dict.fromkeys(rows["scenario"]), key=lambda name: name != chosen):
        part = rows[rows["scenario"] == name]
        line(fig, part["date"], part["ratio"], f"Rates {name}", BLUE if name == chosen else SILVER)
    limit(fig, part["date"], part["target"], "Target")
    below = float("-inf")
    for name, end in rows.groupby("scenario")["ratio"].last().sort_values().items():
        below = max(end, below + 0.06 * rows["ratio"].max())
        fig.add_annotation(x=len(part) - 1, y=below, text=name, showarrow=False, xanchor="left", xshift=6, font=dict(color=INK))
    fig.update_layout(margin=dict(l=72, r=70, t=48, b=52))
    return fig


def income_figure(rows: pd.DataFrame) -> go.Figure:
    """Net income of each year, or of the years since the bar before."""
    rows = rows.dropna(subset=["net_income"])
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Net income", xaxis=_YEAR, showlegend=False)
    bars(fig, rows["covers"], rows["net_income"], "Net income", BLUE)
    return fig


def pair_figure(matrix: pd.DataFrame, share: bool, most: float) -> go.Figure:
    """What each two blocks save: darker for more, on a scale that ends at `most`."""
    if matrix.empty:
        return empty_figure("A company needs two blocks or more")
    if matrix.isna().all().all():
        return empty_figure("The run left this date out")
    return heatmap(matrix, fmt_pct if share else fmt_money, most)


def _ranked(names, values, title: str, written, color: str = BLUE, axis: dict = MONEY_AXIS, reach: float = 0.0) -> go.Figure:
    """Bars across, one for each name, with their figures at the ends."""
    fig = figure("", showlegend=False, hovermode="closest")
    fig.add_bar(y=list(names), x=list(values), orientation="h", marker=dict(color=color), text=written, textposition="outside",
                textfont=dict(color=INK),
                cliponaxis=False, hovertemplate="%{y}<br>%{text}<extra></extra>")
    fig.update_layout(height=110 + 38 * len(names), margin=dict(l=10, r=80, t=20, b=46), bargap=0.45)
    fig.update_xaxes(**{**axis, "title": title}, showgrid=True)
    fig.update_yaxes(title="", tickformat=None, automargin=True, autorange="reversed", showgrid=False, zeroline=False)
    if reach:
        fig.update_xaxes(range=[-reach, reach])
    return fig


def source_figure(rows: pd.DataFrame) -> go.Figure:
    """Where the saving comes from."""
    if rows.empty:
        return empty_figure(_NOTHING)
    return _ranked(rows["source"].str.wrap(46).str.replace("\n", "<br>"), rows["benefit"], "Capital saved", rows["benefit"].map(fmt_money))


def share_figure(rows: pd.DataFrame) -> go.Figure:
    """What each block needs on its own, and its share of what the company needs."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Capital at the target", hovermode="x unified")
    bars(fig, rows["block"], rows["alone"], "On its own", SILVER)
    bars(fig, rows["block"], rows["average_share"], "Its share inside the company", BLUE)
    fig.update_layout(barmode="group", bargroupgap=0.08)
    return fig


def together_figure(rows: pd.DataFrame) -> go.Figure:
    """What the blocks need apart and together, by year: the gap is what they save."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Capital at the target", xaxis=_YEAR)
    line(fig, rows["date"], rows["apart"], "Blocks on their own, added up", ORANGE)
    line(fig, rows["date"], rows["together"], "The company", BLUE)
    return fig


def size_figure(frame: pd.DataFrame) -> go.Figure:
    """What the company would save with one block at other sizes, a line for each block."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure("Capital saved", x="Size of the block (1 = as it is)")
    for i, block in enumerate(frame.columns):
        line(fig, frame.index, frame[block], block, series_color(i))
    return fig


def change_figure(changes: pd.DataFrame, figure_name: str, label: str) -> go.Figure:
    """How far each what-if moves one figure, up to the right and down to the left."""
    if changes.empty:
        return empty_figure(_NOTHING)
    ratio = figure_name == "ratio"
    written = [f"{'+' if v > 0 else ''}{fmt_pct(v, 0) if ratio else fmt_money(v)}" for v in changes["change"]]
    return _ranked(changes["what_if"], changes["change"], f"Change in: {label[0].lower()}{label[1:]}", written,
                   axis=SHARE_AXIS if ratio else MONEY_AXIS, reach=1.35 * max(changes["change"].abs().max(), 1e-9))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def statement_table(name: str, frame: pd.DataFrame) -> html.Div:
    """One statement: lines down, years across, totals in bold."""
    head = html.H4(f"{name.capitalize()} ($ millions)", style={"margin": "18px 0 0"})
    if frame.empty:
        return html.Div([head, note(_NOTHING)])
    years = [c for c in frame if c not in ("label", "total")]
    return html.Div([head, dash_table.DataTable(
        data=frame.drop(columns="total").to_dict("records"), export_format="xlsx", export_headers="display",
        columns=[{"name": "", "id": "label"}, *({"name": y, "id": y, "type": "numeric", "format": _MILLIONS} for y in years)],
        style_table={"overflowX": "auto"}, style_header={"fontWeight": "600", "backgroundColor": "#f4f6fb"},
        style_cell={"fontFamily": "system-ui", "fontSize": "13px", "padding": "4px 8px", "fontVariantNumeric": "tabular-nums", "minWidth": "64px"},
        style_cell_conditional=[{"if": {"column_id": "label"}, "textAlign": "left", "minWidth": "300px"}],
        style_data_conditional=[{"if": {"row_index": [i for i, total in enumerate(frame["total"]) if total]}, "fontWeight": "700",
                                 "borderTop": "1px solid #9aa3b2"}])])


def headline_cards(figures: dict) -> List[html.Div]:
    return kpi_card_row([(name, fmt_pct(v, 0) if "ratio" in name else fmt_money(v)) for name, v in figures.items()])


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def _choices(company: str) -> dict:
    """What can be chosen for a company."""
    about = cd.about(company)
    return {"regimes": options({r: cd.REGIMES[r] for r in about["regimes"]}), "blocks": options(cd.blocks(company)),
            "scenarios": options(about["scenarios"])}


def _date(dates: List[str], chosen: Any = None) -> str:
    """The date chosen if it is among them, or else the sixth December 31, by when a change in experience shows."""
    return chosen if chosen in dates else dates[min(5, len(dates) - 1)]


def build_layout(there: dict) -> html.Div:
    if not there:
        return missing_data_panel(TITLE, DESCRIPTION, _missing_status())
    company = next(iter(there))
    c = _choices(company)
    dates = cd.dates(company, c["regimes"][0]["value"])
    return html.Div(className="wrap", children=[
        page_header(TITLE, DESCRIPTION),
        html.Div(className="card", children=[html.Div(className="ctl-row", children=[
            control("Company", dcc.Dropdown(id=f"{KEY}-name", options=options(there), value=company, clearable=False), "220px"),
            control("Rules", dcc.Dropdown(id=f"{KEY}-regime", options=c["regimes"], value=c["regimes"][0]["value"], clearable=False), "290px"),
            control("Block", dcc.Dropdown(id=f"{KEY}-block", options=c["blocks"], value=COMPANY, clearable=False), "170px"),
            control("Economic scenario", dcc.Dropdown(id=f"{KEY}-scenario", options=c["scenarios"], value=c["scenarios"][0]["value"],
                                                      clearable=False), "150px"),
            control("December 31", dcc.Dropdown(id=f"{KEY}-date", options=options(dates), value=_date(dates), clearable=False), "110px"),
        ])]),
        html.Div(id=f"{KEY}-headline", className="kpi-row"),
        dcc.Tabs(id=f"{KEY}-tabs", value="t-time", children=[
            dcc.Tab(label="Over time", value="t-time", children=[
                card(html.P(id=f"{KEY}-owner-note", className="note"), graph(f"{KEY}-fig-capital")),
                card(graph(f"{KEY}-fig-ratio")), card(graph(f"{KEY}-fig-income"))]),
            dcc.Tab(label="Statements", value="t-statements", children=[card(
                note("The surplus account and the income statement start with the first year after the valuation date. Lines that are zero in every "
                     "year are left out."), html.Div(id=f"{KEY}-statements"))]),
            dcc.Tab(label="Diversification", value="t-diversification", children=[
                card(html.H4("What the blocks save together", style={"marginTop": 0}),
                     note("A company needs less capital than its blocks would on their own, because their risks do not all strike at once. Each "
                          "square is what two blocks save when they are the only ones together. The block and the rules chosen above do not change "
                          "this part."),
                     control("Each pair", dcc.RadioItems(id=f"{KEY}-show", value="dollars", inline=True, options=[
                         {"label": " in dollars", "value": "dollars"}, {"label": " as a share of what the two need apart", "value": "share"}])),
                     html.Div(id=f"{KEY}-regimes", className="two-up")),
                card(html.H4(id=f"{KEY}-regime-title", style={"marginTop": 0}),
                     note("The saving is shared by what each block adds to the company, averaged over every order in which the blocks could join it, "
                          "so the shares add up to what the company needs. The chart of sizes puts one block last instead: what it needs on its own "
                          "less what it adds to the other blocks."),
                     html.Div(className="two-up", children=[
                         html.Div([html.H5("Where it comes from"), graph(f"{KEY}-fig-sources")]),
                         html.Div([html.H5("How it is shared"), graph(f"{KEY}-fig-shares")]),
                         html.Div([html.H5("Over time"), graph(f"{KEY}-fig-together")]),
                         html.Div([html.H5("With one block at another size"), graph(f"{KEY}-fig-sizes")])]),
                     table(f"{KEY}-shares-table"))]),
            dcc.Tab(label="What if", value="t-what-if", children=[card(
                note("Each change is made by itself, and the company is run again. Changes in experience need years to show: choose a later December "
                     "31. Nothing is paid to the owner in these runs."),
                html.Div(control("Figure", dcc.Dropdown(id=f"{KEY}-figure", clearable=False), "340px"), className="ctl-row"),
                graph(f"{KEY}-fig-changes"), table(f"{KEY}-what-if-table"))]),
            dcc.Tab(label="Checks", value="t-checks", children=[card(
                note("Each statement is worked out a second way and compared."), table(f"{KEY}-checks-table"))]),
        ]),
    ])


def _missing_status() -> DataStatus:
    return DataStatus(False, f"No company has been run: there is no folder in {cd.COMPANIES}.", BUILD_STEPS)


def data_status() -> DataStatus:
    there = cd.companies()
    if not there:
        return _missing_status()
    about = cd.about(next(iter(there)))
    return DataStatus(True, f"{', '.join(there.values())}. The latest has {len(about['blocks'])} blocks for {about['years']} years from "
                            f"{about['valuation_date']}; {' and '.join({'us': 'US', 'bermuda': 'Bermuda'}[r] for r in about['regimes'])} rules.",
                      BUILD_STEPS)


def layout() -> html.Div:
    return build_layout(cd.companies())


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

_KEPT = "Nothing is paid to the owner in this run, so capital builds up."
_PAID = {"us": "What is held above the target is paid to the owner every December 31: the Dividends page shows it. The what-ifs are without "
               "dividends.",
         "bermuda": "What is held above the target is paid to the owner every December 31, but only out of statutory surplus. Capital stays above "
                    "the target where that runs out: the Dividends page shows it. The what-ifs are without dividends."}
_CHOSEN = tuple(Input(f"{KEY}-{name}", "value") for name in ("name", "regime", "block", "scenario", "date"))


@callback(*(Output(f"{KEY}-{name}", part) for name in ("regime", "block", "scenario") for part in ("options", "value")),
          Input(f"{KEY}-name", "value"), prevent_initial_call=True)
def _update_choices(company):
    """Another company: its own regimes, blocks and scenarios."""
    c = _choices(company)
    return c["regimes"], c["regimes"][0]["value"], c["blocks"], COMPANY, c["scenarios"], c["scenarios"][0]["value"]


@callback(Output(f"{KEY}-date", "options"), Output(f"{KEY}-date", "value"), Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"),
          State(f"{KEY}-date", "value"), prevent_initial_call=True)
def _update_dates(company, regime, chosen):
    """The dates that the run has figures at under the rules chosen."""
    dates = cd.dates(company, regime)
    return (options(dates), _date(dates, chosen)) if dates else (no_update, no_update)


def _there(company: str, regime: str, block: str = COMPANY, scenario: Any = None) -> bool:
    """Whether a choice is one of this company's: not so for a moment after another company is chosen."""
    about = cd.about(company)
    return bool(about) and regime in about["regimes"] and block in cd.blocks(company) and (scenario is None or scenario in about["scenarios"])


@callback(Output(f"{KEY}-headline", "children"), Output(f"{KEY}-fig-capital", "figure"), Output(f"{KEY}-fig-ratio", "figure"),
          Output(f"{KEY}-fig-income", "figure"), Output(f"{KEY}-statements", "children"), Output(f"{KEY}-owner-note", "children"), *_CHOSEN)
def _update_statements(company, regime, block, scenario, date):
    if not _there(company, regime, block, scenario):
        return (no_update,) * 6
    every = cd.by_year(company, regime, block)
    rows = every[every["scenario"] == scenario]
    return (headline_cards(cd.headline(company, regime, block, scenario, date)), capital_figure(rows), ratio_figure(every, scenario),
            income_figure(rows),
            [statement_table(name, cd.statement(company, regime, block, scenario, name)) for name in STATEMENTS],
            _PAID[regime] if cd.about(company)["dividends"] else _KEPT)


@callback(Output(f"{KEY}-regimes", "children"), Input(f"{KEY}-name", "value"), Input(f"{KEY}-scenario", "value"), Input(f"{KEY}-date", "value"),
          Input(f"{KEY}-show", "value"))
def _update_pairs(company, scenario, date, show):
    if scenario not in cd.about(company)["scenarios"]:
        return no_update
    share, regimes = show == "share", cd.about(company)["regimes"]
    found = {r: cd.pair_matrix(company, r, scenario, date, share) for r in regimes}
    most = max((m.max().max() for m in found.values() if m.notna().any().any()), default=0.0)                  # one scale for both regimes
    out = []
    for regime, matrix in found.items():
        saves = cd.saving(company, regime, scenario, date)
        cards = kpi_card_row([("Apart", fmt_money(saves["apart"])), ("Together", fmt_money(saves["together"])),
                              ("Saved", f"{fmt_money(saves['benefit'])} ({fmt_pct(saves['benefit_share'], 0)})")]) if saves else []
        out.append(html.Div([html.H5(cd.REGIMES[regime]), html.Div(cards, className="kpi-row"),
                             dcc.Graph(figure=pair_figure(matrix, share, most), config={"displayModeBar": False})]))
    return out


@callback(Output(f"{KEY}-regime-title", "children"), Output(f"{KEY}-fig-sources", "figure"), Output(f"{KEY}-fig-shares", "figure"),
          Output(f"{KEY}-fig-together", "figure"), Output(f"{KEY}-fig-sizes", "figure"), Output(f"{KEY}-shares-table", "data"),
          Output(f"{KEY}-shares-table", "columns"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"), Input(f"{KEY}-scenario", "value"), Input(f"{KEY}-date", "value"))
def _update_diversification(company, regime, scenario, date):
    if not _there(company, regime, scenario=scenario):
        return (no_update,) * 7
    shares = cd.shares(company, regime, scenario, date)
    names = {"block": "Block", "alone": "On its own", "average_share": "Its share inside the company", "adds_last": "What it adds to the others",
             "benefit": "What it saves", "benefit_share": "Saved, % of its own"}
    return (cd.REGIMES[regime], source_figure(cd.sources(company, regime, scenario, date)), share_figure(shares),
            together_figure(cd.saving_by_year(company, regime, scenario)), size_figure(cd.saving_by_size(company, regime, scenario, date)),
            shares.to_dict("records"), columns(shares, names, shares=("benefit_share",)))


@callback(Output(f"{KEY}-figure", "options"), Output(f"{KEY}-figure", "value"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"), Input(f"{KEY}-block", "value"), State(f"{KEY}-figure", "value"))
def _update_figures(company, regime, block, chosen):
    """The figures that the what-ifs have for this regime and block."""
    there = cd.what_if_figures(company, regime, block)
    return options(there), chosen if chosen in there else next(iter(there), None)


@callback(Output(f"{KEY}-fig-changes", "figure"), Output(f"{KEY}-what-if-table", "data"), Output(f"{KEY}-what-if-table", "columns"),
          *_CHOSEN, Input(f"{KEY}-figure", "value"))
def _update_what_ifs(company, regime, block, scenario, date, chosen):
    if cd.saved(company, "what_ifs") is None:
        return empty_figure("Run the company with --what-ifs"), [], []
    names = cd.what_if_figures(company, regime, block)
    if chosen not in names or not _there(company, regime, block, scenario):
        return (no_update,) * 3
    every = cd.what_ifs(company, regime, block, scenario, date)
    return (change_figure(cd.what_if_changes(every, chosen), chosen, names[chosen]), every.to_dict("records"),
            columns(every, {"what_if": "What if", **names}, shares=("ratio",)))


@callback(Output(f"{KEY}-checks-table", "data"), Output(f"{KEY}-checks-table", "columns"), Input(f"{KEY}-name", "value"))
def _update_checks(company):
    found = cd.checks(company)
    return found.to_dict("records"), columns(found)
