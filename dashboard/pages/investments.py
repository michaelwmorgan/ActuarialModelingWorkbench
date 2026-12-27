"""
dashboard.pages.investments
===========================
**The Assets page: what is behind a block, what it earns and loses, and how it compares with the reserve.**

Inputs : a company's folder of results, through `block_data`; the company, block, economic scenario, date and filters chosen on the page
         (where a holding came from, asset class, rating, sector).
Calc   : none: each chart is drawn from a small table by a function of its own, which `tests/test_block_dashboard.py` calls.
Outputs: the assets at the date chosen, and tabs with
           - What is held: book and market value by any feature at that date;
           - Over time: book and market value, the gap between them, and how the make-up changes as cash is invested;
           - Cash flows: what comes in and goes out each year, and investment income;
           - Credit: losses on defaults by rating;
           - Against the reserve: the assets beside the statutory reserve, and the assets for each dollar of it;
           - Scenarios: any figure in every economic scenario.

Upstream  : `block_data`; `python -m amw.runner <company>`.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`; `docs/methods.md`; `docs/formula-map.md` Step C5.
"""

from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, dcc, html, no_update

import block_data as bd
import company_data as cd
from amw.runner import COMPANY
from amw.runner.by_feature import ASSET_FEATURES
from theme import (
    BLUE, MONEY_AXIS, ORANGE, bars, card, columns, control, empty_figure, figure, fmt_money, fmt_pct, graph, kpi_card_row, limit, line, note, options,
    series_color, stack, table,
)

from .base import DataStatus, missing_data_panel, page_header

KEY = "investments"
PATH = "/investments"
NAV_LABEL = "Assets"
TITLE = "Assets"
DESCRIPTION = "What is behind each block: holdings, income, reinvestment and losses in every economic scenario, beside the reserve."
BUILD_STEPS = ("# any run of a company writes what this page shows", "python -m amw.runner sample --regimes us")

FILTER = f"{KEY}-filter"
_NOTHING = "Nothing for this selection"
_YEAR = dict(title="December 31", type="category", showgrid=False, nticks=16)


# ---------------------------------------------------------------------------
# Charts: each from its own small table
# ---------------------------------------------------------------------------

def holdings_figure(frame: pd.DataFrame, feature: str) -> go.Figure:
    """Book and market value for each level of a feature."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure("Value", barmode="group", bargroupgap=0.08)
    names = ["<br>".join(textwrap.wrap(level, 18)) for level in frame[feature]]
    bars(fig, names, frame["book_value"], "Book value", BLUE)
    bars(fig, names, frame["market_value"], "Market value", ORANGE)
    return fig


def value_figure(rows: pd.DataFrame) -> go.Figure:
    """Book and market value over time."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Value", xaxis=_YEAR)
    line(fig, rows["date"], rows["book_value"], "Book value", BLUE)
    line(fig, rows["date"], rows["market_value"], "Market value", ORANGE)
    return fig


def unrealized_figure(rows: pd.DataFrame) -> go.Figure:
    """Market less book value: a gain above the line and a loss below it."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Market less book value", xaxis=_YEAR, showlegend=False)
    bars(fig, rows["date"], rows["unrealized"], "Market less book value", BLUE)
    return fig


def split_figure(frame: pd.DataFrame, figure_name: str, levels: List[str]) -> go.Figure:
    """One figure for each of a feature's `levels`, stacked."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure(bd.ASSET_FIGURES[figure_name], xaxis=_YEAR, barmode="relative")
    stack(fig, frame, levels)
    return fig


def cash_figure(rows: pd.DataFrame) -> go.Figure:
    """What comes in each year above the line, and what is bought or paid out below it."""
    if rows.empty:
        return empty_figure(_NOTHING)
    rows = rows[rows["month"] > 0]
    fig = figure("Cash in (out)", xaxis=_YEAR, barmode="relative")
    for i, (column, (label, sign)) in enumerate(bd.ASSET_CASH.items()):
        if rows[column].abs().sum() > 0:
            bars(fig, rows["date"], sign * rows[column], label, series_color(i))
    return fig


def income_figure(rows: pd.DataFrame) -> go.Figure:
    """Investment income of each year."""
    if rows.empty:
        return empty_figure(_NOTHING)
    rows = rows[rows["month"] > 0]
    fig = figure("Investment income", xaxis=_YEAR, showlegend=False)
    bars(fig, rows["date"], rows["investment_income"], "Investment income", BLUE)
    return fig


def reserve_figure(rows: pd.DataFrame) -> go.Figure:
    """The assets beside the reserve they are behind."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Value", xaxis=_YEAR)
    line(fig, rows["date"], rows["book_value"], "Assets at book value", BLUE)
    line(fig, rows["date"], rows["market_value"], "Assets at market value", ORANGE)
    limit(fig, rows["date"], rows["reserve"], "Statutory reserve")
    return fig


def cover_figure(rows: pd.DataFrame) -> go.Figure:
    """Assets at book value for each dollar of reserve."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Assets for each dollar of reserve", axis=dict(MONEY_AXIS, tickformat="$.2f"), xaxis=_YEAR)
    line(fig, rows["date"], rows["cover"], "Assets at book value for each dollar of reserve", BLUE)
    limit(fig, rows["date"], [1.0] * len(rows), "The reserve")
    return fig


def scenario_figure(frame: pd.DataFrame, figure_name: str) -> go.Figure:
    """One figure in every scenario."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure(bd.ASSET_FIGURES[figure_name], xaxis=_YEAR)
    for i, name in enumerate(frame.columns):
        line(fig, frame.index, frame[name], f"Rates {name}", series_color(i))
    return fig


def headline_cards(figures: Mapping[str, float]) -> List[html.Div]:
    if not figures:
        return []
    return kpi_card_row([
        ("Book value", fmt_money(figures["book_value"])), ("Market value", fmt_money(figures["market_value"])),
        ("Market less book value", fmt_money(figures["unrealized"])), ("Income over the year", fmt_money(figures["investment_income"])),
        ("Yield over the year", fmt_pct(figures["yield"], 2)), ("Losses on defaults", fmt_money(figures["default_loss"]))])


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def filter_controls(company: str, block: str) -> List[html.Div]:
    """A list of levels to keep, for each feature of the block's assets."""
    return [control(name.replace("_", " "), dcc.Dropdown(id={"type": FILTER, "feature": name}, multi=True, options=options(levels),
                                                         placeholder="All"), "190px")
            for name, levels in bd.features(company, "assets", block).items()]


def build_layout(there: Dict[str, str]) -> html.Div:
    if not there:
        return missing_data_panel(TITLE, DESCRIPTION, _missing_status())
    company = next(iter(there))
    about, dates = cd.about(company), cd.dates(company)
    split_by = options(ASSET_FEATURES)
    figures = options(bd.ASSET_FIGURES)
    return html.Div(className="wrap", children=[
        page_header(TITLE, DESCRIPTION),
        card(html.Div(className="ctl-row", children=[
            control("Company", dcc.Dropdown(id=f"{KEY}-name", options=options(there), value=company, clearable=False), "220px"),
            control("Block", dcc.Dropdown(id=f"{KEY}-block", options=options(cd.blocks(company)), value=COMPANY, clearable=False), "170px"),
            control("Economic scenario", dcc.Dropdown(id=f"{KEY}-scenario", options=options(about["scenarios"]), value=about["scenarios"][0],
                                                      clearable=False), "150px"),
            control("December 31", dcc.Dropdown(id=f"{KEY}-date", options=options(dates), value=dates[0], clearable=False), "110px"),
        ]),
             html.Details(children=[html.Summary("Filters", className="filters-summary"),
                                    html.Div(filter_controls(company, COMPANY), id=f"{KEY}-filters", className="ctl-row")]),
            html.P(id=f"{KEY}-note", className="note")),
        html.Div(id=f"{KEY}-headline", className="kpi-row"),
        dcc.Tabs(id=f"{KEY}-tabs", value="t-held", children=[
            dcc.Tab(label="What is held", value="t-held", children=[card(
                html.Div(control("Split by", dcc.Dropdown(id=f"{KEY}-feature", options=split_by, value="asset_class", clearable=False), "240px"),
                         className="ctl-row"), graph(f"{KEY}-fig-holdings"),
                table(f"{KEY}-holdings-table"))]),
            dcc.Tab(label="Over time", value="t-time", children=[
                card(note("Book value is amortized cost at the yield each holding was bought at. Market value discounts the same cash flows on the "
                          "scenario's curve and the spread for the rating."), graph(f"{KEY}-fig-value"), graph(f"{KEY}-fig-unrealized")),
                card(html.H5("The make-up"), html.Div(className="ctl-row", children=[
                    control("Split by", dcc.Dropdown(id=f"{KEY}-by", options=split_by, value="holding", clearable=False), "220px"),
                    control("Figure", dcc.Dropdown(id=f"{KEY}-figure", options=figures, value="book_value", clearable=False), "240px")]),
                     graph(f"{KEY}-fig-make-up"))]),
            dcc.Tab(label="Cash flows", value="t-cash",
                    children=[card(graph(f"{KEY}-fig-cash")), card(html.H5("Investment income"), graph(f"{KEY}-fig-income"))]),
            dcc.Tab(label="Credit", value="t-credit",
                    children=[card(note("What defaults cost each year after recoveries, by rating."), graph(f"{KEY}-fig-credit"))]),
            dcc.Tab(label="Against the reserve", value="t-reserve", children=[
                card(note("All of the block's assets, whatever the filters say. The reserve is net of deferred premiums."),
                     graph(f"{KEY}-fig-reserve"), graph(f"{KEY}-fig-cover"))]),
            dcc.Tab(label="Scenarios", value="t-scenarios", children=[card(
                html.Div(control("Figure", dcc.Dropdown(id=f"{KEY}-compared", options=figures, value="market_value", clearable=False), "240px"),
                         className="ctl-row"), graph(f"{KEY}-fig-scenarios"))]),
        ]),
    ])


def _missing_status() -> DataStatus:
    return DataStatus(False, f"No company has been run: there is no folder in {cd.COMPANIES}.", BUILD_STEPS)


def data_status() -> DataStatus:
    there = cd.companies("assets")
    if not there:
        return _missing_status()
    about = cd.about(next(iter(there)))
    return DataStatus(True, f"{', '.join(there.values())}. The latest has {len(about['blocks'])} blocks in {len(about['scenarios'])} scenarios.",
                      BUILD_STEPS)


def layout() -> html.Div:
    return build_layout(cd.companies("assets"))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

_CHOSEN = tuple(Input(f"{KEY}-{name}", "value") for name in ("name", "block", "scenario"))
_FILTERS = (Input({"type": FILTER, "feature": ALL}, "value"), State({"type": FILTER, "feature": ALL}, "id"))


def _there(company: str, block: str, scenario: Any = None) -> bool:
    """Whether a choice is one of this company's: not so for a moment after another company is chosen."""
    return block in cd.blocks(company) and (scenario is None or scenario in cd.about(company)["scenarios"])


def _filters(company: str, block: str, values: List[Optional[List[str]]], ids: List[Dict[str, str]]) -> Dict[str, List[str]]:
    """The levels kept, for the features this block's assets have."""
    has = bd.features(company, "assets", block)
    return {i["feature"]: chosen for chosen, i in zip(values, ids) if chosen and i["feature"] in has}


@callback(*(Output(f"{KEY}-{name}", part) for name in ("block", "scenario", "date") for part in ("options", "value")),
          Output(f"{KEY}-note", "children"),
          Input(f"{KEY}-name", "value"))
def _update_choices(company):
    """Another company: its own blocks, scenarios and dates."""
    about, dates = cd.about(company), cd.dates(company)
    text = "These are the assets of the run without dividends." if about["dividends"] else ""
    return options(cd.blocks(company)), COMPANY, options(about["scenarios"]), about["scenarios"][0], options(dates), dates[0], text


@callback(Output(f"{KEY}-filters", "children"), Input(f"{KEY}-name", "value"), Input(f"{KEY}-block", "value"))
def _update_filters(company, block):
    return filter_controls(company, block) if _there(company, block) else no_update


@callback(Output(f"{KEY}-headline", "children"), Output(f"{KEY}-fig-holdings", "figure"), Output(f"{KEY}-holdings-table", "data"),
          Output(f"{KEY}-holdings-table", "columns"),
          *_CHOSEN, Input(f"{KEY}-date", "value"), Input(f"{KEY}-feature", "value"), *_FILTERS)
def _update_holdings(company, block, scenario, date, feature, values, ids):
    if not _there(company, block, scenario):
        return (no_update,) * 4
    rows = bd.assets(company, block, scenario, _filters(company, block, values, ids))
    held = bd.holdings(rows, feature, date)
    names = {"book_value": "Book value", "market_value": "Market value", "unrealized": "Market less book", "par_outstanding": "Par",
             "share": "Share of book value"}
    return (headline_cards(bd.asset_headline(rows, date)), holdings_figure(held, feature), held.to_dict("records"),
            columns(held, names, shares=("share",)))


@callback(*(Output(f"{KEY}-fig-{name}", "figure") for name in ("value", "unrealized", "cash", "income", "credit")), *_CHOSEN, *_FILTERS)
def _update_time(company, block, scenario, values, ids):
    if not _there(company, block, scenario):
        return (no_update,) * 5
    rows = bd.assets(company, block, scenario, _filters(company, block, values, ids))
    x, lost = bd.by_date(rows), bd.split(rows, "rating", "default_loss")
    lost = lost.loc[:, (lost != 0).any()]                                            # cash and agencies lose nothing
    ratings = bd.in_order(bd.assets(company, block, None)["rating"].unique())
    return value_figure(x), unrealized_figure(x), cash_figure(x), income_figure(x), split_figure(lost, "default_loss", ratings)


@callback(Output(f"{KEY}-fig-make-up", "figure"), *_CHOSEN, Input(f"{KEY}-by", "value"), Input(f"{KEY}-figure", "value"), *_FILTERS)
def _update_make_up(company, block, scenario, feature, chosen, values, ids):
    if not _there(company, block, scenario):
        return no_update
    rows = bd.assets(company, block, scenario, _filters(company, block, values, ids))
    levels = bd.in_order(bd.assets(company, block, None)[feature].unique())
    return split_figure(bd.split(rows, feature, chosen), chosen, levels)


@callback(Output(f"{KEY}-fig-reserve", "figure"), Output(f"{KEY}-fig-cover", "figure"), *_CHOSEN)
def _update_reserve(company, block, scenario):
    if not _there(company, block, scenario):
        return no_update, no_update
    rows = bd.against_reserve(company, block, scenario)
    return reserve_figure(rows), cover_figure(rows)


@callback(Output(f"{KEY}-fig-scenarios", "figure"), Input(f"{KEY}-name", "value"), Input(f"{KEY}-block", "value"), Input(f"{KEY}-compared", "value"),
          *_FILTERS)
def _update_scenarios(company, block, chosen, values, ids):
    if not _there(company, block):
        return no_update
    return scenario_figure(bd.by_scenario(company, block, chosen, _filters(company, block, values, ids), table="assets"), chosen)
