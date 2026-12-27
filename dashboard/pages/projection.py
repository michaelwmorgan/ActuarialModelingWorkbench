"""
dashboard.pages.projection
==========================
**The Projection page: a block's cash flows, reserves, profit and lives to the end of the block, split by any feature of its policies.**

Inputs : a company's folder of results, through `block_data`; the company, block, economic scenario, number of years and filters chosen on
         the page. The filters are the features that the block's own policy file has.
Calc   : none: each chart is drawn from a small table by a function of its own, which `tests/test_block_dashboard.py` calls.
Outputs: lives and reserve today and present values, and tabs with
           - Cash flows: premiums, benefits by kind and expenses each year, and the net;
           - Reserves: the statutory reserve by kind, and for each life in force;
           - Profit: statutory profit before tax, what it is made of, and added up;
           - Lives: by kind, and the share still in force and on claim;
           - By feature: present values and any figure for each level of a feature;
           - Scenarios: any figure in every economic scenario.

Upstream  : `block_data`; `python -m amw.runner <company>`.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`; `docs/methods.md`; `docs/formula-map.md` Step C5.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, dcc, html, no_update

import block_data as bd
import company_data as cd
from theme import (
    AQUA, BLUE, COUNT_AXIS, GREEN, INK, MAGENTA, MONEY_AXIS, ORANGE, RED, SHARE_AXIS, VIOLET, YELLOW, bars, card, columns, control, empty_figure,
    figure,
    fmt_money, fmt_pct, graph, heatmap, kpi_card_row, line, note, options, series_color, stack, table,
)

from .base import DataStatus, missing_data_panel, page_header

KEY = "projection"
PATH = "/projection"
NAV_LABEL = "Projection"
TITLE = "Projection and reserves"
DESCRIPTION = "Each block's premiums, benefits, expenses, reserves and lives to the end of the block, split by any feature of its policies."
BUILD_STEPS = ("# any run of a company writes what this page shows", "python -m amw.runner sample --regimes us")

FILTER = f"{KEY}-filter"
_NOTHING = "Nothing for this selection"
_YEAR = dict(title="December 31", type="category", showgrid=False, nticks=16)
#: A flow has the same colour in every block, and one that a colour-blind reader can tell from its neighbours'. The two with one colour are one bar.
_BENEFIT_COLORS = dict(zip(bd.BENEFITS, (ORANGE, AQUA, RED, RED, YELLOW, MAGENTA, GREEN)))
_LIVES = {"active": ("inforce_active", "In force", BLUE), "claim": ("inforce_claim", "On claim", ORANGE)}
_MEMBERS = {"payment": ("inforce_in_payment", "Paying the member", BLUE), "survivor": ("inforce_survivor", "Paying a survivor", ORANGE),
            "deferred": ("inforce_deferred", "Not yet retired", AQUA)}
_RESERVES = {"active_life_reserve": ("Policy reserves", BLUE), "deficiency_reserve": ("Deficiency reserves", AQUA),
             "disabled_life_reserve": ("Claim reserves and benefits due", ORANGE)}


# ---------------------------------------------------------------------------
# Charts: each from its own small table
# ---------------------------------------------------------------------------

def cash_flow_figure(rows: pd.DataFrame) -> go.Figure:
    """Money in above the line, benefits by kind and expenses below it, and the net."""
    if rows.empty:
        return empty_figure(_NOTHING)
    rows = rows[rows["month"] > 0]
    fig = figure("Each year", xaxis=_YEAR, barmode="relative")
    if rows["premium"].abs().sum() > 0:
        bars(fig, rows["date"], rows["premium"], "Premiums", BLUE)
    paid = [kind for kind in bd.BENEFITS if rows[kind].abs().sum() > 0]
    for color in dict.fromkeys(_BENEFIT_COLORS[kind] for kind in paid):
        kinds = [kind for kind in paid if _BENEFIT_COLORS[kind] == color]
        bars(fig, rows["date"], -rows[kinds].sum(axis=1), " and ".join(bd.BENEFITS[kind] for kind in kinds).capitalize(), color)
    bars(fig, rows["date"], -rows["expenses"], "Expenses", VIOLET)
    line(fig, rows["date"], rows["net_cash_flow"], "Net cash flow", INK)
    return fig


def reserve_figure(rows: pd.DataFrame) -> go.Figure:
    """The statutory reserve by kind; the total is net of deferred premiums."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Statutory reserve", xaxis=_YEAR, barmode="relative")
    for column, (label, color) in _RESERVES.items():
        if rows[column].abs().sum() > 0:
            bars(fig, rows["date"], rows[column], label, color)
    line(fig, rows["date"], rows["reserve"], "Held, net of deferred premiums", INK)
    return fig


def reserve_per_life_figure(rows: pd.DataFrame) -> go.Figure:
    """The reserve for each life in force, while there are enough lives left for it to mean something."""
    rows = rows[rows["lives"] > 0.01 * rows["lives"].max()] if len(rows) else rows
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Reserve for each life in force", xaxis=_YEAR, showlegend=False)
    line(fig, rows["date"], rows["reserve"] / rows["lives"], "Reserve for each life", BLUE)
    return fig


def profit_figure(rows: pd.DataFrame) -> go.Figure:
    """What each year's profit is made of, and the profit."""
    if rows.empty:
        return empty_figure(_NOTHING)
    rows = rows[rows["month"] > 0]
    fig = figure("Each year", xaxis=_YEAR, barmode="relative")
    bars(fig, rows["date"], rows["net_cash_flow"], "Net cash flow", BLUE)
    bars(fig, rows["date"], rows["investment_income"], "Interest on the reserve", AQUA)
    bars(fig, rows["date"], -rows["reserve_increase"], "Reserve released (or added)", ORANGE)
    line(fig, rows["date"], rows["profit"], "Statutory profit before tax", INK)
    return fig


def profit_so_far_figure(rows: pd.DataFrame) -> go.Figure:
    """Profit added up since the valuation date."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Since the valuation date", xaxis=_YEAR, showlegend=False)
    line(fig, rows["date"], rows["profit"].cumsum(), "Profit so far", BLUE)
    return fig


def lives_figure(rows: pd.DataFrame) -> go.Figure:
    """Lives by kind: paying a premium or on claim, or for a pension who is paid."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Lives", axis=COUNT_AXIS, xaxis=_YEAR, barmode="stack")
    kinds = _MEMBERS if rows[["inforce_deferred", "inforce_in_payment", "inforce_survivor"]].to_numpy().sum() > 0 else _LIVES
    for column, label, color in kinds.values():
        if rows[column].sum() > 0:
            bars(fig, rows["date"], rows[column], label, color)
    return fig


def persistency_figure(rows: pd.DataFrame) -> go.Figure:
    """The share of today's lives still in force, and the share of those on claim."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Share", axis=SHARE_AXIS, xaxis=_YEAR)
    line(fig, rows["date"], rows["persistency"], "Still in force, of today's lives", BLUE)
    if rows["inforce_claim"].sum() > 0:
        line(fig, rows["date"], rows["on_claim"], "On claim, of those in force", ORANGE)
    return fig


def _axis(figure_name: str) -> dict:
    return COUNT_AXIS if figure_name == "lives" else MONEY_AXIS


def split_figure(frame: pd.DataFrame, figure_name: str, how: str, levels: List[str]) -> go.Figure:
    """One figure for each of a feature's `levels`: stacked bars that add up to the block, or a heat map."""
    if frame.empty:
        return empty_figure(_NOTHING)
    if how == "heatmap":
        return heatmap(frame.T, "{:,.0f}".format if figure_name == "lives" else fmt_money, xaxis=_YEAR)
    fig = figure(bd.POLICY_FIGURES[figure_name], axis=_axis(figure_name), xaxis=_YEAR, barmode="relative")
    stack(fig, frame, levels)
    return fig


def scenario_figure(frame: pd.DataFrame, figure_name: str) -> go.Figure:
    """One figure in every scenario."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure(bd.POLICY_FIGURES[figure_name], axis=_axis(figure_name), xaxis=_YEAR)
    for i, name in enumerate(frame.columns):
        line(fig, frame.index, frame[name], f"Rates {name}", series_color(i))
    return fig


def headline_cards(figures: Mapping[str, float]) -> List[html.Div]:
    return kpi_card_row([
        ("Lives today", f"{figures['lives']:,.0f}"), ("Statutory reserve today", fmt_money(figures["reserve"])),
        ("Premiums, present value", fmt_money(figures["pv_premium"])), ("Benefits, present value", fmt_money(figures["pv_benefits"])),
        ("Expenses, present value", fmt_money(figures["pv_expenses"])), ("Benefits as a share of premiums", fmt_pct(figures["loss_ratio"], 0))])


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def filter_controls(company: str, block: str) -> List[html.Div]:
    """A list of levels to keep, for each feature of the block."""
    return [control(name.replace("_", " "), dcc.Dropdown(id={"type": FILTER, "feature": name}, multi=True, options=options(levels),
                                                         placeholder="All"), "170px")
            for name, levels in bd.features(company, "policies", block).items()]


def build_layout(there: Dict[str, str]) -> html.Div:
    if not there:
        return missing_data_panel(TITLE, DESCRIPTION, _missing_status())
    company = next(iter(there))
    blocks, scenarios = cd.about(company)["blocks"], cd.about(company)["scenarios"]
    figures = options(bd.POLICY_FIGURES)
    return html.Div(className="wrap", children=[
        page_header(TITLE, DESCRIPTION),
        card(html.Div(className="ctl-row", children=[
            control("Company", dcc.Dropdown(id=f"{KEY}-name", options=options(there), value=company, clearable=False), "220px"),
            control("Block", dcc.Dropdown(id=f"{KEY}-block", options=options(cd.blocks(company)), value=blocks[0], clearable=False), "170px"),
            control("Economic scenario", dcc.Dropdown(id=f"{KEY}-scenario", options=options(scenarios), value=scenarios[0], clearable=False),
                    "150px"),
            control("Years shown", dcc.Dropdown(id=f"{KEY}-years", options=[*options((10, 20, 30, 40)), {"label": "to the end", "value": 0}],
                                                value=30, clearable=False), "120px"),
        ]),
             html.Details(children=[html.Summary("Filters", className="filters-summary"),
                                    html.Div(filter_controls(company, blocks[0]), id=f"{KEY}-filters", className="ctl-row")])),
        html.Div(id=f"{KEY}-headline", className="kpi-row"),
        dcc.Tabs(id=f"{KEY}-tabs", value="t-cash", children=[
            dcc.Tab(label="Cash flows", value="t-cash", children=[card(graph(f"{KEY}-fig-cash"))]),
            dcc.Tab(label="Reserves", value="t-reserves", children=[card(graph(f"{KEY}-fig-reserve")), card(graph(f"{KEY}-fig-per-life"))]),
            dcc.Tab(label="Profit", value="t-profit", children=[
                card(note("Before tax, and with interest on the reserve at the basis's discount rate in place of what the assets earn: a way to see "
                          "which policies make the money. The Company page has the income that the assets earn, and tax."),
                     graph(f"{KEY}-fig-profit")),
                card(html.H5("Added up"), graph(f"{KEY}-fig-profit-so-far"))]),
            dcc.Tab(label="Lives", value="t-lives", children=[card(graph(f"{KEY}-fig-lives")), card(graph(f"{KEY}-fig-persistency"))]),
            dcc.Tab(label="By feature", value="t-feature", children=[card(
                html.Div(className="ctl-row", children=[
                    control("Split by", dcc.Dropdown(id=f"{KEY}-feature", clearable=False), "220px"),
                    control("Figure", dcc.Dropdown(id=f"{KEY}-figure", options=figures, value="benefits", clearable=False), "220px"),
                    control("Chart", dcc.RadioItems(id=f"{KEY}-how", value="bars", inline=True, options=[
                        {"label": " Bars", "value": "bars"}, {"label": " Heat map", "value": "heatmap"}]))]),
                graph(f"{KEY}-fig-split"), html.H5("Today, and present values"), table(f"{KEY}-feature-table"))]),
            dcc.Tab(label="Scenarios", value="t-scenarios", children=[card(
                html.P(id=f"{KEY}-scenario-note", className="note"),
                html.Div(control("Figure", dcc.Dropdown(id=f"{KEY}-compared", options=figures, value="net_cash_flow", clearable=False), "240px"),
                         className="ctl-row"), graph(f"{KEY}-fig-scenarios"))]),
        ]),
    ])


def _missing_status() -> DataStatus:
    return DataStatus(False, f"No company has been run: there is no folder in {cd.COMPANIES}.", BUILD_STEPS)


def data_status() -> DataStatus:
    there = cd.companies("policies")
    if not there:
        return _missing_status()
    about = cd.about(next(iter(there)))
    return DataStatus(True, f"{', '.join(there.values())}. The latest has {', '.join(about['blocks'])}.", BUILD_STEPS)


def layout() -> html.Div:
    return build_layout(cd.companies("policies"))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

_CHOSEN = tuple(Input(f"{KEY}-{name}", "value") for name in ("name", "block", "scenario", "years"))
_FILTERS = (Input({"type": FILTER, "feature": ALL}, "value"), State({"type": FILTER, "feature": ALL}, "id"))


def _there(company: str, block: str, scenario: Any = None) -> bool:
    """Whether a choice is one of this company's: not so for a moment after another company is chosen."""
    return block in cd.blocks(company) and (scenario is None or scenario in cd.about(company)["scenarios"])


def _filters(company: str, block: str, values: List[Optional[List[str]]], ids: List[Dict[str, str]]) -> Dict[str, List[str]]:
    """The levels kept, for the features this block has."""
    has = bd.features(company, "policies", block)
    return {i["feature"]: chosen for chosen, i in zip(values, ids) if chosen and i["feature"] in has}


@callback(Output(f"{KEY}-block", "options"), Output(f"{KEY}-block", "value"), Output(f"{KEY}-scenario", "options"),
          Output(f"{KEY}-scenario", "value"),
          Input(f"{KEY}-name", "value"), prevent_initial_call=True)
def _update_choices(company):
    """Another company: its own blocks and scenarios."""
    about = cd.about(company)
    return options(cd.blocks(company)), about["blocks"][0], options(about["scenarios"]), about["scenarios"][0]


@callback(Output(f"{KEY}-filters", "children"), Output(f"{KEY}-feature", "options"), Output(f"{KEY}-feature", "value"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-block", "value"))
def _update_features(company, block):
    """Another block: its own features to filter and split by."""
    if not _there(company, block):
        return (no_update,) * 3
    names = list(bd.features(company, "policies", block))
    return filter_controls(company, block), options(names), next(iter(names), None)


@callback(Output(f"{KEY}-headline", "children"), *(Output(f"{KEY}-fig-{name}", "figure") for name in (
    "cash", "reserve", "per-life", "profit", "profit-so-far", "lives", "persistency")), *_CHOSEN, *_FILTERS)
def _update_block(company, block, scenario, years, values, ids):
    if not _there(company, block, scenario):
        return (no_update,) * 8
    rows = bd.policies(company, block, scenario, _filters(company, block, values, ids))
    x = bd.lives(rows, years or None)
    return (headline_cards(bd.headline(rows)), cash_flow_figure(x), reserve_figure(x), reserve_per_life_figure(x), profit_figure(x),
            profit_so_far_figure(x),
            lives_figure(x), persistency_figure(x))


@callback(Output(f"{KEY}-fig-split", "figure"), Output(f"{KEY}-feature-table", "data"), Output(f"{KEY}-feature-table", "columns"),
          *_CHOSEN, Input(f"{KEY}-feature", "value"), Input(f"{KEY}-figure", "value"), Input(f"{KEY}-how", "value"), *_FILTERS)
def _update_feature(company, block, scenario, years, feature, chosen, how, values, ids):
    levels = bd.features(company, "policies", block).get(feature) if _there(company, block, scenario) else None
    if levels is None:
        return empty_figure("This block's policies have nothing to split them by"), [], []
    rows = bd.policies(company, block, scenario, _filters(company, block, values, ids))
    each = bd.by_feature(rows, feature).sort_values(feature, key=lambda level: level.map(list(levels).index))       # in the chart's order
    names = {feature: feature.replace("_", " ").capitalize(), "lives": "Lives", "reserve": "Statutory reserve", "pv_premium": "Premiums, PV",
             "pv_benefits": "Benefits, PV", "pv_expenses": "Expenses, PV", "pv_net_cash_flow": "Net cash flow, PV",
             "loss_ratio": "Benefits / premiums"}
    return (split_figure(bd.split(rows, feature, chosen, years or None), chosen, how, levels), each.to_dict("records"),
            columns(each, names, shares=("loss_ratio",), counts=("lives",)))


@callback(Output(f"{KEY}-fig-scenarios", "figure"), Output(f"{KEY}-scenario-note", "children"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-block", "value"), Input(f"{KEY}-years", "value"), Input(f"{KEY}-compared", "value"), *_FILTERS)
def _update_scenarios(company, block, years, chosen, values, ids):
    if not _there(company, block):
        return no_update, no_update
    frame = bd.by_scenario(company, block, chosen, _filters(company, block, values, ids), years or None)
    same = frame.nunique(axis=1).max() == 1
    return scenario_figure(frame, chosen), (
        "This block's cash flows are the same in every economic scenario: they do not move with interest rates." if same
        else "Rate-sensitive policies lapse, renew and withdraw according to the interest rates of each scenario.")
