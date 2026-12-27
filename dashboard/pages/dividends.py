"""
dashboard.pages.dividends
=========================
**The Dividends page: what a block can pay its owner and still hold its capital, and what that is worth.**

Inputs : a company's folder of results from a run with dividends, through `company_data`; the company, regime, block, economic scenario and
         discount rate chosen on the page.
Calc   : none: each chart is drawn from a small table by a function of its own, which `tests/test_company_dashboard.py` calls.
Outputs: the value at the discount rate chosen, and tabs with
           - Dividends: what is paid each December 31 against the limit without approval, and where it comes from;
           - Capital: capital before and after the dividend against the target, and what the requirement is charged on;
           - Value: the value of the business at every discount rate, and every block and scenario side by side;
           - Year by year: the figures behind the charts.

Upstream  : `company_data`; `python -m amw.runner <company> --dividends`.
Downstream: the reader's browser.
Back-trace: `docs/guide.md`; `docs/methods.md` (distributable earnings); `docs/formula-map.md` Steps D1-D7.
"""

from __future__ import annotations

from typing import List

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update

import company_data as cd
from amw.runner import COMPANY
from theme import (
    AQUA, BLUE, GREY, INK, ORANGE, YELLOW, bars, card, columns, control, empty_figure, figure, fmt_money, fmt_pct, graph, kpi_card_row, limit, line,
    note,
    options, series_color, table,
)

from .base import DataStatus, missing_data_panel, page_header

KEY = "dividends"
PATH = "/dividends"
NAV_LABEL = "Dividends"
TITLE = "Distributable earnings"
DESCRIPTION = ("What the company and each block can pay their owner every December 31 and still hold the capital they need, and what those payments "
               "are worth, on US or Bermuda capital.")
BUILD_STEPS = ("# US: a minute or two", "python -m amw.runner sample --regimes us --dividends",
               "# both regimes: about a quarter of an hour", "python -m amw.runner sample --dividends")

_NOTHING = "Nothing for this selection"
_YEAR = dict(title="December 31", type="category", showgrid=False)
_YEAR_COLUMNS = {
    "date": "December 31", "capital_before": "Capital before the dividend", "distributable_earnings": "Dividend (negative: put in)",
    "capital": "Capital after it",
    "required_capital": "Capital at the target", "capital_ratio": "Capital ratio", "profit_on_business": "Profit on the business",
    "income_on_surplus": "Income on the capital held", "released": "Capital released", "ordinary_dividend_limit": "Dividend without approval",
    "surplus_held": "Statutory surplus held", "total_reserve": "Statutory reserve"}
_VALUE_COLUMNS = {
    "block": "Block", "scenario": "Rates", "opening_surplus": "Opening surplus", "day_one": "Paid (put in) on the first day",
    "day_one_deferred_tax": "Change that day in the deferred tax that counts", "surplus_held": "Surplus held then",
    "pv_profit_on_business": "Profit on the business",
    "cost_of_capital": "Cost of capital", "value_of_business": "Value of the business", "appraisal_value": "Appraisal value",
    "return_on_capital": "Return on the capital held"}
_CAPITAL_NOTE = {
    "us": ("Capital is statutory surplus, and the target is a multiple of the authorized control level under US life risk-based capital. The "
           "dividend is what is above the target, so capital after it is the target."),
    "bermuda": ("Capital is measured on the economic balance sheet, and the target is a share of the enhanced capital requirement. Where capital "
                "stays above the target after the dividend, statutory surplus is what ran out: a dividend never takes assets below the statutory "
                "reserve."),
}


# ---------------------------------------------------------------------------
# Charts: each from its own small table
# ---------------------------------------------------------------------------

def dividend_figure(rows: pd.DataFrame) -> go.Figure:
    """What is paid at each year-end, against what needs no approval."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Paid to the owner (put in when negative)", xaxis=_YEAR)
    bars(fig, rows["date"], rows["distributable_earnings"], "Dividend", BLUE)
    limit(fig, rows["date"], rows["ordinary_dividend_limit"], "Without approval, up to")
    return fig


def parts_figure(rows: pd.DataFrame) -> go.Figure:
    """The parts of each year's dividend after the valuation date, stacked."""
    rows = rows.iloc[1:]
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Each year", xaxis=_YEAR, barmode="relative")
    for (column, label), color in zip(cd.DIVIDEND_PARTS.items(), (BLUE, ORANGE, AQUA)):
        bars(fig, rows["date"], rows[column], label, color)
    return fig


def capital_figure(rows: pd.DataFrame) -> go.Figure:
    """Capital before and after the dividend, against the target."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Capital", xaxis=_YEAR)
    line(fig, rows["date"], rows["capital_before"], "Before the dividend", ORANGE)
    line(fig, rows["date"], rows["capital"], "After the dividend", BLUE)
    limit(fig, rows["date"], rows["required_capital"], "Target")
    return fig


def charge_figure(rows: pd.DataFrame) -> go.Figure:
    """What the requirement is charged on, before the risks offset each other."""
    if rows.empty:
        return empty_figure(_NOTHING)
    fig = figure("Charge before risks offset", xaxis=_YEAR, barmode="stack")
    for (column, label), color in zip(cd.CHARGES.items(), (BLUE, ORANGE, AQUA, YELLOW)):
        bars(fig, rows["date"], rows[column], label, color)
    return fig


def value_figure(frame: pd.DataFrame, rate: float) -> go.Figure:
    """The value of the business against the discount rate, a line for each scenario."""
    if frame.empty:
        return empty_figure(_NOTHING)
    fig = figure("Value of the business", xaxis=dict(title="Discount rate", tickformat=".0%", showgrid=False))
    for i, name in enumerate(frame.columns):
        line(fig, frame.index, frame[name], f"Rates {name}", series_color(i))
    fig.add_vline(x=rate, line=dict(color=GREY, width=1.5, dash="6px,4px"), annotation=dict(text="chosen", font=dict(color=INK)))
    return fig


def value_cards(value: dict) -> List[html.Div]:
    """What a block is worth at the discount rate chosen."""
    if not value:
        return []
    return kpi_card_row([
        ("Paid on the first day" if value["day_one"] >= 0 else "Put in on the first day", fmt_money(abs(value["day_one"]))),
        (f"Profit on the business at {value['discount_rate']:.1%}", fmt_money(value["pv_profit_on_business"])),
        ("Less: cost of holding capital", fmt_money(value["cost_of_capital"])), ("Value of the business", fmt_money(value["value_of_business"])),
        ("Appraisal value", fmt_money(value["appraisal_value"])), ("Return on the capital held", fmt_pct(value["return_on_capital"]))])


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def _regimes(company: str) -> List[str]:
    """The regimes that dividends were worked out in."""
    return [regime for regime in cd.REGIMES if cd.dividend_scenarios(company, regime)]


def build_layout(there: dict) -> html.Div:
    if not there:
        return missing_data_panel(TITLE, DESCRIPTION, _missing_status())
    company = next(iter(there))
    regimes = _regimes(company)
    scenarios = cd.dividend_scenarios(company, regimes[0])
    return html.Div(className="wrap", children=[
        page_header(TITLE, DESCRIPTION),
        html.Div(className="card", children=[html.Div(className="ctl-row", children=[
            control("Company", dcc.Dropdown(id=f"{KEY}-name", options=options(there), value=company, clearable=False), "220px"),
            control("Capital", dcc.Dropdown(id=f"{KEY}-regime", options=options({r: cd.REGIMES[r] for r in regimes}), value=regimes[0],
                                            clearable=False), "290px"),
            control("Block", dcc.Dropdown(id=f"{KEY}-block", options=options(cd.blocks(company)), value=COMPANY, clearable=False), "170px"),
            control("Economic scenario", dcc.Dropdown(id=f"{KEY}-scenario", options=options(scenarios), value=scenarios[0], clearable=False),
                    "150px"),
            control("Discount rate", dcc.Slider(id=f"{KEY}-rate", min=4, max=16, step=0.5, value=10, marks={r: f"{r}%" for r in range(4, 17, 2)}),
                    "300px"),
        ])]),
        html.Div(id=f"{KEY}-value-cards", className="kpi-row"),
        dcc.Tabs(id=f"{KEY}-tabs", value="t-dividends", children=[
            dcc.Tab(label="Dividends", value="t-dividends", children=[
                card(html.H5("What is paid"),
                     note("Each December 31 what is held above the target is paid out, or the owner puts in what is missing; the first bar is the "
                          "valuation date's. In Bermuda no more is paid than there is statutory surplus. A dividend above the dashed line needs the "
                          "regulator's approval, or in Bermuda an affidavit from the directors; nothing is held back for it."),
                     graph(f"{KEY}-fig-dividends")),
                card(html.H5("Where it comes from"),
                     note("The business makes a profit after tax, the capital held earns income after tax, and capital is released as the block runs "
                          "off. Together they are the year's dividend."), graph(f"{KEY}-fig-parts"))]),
            dcc.Tab(label="Capital", value="t-capital", children=[
                card(html.P(id=f"{KEY}-capital-note", className="note"), graph(f"{KEY}-fig-capital")),
                card(html.H5("What the requirement is charged on"), graph(f"{KEY}-fig-charges"))]),
            dcc.Tab(label="Value", value="t-value", children=[card(
                note("The value of the business is its profit less the cost of the capital it holds, which earns less than the discount rate. With "
                     "the opening surplus, and what the first day's payment does to the deferred tax that counts, it is the appraisal value. New "
                     "business and what the block cost to acquire are left out."), graph(f"{KEY}-fig-value"), table(f"{KEY}-value-table"))]),
            dcc.Tab(label="Year by year", value="t-years",
                    children=[card(table(f"{KEY}-year-table", export_format="xlsx", export_headers="display"))]),
        ]),
    ])


def _missing_status() -> DataStatus:
    return DataStatus(False, f"No company has been run with dividends in {cd.COMPANIES}.", BUILD_STEPS)


def data_status() -> DataStatus:
    there = cd.companies("dividends")
    if not there:
        return _missing_status()
    company = next(iter(there))
    regimes = " and ".join({"us": "US", "bermuda": "Bermuda"}[r] for r in _regimes(company))
    return DataStatus(True, f"{', '.join(there.values())}. The latest has {regimes} dividends in {len(cd.about(company)['scenarios'])} scenarios.",
                      BUILD_STEPS)


def layout() -> html.Div:
    return build_layout(cd.companies("dividends"))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

@callback(Output(f"{KEY}-regime", "options"), Output(f"{KEY}-regime", "value"), Output(f"{KEY}-block", "options"), Output(f"{KEY}-block", "value"),
          Input(f"{KEY}-name", "value"), prevent_initial_call=True)
def _update_choices(company):
    """Another company: its own regimes and blocks."""
    regimes = _regimes(company)
    return options({r: cd.REGIMES[r] for r in regimes}), regimes[0], options(cd.blocks(company)), COMPANY


@callback(Output(f"{KEY}-scenario", "options"), Output(f"{KEY}-scenario", "value"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"), State(f"{KEY}-scenario", "value"))
def _update_scenarios(company, regime, chosen):
    """The scenarios of the company's dividends in a regime."""
    there = cd.dividend_scenarios(company, regime)
    return (options(there), chosen if chosen in there else there[0]) if there else (no_update, no_update)


@callback(Output(f"{KEY}-fig-dividends", "figure"), Output(f"{KEY}-fig-parts", "figure"), Output(f"{KEY}-fig-capital", "figure"),
          Output(f"{KEY}-fig-charges", "figure"), Output(f"{KEY}-year-table", "data"), Output(f"{KEY}-year-table", "columns"),
          Output(f"{KEY}-capital-note", "children"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"), Input(f"{KEY}-block", "value"), Input(f"{KEY}-scenario", "value"))
def _update_years(company, regime, block, scenario):
    rows = cd.year_ends(company, regime, block, scenario)
    shown = rows[list(_YEAR_COLUMNS)]
    return (dividend_figure(rows), parts_figure(rows), capital_figure(rows), charge_figure(rows), shown.to_dict("records"),
            columns(shown, _YEAR_COLUMNS, shares=("capital_ratio",)), _CAPITAL_NOTE[regime])


@callback(Output(f"{KEY}-value-cards", "children"), Output(f"{KEY}-fig-value", "figure"), Output(f"{KEY}-value-table", "data"),
          Output(f"{KEY}-value-table", "columns"),
          Input(f"{KEY}-name", "value"), Input(f"{KEY}-regime", "value"), Input(f"{KEY}-block", "value"), Input(f"{KEY}-scenario", "value"),
          Input(f"{KEY}-rate", "value"))
def _update_value(company, regime, block, scenario, percent):
    rate = percent / 100.0
    every = cd.value_table(company, regime, rate)
    return (value_cards(cd.value_at(company, regime, block, scenario, rate)), value_figure(cd.value_by_rate(company, regime, block), rate),
            every.to_dict("records"), columns(every, _VALUE_COLUMNS, shares=("return_on_capital",)))
