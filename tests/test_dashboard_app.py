"""
What these tests prove: the dashboard is one app whose pages cannot trip over each other. Every page is registered once with an address and an
id prefix of its own; every component and callback of a page carries that prefix; and a page's callbacks point only at components that its
layout draws. Each address leads to its page, and a page whose data is not there says what to run instead of failing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("dash")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))

import app as dashboard_app  # noqa: E402
import company_data as cd  # noqa: E402
import pages  # noqa: E402
from pages import home, investments  # noqa: E402

PAGES_WITH_DATA = pages.PAGES[1:]

@pytest.fixture()
def data(company_folders, monkeypatch):
    """Every page with something to show."""
    monkeypatch.setattr(cd, "COMPANIES", company_folders)


@pytest.fixture()
def no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "COMPANIES", tmp_path / "companies")


# ---------------------------------------------------------------------------
# Ids: in a layout, and touched by a callback
# ---------------------------------------------------------------------------

def _drawn(layout):
    """The ids in a layout, with the type of those that are made for each feature."""
    ids = [getattr(c, "id", None) for c in [layout, *layout._traverse()]]
    return {i for i in ids if isinstance(i, str)} | {i["type"] for i in ids if isinstance(i, dict)}


def _touched(callback):
    output = callback["output"]
    parts = output[2:-2].split("...") if output.startswith("..") else [output]
    ids = [part.rsplit(".", 1)[0] for part in parts] + [d["id"] for d in (*callback["inputs"], *callback.get("state", []))]
    named = [json.loads(i) if isinstance(i, str) and i.startswith("{") else i for i in ids]
    return {i["type"] if isinstance(i, dict) else i for i in named}


def _callbacks():
    from dash._callback import GLOBAL_CALLBACK_LIST

    return list({c["output"]: c for c in [*GLOBAL_CALLBACK_LIST, *dashboard_app.app._callback_list]}.values())


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

def test_every_page_is_registered_once():
    assert len({p.KEY for p in pages.PAGES}) == len({p.PATH for p in pages.PAGES}) == len(pages.PAGES) and pages.PAGES[0].PATH == "/"
    for page in pages.PAGES:
        assert all(hasattr(page, name) for name in ("NAV_LABEL", "TITLE", "DESCRIPTION", "layout", "data_status")), page.__name__
    assert pages.page_for("/investments/") is investments and pages.page_for("") is home and pages.page_for("/nope") is None


def test_every_callback_belongs_to_one_page():
    keys = {p.KEY for p in pages.PAGES}
    for callback in _callbacks():
        prefixes = {name.split("-", 1)[0] for name in _touched(callback)}
        assert prefixes <= {"page", "url", "nav"} or (len(prefixes) == 1 and prefixes <= keys), callback["output"]


@pytest.mark.parametrize("page", PAGES_WITH_DATA, ids=lambda p: p.KEY)
def test_a_pages_callbacks_point_at_what_it_draws(data, page):
    drawn = _drawn(page.layout())
    assert all(name.startswith(f"{page.KEY}-") for name in drawn)
    own = [c for c in _callbacks() if any(name.startswith(f"{page.KEY}-") for name in _touched(c))]
    assert len(own) >= 4
    for callback in own:
        assert _touched(callback) <= drawn, callback["output"]


def test_an_address_leads_to_its_page(data):
    for page in pages.PAGES:
        content, classes = dashboard_app.render_page(page.PATH)
        assert page.TITLE in str(content) and [p for p, c in zip(pages.PAGES, classes) if "active" in c] == [page]
        assert page.data_status().ready
    missing, classes = dashboard_app.render_page("/no-such-page")
    assert "Page not found" in str(missing) and not any("active" in c for c in classes)


def test_a_page_without_data_says_what_to_run(no_data):
    for page in PAGES_WITH_DATA:
        status = page.data_status()
        assert not status.ready and "python " in " ".join(status.build) and status.build[-1] in str(page.layout()), page.KEY
    assert str(home.layout()).count("no data yet") == len(PAGES_WITH_DATA)
