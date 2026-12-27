"""
What these tests prove: every package of the platform imports, and has each name that it lists for use (`__all__`). That no package uses
one above it is checked by `lint-imports`, with the layers in `pyproject.toml`.
"""

from __future__ import annotations

import importlib

import pytest

PACKAGES = ["core", "assumptions", "projection", "assets", "reporting", "runner", "audit"]


@pytest.mark.parametrize("name", PACKAGES)
def test_a_package_has_what_it_lists(name):
    package = importlib.import_module(f"amw.{name}")
    assert package.__all__, "it lists what it is for"
    assert [entry for entry in package.__all__ if not hasattr(package, entry)] == []
    assert len(set(package.__all__)) == len(package.__all__), "a name is listed once"
