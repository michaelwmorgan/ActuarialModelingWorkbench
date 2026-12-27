"""
What these tests prove: every code file opens with the same header, so a reader finds in the same place what the file is for, what it
takes, works out and gives, what comes before and after it, and where the method is written down. The modules, files and guides that a
header names exist. Every test file opens with what its tests prove. No line of code is too long to read without scrolling.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(path for folder in ("src", "dashboard") for path in (ROOT / folder).rglob("*.py"))
EVERY_FILE = FILES + sorted(path for folder in ("examples", "tests") for path in (ROOT / folder).rglob("*.py"))
LONGEST = 150
LABELS = ("Inputs :", "Calc   :", "Outputs:", "Upstream  :", "Downstream:", "Back-trace:")
#: Files that a run or a script writes, so they need not be there.
WRITTEN_BY_A_RUN = ("output/",)


def _header(path: Path) -> str:
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")), clean=False) or ""


def _module_name(path: Path) -> str:
    """How the title gives the file's name: `amw.core.basis`, `dashboard.theme`."""
    parts = path.relative_to(ROOT / "src" if ROOT / "src" in path.parents else ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_file_opens_with_the_same_header(path):
    lines = _header(path).strip("\n").split("\n")
    title, rule = lines[:2]
    assert title.split(":")[0] == _module_name(path), "the first line is the file's name"
    assert rule == "=" * len(title), "underlined to its length"
    assert lines[2].startswith("**"), "then what the file is for, in bold"
    starts = [next((i for i, line in enumerate(lines) if line.startswith(label)), None) for label in LABELS]
    assert None not in starts, f"it has no {[label for label, at in zip(LABELS, starts) if at is None]}"
    assert starts == sorted(starts), "the labels are in this order: " + ", ".join(LABELS)


def test_no_line_is_too_long():
    long = [f"{path.relative_to(ROOT)}:{i} ({len(line)})" for path in EVERY_FILE
            for i, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1) if len(line) > LONGEST]
    assert not long, f"break these at {LONGEST} characters: " + ", ".join(long)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_what_a_header_names_exists(path):
    text = _header(path)
    for name in set(re.findall(r"`(amw(?:\.\w+)+)", text)):
        module, attributes = name, []
        while True:                                                     # `amw.runner.market_rates` is a function of a module
            try:
                found = importlib.import_module(module)
                break
            except ModuleNotFoundError:
                module, _, last = module.rpartition(".")
                attributes.insert(0, last)
                assert module, f"{name} does not exist"
        for attribute in attributes:
            assert hasattr(found, attribute), f"{name} does not exist"
            found = getattr(found, attribute)
    for name in set(re.findall(r"`((?:docs|tests|examples|inputs|dashboard|output)/[\w\-./]+)`", text)):
        if not name.startswith(WRITTEN_BY_A_RUN):
            assert (ROOT / name).exists(), f"{name} does not exist"


def test_every_test_file_says_what_it_proves():
    openings = {path.name: _header(path).strip() for path in sorted((ROOT / "tests").glob("test_*.py"))}
    assert [name for name, text in openings.items() if not text.startswith("What these tests prove")] == []
