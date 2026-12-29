"""
What these tests prove: the guides can be followed. Every link between them leads to a file and a heading that are there, every module, file
and test they name exists, and every example in them is Python that imports what is there. The data dictionary has every column that goes in
and every column that comes out, and the code map every file.

After adding a file, put it in the code map with:  python tests/test_docs.py
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

from amw.assets import AssetSchema
from amw.core import PRODUCT_REGISTRY, VALUE_COLUMNS
from amw.runner.statements import LINES

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), ROOT / "workbooks" / "README.md",
                 *(path for path in (ROOT / "inputs").rglob("README.md") if "private" not in path.parts)])
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)


def _name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _prose(path: Path) -> str:
    """A guide without its code blocks."""
    return FENCE.sub("", path.read_text(encoding="utf-8"))


def _anchors(path: Path) -> set:
    """The names GitHub gives a guide's headings: lower case, no punctuation, a hyphen for each space."""
    found, seen = set(), {}
    for heading in re.findall(r"^#{1,6} (.+?)\s*$", _prose(path), re.M):
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-")
        seen[slug] = seen.get(slug, -1) + 1
        found.add(slug if seen[slug] == 0 else f"{slug}-{seen[slug]}")
    return found


def _exists(name: str) -> bool:
    """Whether `amw.runner.market_rates`, a module or something in one, is there."""
    module, attributes = name, []
    while module:
        try:
            found = importlib.import_module(module)
            break
        except ModuleNotFoundError:
            module, _, last = module.rpartition(".")
            attributes.insert(0, last)
    else:
        return False
    for attribute in attributes:
        if not hasattr(found, attribute):
            return False
        found = getattr(found, attribute)
    return True


@pytest.mark.parametrize("guide", GUIDES, ids=_name)
def test_every_link_leads_somewhere(guide):
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", _prose(guide)):
        if re.match(r"[a-z]+:", target):                                # a web address
            continue
        file, _, anchor = target.partition("#")
        path = (guide.parent / file).resolve() if file else guide
        if not path.exists():
            broken.append(f"{target}: no such file")
        elif anchor and path.suffix == ".md" and anchor not in _anchors(path):
            broken.append(f"{target}: no such heading")
    assert not broken, "\n".join(broken)


@pytest.mark.parametrize("guide", GUIDES, ids=_name)
def test_what_a_guide_names_exists(guide):
    text = _prose(guide)
    missing = [name for name in sorted(set(re.findall(r"`(amw(?:\.\w+)+)`", text))) if not _exists(name)]
    missing += [name for name in sorted(set(re.findall(r"`((?:src|docs|tests|examples|inputs|dashboard)/[\w\-./]+)`", text)))
                if not (ROOT / name).exists() and not (guide.parent / name).exists() and "private" not in name]
    tests = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "tests").glob("test_*.py"))
    missing += [name for name in sorted(set(re.findall(r"`(test_\w+)`", text)))
                if f"def {name}(" not in tests and not (ROOT / "tests" / f"{name}.py").exists()]
    assert not missing, f"{_name(guide)} names what does not exist: {missing}"


@pytest.mark.parametrize("guide", GUIDES, ids=_name)
def test_the_examples_in_a_guide_can_be_run(guide):
    """Each is Python, and imports modules and names that are there. A command runs a file that is there."""
    text = guide.read_text(encoding="utf-8")
    missing = []
    for language, code in FENCE.findall(text):
        if language == "python":
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.ImportFrom) and node.module.split(".")[0] == "amw":
                    missing += [f"{node.module}.{alias.name}" for alias in node.names if not _exists(f"{node.module}.{alias.name}")]
                elif isinstance(node, ast.Import):
                    missing += [alias.name for alias in node.names if alias.name.split(".")[0] == "amw" and not _exists(alias.name)]
        for script in re.findall(r"^\s*python ([\w\-./]+\.py)", code, re.M):
            missing += [] if (ROOT / script).exists() else [script]
        for module in re.findall(r"python -m (amw[\w.]*)", code):
            missing += [] if _exists(module) else [module]
    assert not missing, f"{_name(guide)}: {missing}"


def test_nothing_is_left_to_fill_in():
    assert [_name(guide) for guide in GUIDES if re.search(r"@@|\bTODO\b|\bTBD\b", guide.read_text(encoding="utf-8"))] == []


def _dictionary() -> set:
    """Every name in backticks in the data dictionary."""
    return set(re.findall(r"`([\w.]+)`", (ROOT / "docs" / "data-dictionary.md").read_text(encoding="utf-8")))


def test_every_column_that_goes_in_is_in_the_dictionary():
    columns = set(AssetSchema.ALL_COLUMNS)
    for product in PRODUCT_REGISTRY:
        columns |= set(PRODUCT_REGISTRY.get(product).policy_columns)
    assert sorted(columns - _dictionary()) == []


def test_every_column_that_comes_out_is_in_the_dictionary(small_company_run, small_company_paying):
    """Of a company's run in both regimes, with dividends in one, and of each block's assets and best estimate."""
    tables = {"projection": VALUE_COLUMNS}
    for result in (small_company_run, small_company_paying):
        for regime, view in result.regimes.items():
            for name, run in view.alm.items():
                tables[f"{regime} run"] = [*run.frame, *run.liability, *run.tax_returns]
                tables["assets"] = [*next(iter(run.assets.values())).frame]
            for name, capital in view.capital.items():
                for part in ("frame", "exposures", "by_year", "by_issuer", "by_counterparty"):
                    tables[f"{regime} capital {part}"] = [*getattr(capital, part, ())]
            for name, paid in view.dividends.items():
                tables["dividends"] = [*paid.frame, *paid.values]
    best = next(iter(small_company_run.best_estimates.values()))
    tables["best estimate"] = [*best.by_scenario, *best.portfolio.classification, *best.portfolio.checks, *best.menu]
    tables["statements"] = [line.column for statements in LINES.values() for lines in statements.values() for line in lines]
    known = _dictionary()
    assert {table: sorted(set(columns) - known) for table, columns in tables.items() if set(columns) - known} == {}


def test_every_statement_line_is_in_the_dictionary():
    text = (ROOT / "docs" / "data-dictionary.md").read_text(encoding="utf-8")
    labels = {line.label for statements in LINES.values() for lines in statements.values() for line in lines}
    assert sorted(label for label in labels if label not in text) == []


CODE_MAP = ROOT / "docs" / "code-map.md"
#: The folders of the code map in order: the layers from the lowest up, then what is outside the package.
FOLDERS = [*(f"src/amw/{layer}" for layer in ("core", "assumptions", "projection", "assets", "reporting", "runner", "audit")), "dashboard"]
BETWEEN = re.compile(r"(<!-- files: begin -->\n).*?(<!-- files: end -->)", re.S)


def _purpose(path: Path) -> str:
    """The bold line of a file's header, without its last full stop."""
    header = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")), clean=False) or ""
    return " ".join(re.search(r"\*\*(.+?)\*\*", header, re.S).group(1).split()).removesuffix(".")


def _tables_of_files() -> str:
    """A table for each folder of code: a line for each file, with its purpose, under the purpose of the folder itself."""
    parts = []
    files_by_folder = [(folder, sorted(path for path in folder.glob("*.py") if path.name != "__init__.py"))
                       for top in FOLDERS for folder in (ROOT / top, *sorted(path for path in (ROOT / top).rglob("*") if path.is_dir()))]
    for folder, files in files_by_folder:
        if not files:
            continue
        itself = folder / "__init__.py"
        parts += [f"### `{_name(folder)}/`", "", *([_purpose(itself) + ".", ""] if itself.exists() else []), "| File | |", "|---|---|",
                  *(f"| [`{path.name}`](../{_name(path)}) | {_purpose(path)} |" for path in files), ""]
    return "\n".join(parts)


def test_the_code_map_has_every_file():
    in_the_package = {f"src/amw/{path.name}" for path in (ROOT / "src" / "amw").iterdir() if (path / "__init__.py").exists()}
    assert in_the_package <= set(FOLDERS)
    text = CODE_MAP.read_text(encoding="utf-8")
    assert BETWEEN.search(text).group(0) == f"<!-- files: begin -->\n{_tables_of_files()}<!-- files: end -->", (
        "run `python tests/test_docs.py` to write the tables of files again")


if __name__ == "__main__":
    CODE_MAP.write_text(BETWEEN.sub(lambda found: found.group(1) + _tables_of_files() + found.group(2), CODE_MAP.read_text(encoding="utf-8")),
                        encoding="utf-8", newline="\n")
    print("The code map has every file.")
