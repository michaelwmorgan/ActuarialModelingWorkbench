"""
What these tests prove: nothing here is dead. Every function, class, method and name defined in the package or the dashboard
is used by something other than itself, and every import in any file is used. Code of the package that only a test
calls, or nothing, is listed in `PUBLIC_API_WITHOUT_CALLER` with the reason it stays. An entry of that list that gains a caller, or
does not exist, fails too.

How they read the code: every `.py` file is parsed, and every name that is read (`foo`, `obj.foo`) is
collected. A definition is used when its name is read outside its own body. Matching is by name, so two definitions that share a name
can let an unused one pass; code that is used never fails. Names inside strings (`__all__` entries, column labels) do not count.
Dash calls the functions decorated as callbacks, so these count as used, as does an import marked `noqa: F401`, which a test file
needs for its fixtures.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
CHECKED_FOLDERS = (SRC / "amw", REPO / "dashboard")
CALLER_FOLDERS = ("src", "tests", "examples", "dashboard")

#: For users, or called by a library, with no caller outside the tests: `module:name` -> why it stays.
PUBLIC_API_WITHOUT_CALLER: Dict[str, str] = {
    "amw.audit.sheets:_Sheet._prepare_formula":
        "xlsxwriter calls it for every formula it writes",
    "amw.projection.reserves:register_reserve_method":
        "how a user adds a reserve method of their own",
    "amw.projection.explain:ProjectionExplanation.to_excel":
        "writes the step-by-step report of one policy to Excel",
    "amw.core.model_point:write_valuation_run":
        "how a user saves a block's policies in a dated folder",
    "amw.assets.economics:flat_economic_scenario":
        "a level scenario to try a portfolio on",
    "amw.core.market:MarketRates.flat":
        "a level curve to try an annuity on",
}


@dataclass(frozen=True)
class Definition:
    module: str
    qualname: str
    path: Path
    first_line: int
    last_line: int

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def key(self) -> str:
        return f"{self.module}:{self.qualname}"

    def __str__(self) -> str:
        return f"{self.path.relative_to(REPO).as_posix()}:{self.first_line}  {self.key}"


def _python_sources() -> Iterator[Tuple[Path, str]]:
    """Every Python source that can call package code, as (path, text)."""
    paths = sorted(REPO.glob("*.py"))
    for folder in CALLER_FOLDERS:
        paths += sorted(p for p in (REPO / folder).rglob("*.py") if "__pycache__" not in p.parts)
    for path in paths:
        yield path, path.read_text(encoding="utf-8")


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC if SRC in path.parents else REPO).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_special(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _definitions(tree: ast.Module, path: Path) -> List[Definition]:
    """Module-level functions, classes and names, and every method of every class."""
    module = _module_name(path)
    found: List[Definition] = []

    def add(node: ast.AST, qualname: str) -> None:
        by_dash = any("callback" in ast.unparse(decorator) for decorator in getattr(node, "decorator_list", ()))
        if not _is_special(qualname.rsplit(".", 1)[-1]) and not by_dash:
            found.append(Definition(module, qualname, path, node.lineno, node.end_lineno))

    def visit_class(cls: ast.ClassDef, prefix: str) -> None:
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node, f"{prefix}.{node.name}")
            elif isinstance(node, ast.ClassDef):
                add(node, f"{prefix}.{node.name}")
                visit_class(node, f"{prefix}.{node.name}")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, node.name)
        elif isinstance(node, ast.ClassDef):
            add(node, node.name)
            visit_class(node, node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    add(node, target.id)
    return found


@lru_cache(maxsize=1)
def _scan() -> Tuple[Tuple[Definition, ...], Dict[str, Set[Tuple[Path, int]]]]:
    """All definitions of the checked folders, and where each name is read outside the tests: name -> {(path, line)}."""
    definitions: List[Definition] = []
    reads: Dict[str, Set[Tuple[Path, int]]] = defaultdict(set)
    for path, text in _python_sources():
        tree = ast.parse(text, filename=str(path))
        if any(folder in path.parents for folder in CHECKED_FOLDERS):
            definitions += _definitions(tree, path)
        if REPO / "tests" in path.parents:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                reads[node.id].add((path, node.lineno))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                reads[node.attr].add((path, node.lineno))
    return tuple(definitions), reads


def _has_caller(d: Definition, reads: Dict[str, Set[Tuple[Path, int]]]) -> bool:
    return any(not (path == d.path and d.first_line <= line <= d.last_line) for path, line in reads.get(d.name, ()))


def test_every_definition_has_a_caller():
    definitions, reads = _scan()
    unused = [d for d in definitions if d.key not in PUBLIC_API_WITHOUT_CALLER and not _has_caller(d, reads)]
    assert not unused, (
        "Defined but never used outside the tests (delete it, call it, or add it to "
        "PUBLIC_API_WITHOUT_CALLER with the reason it stays):\n  " + "\n  ".join(map(str, unused))
    )


def _unused_imports(tree: ast.Module) -> List[Tuple[str, int]]:
    """Names a module imports and never reads. A package `__init__` re-exports
    what it imports, so a name listed in `__all__` counts as used."""
    reads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    exported: Set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            exported |= {c.value for c in ast.walk(node.value) if isinstance(c, ast.Constant)}
    unused = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = (alias.asname or alias.name).split(".")[0]
                if name not in reads and name not in exported:
                    unused.append((name, node.lineno))
    return unused


def test_every_import_is_used():
    unused = []
    for path, text in _python_sources():
        lines = text.splitlines()
        unused += [f"{path.relative_to(REPO).as_posix()}:{line}  {name}" for name, line in _unused_imports(ast.parse(text, filename=str(path)))
                   if "F401" not in lines[line - 1]]
    assert not unused, "Imported but never used:\n  " + "\n  ".join(unused)


def test_the_public_api_list_is_current():
    definitions, reads = _scan()
    by_key = {d.key: d for d in definitions}
    missing = sorted(k for k in PUBLIC_API_WITHOUT_CALLER if k not in by_key)
    called = sorted(k for k in PUBLIC_API_WITHOUT_CALLER if k in by_key and _has_caller(by_key[k], reads))
    assert not missing, f"PUBLIC_API_WITHOUT_CALLER names definitions that no longer exist: {missing}"
    assert not called, f"These now have a caller; take them off PUBLIC_API_WITHOUT_CALLER: {called}"
