"""
amw.audit.engine_code
=====================
**Finds lines in the engine's own code: those that do a step, and the one where an input enters.**

Inputs : the platform's .py files, as installed: their functions, and their `# FORMULA-MAP: Step ...` comments.
Calc   : a search of their text when a workbook is written, so that the line numbers in it are those of the engine it is compared with.
Outputs: - `engine_steps`: every step's lines, with what each does;
         - `Place`: a line given by its file, its function and some of its text; it finds the line's number.

Upstream  : the source of `amw` itself.
Downstream: `input_map` (where inputs enter), `sheets` (the `Input map` and `Engine steps` sheets).
Back-trace: `docs/formula-map.md`; `tests/test_input_map.py` checks that every place is there.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

#: The folder of the platform's code. Files are named from here.
SOURCE = Path(__file__).resolve().parents[1]
_STEP = re.compile(r"# FORMULA-MAP: Step ([A-Z]?\d+[a-z]?)\b\W*(.*)")


@lru_cache(maxsize=None)
def _lines(file: str) -> Tuple[str, ...]:
    return tuple((SOURCE / file).read_text(encoding="utf-8").splitlines())


@lru_cache(maxsize=None)
def _functions(file: str) -> Dict[str, Tuple[int, int]]:
    """The first and last line of every function and class of a file. A method is `Class.method`; an inner function goes by its outer one."""
    found = {}

    def look(node: ast.AST, inside: str) -> None:
        for one in ast.iter_child_nodes(node):
            if isinstance(one, (ast.FunctionDef, ast.ClassDef)):
                name = f"{inside}{one.name}"
                found[name] = (one.lineno, one.end_lineno or one.lineno)
                if isinstance(one, ast.ClassDef):
                    look(one, f"{name}.")
    look(ast.parse("\n".join(_lines(file))), "")
    return found


@dataclass(frozen=True)
class StepLine:
    """A line of the engine that says which step it does."""

    step: str
    words: str
    file: str
    line: int

    @property
    def where(self) -> str:
        return f"{self.file}:{self.line}"

    @property
    def function(self) -> str:
        """The function it is in: the innermost, or nothing for a line outside them all."""
        around = [(last - first, name) for name, (first, last) in _functions(self.file).items() if first <= self.line <= last]
        return min(around)[1] if around else ""


@lru_cache(maxsize=None)
def engine_steps() -> Tuple[StepLine, ...]:
    """Every line with a step's comment, in the order of the steps."""
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        file = path.relative_to(SOURCE).as_posix()
        if "FORMULA-MAP: Step" in path.read_text(encoding="utf-8"):
            for number, text in enumerate(_lines(file), start=1):
                step = _STEP.search(text)
                if step and not file.startswith("audit/"):
                    found.append(StepLine(step[1], step[2], file, number))

    def order(one: StepLine) -> Tuple[str, int, str]:
        parts = re.fullmatch(r"([A-Z]?)(\d+)([a-z]?)", one.step)
        assert parts is not None
        return parts[1], int(parts[2]), parts[3]
    return tuple(sorted(found, key=order))


@dataclass(frozen=True)
class Place:
    """A line of the engine: its file, the function or class it is in ("" for one outside them), and enough of its text to find it."""

    file: str
    function: str
    text: str

    @property
    def line(self) -> int:
        """The number of the first line of the function with that text."""
        lines = _lines(self.file)
        first, last = _functions(self.file)[self.function] if self.function else (1, len(lines))
        for number in range(first, last + 1):
            if self.text in lines[number - 1]:
                return number
        raise LookupError(f"{self.file}: no line of {self.function or 'the file'} has {self.text!r}.")

    @property
    def code(self) -> str:
        """The line itself."""
        return _lines(self.file)[self.line - 1].strip()

    @property
    def where(self) -> str:
        return f"{self.file}:{self.line}" + (f" in {self.function}" if self.function else "")


__all__ = ["Place", "SOURCE", "StepLine", "engine_steps"]
