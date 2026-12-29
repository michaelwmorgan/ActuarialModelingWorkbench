"""
What these tests prove: `docs/visual-code-map.md` opens the code it shows. Each of its links to a line lands on the function or class it is
for: the one written beside it, or else the one that the box's `click` line names, or the first chart's for the same file. Every box opens a
file that is there, the same one on GitHub and in VS Code, and a file name written beside a link is the file it opens. Code moves, so they
fail when a line number is out of date or a function has gone. Each column of the step-by-step diagrams is a file that is there. The arrows
of the diagrams are not checked.

After moving code, put the line numbers right with:  python tests/test_visual_code_map.py
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
VISUAL_MAP = ROOT / "docs" / "visual-code-map.md"
ON_GITHUB = "https://github.com/michaelwmorgan/ActuarialModelingWorkbench/blob/main/"

#: A link to a line, with the function or class beside it if there is one: [`name()`](../path#L1), `name()` in [file.py](../path#L1),
#: data-href='../path#L1'>name()</a> or click BOX "https://.../path#L1" "Open name() in ...". Without its () it is a class.
LINE_LINK = re.compile(r"(?:(?:\[`([\w.]+)\(\)`\]|`([\w.]+)(?:\(\))?` in \[[\w./]+\])\()?"
                       r"(?:\.\./|/blob/main/)([\w/]+\.py)#L(\d+)(?:'>([\w.]+)(?:\(\))?</a>|\" \"Open ([\w.]+))?")
#: The name in a box. It has two addresses: GitHub follows the first, to the line there, and VS Code's own preview the second, to the file here.
LABEL = re.compile(r"^\s*(\w+)[\[(]+\"[^<\"]*<a href='" + ON_GITHUB + r"([^']+)' target='_blank' data-href='\.\./([^']+)'>", re.M)
CLICK = re.compile(r"^\s*click (\w+) \"" + ON_GITHUB + r"([^\"]+)\" \"[^\"]+\" _blank$", re.M)
#: A file named beside a link to it: [core/basis.py](../src/amw/core/basis.py), or in italics under the name in a box.
SHOWN = re.compile(r"\[([\w./]+\.py)\]\(\.\./([\w./]+\.py)|data-href='\.\./([\w./]+\.py)[^>]*>[^<]*</a><br/><i>([^<]+)</i>")

#: A column of the step-by-step diagrams, by its file: participant ALM as runner/alm.py, with a class before it if it is one.
COLUMN = re.compile(r"^\s*participant (\w+) as (?:\w+<br/>)?([\w/]+\.py)$", re.M)


class Link(NamedTuple):
    path: str
    line: int
    name: Optional[str]                     # the function or class it is for; None when the map does not say
    place: Tuple[int, int]                  # of the line number in the text


def _links(text: str) -> List[Link]:
    """Every link to a line in the map."""
    by_box = {box: name for box, name in re.findall(r"^\s*click (\w+) .* \"Open ([\w.]+)(?:\(\))? in ", text, re.M)}
    first_chart = text[: text.index("\n## 2. ")]
    by_file: Dict[str, set] = {}
    for m in LINE_LINK.finditer(first_chart):
        if m[6]:
            by_file.setdefault(m[3], set()).add(m[6])
    out = []
    for m in LINE_LINK.finditer(text):
        name = m[1] or m[2] or m[5] or m[6]
        if name is None:
            box = re.match(r"\s*(\w+)[\[(]", text[text.rindex("\n", 0, m.start()) + 1:])
            names = {by_box[box[1]]} if box and box[1] in by_box else by_file.get(m[3], set())
            name = next(iter(names)) if len(names) == 1 else None
        out.append(Link(m[3], int(m[4]), name, m.span(4)))
    return out


@lru_cache(maxsize=None)
def _defined(path: str) -> Dict[str, int]:
    """The line of each function and class of a file; a method is `Class.method`. Empty when there is no such file."""
    if not (ROOT / path).exists():
        return {}
    found: Dict[str, int] = {}

    def read(body: List[ast.stmt], within: str) -> None:
        for one in body:
            if isinstance(one, (ast.FunctionDef, ast.ClassDef)):
                found[within + one.name] = one.lineno
                if isinstance(one, ast.ClassDef):
                    read(one.body, f"{one.name}.")
    read(ast.parse((ROOT / path).read_text(encoding="utf-8")).body, "")
    return found


def _wrong(text: str) -> List[str]:
    """What is out of date in the map's links to lines."""
    out = []
    for path, line, name, _ in _links(text):
        now = _defined(path).get(name)
        if name is None:
            out.append(f"{path}#L{line}: the map does not say which function this is for")
        elif now is None:
            out.append(f"{path}#L{line}: there is no `{name}` in that file")
        elif now != line:
            out.append(f"{path}#L{line}: `{name}` is on line {now}")
    return list(dict.fromkeys(out))


def test_every_link_to_a_line_lands_on_its_function():
    text = VISUAL_MAP.read_text(encoding="utf-8")
    assert len(_links(text)) == text.count("#L") > 0, "a link to a line is written in a way that this test does not read"
    wrong = _wrong(text)
    assert not wrong, ("Links of the visual code map that no longer point at their code (python tests/test_visual_code_map.py puts line numbers "
                       "right):\n  " + "\n  ".join(wrong))


def test_every_box_opens_a_file_that_is_there():
    text = VISUAL_MAP.read_text(encoding="utf-8")
    label = {box: here for box, _, here in LABEL.findall(text)}
    assert label == {box: there for box, there, _ in LABEL.findall(text)} == dict(CLICK.findall(text)), "every address of a box is the same place"
    assert len(label) == text.count("<a href="), "a name in a box is written in a way that this test does not read"
    assert [path for path in label.values() if not (ROOT / path.partition("#")[0]).exists()] == []


def test_every_diagram_can_be_drawn():
    """GitHub and VS Code leave a diagram out that is longer than this."""
    diagrams = re.findall(r"^```mermaid\n(.*?)^```", VISUAL_MAP.read_text(encoding="utf-8"), re.M | re.S)
    assert diagrams and max(map(len, diagrams)) < 50_000


def test_every_column_of_the_steps_is_a_file_that_is_there():
    text = VISUAL_MAP.read_text(encoding="utf-8")
    columns = COLUMN.findall(text)
    assert len(columns) == text.count("    participant ") > 0, "a column is written in a way that this test does not read"
    assert [path for _, path in columns if not (ROOT / "src/amw" / path).exists()] == []
    assert len(set(columns)) == len({column for column, _ in columns}), "a column has the same name in every part"


def test_file_names_shown_are_the_files_opened():
    shown = [(name or below, path or opened) for name, path, opened, below in SHOWN.findall(VISUAL_MAP.read_text(encoding="utf-8"))]
    assert len(shown) > 100
    assert [pair for pair in shown if not f"/{pair[1]}".endswith(f"/{pair[0]}")] == []


# ---------------------------------------------------------------------------
# Putting the line numbers right
# ---------------------------------------------------------------------------

def links_put_right(text: str) -> str:
    """The map with every link moved to the line its function is on now. One whose function has gone is left as it is."""
    for path, line, name, (start, end) in reversed(_links(text)):               # from the end, so that the places before stay true
        text = f"{text[:start]}{_defined(path).get(name, line)}{text[end:]}"
    return text


def test_line_numbers_are_put_right_after_code_has_moved():
    right = links_put_right(VISUAL_MAP.read_text(encoding="utf-8"))             # so that a map out of date fails only the test above
    gone = len(_wrong(right))
    moved = re.sub(r"#L(\d+)", lambda m: f"#L{int(m.group(1)) + 3}", right)
    assert len(_wrong(moved)) > gone
    back = links_put_right(moved)
    assert len(_wrong(back)) == gone
    assert re.sub(r"#L\d+", "", back) == re.sub(r"#L\d+", "", right), "only line numbers change"


if __name__ == "__main__":
    before = VISUAL_MAP.read_text(encoding="utf-8")
    after = links_put_right(before)
    VISUAL_MAP.write_text(after, encoding="utf-8", newline="\n")
    print(f"{sum(a != b for a, b in zip(before.splitlines(), after.splitlines()))} lines of {VISUAL_MAP.name} changed.")
    left = _wrong(after)
    print("\n".join(["To put right by hand:", *left]) if left else "Every link lands on its code.")
