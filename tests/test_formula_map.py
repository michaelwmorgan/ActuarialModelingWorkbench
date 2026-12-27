"""
What these tests prove: `docs/formula-map.md` points at the code it describes. Each step links its code by file and line, either to the
step's `# FORMULA-MAP: Step ...` comment or to a function or class by name (written `` `name` ([`file.py:N`](...#LN)) ``). Code
moves, so they fail when a link no longer lands on its comment or definition, and when a comment in the code has no link in the map.

After moving code, put the line numbers right with:  python tests/test_formula_map.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
FORMULA_MAP = ROOT / "docs" / "formula-map.md"
SRC = ROOT / "src" / "amw"

HEADING = re.compile(r"^#{1,3} (?:Step )?([A-Z]?\d+[a-z]?)\b")
LINE_LINK = re.compile(r"\[`([\w/.]+):(\d+)`\]\(\.\./src/amw/([\w/.]+)#L(\d+)\)")
NAMED_LINK = re.compile(r"`([\w.]+)` \(\[`[\w/.]+:\d+`\]\(\.\./src/amw/([\w/.]+)#L(\d+)\)\)")
ANCHOR = re.compile(r"# FORMULA-MAP: Step ([A-Z]?\d+[a-z]?)\b")


def _source_lines(rel: str) -> List[str]:
    return (SRC / rel).read_text(encoding="utf-8").splitlines()


def _by_step(formula_map: str) -> List[Tuple[Optional[str], str]]:
    """Every line of the map, with the step heading it sits under."""
    step, out = None, []
    for text in formula_map.splitlines():
        if text.startswith("#"):
            heading = HEADING.match(text)
            step = heading.group(1) if heading else None
        out.append((step, text))
    return out


def _links() -> List[Tuple[Optional[str], str, int, int, Optional[str]]]:
    """Every line link in the map: (step heading it sits under, file, line in
    the link text, line in the target, the function named before it)."""
    found = []
    for step, text in _by_step(FORMULA_MAP.read_text(encoding="utf-8")):
        named = {(m.group(2), int(m.group(3))): m.group(1) for m in NAMED_LINK.finditer(text)}
        for m in LINE_LINK.finditer(text):
            shown, shown_line, rel, line = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
            assert shown == rel, f"FORMULA-MAP shows `{shown}` but links {rel}"
            found.append((step, rel, shown_line, line, named.get((rel, line))))
    return found


def _anchors() -> Dict[Tuple[str, int], str]:
    """Every `# FORMULA-MAP: Step ...` comment in the source: (file, line) -> step."""
    found = {}
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = ANCHOR.search(text)
            if m:
                found[(rel, number)] = m.group(1)
    return found


def _defined_on(rel: str, name: str) -> List[int]:
    """The lines of a file on which a function or class is defined (`Class.method`: the method)."""
    pattern = re.compile(rf"\s*(def|class) {re.escape(name.split('.')[-1])}\b")
    return [i for i, text in enumerate(_source_lines(rel), 1) if pattern.match(text)]


def _covers(section: Optional[str], anchor_step: str) -> bool:
    """A section for Step A8 covers the anchors of Steps A8, A8a and A8b."""
    if section is None or not anchor_step.startswith(section):
        return False
    rest = anchor_step[len(section):]
    return rest == "" or rest.isalpha()


def test_every_line_link_lands_on_its_anchor_or_function():
    anchors = _anchors()
    wrong = []
    for step, rel, shown_line, line, name in _links():
        if not (SRC / rel).exists():
            wrong.append(f"Step {step}: {rel} does not exist")
            continue
        if shown_line != line:
            wrong.append(f"Step {step}: link text says {rel}:{shown_line} but the link goes to line {line}")
        if name is not None:
            if line not in _defined_on(rel, name):
                wrong.append(f"Step {step}: `{name}` is not on {rel}:{line} (it is on line {_defined_on(rel, name)})")
        else:
            step_there = anchors.get((rel, line))
            if step_there is None or not _covers(step, step_there):
                actual = [n for (r, n), s in anchors.items() if r == rel and _covers(step, s)]
                wrong.append(f"Step {step}: {rel}:{line} is not a Step {step} anchor (anchors on lines {actual})")
    assert not wrong, ("FORMULA-MAP links that no longer point at their code (python tests/test_formula_map.py puts line numbers right):\n  "
                       + "\n  ".join(wrong))


def test_every_anchor_in_the_source_is_linked_from_the_map():
    linked = {(rel, line) for _, rel, _, line, name in _links() if name is None}
    missing = [f"{rel}:{line} (Step {step})" for (rel, line), step in sorted(_anchors().items())
               if (rel, line) not in linked]
    assert not missing, "anchors with no link in docs/formula-map.md:\n  " + "\n  ".join(missing)


def test_the_map_has_asset_and_liability_links():
    steps = {step for step, *_ in _links()}
    assert {"0", "3", "9", "A1", "A7", "A11"} <= steps


# ---------------------------------------------------------------------------
# Putting the line numbers right
# ---------------------------------------------------------------------------

def links_put_right(formula_map: str) -> Tuple[str, List[str]]:
    """The map with every line link moved to where its code is now, and what could not be matched.

    A link that follows a name goes to its definition. The others go to a step's comments in a file: the links under the step's
    heading are taken in the order of their lines, so there must be as many as the file has comments for the step."""
    anchors, lines = _anchors(), _by_step(formula_map)
    linked: Dict[Tuple[Optional[str], str], set] = {}
    for step, text in lines:
        named = {m.span(3) for m in NAMED_LINK.finditer(text)}
        for m in LINE_LINK.finditer(text):
            if m.span(4) not in named:
                linked.setdefault((step, m.group(3)), set()).add(int(m.group(4)))
    now, unmatched = {}, []
    for (step, rel), old in linked.items():
        own = sorted(n for (r, n), s in anchors.items() if r == rel and s == step)
        every = sorted(n for (r, n), s in anchors.items() if r == rel and _covers(step, s))
        here = own if len(own) == len(old) else every
        if len(here) == len(old):
            now.update({(step, rel, before): after for before, after in zip(sorted(old), here)})
        elif not old <= set(every):
            unmatched.append(f"Step {step}: {len(old)} links to {rel}, which has its comments on lines {every}")
    out = []
    for step, text in lines:
        names = {m.span(3): m.group(1) for m in NAMED_LINK.finditer(text)}

        def moved(m: re.Match) -> str:
            rel, line, name = m.group(3), int(m.group(4)), names.get(m.span(4))
            if name is None:
                line = now.get((step, rel, line), line)
            elif _defined_on(rel, name):
                line = min(_defined_on(rel, name), key=lambda n: abs(n - line))
            else:
                unmatched.append(f"Step {step}: {rel} has no `{name}`")
            return f"[`{rel}:{line}`](../src/amw/{rel}#L{line})"
        out.append(LINE_LINK.sub(moved, text))
    return "\n".join(out) + "\n", unmatched


def test_line_numbers_are_put_right_after_code_has_moved():
    right = FORMULA_MAP.read_text(encoding="utf-8")
    moved = LINE_LINK.sub(lambda m: f"[`{m.group(1)}:{int(m.group(2)) + 3}`](../src/amw/{m.group(3)}#L{int(m.group(4)) + 3})", right)
    assert moved != right
    assert links_put_right(moved)[0].count("](../src/amw/") == right.count("](../src/amw/")
    back = [(a, b) for a, b in zip(links_put_right(moved)[0].splitlines(), right.splitlines()) if a != b]
    assert len(back) <= 0.05 * len(LINE_LINK.findall(right))            # what is linked from two steps is left to a person


if __name__ == "__main__":
    before = FORMULA_MAP.read_text(encoding="utf-8")
    after, left = links_put_right(before)
    FORMULA_MAP.write_text(after, encoding="utf-8", newline="\n")
    print(f"{sum(a != b for a, b in zip(before.splitlines(), after.splitlines()))} lines of {FORMULA_MAP.name} changed.")
    print("\n".join(["To put right by hand:", *left]) if left else "Every link lands on its code.")
