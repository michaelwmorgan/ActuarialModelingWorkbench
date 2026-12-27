"""
amw.audit.input_map
===================
**What the input map says of an input: what it is, where it is set, and the lines of the engine that read it.**

Inputs : none.
Calc   : none. Most entries are made by one of the functions here, one for each kind of place an input can be set in: a column of the policy or the
         asset file, a setting of the company, a table of the assumption set, the contract, a figure in the code, or the run.
Outputs: `Entry`, and `find`, which gives the entry for an input of a workbook.

Upstream  : `engine_code` (`Place`: a line of the engine, found by its text).
Downstream: `input_map_policies` and `input_map_company`, which have the entries of every workbook; `sheets`, which writes the `Input map` sheet.
Back-trace: `docs/guide.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from typing import Optional, Sequence, Tuple

from .engine_code import Place


@dataclass(frozen=True)
class Entry:
    """An input of a workbook.

    key     its name: of its cell, of its sheet, or its sheet and column (`Policies.face_amount`). A `*` stands for any text
    what    what it is, in words that need nothing beside them
    set_in  where it is set; names of settings, columns and files are in `backticks`
    places  the lines of the engine that read it: none for a choice of what the workbook shows
    step    the engine's steps those lines belong to
    set_at  the line of the code it is set on, for a figure in the code or one the run works out"""

    key: str
    what: str
    set_in: str
    places: Tuple[Place, ...] = ()
    step: str = ""
    set_at: Optional[Place] = None

    def also(self, step: str, *places: Place) -> "Entry":
        """The same input, read in more places."""
        return replace(self, places=(*self.places, *places), step=", ".join(dict.fromkeys(part for part in (*self.step.split(", "), *step.split(", "))
                                                                                          if part)))


def find(entries: Sequence[Entry], key: str) -> Entry:
    """The entry for an input: its own, or else the first whose key has a `*` and fits."""
    for entry in entries:
        if entry.key == key:
            return entry
    for entry in entries:
        if "*" in entry.key and fnmatchcase(key, entry.key):
            return entry
    raise KeyError(f"The input map has no entry for {key}.")


# ---------------------------------------------------------------------------
# One function for each kind of place an input is set in
# ---------------------------------------------------------------------------

def policy(column: str, what: str, step: str, *places: Place) -> Entry:
    """A column of the policy file."""
    return Entry(f"Policies.{column}", what, f"Policy file: column `{column}`", places, step)


def asset(key: str, what: str, column: str, step: str, *places: Place) -> Entry:
    """A column of the asset file."""
    return Entry(key, what, f"Asset file: column `{column}`", places, step)


def setting(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    """A setting of the company."""
    return Entry(key, what, f"company.json: `{name}`", places, step)


def block_setting(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    """A setting of one block of the company."""
    return Entry(key, what, f"company.json, the block's `{name}`", places, step)


def multiple(key: str, what: str, assumption: str, step: str, *places: Place) -> Entry:
    """A multiple of an assumption, which a block of the company can have."""
    return Entry(key, what, f"company.json, the block's `multipliers`: `{assumption}`", places, step)


def assumption(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    """A table or a setting of the assumption set."""
    return Entry(key, what, f"Assumption set, manifest.json: `{name}`", places, step)


def contract(key: str, what: str, name: str, set_at: Place, step: str, *places: Place) -> Entry:
    """A term of the product's contract."""
    return Entry(key, what, f"Contract, the product's `{name}`", places, step, set_at)


def in_code(key: str, what: str, name: str, set_at: Place, step: str, *places: Place) -> Entry:
    """A figure of a law, a regulator or a standard, which the code has with its source."""
    return Entry(key, what, f"In the code: `{name}`", places, step, set_at)


def from_run(key: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """A figure that the run gives: `how` it is worked out, and where."""
    return Entry(key, what, f"From the run: {how}", places, step, set_at)


def shown(key: str, what: str) -> Entry:
    """A choice of what the workbook shows, which the engine does not have."""
    return Entry(key, what, "Chosen in the workbook. It only picks what is shown")


__all__ = ["Entry", "asset", "assumption", "block_setting", "contract", "find", "from_run", "in_code", "multiple", "policy", "setting", "shown"]
