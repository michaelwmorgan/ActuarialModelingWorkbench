"""
amw.core.paths
==============
**Where the input files are.**

Inputs : nothing.
Calc   : the folder this copy of the package was installed from, and `inputs/` in it.
Outputs: paths. Every reader of a file kept with the platform starts from one of them; each also takes a path of your own.

Upstream  : nothing.
Downstream: the model point, assumption, regulatory table, economic scenario and company readers.
Back-trace: `docs/methods.md` (what is in `inputs/`).
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """The folder that holds `src/`, `inputs/` and `output/`."""
    return Path(__file__).resolve().parents[3]


def inputs_root() -> Path:
    """`<repo>/inputs`: assumptions, model points, tables, economic scenarios and companies."""
    return repo_root() / "inputs"


__all__ = ["inputs_root", "repo_root"]
