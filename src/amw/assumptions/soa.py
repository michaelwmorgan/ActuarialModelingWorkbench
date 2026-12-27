"""
amw.assumptions.soa
===================
**The Society of Actuaries' published mortality tables.**

Inputs : the XTbML files that the SOA gives out at mort.soa.org, unchanged, under `inputs/tables/soa/` (`t<table id>.xml`, listed
         in `catalog.json`). The SOA provides the tables as they are and asks users
         to verify them (its Terms of Use); `inputs/tables/soa/README.md` records the source.
Calc   : `read_xtbml` reads one file. `SoaTableLibrary` builds the table that an assumption set asks for from one or more of them,
         split by classes such as gender and smoker status::

             "mortality": {"soa": "select_ultimate", "by": ["gender", "smoker_status"],
                           "tables": [{"gender": "Male", "smoker_status": "nonsmoker", "id": 3291}, ...]}

         A set can ask for `select_ultimate` (2017 CSO, 2015 VBT), `ultimate` (by attained age: Pri-2012), `improvement` (Scale
         G2, MP-2021), or `generational`, a base table carried forward with a scale (2012 IAR: the 2012 IAM Period table with
         Scale G2; 1994 GAR: the 1994 GAM Static table with Scale AA).
Outputs: the matching table of `amw.core`.

Upstream  : `amw.core.mortality` and `rate_table` (the tables' types).
Downstream: `tables`, when a set's manifest has a `"soa"` entry.
Back-trace: `docs/formula-map.md` Step 1b; `docs/data-dictionary.md` (SOA tables).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from amw.core import GenerationalTable, ImprovementScale, IssueYearTable, RateTable, SelectUltimateTable, inputs_root


def default_soa_tables_dir() -> Path:
    """`<repo>/inputs/tables/soa`: the SOA table files and their catalog."""
    return inputs_root() / "tables" / "soa"


@dataclass(frozen=True)
class XtbmlAxis:
    """One axis of an XTbML table: its name (`Age`, `Duration`, `Year`) and labels."""

    name: str
    scale_type: str
    labels: np.ndarray


@dataclass(frozen=True)
class XtbmlTable:
    """One XTbML file: its identity and description, and its tables of values.

    A select-and-ultimate file holds two tables (the select block by issue age and
    duration, then the ultimate rates by attained age); most others hold one.
    `values[k]` has one dimension per axis of `axes[k]`; a cell the file leaves
    blank is NaN.
    """

    identity: int
    name: str
    content_type: str
    description: str
    reference: str
    axes: Tuple[Tuple[XtbmlAxis, ...], ...]
    values: Tuple[np.ndarray, ...]

    @property
    def age_basis(self) -> Optional[str]:
        """`"ANB"` or `"ALB"` when the table's name says which, else `None`."""
        found = re.search(r"\b(ANB|ALB)\b", self.name)
        return found.group(1) if found else None


def _text(node: Optional[ET.Element]) -> str:
    return "" if node is None or node.text is None else node.text.strip()


def _axis_definition(axis: ET.Element) -> Tuple[str, str, np.ndarray]:
    """An `AxisDef`: its name, scale type and the labels its range declares."""
    lo = float(_text(axis.find("MinScaleValue")))
    hi = float(_text(axis.find("MaxScaleValue")))
    step = float(_text(axis.find("Increment")) or 1)
    return _text(axis.find("AxisName")), _text(axis.find("ScaleType")), np.arange(lo, hi + step / 2.0, step)


def _cells(node: ET.Element, depth: int, n_axes: int, prefix: Tuple[float, ...], out: Dict[Tuple[float, ...], float]) -> None:
    """Walk the nested `Axis` / `Y` elements: `out[(label, ...)] = value`."""
    if depth == n_axes - 1:
        for y in node.findall("Y") or node.findall("Axis/Y"):
            if y.text is not None and y.text.strip():
                out[prefix + (float(y.get("t")),)] = float(y.text)
        return
    for child in node.findall("Axis"):
        inner = child.find("Axis")
        _cells(inner if inner is not None else child, depth + 1, n_axes, prefix + (float(child.get("t")),), out)


def read_xtbml(path) -> XtbmlTable:
    """Read one SOA XTbML file (as downloaded from mort.soa.org).

    Each axis's labels are its declared range plus any label the values use
    beyond it (the MP-2021 files, for one, declare years to 2036 but also give
    the ultimate rates as 2037)."""
    root = ET.parse(str(path)).getroot()
    info = root.find("ContentClassification")
    axes_out: List[Tuple[XtbmlAxis, ...]] = []
    values_out: List[np.ndarray] = []
    for table in root.findall("Table"):
        definitions = [_axis_definition(a) for a in table.find("MetaData").findall("AxisDef")]
        cells: Dict[Tuple[float, ...], float] = {}
        _cells(table.find("Values"), 0, len(definitions), (), cells)
        axes = []
        for k, (name, scale_type, declared) in enumerate(definitions):
            labels = np.union1d(declared, [c[k] for c in cells])
            if all(float(v).is_integer() for v in labels):
                labels = labels.astype(int)
            axes.append(XtbmlAxis(name=name, scale_type=scale_type, labels=labels))
        values = np.full(tuple(len(a.labels) for a in axes), np.nan)
        for cell, value in cells.items():
            values[tuple(int(np.searchsorted(axes[k].labels, v)) for k, v in enumerate(cell))] = value
        axes_out.append(tuple(axes))
        values_out.append(values)
    return XtbmlTable(
        identity=int(_text(info.find("TableIdentity"))),
        name=_text(info.find("TableName")),
        content_type=_text(info.find("ContentType")),
        description=_text(info.find("TableDescription")),
        reference=_text(info.find("TableReference")),
        axes=tuple(axes_out),
        values=tuple(values_out),
    )


def _class_grid(entries: Sequence[Mapping[str, Any]], by: Sequence[str]) -> Tuple[Dict[str, List[str]], List[Tuple[int, ...]]]:
    """The class axes' labels and each entry's position on them; every combination
    of labels must have exactly one entry."""
    labels = {axis: sorted({str(e[axis]) for e in entries}) for axis in by}
    cells = [tuple(labels[axis].index(str(e[axis])) for axis in by) for e in entries]
    expected = int(np.prod([len(v) for v in labels.values()])) if by else 1
    if len(set(cells)) != len(cells) or len(cells) != expected:
        raise ValueError(f"SOA table spec needs exactly one table for each combination of {list(by)}.")
    return labels, cells


class SoaTableLibrary:
    """The SOA tables under `inputs/tables/soa/` (or `root`), read once and cached."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else default_soa_tables_dir()
        catalog = self.root / "catalog.json"
        self.catalog: Dict[str, Any] = json.loads(catalog.read_text(encoding="utf-8")) if catalog.exists() else {}
        self._files: Dict[int, XtbmlTable] = {}

    def xtbml(self, identity: int) -> XtbmlTable:
        """The XTbML table with SOA table identity `identity`."""
        identity = int(identity)
        if identity not in self._files:
            path = self.root / f"t{identity}.xml"
            if not path.exists():
                raise FileNotFoundError(
                    f"SOA table {identity} is not in {self.root}. Download t{identity}.xml from mort.soa.org into it."
                )
            self._files[identity] = read_xtbml(path)
        return self._files[identity]

    # ------------------------------------------------------------------
    def select_ultimate(self, entries: Sequence[Mapping[str, Any]], by: Sequence[str] = ()) -> SelectUltimateTable:
        """A select-and-ultimate table from one SOA file per class. The classes may
        cover different ages (the 2017 CSO composite table starts at issue age 0,
        the smoker distinct tables at 18): each class holds rates at its own ages
        only, and a policy at an age its class does not cover gets none."""
        labels, cells = _class_grid(entries, by)
        files = [self.xtbml(e["id"]) for e in entries]
        first = files[0]
        for table in files:
            if len(table.values) != 2:
                raise ValueError(f"SOA table {table.identity} ({table.name}) is not a select-and-ultimate table.")
        years = first.axes[0][1].labels
        issue_ages = np.unique(np.concatenate([t.axes[0][0].labels for t in files]))
        ages = np.unique(np.concatenate([t.axes[1][0].labels for t in files]))
        shape = tuple(len(v) for v in labels.values())
        select = np.full(shape + (len(issue_ages), len(years)), np.nan)
        ultimate = np.full(shape + (len(ages),), np.nan)
        for cell, table in zip(cells, files):
            if not np.array_equal(table.axes[0][1].labels, years):
                raise ValueError(f"SOA table {table.identity} does not have the same select period as {first.identity}.")
            select[cell + (np.searchsorted(issue_ages, table.axes[0][0].labels),)] = table.values[0]
            ultimate[cell + (np.searchsorted(ages, table.axes[1][0].labels),)] = table.values[1]
        if not np.array_equal(years, np.arange(1, len(years) + 1)):
            raise ValueError(f"SOA table {first.identity}: select durations must run 1, 2, 3, ...")
        name = "+".join(str(e["id"]) for e in entries)
        return SelectUltimateTable(f"soa[{name}]", select, issue_ages, ultimate, ages,
                                   classes=labels, age_basis=first.age_basis)

    def ultimate(self, entries: Sequence[Mapping[str, Any]], by: Sequence[str] = ()) -> RateTable:
        """A rate by `attained_age` (and the class axes) from one SOA file per class.

        An entry's `extend_with` lists other tables to read, in order, at the ages
        its own table does not cover (the Pri-2012 retiree tables start at 50 and
        the employee tables end at 80, say)."""
        labels, cells = _class_grid(entries, by)
        by_entry = [[self.xtbml(i) for i in (e["id"], *e.get("extend_with", ()))] for e in entries]
        ages = np.unique(np.concatenate([t.axes[-1][0].labels for tables in by_entry for t in tables]))
        shape = tuple(len(v) for v in labels.values())
        values = np.full(shape + (len(ages),), np.nan)
        for cell, tables in zip(cells, by_entry):
            for table in tables:
                if len(table.axes[-1]) != 1:
                    raise ValueError(f"SOA table {table.identity} ({table.name}) is not a table by age alone.")
                pos = np.searchsorted(ages, table.axes[-1][0].labels)
                held = values[cell + (pos,)]
                values[cell + (pos,)] = np.where(np.isnan(held), table.values[-1], held)
        name = "+".join(str(e["id"]) for e in entries)
        return RateTable(f"soa[{name}]", values, {**labels, "attained_age": ages})

    def improvement(self, entries: Sequence[Mapping[str, Any]], by: Sequence[str] = ()) -> ImprovementScale:
        """An improvement scale from one SOA file per class (by age, or by age and year)."""
        labels, cells = _class_grid(entries, by)
        files = [self.xtbml(e["id"]) for e in entries]
        first = files[0]
        axes = first.axes[0]
        shape = tuple(len(v) for v in labels.values())
        rates = np.zeros(shape + first.values[0].shape)
        for cell, table in zip(cells, files):
            if table.values[0].shape != first.values[0].shape:
                raise ValueError(f"SOA scale {table.identity} does not have the same ages as {first.identity}.")
            rates[cell] = np.nan_to_num(table.values[0])
        years = axes[1].labels if len(axes) == 2 else None
        name = "+".join(str(e["id"]) for e in entries)
        return ImprovementScale(f"soa[{name}]", rates, axes[0].labels, years=years, classes=labels)

    def generational(self, entries: Sequence[Mapping[str, Any]], by: Sequence[str], base_year: int,
                     round_per_thousand: Optional[int] = None) -> GenerationalTable:
        """A base table (`id`) projected with an improvement scale (`improvement_id`)."""
        base = self.ultimate(entries, by)
        if len({int(e["improvement_id"]) for e in entries}) == 1:
            scale = self.improvement([{"id": entries[0]["improvement_id"]}])
        else:
            scale = self.improvement([{**{a: e[a] for a in by}, "id": e["improvement_id"]} for e in entries], by)
        return GenerationalTable(f"{base.name} with {scale.name}", base, scale, int(base_year),
                                 round_per_thousand=round_per_thousand)

    def from_spec(self, spec: Mapping[str, Any]):
        """The table an assumption-set manifest's `"soa"` entry describes."""
        kind = str(spec["soa"])
        if kind == "by_issue_year":
            # FORMULA-MAP: Step 1d — one valuation table per range of issue years.
            return IssueYearTable(
                spec.get("name", "by_issue_year"),
                [(band.get("first_issue_year"), band.get("last_issue_year"), self.from_spec(band["table"]))
                 for band in spec["tables"]],
            )
        entries = spec.get("tables")
        if entries is None:
            entries = [{"id": spec["id"], **({"improvement_id": spec["improvement_id"]}
                                            if "improvement_id" in spec else {})}]
        by = list(spec.get("by", []))
        if kind == "select_ultimate":
            return self.select_ultimate(entries, by)
        if kind == "ultimate":
            return self.ultimate(entries, by)
        if kind == "improvement":
            return self.improvement(entries, by)
        if kind == "generational":
            return self.generational(entries, by, int(spec["base_year"]),
                                     round_per_thousand=spec.get("round_per_thousand"))
        raise ValueError(f"Unknown SOA table kind '{kind}': use select_ultimate, ultimate, improvement, generational "
                         "or by_issue_year.")


__all__ = ["SoaTableLibrary", "XtbmlAxis", "XtbmlTable", "default_soa_tables_dir", "read_xtbml"]
