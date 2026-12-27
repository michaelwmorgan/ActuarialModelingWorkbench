"""
Writes a published mortality table or improvement scale as the Society of Actuaries does (XTbML), for the tests that need a small one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence, Tuple

import numpy as np


def write_xtbml(folder: Path, identity: int, tables: Sequence[Tuple[Mapping[str, Sequence[int]], np.ndarray]]) -> None:
    """Table `identity`, in the file the platform looks for it in. Each of `tables` has its axes, `{"Age": labels}`, and its rates; a rate that is
    not a number is left blank."""
    def axis(name: str, labels: Sequence[int]) -> str:
        return (f"<AxisDef><ScaleType>{name}</ScaleType><AxisName>{name}</AxisName><MinScaleValue>{min(labels)}</MinScaleValue>"
                f"<MaxScaleValue>{max(labels)}</MaxScaleValue><Increment>1</Increment></AxisDef>")

    def cells(labels: Sequence[int], rates: np.ndarray) -> str:
        written = ("" if np.isnan(rate) else repr(float(rate)) for rate in rates)
        return "<Axis>" + "".join(f'<Y t="{t}">{rate}</Y>' for t, rate in zip(labels, written)) + "</Axis>"
    parts = []
    for axes, rates in tables:
        first, *more = axes.values()
        body = (cells(first, rates) if not more
                else "".join(f'<Axis t="{t}">{cells(more[0], row)}</Axis>' for t, row in zip(first, np.asarray(rates))))
        parts.append(f"<Table><MetaData>{''.join(axis(*a) for a in axes.items())}</MetaData><Values>{body}</Values></Table>")
    (folder / f"t{identity}.xml").write_text(
        f"<XTbML><ContentClassification><TableIdentity>{identity}</TableIdentity><TableName>Table {identity} ANB</TableName>"
        f"</ContentClassification>{''.join(parts)}</XTbML>", encoding="utf-8")
