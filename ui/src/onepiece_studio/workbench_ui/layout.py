"""Pure naming and canvas-layout helpers for Studio workbenches."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date
from pathlib import Path

from onepiece.workbench_v2 import DataFrameNode

CANVAS_LAYOUT_LAYERED = "Layered (NetworkX)"
CANVAS_LAYOUT_STORED = "Stored positions"


def crawl_workspace_filename(paths: list[str] | tuple[str, ...]) -> str:
    folder_names = []
    for value in paths:
        name = Path(value).expanduser().name or "root"
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "folder"
        folder_names.append(safe_name)
    suffix = "_".join(folder_names) if folder_names else "crawl"
    stem = f"{date.today().isoformat()}_{suffix}"
    if len(stem) > 220:
        digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:10]
        stem = f"{stem[:209]}_{digest}"
    return f"{stem}.json"


def workbench_source_position(node_count: int) -> tuple[float, float]:
    return 80.0, 100.0 + node_count * 120.0


def workbench_derived_position(
    nodes: dict[str, DataFrameNode], source_id: str
) -> tuple[float, float]:
    source = nodes[source_id]
    x, y = source.x + 340.0, source.y
    occupied = {(round(node.x), round(node.y)) for node in nodes.values()}
    while (round(x), round(y)) in occupied:
        y += 130.0
    return x, y


def format_composition_phase_label(value: object, element: str) -> str:
    match = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:%\s*[A-Z][a-z]?)?\s*",
        str(value),
    )
    if match is None:
        return str(value)
    number = float(match.group(1))
    return f"{number:.1f} % {element}" if math.isfinite(number) else str(value)
