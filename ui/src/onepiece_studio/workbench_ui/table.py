"""Ephemeral table presentation models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TableViewState:
    """Viewport state that is deliberately absent from workflow provenance."""

    row_start: int = 0
    sort_column: str | None = None
    sort_ascending: bool = True
    filter_column: str | None = None
    filter_text: str = ""
    visible_columns: tuple[str, ...] | None = None
