from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class OperationDiagnostic:
    severity: str
    code: str
    message: str
    row_uid: str | None = None
    atom_index: int | None = None
    source_path: str | None = None


@dataclass(frozen=True, slots=True)
class TableOperationResult:
    tables: dict[str, pd.DataFrame]
    diagnostics: tuple[OperationDiagnostic, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WorkspaceState:
    """In-memory local workbench state independent of any graph editor."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    table_kinds: dict[str, str] = field(default_factory=dict)
    operation_history: list[dict[str, Any]] = field(default_factory=list)

    def put_table(self, name: str, frame: pd.DataFrame, *, kind: str) -> None:
        label = str(name).strip()
        if not label:
            raise ValueError("Managed table name cannot be empty")
        self.tables[label] = frame.copy()
        self.table_kinds[label] = str(kind)

    def apply_result(self, operation: str, result: TableOperationResult) -> None:
        for name, table in result.tables.items():
            self.put_table(name, table, kind=str(result.metadata.get("table_kinds", {}).get(name, "derived")))
        self.operation_history.append(
            {
                "operation": operation,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "diagnostic_count": len(result.diagnostics),
                **result.metadata,
            }
        )
