from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

ROW_UID_COLUMN = "__onepiece_row_uid__"
ROW_IDENTITY_STATUS_COLUMN = "__onepiece_row_identity_status__"
ROW_LINEAGE_COLUMN = "__onepiece_source_row_uids__"
INTERNAL_ROW_COLUMNS = frozenset(
    {ROW_UID_COLUMN, ROW_IDENTITY_STATUS_COLUMN, ROW_LINEAGE_COLUMN}
)

_SOURCE_IDENTITY_COLUMNS = (
    "calculation_id",
    "relative_path",
    "Path",
    "path",
    "source_path",
    "source_hdf",
    "Name",
)


@dataclass(frozen=True, slots=True)
class RowIdentityReport:
    row_count: int
    unique_count: int
    ambiguous_count: int
    source_columns: tuple[str, ...]


def add_stable_row_identity(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    output_column: str = ROW_UID_COLUMN,
) -> tuple[pd.DataFrame, RowIdentityReport]:
    """Add deterministic dataset-scoped row identities.

    Identity is derived from the declared dataset id and the available source
    locator columns. Rows with the same identity material receive an occurrence
    suffix and are marked ``ambiguous_duplicate``: their individual identity
    cannot be guaranteed across source reordering without a source-provided id.
    """

    dataset_text = str(dataset_id).strip()
    if not dataset_text:
        raise ValueError("dataset_id is required for stable row identity")

    result = frame.copy()
    source_columns = tuple(column for column in _SOURCE_IDENTITY_COLUMNS if column in result.columns)
    if not source_columns:
        raise ValueError(
            "Stable row identity requires at least one source identity column: "
            + ", ".join(_SOURCE_IDENTITY_COLUMNS)
        )

    base_keys = result.apply(
        lambda row: _identity_hash(dataset_text, source_columns, row),
        axis=1,
    )
    duplicate_counts = base_keys.groupby(base_keys, sort=False).transform("size")
    duplicate_ordinals = base_keys.groupby(base_keys, sort=False).cumcount()
    result[output_column] = [
        key if count == 1 else f"{key}:{ordinal}"
        for key, count, ordinal in zip(base_keys, duplicate_counts, duplicate_ordinals, strict=True)
    ]
    result[ROW_IDENTITY_STATUS_COLUMN] = duplicate_counts.map(
        lambda count: "stable" if int(count) == 1 else "ambiguous_duplicate"
    )
    result[ROW_LINEAGE_COLUMN] = result[output_column].map(lambda value: (str(value),))
    report = RowIdentityReport(
        row_count=int(len(result)),
        unique_count=int(result[output_column].nunique(dropna=False)),
        ambiguous_count=int((duplicate_counts > 1).sum()),
        source_columns=source_columns,
    )
    return result, report


def _identity_hash(dataset_id: str, columns: tuple[str, ...], row: pd.Series) -> str:
    payload = {
        "dataset_id": dataset_id,
        "source": {column: _json_scalar(row.get(column)) for column in columns},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _json_scalar(value: Any) -> Any:
    if value is None:
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool | int | float | str):
        return value
    return str(value)
