"""Disk-backed display materializations and lazy column profiles."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from onepiece.row_identity import INTERNAL_ROW_COLUMNS

from .access import FrameColumn, FrameHandle, FrameSlice, FrameSummary
from .display import display_frame


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    node_id: str
    revision_id: str
    column: str
    row_count: int
    missing_count: int
    unique_count: int
    minimum: object | None = None
    maximum: object | None = None


class MaterializationStore:
    """Content-addressed Parquet projections used only for UI reads."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._profile_cache: dict[tuple[str, str, str], ColumnProfile] = {}

    @staticmethod
    def _token(node_id: str) -> str:
        return hashlib.sha256(node_id.encode("utf-8")).hexdigest()

    def _paths(self, node_id: str) -> tuple[Path, Path]:
        token = self._token(node_id)
        return self.directory / f"{token}.parquet", self.directory / f"{token}.json"

    def write(
        self,
        node_id: str,
        frame: pd.DataFrame,
        revision_id: str,
        *,
        materialization_key: str | None = None,
    ) -> FrameHandle:
        parquet_path, metadata_path = self._paths(node_id)
        visible_columns = [
            column for column in frame.columns if str(column) not in INTERNAL_ROW_COLUMNS
        ]
        projected = display_frame(frame.loc[:, visible_columns])
        columns = tuple(
            FrameColumn(str(column), str(dtype))
            for column, dtype in zip(frame.columns, frame.dtypes, strict=True)
            if str(column) not in INTERNAL_ROW_COLUMNS
        )
        metadata = {
            "node_id": node_id,
            "revision_id": revision_id,
            "row_count": len(frame),
            "columns": [asdict(column) for column in columns],
            "materialization_key": materialization_key,
        }
        parquet_tmp = parquet_path.with_suffix(".parquet.tmp")
        metadata_tmp = metadata_path.with_suffix(".json.tmp")
        projected.to_parquet(parquet_tmp, index=False)
        metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(parquet_tmp, parquet_path)
        os.replace(metadata_tmp, metadata_path)
        return FrameHandle(node_id, revision_id, len(frame), columns)

    def materialization_key(self, node_id: str) -> str | None:
        """Return the workflow fingerprint attached to a display projection."""

        _parquet_path, metadata_path = self._paths(node_id)
        if not metadata_path.is_file():
            return None
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        value = payload.get("materialization_key")
        return str(value) if value is not None else None

    def remove(self, node_id: str) -> None:
        """Remove a stale display projection and its cached profiles."""

        for path in self._paths(node_id):
            path.unlink(missing_ok=True)
        self._profile_cache = {
            key: value for key, value in self._profile_cache.items() if key[0] != node_id
        }

    def handle(self, node_id: str) -> FrameHandle | None:
        parquet_path, metadata_path = self._paths(node_id)
        if not parquet_path.is_file() or not metadata_path.is_file():
            return None
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        return FrameHandle(
            node_id=str(payload["node_id"]),
            revision_id=str(payload["revision_id"]),
            row_count=int(payload["row_count"]),
            columns=tuple(FrameColumn(**item) for item in payload["columns"]),
        )

    def summary(self, node_id: str) -> FrameSummary | None:
        handle = self.handle(node_id)
        return (
            FrameSummary(
                handle.node_id,
                handle.revision_id,
                handle.row_count,
                handle.column_count,
            )
            if handle is not None
            else None
        )

    def slice(
        self,
        node_id: str,
        *,
        revision_id: str,
        row_start: int,
        row_count: int,
        sort_keys: tuple[tuple[str, bool], ...] = (),
        contains_filter: tuple[str, str] | None = None,
    ) -> FrameSlice:
        handle = self.handle(node_id)
        if handle is None:
            raise KeyError(node_id)
        if handle.revision_id != revision_id:
            raise ValueError(f"Stale DataFrame revision for {node_id!r}")
        parquet_path, _metadata_path = self._paths(node_id)
        columns = ["__onepiece_index__", *(column.name for column in handle.columns)]
        if sort_keys or contains_filter is not None:
            view = pd.read_parquet(parquet_path, columns=columns)
            if contains_filter is not None:
                column, text = contains_filter
                view = view.loc[
                    view[column].astype("string").str.contains(
                        text, case=False, regex=False, na=False
                    )
                ]
            if sort_keys:
                view = view.sort_values(
                    [column for column, _ascending in sort_keys],
                    ascending=[ascending for _column, ascending in sort_keys],
                    kind="mergesort",
                    na_position="last",
                )
            total_rows = len(view)
            window = view.iloc[row_start : row_start + row_count]
        else:
            parquet = pq.ParquetFile(parquet_path)
            total_rows = parquet.metadata.num_rows
            remaining_start = row_start
            pieces: list[pd.DataFrame] = []
            remaining_count = row_count
            for batch in parquet.iter_batches(batch_size=max(256, row_count), columns=columns):
                batch_frame = batch.to_pandas()
                if remaining_start >= len(batch_frame):
                    remaining_start -= len(batch_frame)
                    continue
                take = batch_frame.iloc[
                    remaining_start : remaining_start + remaining_count
                ]
                pieces.append(take)
                remaining_count -= len(take)
                remaining_start = 0
                if remaining_count <= 0:
                    break
            window = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=columns)
        stop = min(total_rows, row_start + len(window))
        return FrameSlice(
            node_id=node_id,
            revision_id=revision_id,
            row_start=row_start,
            row_stop=stop,
            total_rows=total_rows,
            source_total_rows=handle.row_count,
            columns=tuple(column.name for column in handle.columns),
            index=tuple(window["__onepiece_index__"].astype(str)),
            values=tuple(
                tuple(row)
                for row in window.drop(columns="__onepiece_index__").itertuples(
                    index=False, name=None
                )
            ),
        )

    def profile(self, node_id: str, revision_id: str, column: str) -> ColumnProfile:
        key = (node_id, revision_id, column)
        if key in self._profile_cache:
            return self._profile_cache[key]
        parquet_path, _metadata_path = self._paths(node_id)
        series = pd.read_parquet(parquet_path, columns=[column])[column]
        numeric = pd.to_numeric(series, errors="coerce")
        profile = ColumnProfile(
            node_id=node_id,
            revision_id=revision_id,
            column=column,
            row_count=len(series),
            missing_count=int(series.isna().sum()),
            unique_count=int(series.nunique(dropna=True)),
            minimum=float(numeric.min()) if numeric.notna().any() else None,
            maximum=float(numeric.max()) if numeric.notna().any() else None,
        )
        self._profile_cache[key] = profile
        return profile
