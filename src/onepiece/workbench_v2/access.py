"""Read-only UI access to materialized workflow DataFrames."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from onepiece.row_identity import INTERNAL_ROW_COLUMNS, ROW_LINEAGE_COLUMN

from .executor import DataFrameExecutor

if TYPE_CHECKING:
    from .materializations import ColumnProfile, MaterializationStore


@dataclass(frozen=True, slots=True)
class FrameColumn:
    """Serializable schema information for one materialized column."""

    name: str
    dtype: str


@dataclass(frozen=True, slots=True)
class FrameSummary:
    """Cheap dimensions and identity for lists that do not need schema details."""

    node_id: str
    revision_id: str
    row_count: int
    column_count: int


@dataclass(frozen=True, slots=True)
class FrameHandle:
    """Small immutable identity and schema record for a DataFrame revision."""

    node_id: str
    revision_id: str
    row_count: int
    columns: tuple[FrameColumn, ...]

    @property
    def column_count(self) -> int:
        return len(self.columns)


@dataclass(frozen=True, slots=True)
class FrameSlice:
    """A bounded rectangular value window suitable for a UI table."""

    node_id: str
    revision_id: str
    row_start: int
    row_stop: int
    total_rows: int
    source_total_rows: int
    columns: tuple[str, ...]
    index: tuple[str, ...]
    values: tuple[tuple[object, ...], ...]


class FrameAccess:
    """Keep pandas objects behind a revision-checked read boundary."""

    max_slice_rows = 1000

    def __init__(
        self,
        executor: DataFrameExecutor,
        *,
        store: MaterializationStore | None = None,
    ) -> None:
        self._executor = executor
        self.store = store
        self._handle_cache: dict[str, FrameHandle] = {}
        self._last_accessed: dict[str, float] = {}

    def _touch(self, node_id: str) -> None:
        self._last_accessed[node_id] = time.monotonic()

    @staticmethod
    def _visible_columns(frame: pd.DataFrame) -> list[object]:
        return [column for column in frame.columns if str(column) not in INTERNAL_ROW_COLUMNS]

    def has_frame(self, node_id: str) -> bool:
        return node_id in self._executor.frames or (
            self.store is not None and self.store.handle(node_id) is not None
        )

    def summary(self, node_id: str) -> FrameSummary | None:
        frame = self._executor.frames.get(node_id)
        if frame is None:
            return self.store.summary(node_id) if self.store is not None else None
        self._touch(node_id)
        return FrameSummary(
            node_id=node_id,
            revision_id=frame.onepiece_meta.revision_id,
            row_count=len(frame),
            column_count=len(self._visible_columns(frame)),
        )

    def handle(self, node_id: str) -> FrameHandle | None:
        frame = self._executor.frames.get(node_id)
        if frame is None:
            self._handle_cache.pop(node_id, None)
            return self.store.handle(node_id) if self.store is not None else None
        self._touch(node_id)
        revision_id = frame.onepiece_meta.revision_id
        cached = self._handle_cache.get(node_id)
        if cached is not None and cached.revision_id == revision_id:
            return cached
        handle = FrameHandle(
            node_id=node_id,
            revision_id=revision_id,
            row_count=len(frame),
            columns=tuple(
                FrameColumn(str(column), str(dtype))
                for column, dtype in zip(frame.columns, frame.dtypes, strict=True)
                if str(column) not in INTERNAL_ROW_COLUMNS
            ),
        )
        self._handle_cache[node_id] = handle
        return handle

    def slice(
        self,
        node_id: str,
        *,
        revision_id: str,
        row_start: int = 0,
        row_count: int = 1000,
        sort_keys: tuple[tuple[str, bool], ...] = (),
        contains_filter: tuple[str, str] | None = None,
    ) -> FrameSlice:
        frame = self._executor.frames.get(node_id)
        if frame is None:
            if self.store is None:
                raise KeyError(f"DataFrame node {node_id!r} is not materialized")
            return self.store.slice(
                node_id,
                revision_id=revision_id,
                row_start=row_start,
                row_count=row_count,
                sort_keys=sort_keys,
                contains_filter=contains_filter,
            )
        self._touch(node_id)
        current_revision = frame.onepiece_meta.revision_id
        if revision_id != current_revision:
            raise ValueError(
                f"Stale DataFrame revision for {node_id!r}: requested "
                f"{revision_id!r}, current {current_revision!r}"
            )
        start = int(row_start)
        count = int(row_count)
        if start < 0:
            raise ValueError("row_start must be non-negative")
        if not 0 <= count <= self.max_slice_rows:
            raise ValueError(f"row_count must be between 0 and {self.max_slice_rows}")
        view = frame.loc[:, self._visible_columns(frame)]
        if contains_filter is not None:
            filter_column, filter_text = contains_filter
            if filter_column not in view.columns:
                raise KeyError(f"Unknown filter column {filter_column!r}")
            mask = view[filter_column].astype("string").str.contains(
                str(filter_text), case=False, regex=False, na=False
            )
            view = view.loc[mask]
        if sort_keys:
            columns = [column for column, _ascending in sort_keys]
            unknown = [column for column in columns if column not in view.columns]
            if unknown:
                raise KeyError(f"Unknown sort columns: {unknown}")
            view = view.sort_values(
                columns,
                ascending=[ascending for _column, ascending in sort_keys],
                kind="mergesort",
                na_position="last",
            )
        stop = min(len(view), start + count)
        window = view.iloc[start:stop]
        return FrameSlice(
            node_id=node_id,
            revision_id=current_revision,
            row_start=start,
            row_stop=stop,
            total_rows=len(view),
            source_total_rows=len(frame),
            columns=tuple(map(str, view.columns)),
            index=tuple(map(str, window.index)),
            values=tuple(tuple(row) for row in window.itertuples(index=False, name=None)),
        )

    def publish(
        self, node_id: str, *, materialization_key: str | None = None
    ) -> FrameHandle | None:
        """Persist a display projection for later slicing after memory eviction."""

        frame = self._executor.frames.get(node_id)
        if frame is None or self.store is None:
            return self.handle(node_id)
        return self.store.write(
            node_id,
            frame,
            frame.onepiece_meta.revision_id,
            materialization_key=materialization_key,
        )

    def evict(self, node_id: str) -> bool:
        """Evict a frame only after a disk display materialization exists."""

        if node_id not in self._executor.frames:
            return False
        if self.store is None or self.store.handle(node_id) is None:
            return False
        self._executor.frames.pop(node_id, None)
        self._handle_cache.pop(node_id, None)
        return True

    def enforce_memory_budget(
        self,
        maximum_bytes: int,
        *,
        retained_nodes: set[str] | None = None,
    ) -> tuple[str, ...]:
        """Evict least-recently-used frames until the requested budget is met."""

        retained = set(retained_nodes or ())
        sizes = {
            node_id: int(frame.memory_usage(index=True, deep=True).sum())
            for node_id, frame in self._executor.frames.items()
        }
        total = sum(sizes.values())
        evicted: list[str] = []
        candidates = sorted(
            (node_id for node_id in sizes if node_id not in retained),
            key=lambda node_id: self._last_accessed.get(node_id, 0.0),
        )
        for node_id in candidates:
            if total <= int(maximum_bytes):
                break
            if self.store is not None and self.store.handle(node_id) is None:
                self.publish(node_id)
            if self.evict(node_id):
                total -= sizes[node_id]
                evicted.append(node_id)
        return tuple(evicted)

    def profile(self, node_id: str, column: str) -> ColumnProfile:
        from .materializations import ColumnProfile

        handle = self.handle(node_id)
        if handle is None:
            raise KeyError(node_id)
        if self.store is None:
            frame = self._executor.frames.get(node_id)
            if frame is None or column not in frame:
                raise KeyError(column)
            series = frame[column]
            numeric = pd.to_numeric(series, errors="coerce")
            return ColumnProfile(
                node_id=node_id,
                revision_id=handle.revision_id,
                column=column,
                row_count=len(series),
                missing_count=int(series.isna().sum()),
                unique_count=int(series.nunique(dropna=True)),
                minimum=float(numeric.min()) if numeric.notna().any() else None,
                maximum=float(numeric.max()) if numeric.notna().any() else None,
            )
        if self.store.handle(node_id) is None:
            self.publish(node_id)
        return self.store.profile(node_id, handle.revision_id, column)

    def export(self, node_id: str, target: Path) -> int:
        """Write a complete materialized frame without returning it to the UI."""

        frame = self._executor.frames.get(node_id)
        if frame is None:
            raise KeyError(f"DataFrame node {node_id!r} is not materialized")
        if target.suffix.lower() == ".parquet":
            pd.DataFrame(frame).loc[:, self._visible_columns(frame)].to_parquet(target, index=True)
        else:
            pd.DataFrame(frame).loc[:, self._visible_columns(frame)].to_csv(target, index=True)
        return len(frame)

    def export_calculation_bundle(
        self,
        node_id: str,
        target: Path,
        authority_node_id: str | None = None,
    ) -> object:
        """Export scientific table metadata and structures without exposing the frame."""

        from onepiece.node_export import (
            export_node_calculation_bundle,
            resolve_calculation_lineage,
        )

        def full_frame(requested_node_id: str) -> pd.DataFrame:
            loaded = self._executor.frames.get(requested_node_id)
            if loaded is not None:
                return loaded
            if self._executor.frame_loader is None:
                raise KeyError(
                    f"DataFrame node {requested_node_id!r} is not materialized"
                )
            loaded = self._executor.frame_loader(requested_node_id)
            self._executor.restore_frame(requested_node_id, loaded)
            return loaded

        frame = full_frame(node_id)
        authority = (
            full_frame(authority_node_id) if authority_node_id is not None else None
        )
        if authority is not None:
            frame = resolve_calculation_lineage(frame, authority)
        return export_node_calculation_bundle(
            frame,
            target,
            node_id=node_id,
            authority_frame=authority,
        )

    def export_graph_base_data(
        self,
        graph_id: str,
        source_node_ids: tuple[str, ...],
        target: Path,
        authority_node_ids: tuple[str, ...],
        *,
        allow_partial: bool = False,
    ) -> object:
        """Export the unique root calculations represented by a saved graph."""

        from onepiece.node_export import (
            export_node_calculation_bundle,
            resolve_calculation_lineage,
        )

        def full_frame(requested_node_id: str) -> pd.DataFrame:
            loaded = self._executor.frames.get(requested_node_id)
            if loaded is not None:
                return loaded
            if self._executor.frame_loader is None:
                raise KeyError(
                    f"DataFrame node {requested_node_id!r} is not materialized"
                )
            loaded = self._executor.frame_loader(requested_node_id)
            self._executor.restore_frame(requested_node_id, loaded)
            return loaded

        if not source_node_ids:
            raise ValueError(f"Saved graph {graph_id!r} has no DataFrame sources")
        pieces = []
        for node_id in source_node_ids:
            piece = pd.DataFrame(full_frame(node_id)).copy()
            piece["graph_source_node"] = node_id
            pieces.append(piece)
        combined = pd.concat(pieces, ignore_index=True, sort=False)
        if ROW_LINEAGE_COLUMN not in combined and {"Name", "E"}.issubset(combined.columns):
            combined = combined.drop_duplicates(["Name", "E"], keep="first")
        if not authority_node_ids:
            raise ValueError(f"Saved graph {graph_id!r} has no highest parent DataFrame")
        authority = pd.concat(
            [pd.DataFrame(full_frame(node_id)) for node_id in authority_node_ids],
            ignore_index=True,
            sort=False,
        )
        combined = resolve_calculation_lineage(combined, authority)
        return export_node_calculation_bundle(
            combined,
            target,
            node_id=f"graph:{graph_id}",
            authority_frame=authority,
            reject_non_pure=not allow_partial,
        )

    def export_structure_images(
        self,
        node_id: str,
        target: Path,
        *,
        rotation_x: float,
        rotation_y: float,
        rotation_z: float,
    ) -> object:
        """Render every ASE structure in one node without exposing its frame."""

        from onepiece.node_export import export_node_structure_images

        frame = self._executor.frames.get(node_id)
        if frame is None:
            if self._executor.frame_loader is None:
                raise KeyError(f"DataFrame node {node_id!r} is not materialized")
            frame = self._executor.frame_loader(node_id)
            self._executor.restore_frame(node_id, frame)
        return export_node_structure_images(
            frame,
            target,
            rotation_x=rotation_x,
            rotation_y=rotation_y,
            rotation_z=rotation_z,
        )
