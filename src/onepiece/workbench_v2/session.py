"""Backend-owned lifetime for execution, materialization, and UI queries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .access import FrameAccess
from .executor import DataFrameExecutor, FrameLoader
from .graph import DataFrameGraph
from .materializations import MaterializationStore
from .operations import DataFrameOperationRegistry
from .queries import FrameQueryService
from .rendering import ViewRenderService
from .trace import GraphTrace, build_graph_trace


class WorkspaceSession:
    """Own all mutable DataFrame services for one opened V2 workspace."""

    def __init__(
        self,
        registry: DataFrameOperationRegistry,
        *,
        cache_directory: Path | None = None,
        frame_loader: FrameLoader | None = None,
    ) -> None:
        self.executor = DataFrameExecutor(registry, frame_loader=frame_loader)
        self.store = (
            MaterializationStore(Path(cache_directory))
            if cache_directory is not None
            else None
        )
        self.access = FrameAccess(self.executor, store=self.store)
        self.queries = FrameQueryService(self.access)
        self.renderer = ViewRenderService(self)

    def set_root(self, node_id: str, frame: pd.DataFrame) -> None:
        self.executor.set_root(node_id, frame)

    def restore(self, node_id: str, frame: pd.DataFrame) -> None:
        self.executor.restore_frame(node_id, frame)

    def is_in_memory(self, node_id: str) -> bool:
        return node_id in self.executor.frames

    @property
    def memory_count(self) -> int:
        return len(self.executor.frames)

    def memory_frame(self, node_id: str) -> pd.DataFrame | None:
        return self.executor.frames.get(node_id)

    def graph_trace(self, graph: DataFrameGraph) -> GraphTrace:
        return build_graph_trace(
            graph,
            self.executor.registry,
            frames=self.executor.frames,
            records=self.executor.records,
        )

    def frame_for_compute(self, node_id: str) -> pd.DataFrame:
        """Return a full frame only to backend computation or rendering code."""

        try:
            return self.executor.frames[node_id]
        except KeyError:
            if self.executor.frame_loader is None:
                raise
            self.executor.restore_frame(node_id, self.executor.frame_loader(node_id))
            return self.executor.frames[node_id]

    def validate_display_materializations(
        self, expected_keys: dict[str, str], valid_nodes: set[str]
    ) -> tuple[str, ...]:
        """Discard disk projections that do not match the current workflow graph."""

        if self.store is None:
            return ()
        removed: list[str] = []
        for node_id, expected_key in expected_keys.items():
            handle = self.store.handle(node_id)
            if handle is None:
                continue
            if (
                node_id not in valid_nodes
                or self.store.materialization_key(node_id) != expected_key
            ):
                self.store.remove(node_id)
                removed.append(node_id)
        return tuple(removed)

    def close(self) -> None:
        self.queries.shutdown()
