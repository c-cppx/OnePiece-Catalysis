"""Immutable UI-facing projections of the V2 workflow state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .executor import ExecutionRecord
from .frame import OnePieceDataFrame
from .graph import DataFrameGraph, ValidationIssue
from .operations import DataFrameOperationRegistry


@dataclass(frozen=True, slots=True)
class NodeTrace:
    id: str
    name: str
    is_root: bool
    materialized: bool
    rows: int | None
    columns: int | None
    revision_id: str | None
    producer_edge: str | None


@dataclass(frozen=True, slots=True)
class EdgeTrace:
    id: str
    label: str
    operation_id: str
    source_nodes: tuple[str, ...]
    target_node: str
    status: str
    input_rows: tuple[int, ...] | None
    output_rows: int | None


@dataclass(frozen=True, slots=True)
class GraphTrace:
    nodes: tuple[NodeTrace, ...]
    edges: tuple[EdgeTrace, ...]
    issues: tuple[ValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not self.issues


def build_graph_trace(
    graph: DataFrameGraph,
    registry: DataFrameOperationRegistry,
    *,
    frames: Mapping[str, OnePieceDataFrame] | None = None,
    records: Mapping[str, ExecutionRecord] | None = None,
) -> GraphTrace:
    """Create a read-only graph snapshot for any UI implementation."""

    frames = frames or {}
    records = records or {}
    producers = {edge.target_node: edge.id for edge in graph.edges.values()}
    node_traces = []
    for node in graph.nodes.values():
        frame = frames.get(node.id)
        node_traces.append(
            NodeTrace(
                id=node.id,
                name=node.name,
                is_root=node.is_root,
                materialized=frame is not None,
                rows=len(frame) if frame is not None else None,
                columns=len(frame.columns) if frame is not None else None,
                revision_id=(
                    frame.onepiece_meta.revision_id if frame is not None else None
                ),
                producer_edge=producers.get(node.id),
            )
        )
    edge_traces = []
    for edge in graph.edges.values():
        record = records.get(edge.id)
        if record is not None:
            status = "complete"
        elif edge.target_node in frames:
            status = "materialized"
        elif all(node_id in frames for node_id in edge.source_nodes):
            status = "ready"
        else:
            status = "waiting"
        edge_traces.append(
            EdgeTrace(
                id=edge.id,
                label=edge.label or edge.operation_id,
                operation_id=edge.operation_id,
                source_nodes=edge.source_nodes,
                target_node=edge.target_node,
                status=status,
                input_rows=record.input_rows if record else None,
                output_rows=record.output_rows if record else None,
            )
        )
    return GraphTrace(
        nodes=tuple(node_traces),
        edges=tuple(edge_traces),
        issues=graph.validation_issues(registry),
    )
