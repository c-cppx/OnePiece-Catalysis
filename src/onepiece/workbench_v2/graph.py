"""Strict node/edge declarations for DataFrame-only workflows."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .operations import DataFrameOperationRegistry


@dataclass(frozen=True, slots=True)
class DataFrameNode:
    id: str
    name: str
    is_root: bool = False
    description: str = ""
    x: float = 0.0
    y: float = 0.0
    display_columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DataFrameEdge:
    id: str
    source_nodes: tuple[str, ...]
    target_node: str
    operation_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    label: str = ""


@dataclass(frozen=True, slots=True)
class ViewSpec:
    id: str
    source_nodes: tuple[str, ...]
    view_type: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    title: str = ""


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    message: str
    object_id: str | None = None


class GraphValidationError(ValueError):
    def __init__(self, issues: tuple[ValidationIssue, ...]) -> None:
        self.issues = issues
        super().__init__("; ".join(issue.message for issue in issues))


class DataFrameGraph:
    def __init__(
        self,
        *,
        nodes: Mapping[str, DataFrameNode] | None = None,
        edges: Mapping[str, DataFrameEdge] | None = None,
        views: Mapping[str, ViewSpec] | None = None,
    ) -> None:
        self.nodes = dict(nodes or {})
        self.edges = dict(edges or {})
        self.views = dict(views or {})

    def validation_issues(
        self, registry: DataFrameOperationRegistry
    ) -> tuple[ValidationIssue, ...]:
        issues: list[ValidationIssue] = []
        producers: dict[str, str] = {}
        atom_frame_sources: dict[str, str] = {}
        adjacency: dict[str, set[str]] = {node_id: set() for node_id in self.nodes}
        indegree = {node_id: 0 for node_id in self.nodes}

        for edge_id, edge in self.edges.items():
            if edge.id != edge_id:
                issues.append(ValidationIssue("edge.id_mismatch", f"Edge key {edge_id!r} does not match its ID {edge.id!r}", edge_id))
            missing_sources = [node_id for node_id in edge.source_nodes if node_id not in self.nodes]
            for node_id in missing_sources:
                issues.append(ValidationIssue("edge.unknown_source", f"Edge {edge_id!r} references unknown source {node_id!r}", edge_id))
            if edge.target_node not in self.nodes:
                issues.append(ValidationIssue("edge.unknown_target", f"Edge {edge_id!r} references unknown target {edge.target_node!r}", edge_id))
            previous = producers.get(edge.target_node)
            if previous is not None:
                issues.append(ValidationIssue("node.multiple_producers", f"Node {edge.target_node!r} is produced by both {previous!r} and {edge_id!r}", edge.target_node))
            else:
                producers[edge.target_node] = edge_id
            if edge.operation_id not in registry:
                issues.append(ValidationIssue("edge.unknown_operation", f"Edge {edge_id!r} uses unknown DataFrame operation {edge.operation_id!r}", edge_id))
            else:
                try:
                    registry.get(edge.operation_id).validate(len(edge.source_nodes), edge.parameters)
                except ValueError as exc:
                    issues.append(ValidationIssue("edge.invalid_parameters", f"Edge {edge_id!r}: {exc}", edge_id))
            if edge.operation_id == "structures.atom_table" and edge.source_nodes:
                source_id = edge.source_nodes[0]
                source_node = self.nodes.get(source_id)
                if source_node is not None and not source_node.is_root:
                    issues.append(
                        ValidationIssue(
                            "atom_frame.source_not_root",
                            f"Atom Frame edge {edge_id!r} must start from a root node",
                            edge_id,
                        )
                    )
                previous_atom_edge = atom_frame_sources.get(source_id)
                if previous_atom_edge is not None:
                    issues.append(
                        ValidationIssue(
                            "atom_frame.duplicate_for_root",
                            f"Root node {source_id!r} already has Atom Frame edge {previous_atom_edge!r}",
                            edge_id,
                        )
                    )
                else:
                    atom_frame_sources[source_id] = edge_id
            try:
                json.dumps(edge.parameters)
            except (TypeError, ValueError):
                issues.append(ValidationIssue("edge.non_json_parameters", f"Edge {edge_id!r} parameters are not JSON-serializable", edge_id))
            if edge.target_node in self.nodes:
                for source in edge.source_nodes:
                    if source in self.nodes and edge.target_node not in adjacency[source]:
                        adjacency[source].add(edge.target_node)
                        indegree[edge.target_node] += 1

        for node_id, node in self.nodes.items():
            has_producer = node_id in producers
            if node.is_root and has_producer:
                issues.append(ValidationIssue("node.root_has_producer", f"Root node {node_id!r} cannot have a producing edge", node_id))
            if not node.is_root and not has_producer:
                issues.append(ValidationIssue("node.missing_producer", f"Derived node {node_id!r} needs exactly one producing edge", node_id))

        for view_id, view in self.views.items():
            if view.id != view_id:
                issues.append(ValidationIssue("view.id_mismatch", f"View key {view_id!r} does not match its ID {view.id!r}", view_id))
            for source in view.source_nodes:
                if source not in self.nodes:
                    issues.append(ValidationIssue("view.unknown_source", f"View {view_id!r} references unknown DataFrame node {source!r}", view_id))

        queue = [node_id for node_id, degree in indegree.items() if degree == 0]
        visited = 0
        while queue:
            node_id = queue.pop()
            visited += 1
            for target in adjacency[node_id]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        if visited != len(self.nodes):
            issues.append(ValidationIssue("graph.cycle", "The DataFrame dependency graph contains a cycle"))
        return tuple(issues)

    def validate(self, registry: DataFrameOperationRegistry) -> None:
        issues = self.validation_issues(registry)
        if issues:
            raise GraphValidationError(issues)

    def topological_edges(self, registry: DataFrameOperationRegistry) -> tuple[DataFrameEdge, ...]:
        self.validate(registry)
        ready = {node_id for node_id, node in self.nodes.items() if node.is_root}
        pending = dict(self.edges)
        ordered: list[DataFrameEdge] = []
        while pending:
            runnable = [edge for edge in pending.values() if set(edge.source_nodes) <= ready]
            if not runnable:
                raise GraphValidationError((ValidationIssue("graph.unrunnable", "No remaining edge has all inputs available"),))
            for edge in sorted(runnable, key=lambda item: item.id):
                ordered.append(edge)
                ready.add(edge.target_node)
                del pending[edge.id]
        return tuple(ordered)

    def upstream_edges(
        self, node_id: str, registry: DataFrameOperationRegistry
    ) -> tuple[DataFrameEdge, ...]:
        """Return the ordered transformations required to materialize one node."""

        if node_id not in self.nodes:
            raise KeyError(f"Unknown DataFrame node {node_id!r}")
        ordered = self.topological_edges(registry)
        producers = {edge.target_node: edge for edge in ordered}
        required: set[str] = set()
        pending = [node_id]
        while pending:
            current = pending.pop()
            edge = producers.get(current)
            if edge is None or edge.id in required:
                continue
            required.add(edge.id)
            pending.extend(edge.source_nodes)
        return tuple(edge for edge in ordered if edge.id in required)
