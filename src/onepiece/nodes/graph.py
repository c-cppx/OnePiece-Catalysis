from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

GRAPH_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class GraphNode:
    id: str
    kind: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    label: str | None = None
    enabled: bool = True
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True, slots=True)
class GraphEdge:
    source_node: str
    source_port: str
    target_node: str
    target_port: str


@dataclass(frozen=True, slots=True)
class NodeGraph:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...] = ()
    schema_version: int = GRAPH_SCHEMA_VERSION

    def node_map(self) -> dict[str, GraphNode]:
        result = {node.id: node for node in self.nodes}
        if len(result) != len(self.nodes):
            raise ValueError("Graph node ids must be unique")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NodeGraph:
        version = int(payload.get("schema_version", 0))
        if version != GRAPH_SCHEMA_VERSION:
            raise ValueError(f"Unsupported graph schema version: {version}")
        return cls(
            nodes=tuple(GraphNode(**item) for item in payload.get("nodes", [])),
            edges=tuple(GraphEdge(**item) for item in payload.get("edges", [])),
            schema_version=version,
        )

    def topological_order(self) -> tuple[str, ...]:
        nodes = self.node_map()
        incoming = {node_id: 0 for node_id in nodes}
        outgoing: dict[str, list[str]] = {node_id: [] for node_id in nodes}
        for edge in self.edges:
            if edge.source_node not in nodes or edge.target_node not in nodes:
                raise ValueError(f"Graph edge references a missing node: {edge}")
            incoming[edge.target_node] += 1
            outgoing[edge.source_node].append(edge.target_node)
        ready = [node_id for node_id, count in incoming.items() if count == 0]
        order: list[str] = []
        while ready:
            node_id = ready.pop(0)
            order.append(node_id)
            for target in outgoing[node_id]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
        if len(order) != len(nodes):
            raise ValueError("Node graph must be acyclic")
        return tuple(order)
