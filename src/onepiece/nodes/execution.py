from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from onepiece.nodes.graph import NodeGraph
from onepiece.nodes.registry import NodeRegistry
from onepiece.nodes.specs import NodeResult


@dataclass(frozen=True, slots=True)
class GraphExecutionResult:
    node_results: Mapping[str, NodeResult]

    def output(self, node_id: str, port: str) -> Any:
        try:
            return self.node_results[node_id].outputs[port]
        except KeyError as exc:
            raise ValueError(f"No output {node_id}.{port}") from exc


def validate_graph(graph: NodeGraph, registry: NodeRegistry) -> tuple[str, ...]:
    nodes = graph.node_map()
    order = graph.topological_order()
    occupied_inputs: set[tuple[str, str]] = set()
    for node in graph.nodes:
        spec = registry.get(node.kind)
        spec.validate_parameters(node.parameters)
    for edge in graph.edges:
        source_spec = registry.get(nodes[edge.source_node].kind)
        target_spec = registry.get(nodes[edge.target_node].kind)
        source_port = source_spec.output(edge.source_port)
        target_port = target_spec.input(edge.target_port)
        if source_port.result_type != target_port.result_type:
            raise ValueError(
                f"Incompatible ports: {edge.source_node}.{edge.source_port} ({source_port.result_type}) -> "
                f"{edge.target_node}.{edge.target_port} ({target_port.result_type})"
            )
        target_key = (edge.target_node, edge.target_port)
        if target_key in occupied_inputs:
            raise ValueError(
                f"Input port has multiple connections: {edge.target_node}.{edge.target_port}"
            )
        occupied_inputs.add(target_key)
    for node in graph.nodes:
        spec = registry.get(node.kind)
        for port in spec.inputs:
            if not port.optional and (node.id, port.name) not in occupied_inputs:
                raise ValueError(f"Required input is not connected: {node.id}.{port.name}")
    return order


def execute_graph(
    graph: NodeGraph,
    registry: NodeRegistry,
    *,
    source_frames: Mapping[str, pd.DataFrame] | None = None,
) -> GraphExecutionResult:
    order = validate_graph(graph, registry)
    nodes = graph.node_map()
    source_frames = source_frames or {}
    results: dict[str, NodeResult] = {}
    incoming_by_node: dict[str, list[Any]] = {node_id: [] for node_id in nodes}
    for edge in graph.edges:
        incoming_by_node[edge.target_node].append(edge)

    for node_id in order:
        node = nodes[node_id]
        spec = registry.get(node.kind)
        if not node.enabled:
            raise ValueError(f"Disabled-node bypass semantics are not defined yet: {node_id}")
        inputs: dict[str, Any] = {}
        for edge in incoming_by_node[node_id]:
            inputs[edge.target_port] = results[edge.source_node].outputs[edge.source_port]
        if node.kind == "source.dataframe":
            try:
                inputs["__source__"] = source_frames[node_id]
            except KeyError as exc:
                raise ValueError(f"No source DataFrame supplied for node {node_id!r}") from exc
        results[node_id] = spec.handler(inputs, node.parameters)
        _validate_result_ports(node_id, spec.outputs, results[node_id])
    return GraphExecutionResult(node_results=results)


def _validate_result_ports(node_id: str, output_specs: tuple[Any, ...], result: NodeResult) -> None:
    expected = {port.name for port in output_specs}
    actual = set(result.outputs)
    if actual != expected:
        raise ValueError(
            f"Node {node_id!r} returned output ports {sorted(actual)}, expected {sorted(expected)}"
        )
