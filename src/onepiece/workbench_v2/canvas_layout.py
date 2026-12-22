"""Renderer-independent NetworkX layouts for workflow canvases."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from .graph import DataFrameGraph


@dataclass(frozen=True, slots=True)
class LayeredCanvasLayout:
    """Deterministic positions and topology for a left-to-right workflow DAG."""

    positions: dict[str, tuple[float, float]]
    layers: dict[str, int]
    graph: nx.DiGraph
    width: float
    height: float


def workflow_networkx_graph(graph: DataFrameGraph) -> nx.DiGraph:
    """Project a workflow declaration to lightweight NetworkX topology."""

    network = nx.DiGraph()
    for node in graph.nodes.values():
        network.add_node(node.id, name=node.name, is_root=node.is_root)
    for edge in graph.edges.values():
        if edge.target_node not in graph.nodes:
            continue
        for source_id in edge.source_nodes:
            if source_id in graph.nodes:
                network.add_edge(
                    source_id,
                    edge.target_node,
                    edge_id=edge.id,
                    operation_id=edge.operation_id,
                )
    return network


def _row_coordinates(ordered_layers: list[list[str]]) -> dict[str, float]:
    """Return centred unit row coordinates for the current layer ordering."""

    max_rows = max((len(layer) for layer in ordered_layers), default=1)
    return {
        node_id: (max_rows - len(members)) / 2.0 + row_index
        for members in ordered_layers
        for row_index, node_id in enumerate(members)
    }


def _incident_edges(network: nx.DiGraph, node_ids: set[str]) -> set[tuple[str, str]]:
    return {
        edge
        for node_id in node_ids
        for edge in (*network.in_edges(node_id), *network.out_edges(node_id))
    }


def _edge_length(
    edges: set[tuple[str, str]], rows: dict[str, float]
) -> float:
    return sum(abs(rows[source] - rows[target]) for source, target in edges)


def _anchor_seed_order(
    network: nx.DiGraph,
    ordered_layers: list[list[str]],
    anchor_layer: int,
) -> None:
    """Keep the densest layer alphabetical and order other layers outwards."""

    ordered_layers[anchor_layer].sort(
        key=lambda node_id: (
            str(network.nodes[node_id].get("name", node_id)).casefold(),
            node_id,
        )
    )

    # Work backwards from the fixed anchor, pulling predecessors towards their
    # already ordered outputs.
    for layer_index in range(anchor_layer - 1, -1, -1):
        rows = _row_coordinates(ordered_layers)

        def successor_key(
            node_id: str, row_positions: dict[str, float] = rows
        ) -> tuple[float, str]:
            targets = tuple(network.successors(node_id))
            target_rows = [row_positions[target] for target in targets]
            mean_row = (
                sum(target_rows) / len(target_rows)
                if target_rows
                else row_positions[node_id]
            )
            return mean_row, node_id

        ordered_layers[layer_index].sort(key=successor_key)

    # Then work forwards, pulling descendants towards their already ordered
    # inputs. The fixed anchor is never changed by either pass.
    for layer_index in range(anchor_layer + 1, len(ordered_layers)):
        rows = _row_coordinates(ordered_layers)

        def predecessor_key(
            node_id: str, row_positions: dict[str, float] = rows
        ) -> tuple[float, str]:
            sources = tuple(network.predecessors(node_id))
            source_rows = [row_positions[source] for source in sources]
            mean_row = (
                sum(source_rows) / len(source_rows)
                if source_rows
                else row_positions[node_id]
            )
            return mean_row, node_id

        ordered_layers[layer_index].sort(key=predecessor_key)


def _shortest_edge_order(
    network: nx.DiGraph,
    ordered_layers: list[list[str]],
    *,
    sweeps: int,
) -> None:
    """Minimize summed vertical node-to-node edge length deterministically.

    The densest layer is the fixed alphabetical anchor. Other layers are seeded
    outwards from it. Each subsequent barycentric proposal or adjacent swap is
    retained only if it does not increase (or strictly decreases, for swaps)
    the global objective. Horizontal length is fixed by layer assignment, so
    minimizing this vertical component minimizes the variable part of total
    routed edge length.
    """

    if not ordered_layers:
        return
    anchor_layer = max(
        range(len(ordered_layers)),
        key=lambda layer_index: (len(ordered_layers[layer_index]), -layer_index),
    )
    _anchor_seed_order(network, ordered_layers, anchor_layer)

    for _ in range(max(0, sweeps)):
        changed = False
        traversal = (*range(len(ordered_layers) - 1, -1, -1), *range(len(ordered_layers)))
        for layer_index in traversal:
            if layer_index == anchor_layer:
                continue
            members = ordered_layers[layer_index]
            if len(members) < 2:
                continue
            before_order = list(members)
            rows = _row_coordinates(ordered_layers)
            layer_edges = _incident_edges(network, set(members))
            before_length = _edge_length(layer_edges, rows)

            def neighbour_key(
                node_id: str, row_positions: dict[str, float] = rows
            ) -> tuple[float, str]:
                neighbours = (*network.predecessors(node_id), *network.successors(node_id))
                neighbour_rows = [row_positions[other] for other in neighbours]
                mean_row = (
                    sum(neighbour_rows) / len(neighbour_rows)
                    if neighbour_rows
                    else row_positions[node_id]
                )
                return mean_row, node_id

            members.sort(key=neighbour_key)
            proposed_rows = _row_coordinates(ordered_layers)
            proposed_length = _edge_length(layer_edges, proposed_rows)
            if proposed_length > before_length:
                members[:] = before_order
            elif members != before_order:
                rows = proposed_rows
                changed = True

            # Local adjacent transpositions finish improvements missed by the
            # barycentric proposal while guaranteeing a monotonic objective.
            index = 0
            while index < len(members) - 1:
                first, second = members[index], members[index + 1]
                affected_edges = _incident_edges(network, {first, second})
                current_length = _edge_length(affected_edges, rows)
                swapped_rows = dict(rows)
                swapped_rows[first], swapped_rows[second] = rows[second], rows[first]
                swapped_length = _edge_length(affected_edges, swapped_rows)
                if swapped_length < current_length:
                    members[index], members[index + 1] = second, first
                    rows = swapped_rows
                    changed = True
                    index = max(0, index - 1)
                else:
                    index += 1
        if not changed:
            break


def layered_canvas_layout(
    graph: DataFrameGraph,
    *,
    origin: tuple[float, float] = (80.0, 70.0),
    layer_gap: float = 330.0,
    row_gap: float = 125.0,
    crossing_sweeps: int = 4,
) -> LayeredCanvasLayout:
    """Build a stable layered layout without changing the workflow declaration.

    Longest-path ranks ensure that every workflow edge progresses left-to-right.
    The densest rank is fixed in alphabetical order and all other ranks are
    optimized around it for short node-to-node paths. Invalid cyclic declarations
    fail explicitly instead of receiving misleading positions.
    """

    network = workflow_networkx_graph(graph)
    if not nx.is_directed_acyclic_graph(network):
        cycle = nx.find_cycle(network)
        raise ValueError(f"Workflow canvas requires a DAG; cycle found: {cycle!r}")

    layers: dict[str, int] = {}
    for node_id in nx.topological_sort(network):
        predecessors = tuple(network.predecessors(node_id))
        layers[node_id] = (
            max(layers[source_id] for source_id in predecessors) + 1
            if predecessors
            else 0
        )

    ordered_layers: list[list[str]] = [
        [] for _ in range(max(layers.values(), default=0) + 1)
    ]
    for node_id in sorted(network.nodes):
        ordered_layers[layers[node_id]].append(node_id)
    _shortest_edge_order(network, ordered_layers, sweeps=crossing_sweeps)

    origin_x, origin_y = origin
    max_rows = max((len(layer) for layer in ordered_layers), default=1)
    positions: dict[str, tuple[float, float]] = {}
    for layer_index, members in enumerate(ordered_layers):
        # Centre short layers so roots and terminals do not hug the top edge.
        offset = (max_rows - len(members)) * row_gap / 2.0
        for row_index, node_id in enumerate(members):
            positions[node_id] = (
                origin_x + layer_index * layer_gap,
                origin_y + offset + row_index * row_gap,
            )

    # Preserve a straight horizontal lane for an unbranched one-to-one step.
    # Reserve those continuation rows first, then move only unrelated nodes in
    # the same layer when their initial centred position would overlap.
    for members in ordered_layers[1:]:
        occupied_y: list[float] = []
        continuations: list[str] = []
        for node_id in members:
            predecessors = tuple(network.predecessors(node_id))
            if len(predecessors) != 1:
                continue
            predecessor = predecessors[0]
            if network.out_degree(predecessor) != 1:
                continue
            desired_y = positions[predecessor][1]
            positions[node_id] = (positions[node_id][0], desired_y)
            occupied_y.append(desired_y)
            continuations.append(node_id)

        for node_id in members:
            if node_id in continuations:
                continue
            initial_y = positions[node_id][1]
            candidates = [initial_y]
            for distance in range(1, len(members) + 2):
                candidates.extend(
                    (initial_y + distance * row_gap, initial_y - distance * row_gap)
                )
            selected_y = next(
                candidate
                for candidate in candidates
                if all(abs(candidate - occupied) >= row_gap for occupied in occupied_y)
            )
            positions[node_id] = (positions[node_id][0], selected_y)
            occupied_y.append(selected_y)

    maximum_y = max((point[1] for point in positions.values()), default=origin_y)

    return LayeredCanvasLayout(
        positions=positions,
        layers=layers,
        graph=network,
        width=origin_x + max(0, len(ordered_layers) - 1) * layer_gap + 210.0,
        height=maximum_y + 88.0,
    )
