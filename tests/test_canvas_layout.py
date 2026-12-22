from __future__ import annotations

import pytest

from onepiece.workbench_v2 import (
    DataFrameEdge,
    DataFrameGraph,
    DataFrameNode,
    layered_canvas_layout,
    workflow_networkx_graph,
)


def _branching_graph() -> DataFrameGraph:
    nodes = {
        "root": DataFrameNode("root", "Root", is_root=True),
        "left": DataFrameNode("left", "Left"),
        "right": DataFrameNode("right", "Right"),
        "joined": DataFrameNode("joined", "Joined"),
    }
    edges = {
        "to-left": DataFrameEdge("to-left", ("root",), "left", "rows.filter"),
        "to-right": DataFrameEdge("to-right", ("root",), "right", "rows.filter"),
        "join": DataFrameEdge("join", ("left", "right"), "joined", "frames.concat"),
    }
    return DataFrameGraph(nodes=nodes, edges=edges)


def test_networkx_projection_keeps_only_lightweight_workflow_topology() -> None:
    network = workflow_networkx_graph(_branching_graph())

    assert set(network.nodes) == {"root", "left", "right", "joined"}
    assert network.edges["root", "left"]["edge_id"] == "to-left"
    assert network.nodes["root"] == {"name": "Root", "is_root": True}


def test_layered_canvas_layout_is_deterministic_and_edges_advance_right() -> None:
    graph = _branching_graph()

    first = layered_canvas_layout(graph)
    second = layered_canvas_layout(graph)

    assert first.positions == second.positions
    assert first.layers == {"root": 0, "left": 1, "right": 1, "joined": 2}
    assert first.positions["left"][1] != first.positions["right"][1]
    for source, target in first.graph.edges:
        assert first.positions[source][0] < first.positions[target][0]


def test_layered_canvas_layout_optimizes_other_layer_around_fixed_anchor() -> None:
    graph = DataFrameGraph(
        nodes={
            "root-a": DataFrameNode("root-a", "Root A", is_root=True),
            "root-b": DataFrameNode("root-b", "Root B", is_root=True),
            "end-a": DataFrameNode("end-a", "End A"),
            "end-b": DataFrameNode("end-b", "End B"),
        },
        edges={
            # The first layer wins the deterministic equal-size tie and remains
            # alphabetical; the other layer is reordered to align both paths.
            "a-to-b": DataFrameEdge(
                "a-to-b", ("root-a",), "end-b", "rows.filter"
            ),
            "b-to-a": DataFrameEdge(
                "b-to-a", ("root-b",), "end-a", "rows.filter"
            ),
        },
    )

    layout = layered_canvas_layout(graph)

    assert layout.positions["root-a"][1] == layout.positions["end-b"][1]
    assert layout.positions["root-b"][1] == layout.positions["end-a"][1]


def test_layered_canvas_layout_keeps_densest_layer_alphabetical_by_name() -> None:
    graph = DataFrameGraph(
        nodes={
            "root-a": DataFrameNode("root-a", "Root A", is_root=True),
            "root-b": DataFrameNode("root-b", "Root B", is_root=True),
            "middle-z": DataFrameNode("middle-z", "Alpha"),
            "middle-a": DataFrameNode("middle-a", "Beta"),
            "middle-m": DataFrameNode("middle-m", "Gamma"),
            "end-a": DataFrameNode("end-a", "End A"),
            "end-b": DataFrameNode("end-b", "End B"),
        },
        edges={
            "to-z": DataFrameEdge("to-z", ("root-a",), "middle-z", "rows.filter"),
            "to-a": DataFrameEdge("to-a", ("root-a",), "middle-a", "rows.filter"),
            "to-m": DataFrameEdge("to-m", ("root-b",), "middle-m", "rows.filter"),
            "z-end": DataFrameEdge("z-end", ("middle-z",), "end-a", "rows.filter"),
            "a-end": DataFrameEdge("a-end", ("middle-a",), "end-a", "rows.filter"),
            "m-end": DataFrameEdge("m-end", ("middle-m",), "end-b", "rows.filter"),
        },
    )

    layout = layered_canvas_layout(graph)

    assert layout.positions["middle-z"][1] < layout.positions["middle-a"][1]
    assert layout.positions["root-b"][1] == layout.positions["middle-m"][1]
    assert len({layout.positions[node][1] for node in ("middle-z", "middle-a", "middle-m")}) == 3


def test_layered_canvas_layout_keeps_unbranched_steps_exactly_horizontal() -> None:
    graph = DataFrameGraph(
        nodes={
            "root": DataFrameNode("root", "Root", is_root=True),
            "step-1": DataFrameNode("step-1", "Step 1"),
            "step-2": DataFrameNode("step-2", "Step 2"),
            "other-root": DataFrameNode("other-root", "Other", is_root=True),
            "other-a": DataFrameNode("other-a", "Other A"),
            "other-b": DataFrameNode("other-b", "Other B"),
        },
        edges={
            "step-1": DataFrameEdge("step-1", ("root",), "step-1", "rows.filter"),
            "step-2": DataFrameEdge("step-2", ("step-1",), "step-2", "rows.filter"),
            "other-a": DataFrameEdge(
                "other-a", ("other-root",), "other-a", "rows.filter"
            ),
            "other-b": DataFrameEdge(
                "other-b", ("other-root",), "other-b", "rows.filter"
            ),
        },
    )

    layout = layered_canvas_layout(graph)

    assert layout.positions["root"][1] == layout.positions["step-1"][1]
    assert layout.positions["step-1"][1] == layout.positions["step-2"][1]
    assert layout.positions["other-a"][1] != layout.positions["other-b"][1]


def test_layered_canvas_layout_rejects_cycles() -> None:
    graph = _branching_graph()
    graph.edges["cycle"] = DataFrameEdge(
        "cycle", ("joined",), "root", "rows.filter"
    )

    with pytest.raises(ValueError, match="requires a DAG"):
        layered_canvas_layout(graph)
