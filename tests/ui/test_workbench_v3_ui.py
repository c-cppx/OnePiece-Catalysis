from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.workbench_v3 import DataFrameWorkbenchV3

from onepiece.workbench_v2 import DataFrameEdge, DataFrameGraph, DataFrameNode, ViewSpec

ROOT = Path(__file__).resolve().parents[2]
CONFORMANCE_WORKSPACE = ROOT / "workspaces/ui_v2_operation_conformance.json"


@pytest.mark.ui
def test_v3_constructs_with_versioned_window_title(tk_root) -> None:
    app = DataFrameWorkbenchV3(tk_root)
    assert app.frontend_version == 3
    assert tk_root.title() == "OnePiece Studio 3 — untitled.json"


@pytest.mark.ui
def test_v3_every_graph_editor_exposes_filled_legend_tab(tk_root) -> None:
    app = DataFrameWorkbenchV3(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "pie": ViewSpec(
                "pie",
                ("source",),
                "pie",
                {"config": {"node_id": "source", "column": "kind"}},
                "Kinds",
            )
        },
    )
    app.executor.set_root("source", pd.DataFrame({"kind": ["A", "B"]}))

    window = app.open_view("pie")
    controls = app._last_view_controls
    assert controls is not None
    notebook = controls["settings_notebook"]
    assert [notebook.tab(tab, "text") for tab in notebook.tabs()] == [
        "Setup",
        "Appearance",
        "Legend",
        "Preview & export",
    ]
    assert controls["legend_show"].get() is True
    assert controls["legend_ncol"].get() == 3
    assert controls["legend_location"].get() == "center right"
    assert controls["legend_numeric"]["markerscale"].get() == 1.0
    window.destroy()


@pytest.mark.ui
def test_v3_layer_count_uses_compact_tabbed_parameter_editor(tk_root) -> None:
    app = DataFrameWorkbenchV3(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.selected_node = "source"

    app.add_operation("structures.layer_count")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    notebook = controls["notebook"]
    assert tuple(notebook.tab(tab, "text") for tab in notebook.tabs()) == (
        "Columns",
        "Layer detection",
        "Algorithm",
    )
    variables = controls["variables"]
    assert len(variables) == 16
    assert variables["use_label_fast_path"].get() is True
    assert variables["tolerance"].get() == 0.75

    controls["metadata"]["target"].set("counted")
    controls["add_button"].invoke()

    edge = next(edge for edge in app.graph.edges.values() if edge.target_node == "counted")
    assert edge.operation_id == "structures.layer_count"
    assert edge.parameters["kmeans_algorithm"] == "elkan"


@pytest.mark.ui
def test_v3_edits_layer_count_with_the_same_tabbed_editor(tk_root) -> None:
    app = DataFrameWorkbenchV3(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "counted": DataFrameNode("counted", "Counted"),
        },
        edges={
            "count": DataFrameEdge(
                "count",
                ("source",),
                "counted",
                "structures.layer_count",
                {"structure_column": "struc"},
                "Count layers",
            )
        },
    )
    app.selected_node = "counted"
    app.selected_edge = "count"

    app.edit_selected_operation()
    controls = app._last_edge_editor_controls
    assert controls is not None
    controls["variables"]["tolerance"].set(0.5)
    controls["apply_button"].invoke()

    assert app.graph.edges["count"].parameters["tolerance"] == 0.5
    assert len(app.graph.edges["count"].parameters) == 16


@pytest.mark.ui
def test_v3_alloy_composition_model_defaults_match_workspace_columns(tk_root) -> None:
    app = DataFrameWorkbenchV3(tk_root)
    app.graph = DataFrameGraph(
        nodes={"alloy": DataFrameNode("alloy", "CuZn 111", is_root=True)}
    )
    app.executor.set_root(
        "alloy",
        pd.DataFrame(
            {
                "alloy_system": ["CuZn", "CuZn"],
                "alloy_facet": ["111", "111"],
                "alloy_fraction": [0.25, 0.5],
                "surface_alloying_energy_eV_per_modifier": [-0.5, -0.4],
                "alloy_composition_model_eligible": [True, True],
            }
        ),
    )
    app.selected_node = "alloy"

    app.add_operation("models.alloy_composition")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    variables = controls["variables"]
    assert variables["composition_column"].get() == "alloy_fraction"
    assert variables["target_column"].get() == "surface_alloying_energy_eV_per_modifier"
    assert variables["group_columns"].get() == "alloy_system, alloy_facet"
    controls["metadata"]["target"].set("fitted")
    controls["add_button"].invoke()

    edge = next(edge for edge in app.graph.edges.values() if edge.target_node == "fitted")
    assert edge.operation_id == "models.alloy_composition"
    assert edge.parameters["group_columns"] == ["alloy_system", "alloy_facet"]


@pytest.mark.ui
def test_v3_ui_can_submit_every_declared_operation_parameter_case(tk_root) -> None:
    payload = json.loads(CONFORMANCE_WORKSPACE.read_text(encoding="utf-8"))
    app = DataFrameWorkbenchV3(tk_root)

    for position, case in enumerate(payload["ui_parameter_cases"]):
        app.graph = DataFrameGraph(
            nodes={
                "source_1": DataFrameNode("source_1", "Source 1", is_root=True),
                "source_2": DataFrameNode("source_2", "Source 2", is_root=True),
                "source_3": DataFrameNode("source_3", "Source 3", is_root=True),
            }
        )
        app.selected_node = "source_1"
        operation_id = case["operation_id"]
        expected = case["parameters"]
        target = f"result_{position}"

        app.add_operation(operation_id)
        controls = app._last_operation_dialog_controls
        assert controls is not None
        if operation_id == "structures.layer_count":
            for name, value in expected.items():
                controls["variables"][name].set(value)
            controls["metadata"]["target"].set(target)
        else:
            editor = controls["parameters"]
            editor.delete("1.0", "end")
            editor.insert("1.0", json.dumps(expected))
            controls["target"].set(target)
        controls["add_button"].invoke()

        edge = next(edge for edge in app.graph.edges.values() if edge.target_node == target)
        assert edge.operation_id == operation_id
        assert dict(edge.parameters) == expected
