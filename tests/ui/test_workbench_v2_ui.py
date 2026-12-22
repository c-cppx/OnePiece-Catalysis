from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path
from tkinter import ttk

import pandas as pd
import pytest
from ase import Atoms
from onepiece_studio.dataframe_workbench_v2 import (
    DataFrameWorkbenchV2,
    _composition_element_from_reference,
    _crawl_workspace_filename,
    _format_composition_phase_label,
    _workbench_derived_position,
    _workbench_source_position,
)
from onepiece_studio.desktop_project import _write_snapshot_hdf

from onepiece.workbench_v2 import DataFrameEdge, DataFrameGraph, DataFrameNode, ViewSpec


def test_temperature_phase_composition_labels_include_element_and_one_decimal() -> None:
    assert _composition_element_from_reference("25 % Ga") == "Ga"
    assert _composition_element_from_reference("0 % Zn") == "Zn"
    assert _composition_element_from_reference("clean reference") is None
    assert _format_composition_phase_label(12.54, "Ga") == "12.5 % Ga"
    assert _format_composition_phase_label("25 % Ga", "Ga") == "25.0 % Ga"
    assert _format_composition_phase_label("surface phase", "Ga") == "surface phase"


def test_crawl_workspace_filename_uses_date_and_selected_folder_names() -> None:
    assert _crawl_workspace_filename(["/data/Cu", "/data/Ga2O3", "/data/gas phases"]) == (
        f"{date.today().isoformat()}_Cu_Ga2O3_gas-phases.json"
    )


def test_v2_node_positions_match_legacy_workbench_lanes() -> None:
    assert _workbench_source_position(0) == (80.0, 100.0)
    assert _workbench_source_position(2) == (80.0, 340.0)
    nodes = {
        "source": DataFrameNode("source", "Source", x=80, y=100, is_root=True),
        "occupied": DataFrameNode("occupied", "Occupied", x=420, y=100),
    }
    assert _workbench_derived_position(nodes, "source") == (420.0, 230.0)


@pytest.mark.ui
def test_v2_creates_every_legacy_view_utility(tk_root, monkeypatch) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.executor.set_root(
        "source",
        pd.DataFrame(
            {
                "Name": ["Ni", "Ni3Ga"],
                "x": [0.0, 1.0],
                "y": [0.1, 0.3],
                "phase_expression": ["0", "1"],
                "alloy_percent": [0.0, 25.0],
            }
        ),
    )
    app.selected_node = "source"
    opened: list[str] = []
    monkeypatch.setattr(app, "open_view", lambda view_id: opened.append(view_id))

    for view_type in (
        "xy",
        "value_per_category",
        "reaction_diagram",
        "reaction_profile",
        "adsorbate_comparison",
        "adsorption_bump",
        "adsorption_waterfall",
        "phase_temperature",
        "phase_fixed_temperature",
        "phase_operating_conditions",
    ):
        app.create_view(view_type)

    assert {view.view_type for view in app.graph.views.values()} == {
        "xy",
        "value_per_category",
        "reaction_diagram",
        "reaction_profile",
        "adsorbate_comparison",
        "adsorption_bump",
        "adsorption_waterfall",
        "phase_temperature",
        "phase_fixed_temperature",
        "phase_operating_conditions",
    }
    assert len(opened) == 10


@pytest.mark.ui
def test_v2_reaction_plot_views_expose_and_persist_scientific_controls(tk_root) -> None:
    frame = pd.DataFrame(
        {
            "state_order": [0, 1],
            "reaction_state": ["CO2*", "HCOO*"],
            "surface_label": ["CuZn", "CuZn"],
            "calculation_label": ["CuZn CO2", "CuZn HCOO"],
            "rxnE": [0.0, -0.2],
        }
    )
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"pathway": DataFrameNode("pathway", "Pathway", is_root=True)},
        views={
            "bump": ViewSpec(
                "bump",
                ("pathway",),
                "adsorption_bump",
                {
                    "config": {
                        "node_id": "pathway",
                        "export_name": "reaction_bump.pdf",
                        "energy_column": "rxnE",
                        "state_order_column": "state_order",
                        "state_label_column": "reaction_state",
                        "series_column": "surface_label",
                        "label_column": "calculation_label",
                    }
                },
                "Reaction bump",
            ),
            "waterfall": ViewSpec(
                "waterfall",
                ("pathway",),
                "adsorption_waterfall",
                {
                    "config": {
                        "node_id": "pathway",
                        "export_name": "reaction_waterfall.pdf",
                        "energy_column": "rxnE",
                        "state_order_column": "state_order",
                        "state_label_column": "reaction_state",
                        "series_column": "surface_label",
                        "label_column": "calculation_label",
                    }
                },
                "Reaction waterfall",
            ),
        },
    )
    app.executor.set_root("pathway", frame)

    bump_window = app.open_view("bump")
    bump = app._last_view_controls
    assert str(bump["render_button"].cget("state")) != "disabled"
    assert bump["reaction_energy_column"].get() == "rxnE"
    assert bump["reaction_optimize_state_order"].get() is True
    bump["reaction_rank_method"].set("dense")
    bump["reaction_optimize_state_order"].set(False)
    bump["reaction_show_labels"].set(False)
    bump["save_button"].invoke()
    bump_config = app.graph.views["bump"].parameters["config"]
    assert bump_config["rank_method"] == "dense"
    assert bump_config["optimize_state_order"] is False
    assert bump_config["show_endpoint_labels"] is False
    bump_window.destroy()

    waterfall_window = app.open_view("waterfall")
    waterfall = app._last_view_controls
    assert str(waterfall["render_button"].cget("state")) != "disabled"
    waterfall["reaction_subplot_columns"].set(1)
    waterfall["reaction_shared_y_axis"].set(False)
    waterfall["save_button"].invoke()
    waterfall_config = app.graph.views["waterfall"].parameters["config"]
    assert waterfall_config["subplot_columns"] == 1
    assert waterfall_config["shared_y_axis"] is False
    waterfall_window.destroy()


@pytest.mark.ui
def test_v2_pie_and_xy_views_expose_workbench_controls(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "second": DataFrameNode("second", "Second source", is_root=True),
        },
        views={
            "pie": ViewSpec(
                "pie",
                ("source",),
                "pie",
                {
                    "config": {
                        "node_id": "source",
                        "column": "phase",
                        "top_n": 10,
                        "include_missing": True,
                    }
                },
                "Phase counts",
            ),
            "xy": ViewSpec(
                "xy",
                ("source",),
                "xy",
                {
                    "config": {
                        "series": [
                            {"node_id": "source", "x": "coverage", "y": "energy"}
                        ]
                    }
                },
                "Energy vs coverage",
            ),
        },
    )
    app.executor.set_root(
        "source",
        pd.DataFrame(
            {
                "phase": ["Ni", "Ni", "Ni3Ga"],
                "coverage": [0.0, 0.5, 1.0],
                "energy": [0.1, 0.3, 0.5],
                "energy_two": [0.2, 0.6, 1.0],
            }
        ),
    )
    app.executor.set_root(
        "second",
        pd.DataFrame(
            {
                "other_x": [1.0, 2.0, 3.0],
                "other_y": [4.0, 6.0, 8.0],
            }
        ),
    )

    pie_window = app.open_view("pie")
    tk_root.update()
    controls = app._last_view_controls
    assert controls is not None
    assert pie_window.geometry().startswith("900x680")
    assert controls["content"].cget("orient") == "horizontal"
    assert controls["top_selector"].cget("from") == 2.0
    assert controls["top_selector"].cget("to") == 30.0
    assert controls["column_selector"].cget("state") == "readonly"
    assert controls["pie_summary"].get() == "3 rows · phase"
    assert len(controls["pie_count_table"].get_children()) == 2
    assert not controls["plot_host"].winfo_children()
    controls["render_button"].invoke()
    tk_root.update()
    assert controls["plot_host"].winfo_children()
    pie_window.destroy()

    xy_window = app.open_view("xy")
    tk_root.update()
    controls = app._last_view_controls
    assert controls is not None
    assert len(controls["xy_series_rows"]) == 1
    assert controls["xy_summary"].get() == "3 total points · 1 series"
    assert controls["xy_standard_deviation_filter"].get() is False
    assert controls["xy_standard_deviations"].get() == 3
    assert not controls["plot_host"].winfo_children()
    controls["render_button"].invoke()
    tk_root.update()
    assert controls["plot_host"].winfo_children()
    assert "R² = 1.000" in controls["xy_series_rows"][0]["regression_text"].get()
    controls["horizontal_line_enabled"].set(True)
    controls["horizontal_line_y"].set("0.25")
    controls["horizontal_line_label"].set("User threshold")
    controls["horizontal_line_font_size"].set(24)
    controls["save_button"].invoke()
    saved_line = app.graph.views["xy"].parameters["config"]["horizontal_lines"]
    assert saved_line[0]["y"] == 0.25
    assert saved_line[0]["label"] == "User threshold"
    assert saved_line[0]["label_font_size"] == 24
    controls["horizontal_line_add_button"].invoke()
    assert len(controls["horizontal_line_rows"]) == 2
    second_line = controls["horizontal_line_rows"][1]
    second_line["y"].set("0.75")
    second_line["label"].set("Second threshold")
    second_line["font_size"].set(19)
    controls["save_button"].invoke()
    saved_lines = app.graph.views["xy"].parameters["config"]["horizontal_lines"]
    assert [line["y"] for line in saved_lines] == [0.25, 0.75]
    assert [line["label"] for line in saved_lines] == [
        "User threshold",
        "Second threshold",
    ]
    controls["horizontal_line_rows"][0]["remove_button"].invoke()
    assert len(controls["horizontal_line_rows"]) == 1
    controls["horizontal_line_rows"][0]["remove_button"].invoke()
    assert len(controls["horizontal_line_rows"]) == 0
    controls["save_button"].invoke()
    assert "horizontal_lines" not in app.graph.views["xy"].parameters["config"]
    controls["xy_add_series_button"].invoke()
    assert len(controls["xy_series_rows"]) == 2
    assert controls["xy_series_rows"][1]["x_selection"].get() == "coverage"
    assert controls["xy_series_rows"][1]["y_selection"].get() == "energy_two"
    second_series = controls["xy_series_rows"][1]
    second_series["node_selector"].current(1)
    second_series["node_selector"].event_generate(
        "<<ComboboxSelected>>", when="now"
    )
    tk_root.update()
    assert tuple(second_series["x_selector"]["values"]) == (
        "other_x",
        "other_y",
    )
    assert second_series["x_selection"].get() == "other_x"
    assert second_series["y_selection"].get() == "other_y"
    second_series["remove_button"].invoke()
    assert len(controls["xy_series_rows"]) == 1
    assert controls["xy_series_rows"][0]["remove_button"].cget("state") == "disabled"
    controls["xy_add_series_button"].invoke()
    second_series = controls["xy_series_rows"][1]
    second_series["node_selector"].current(1)
    second_series["node_selector"].event_generate("<<ComboboxSelected>>", when="now")
    tk_root.update()
    controls["xy_regression_by_series"].set(True)
    controls["xy_standard_deviation_filter"].set(True)
    controls["xy_standard_deviations"].set(4)
    controls["xy_x_axis_label"].set("Coverage / ML")
    controls["xy_y_axis_label"].set("Energy / eV")
    controls["figure_width"].set("7.5")
    controls["figure_height"].set("5.5")
    controls["save_button"].invoke()
    config = app.graph.views["xy"].parameters["config"]
    assert config["regression_by_series"] is True
    assert config["standard_deviation_filter"] is True
    assert config["standard_deviations"] == 4
    assert config["x_axis_label"] == "Coverage / ML"
    assert config["y_axis_label"] == "Energy / eV"
    assert config["figure_width"] == 7.5
    assert config["figure_height"] == 5.5
    assert app.graph.views["xy"].source_nodes == ("source", "second")
    xy_window.destroy()


def _v1_project(tmp_path: Path) -> Path:
    data_path = tmp_path / "workflow.h5"
    _write_snapshot_hdf(data_path, {"source": pd.DataFrame({"A": [1, 2], "B": [10, 20]})})
    project = tmp_path / "workflow.json"
    project.write_text(
        json.dumps(
            {
                "format": "onepiece-dataframe-workbench-v1",
                "nodes": [
                    {"id": "source", "name": "Source", "x": 40, "y": 40},
                    {"id": "result", "name": "Result", "x": 300, "y": 40},
                ],
                "edges": [
                    {
                        "id": "calculate",
                        "source_nodes": ["source"],
                        "target_node": "result",
                        "operation": "columns.calculate",
                        "parameters": {"expressions": {"C": "A + B"}},
                        "label": "Calculate C",
                    }
                ],
                "snapshot_nodes": ["source"],
                "data_file": data_path.name,
                "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return project


@pytest.mark.ui
def test_v2_edges_are_labeled_clickable_and_editable(tmp_path: Path, tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root, path=_v1_project(tmp_path))
    tk_root.update()

    edge_items = app.canvas.find_withtag("edge:calculate")
    assert edge_items
    assert app.canvas.tag_bind("edge:calculate", "<Button-1>")
    assert app.canvas.tag_bind("edge:calculate", "<Double-Button-1>")
    assert app.canvas.tag_bind("edge:calculate", "<Button-3>")
    assert app.canvas.tag_bind("node:source", "<Button-3>")
    assert "Calculate C" in {
        app.canvas.itemcget(item, "text")
        for item in edge_items
        if app.canvas.type(item) == "text"
    }

    app.select_edge("calculate")
    assert app.selected_edge == "calculate"
    assert app.selected_node == "result"
    assert app._inspector_visible
    assert app.edit_operation_button.winfo_ismapped()
    assert not app.transform_selected_button.winfo_ismapped()
    assert not app.rename_selected_button.winfo_ismapped()
    assert "Edge ID: calculate" in app.inspector_text.get("1.0", "end")
    assert "Edge overview" in app.networkx_text.get("1.0", "end")
    app._show_networkx_node_info("result", "ancestors")
    assert "source" in app.networkx_text.get("1.0", "end")
    assert app.details_notebook.select() == str(app.network_tab)
    app._show_networkx_edge_info("calculate", "upstream")
    assert "source" in app.networkx_text.get("1.0", "end")

    app.edit_selected_operation()
    controls = app._last_edge_editor_controls
    assert controls is not None
    controls["label"].set("Subtract B from A")
    editor = controls["parameters"]
    editor.delete("1.0", "end")
    editor.insert("1.0", json.dumps({"expressions": {"C": "A - B"}}))
    controls["apply_button"].invoke()

    assert app.graph.edges["calculate"].label == "Subtract B from A"
    assert app.graph.edges["calculate"].parameters == {
        "expressions": {"C": "A - B"}
    }
    assert app.selected_edge == "calculate"


@pytest.mark.ui
def test_v2_layer_count_dialog_uses_hybrid_backend_defaults(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.selected_node = "source"

    app.add_operation("structures.layer_count")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    parameters = json.loads(controls["parameters"].get("1.0", "end"))

    assert parameters["use_label_fast_path"] is True
    assert parameters["name_column"] == "Name"
    assert parameters["path_column"] == "Path"
    assert parameters["atom_count_column"] == "natoms"
    controls["window"].destroy()


@pytest.mark.ui
def test_v2_alloy_symmetry_operation_is_available_without_custom_ui(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.selected_node = "source"

    app.add_operation("structures.in_plane_alloy_symmetry")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    parameters = json.loads(controls["parameters"].get("1.0", "end"))

    assert parameters["structure_column"] == "struc"
    assert parameters["host"] == "Ni"
    assert parameters["modifier"] == "Ga"
    assert parameters["facet"] == "100"
    assert parameters["use_label_fast_path"] is True
    controls["window"].destroy()


@pytest.mark.ui
def test_v2_merge_dialog_selects_second_dataframe_explicitly(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "left": DataFrameNode("left", "Left", is_root=True),
            "right": DataFrameNode("right", "Right", is_root=True),
        }
    )
    app.selected_node = "left"

    app.add_operation("frames.merge")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    assert controls["sources"].get() == "left"
    assert controls["second_source"].get() == "right"
    assert tuple(controls["second_source_selector"]["values"]) == ("left", "right")
    controls["target"].set("merged")
    controls["add_button"].invoke()

    edge = next(edge for edge in app.graph.edges.values() if edge.target_node == "merged")
    assert edge.operation_id == "frames.merge"
    assert edge.source_nodes == ("left", "right")


@pytest.mark.ui
def test_v2_coordinate_matched_bader_operation_exposes_all_parameters(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.selected_node = "source"

    app.add_operation("charges.element_average_bader_by_coordinates")
    controls = app._last_operation_dialog_controls
    assert controls is not None
    parameters = json.loads(controls["parameters"].get("1.0", "end"))

    assert parameters == {
        "structure_column": "struc",
        "coordinates_column": "acf_coordinates_A",
        "population_column": "integrated_electron_populations",
        "source_column": "charge_source_used",
        "required_source": "acf",
        "valence_electrons": {
            "Al": 3.0,
            "C": 4.0,
            "Ca": 8.0,
            "Cu": 11.0,
            "Ga": 3.0,
            "H": 1.0,
            "K": 7.0,
            "Mg": 2.0,
            "N": 5.0,
            "Na": 1.0,
            "Ni": 10.0,
            "O": 6.0,
            "Zn": 12.0,
        },
        "column_template": "average_{element}_Bader_charge_e",
    }
    controls["window"].destroy()


@pytest.mark.ui
def test_v2_ui_traces_executes_and_saves_backend_graph(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _v1_project(tmp_path)
    app = DataFrameWorkbenchV2(tk_root, path=project)

    assert tk_root.title() == f"OnePiece — {project.name}"
    assert set(app.graph.nodes) == {"source", "result"}
    assert app.graph.validation_issues(app.registry) == ()
    assert set(app.executor.frames) == {"source"}

    app.run_all()
    deadline = time.monotonic() + 10
    while app._run_thread is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)
    assert app._run_thread is None
    assert app.executor.frames["result"]["C"].tolist() == [11, 22]
    app.select_node("result")
    tk_root.update()
    assert app._table_handle is not None
    assert app._table_handle.node_id == "result"
    assert app._table_handle.row_count == len(app.executor.frames["result"])
    table_deadline = time.monotonic() + 5
    while (
        app.table_summary.cget("text") == "Loading visible rows…"
        and time.monotonic() < table_deadline
    ):
        tk_root.update()
        time.sleep(0.01)
    assert app.table_summary.cget("text").startswith("Showing rows 1–2 of 2")
    assert {"A", "B", "C"} <= set(app.table["columns"])
    assert len(app.node_list.get(0, "end")) == 2
    target = tmp_path / "saved.onepiece-v2.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(target))

    app.save_project()
    assert tk_root.title() == f"OnePiece — {target.name}"

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["format"] == "onepiece-dataframe-workbench-v2"
    assert payload["snapshot_nodes"] == ["source"]
    assert payload["materialized_nodes"] == []
    assert payload["materialization_policy"] == "roots_only"
    assert "auto_save_materialized_frames" not in payload
    assert target.with_suffix(".h5").is_file()

    reopened = DataFrameWorkbenchV2(tk_root, path=target)
    assert tk_root.title() == f"OnePiece — {target.name}"
    assert set(reopened.executor.frames) == {"source"}
    assert reopened.executor.records == {}


@pytest.mark.ui
def test_v2_run_all_does_not_persist_materialized_frames(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _v1_project(tmp_path)
    target = tmp_path / "autosave.onepiece-v2.json"
    app = DataFrameWorkbenchV2(tk_root, path=source)
    app.project_path = target

    app.run_all()
    deadline = time.monotonic() + 10
    while app._run_thread is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)

    assert not target.exists()
    assert app.executor.frames["result"]["C"].tolist() == [11, 22]


@pytest.mark.ui
def test_v2_run_all_checkpoints_workflow_with_multiple_roots(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    left = pd.DataFrame({"Name": ["left-1", "left-2"], "id": [1, 2], "value": [3.0, 4.0]})
    right = pd.DataFrame({"Name": ["right-1", "right-2"], "id": [1, 2], "kind": ["a", "b"]})
    app.graph = DataFrameGraph(
        nodes={
            "left": DataFrameNode("left", "Left", is_root=True),
            "right": DataFrameNode("right", "Right", is_root=True),
            "merged": DataFrameNode("merged", "Merged"),
        },
        edges={
            "merge": DataFrameEdge(
                "merge",
                ("left", "right"),
                "merged",
                "frames.merge",
                {"on": "id", "how": "left", "validate": "many_to_one"},
            )
        },
    )
    app.source_frames = {"left": left, "right": right}
    app.executor.set_root("left", left)
    app.executor.set_root("right", right)
    project = tmp_path / "multiple-roots.json"
    assert app._save_project_to(project)
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )

    app.run_all()
    deadline = time.monotonic() + 10
    while app._run_thread is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)

    assert app._run_thread is None
    assert errors == []
    assert app.executor.frames["merged"][["id", "value", "kind"]].to_dict("records") == [
        {"id": 1, "value": 3.0, "kind": "a"},
        {"id": 2, "value": 4.0, "kind": "b"},
    ]
    assert "merged" in app._valid_cached_nodes
    assert app._node_delta_files["merged"].is_file()

    def fail_dialog(title: str, message: str, **_kwargs: object) -> None:
        pytest.fail(f"Unexpected Tk dialog {title!r}: {message}")

    monkeypatch.setattr("tkinter.messagebox.showerror", fail_dialog)
    app.graph = DataFrameGraph(
        nodes=app.graph.nodes,
        edges=app.graph.edges,
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_fixed_temperature",
                {"config": {"node_id": "source"}},
                "CuZn fixed-temperature phase diagram",
            )
        },
    )
    app.refresh()
    assert app.graph_list.get_children() == ("phase",)
    assert app.graph_gallery_content.winfo_children()
    assert app.canvas.find_withtag("view-link:phase")

    window = app.open_view("phase")
    tk_root.update()
    controls = app._last_view_controls
    assert controls is not None
    assert controls["export_name"].get() == "phase.pdf"
    assert controls["invert_x_axis"].get() is True
    assert controls["x_axis_label"].get() == r"$p(H_2O)/p(H_2)$"
    assert controls["colorbar_label"].get() == "alloy %"
    assert controls["phase_label_rotation"].get() == 90.0
    assert controls["temperature"].get() == "500"
    assert controls["color_column"].get() == "alloy_percent"
    assert controls["color_min"].get() == "0"
    assert controls["color_max"].get() == "100"
    assert controls["conversion_one"].get() == "1"
    assert controls["conversion_two"].get() == "10"
    assert controls["font_sizes"]["plot_labels"].get() == 10
    assert controls["font_sizes"]["title"].get() == 12
    assert float(controls["font_scales"]["title"].cget("from")) == 1
    assert float(controls["font_scales"]["title"].cget("to")) == 40
    assert str(controls["render_button"]["state"]) == "normal"
    controls["export_name"].set("CuZn_bulk_and_surfaces_at_500K")
    controls["invert_x_axis"].set(False)
    controls["x_axis_label"].set("custom pressure label")
    controls["colorbar_label"].set("alloy %")
    controls["phase_label_rotation"].set(75.0)
    controls["temperature"].set("525")
    controls["color_min"].set("10")
    controls["color_max"].set("90")
    controls["color_column"].set("coverage_percent")
    controls["conversion_one"].set("2")
    controls["font_sizes"]["legend"].set(11)
    controls["save_button"].invoke()
    tk_root.update()

    assert app.graph.views["phase"].parameters["config"]["export_name"] == (
        "CuZn_bulk_and_surfaces_at_500K.pdf"
    )
    assert app.graph.views["phase"].parameters["config"]["invert_x_axis"] is False
    assert app.graph.views["phase"].parameters["config"]["x_axis_label"] == (
        "custom pressure label"
    )
    assert app.graph.views["phase"].parameters["config"]["colorbar_label"] == "alloy %"
    assert app.graph.views["phase"].parameters["config"]["phase_label_rotation"] == 75.0
    assert app.graph.views["phase"].parameters["config"]["temperature"] == "525"
    assert app.graph.views["phase"].parameters["config"]["color_column"] == "coverage_percent"
    assert app.graph.views["phase"].parameters["config"]["conversion_one"] == "2"
    assert app.graph.views["phase"].parameters["config"]["font_sizes"]["legend"] == 11
    assert "CuZn_bulk_and_surfaces_at_500K.pdf" in controls["note"].get()

    target = tmp_path / "named-view.onepiece-v2.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(target))
    app.save_project()
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["views"][0]["parameters"]["config"]["export_name"] == (
        "CuZn_bulk_and_surfaces_at_500K.pdf"
    )
    assert payload["views"][0]["parameters"]["config"]["invert_x_axis"] is False
    window.destroy()


@pytest.mark.ui
def test_phase_temperature_view_persists_legend_columns(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_temperature",
                {"config": {"node_id": "source", "export_name": "phase.pdf"}},
                "Phase",
            )
        },
    )
    app.refresh()
    window = app.open_view("phase")
    tk_root.update()
    controls = app._last_view_controls
    notebook = controls["settings_notebook"]
    assert [notebook.tab(tab_id, "text") for tab_id in notebook.tabs()] == [
        "Setup",
        "Appearance",
        "Legend",
        "Preview & export",
    ]
    assert notebook.select() == str(controls["setup_tab"])
    assert controls["legend_ncol"].get() == 3
    assert controls["expression"].get() == "phase_expression"
    assert controls["legend_label"].get() == "Name"
    assert controls["temperature_min"].get() == "400"
    assert controls["displayed_ratio"].get() == "h2_over_h2o"
    assert controls["scientific_preset"] == "methanol"
    assert controls["scientific_controls_locked"] is False
    assert controls["color_min"].get() == "0"
    assert controls["color_max"].get() == "100"
    controls["legend_ncol"].set(4)
    controls["temperature_min"].set("350")
    controls["displayed_ratio"].set("h2o_over_h2")
    controls["font_sizes"]["ticks"].set(12)
    controls["color_min"].set("5")
    controls["color_max"].set("95")
    controls["save_button"].invoke()
    tk_root.update()
    assert app.graph.views["phase"].parameters["config"]["legend_ncol"] == 4
    assert app.graph.views["phase"].parameters["config"]["temperature_min"] == "350"
    assert app.graph.views["phase"].parameters["config"]["displayed_ratio"] == "h2o_over_h2"
    assert app.graph.views["phase"].parameters["config"]["font_sizes"]["ticks"] == 12
    assert app.graph.views["phase"].parameters["config"]["color_min"] == 5.0
    assert app.graph.views["phase"].parameters["config"]["color_max"] == 95.0
    window.destroy()


@pytest.mark.ui
def test_other_operating_conditions_persists_editable_reservoir_axis(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_operating_conditions",
                {
                    "config": {
                        "node_id": "source",
                        "scientific_preset": "custom",
                        "source_ratio_symbol": "p_N2_over_p_H2",
                        "ratio_numerator_label": "N2",
                        "ratio_denominator_label": "H2",
                        "displayed_ratio": "source_ratio",
                    }
                },
                "Other operating conditions",
            )
        },
    )
    app.refresh()
    window = app.open_view("phase")
    tk_root.update()
    controls = app._last_view_controls

    assert controls["scientific_preset"] == "custom"
    assert controls["scientific_controls_locked"] is False
    assert controls["source_ratio_symbol"].get() == "p_N2_over_p_H2"
    controls["ratio_numerator_label"].set("NH3")
    controls["ratio_denominator_label"].set("N2")
    controls["displayed_ratio"].set("inverse_ratio")
    controls["save_button"].invoke()
    tk_root.update()

    config = app.graph.views["phase"].parameters["config"]
    assert config["ratio_numerator_label"] == "NH3"
    assert config["ratio_denominator_label"] == "N2"
    assert config["displayed_ratio"] == "inverse_ratio"
    window.destroy()


@pytest.mark.ui
def test_operating_conditions_dialog_updates_columns_and_creates_view(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "first": DataFrameNode("first", "First", is_root=True),
            "second": DataFrameNode("second", "Second", is_root=True),
        }
    )
    app.executor.set_root(
        "first",
        pd.DataFrame({"Name": ["a"], "first_expression": ["0"], "label": ["A"]}),
    )
    app.executor.set_root(
        "second",
        pd.DataFrame(
            {
                "Name": ["b"],
                "phase_expression": ["0.1 + T"],
                "coverage": [0.5],
            }
        ),
    )
    app.selected_node = "first"
    opened: list[str] = []
    monkeypatch.setattr(app, "open_view", lambda view_id: opened.append(view_id))
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda title, message, **_kwargs: pytest.fail(f"{title}: {message}"),
    )

    app.create_operating_conditions_view()
    tk_root.update()
    controls = app._last_operating_conditions_controls
    assert "first_expression" in controls["expression_selector"].cget("values")

    controls["source_node"].set("second")
    controls["source_selector"].event_generate("<<ComboboxSelected>>")
    tk_root.update()
    assert "phase_expression" in controls["expression_selector"].cget("values")
    assert "coverage" not in controls["expression_selector"].cget("values")
    assert "coverage" in controls["color_selector"].cget("values")
    assert "phase_expression" not in controls["color_selector"].cget("values")
    assert controls["expression"].get() == "phase_expression"
    controls["legend_label"].set("Name")
    controls["color_column"].set("coverage")
    controls["color_min"].set("0")
    controls["color_max"].set("1")
    controls["figure_width"].set("1000")
    controls["figure_height"].set("700")
    controls["source_ratio_symbol"].set("p_N2_over_p_H2")
    controls["help_bindings"][0]._show()
    assert "Title stored" in controls["explanation"].get()
    controls["help_bindings"][0]._hide()
    controls["create_button"].invoke()
    tk_root.update()

    created = next(iter(app.graph.views.values()))
    assert created.view_type == "phase_operating_conditions"
    assert created.source_nodes == ("second",)
    assert created.parameters["config"]["source_ratio_symbol"] == "p_N2_over_p_H2"
    assert created.parameters["config"]["color_min"] == 0.0
    assert created.parameters["config"]["color_max"] == 1.0
    assert created.parameters["config"]["figure_width"] == 1000.0
    assert created.parameters["config"]["figure_height"] == 700.0
    assert opened == [created.id]


@pytest.mark.ui
def test_run_all_graphs_requires_images_directory_and_exports_pdf(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.project_path = tmp_path / "workflow.json"
    frame = pd.DataFrame(
        {
            "Name": ["calc-a", "calc-b"],
            "state_order": [0, 1],
            "reaction_state": ["CO2", "HCOO"],
            "rxnE": [0.0, -0.5],
            "surface_ref_name": ["surface-a", "surface-a"],
        }
    )
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "result": DataFrameNode("result", "Result"),
        },
        edges={
            "sort": DataFrameEdge(
                "sort", ("source",), "result", "rows.sort", {"by": ["state_order"]}
            )
        },
        views={
            "profile": ViewSpec(
                "profile",
                ("result",),
                "reaction_profile",
                {"config": {"node_id": "result", "export_name": "profile.png"}},
                "Profile",
            )
        },
    )
    app.source_frames = {"source": frame}
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda title, message, **_kwargs: errors.append((title, message)),
    )

    app.run_graphs_button.invoke()

    assert errors == [
        (
            "Images folder does not exist",
            f"The workspace images folder does not exist:\n{tmp_path / 'images'}",
        )
    ]
    assert app._run_thread is None

    errors.clear()
    (tmp_path / "images").mkdir()
    app.run_graphs_button.invoke()
    deadline = time.monotonic() + 10
    while app._run_thread is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)

    exported = tmp_path / "images" / "profile.pdf"
    assert app._run_thread is None
    assert errors == []
    assert exported.read_bytes().startswith(b"%PDF")
    assert "Export all graphs complete: saved 1 PDF(s)" in app.status.get()
    assert "profile" in app._graph_gallery_images
    assert app._graph_gallery_preview_labels["profile"].cget("text") == ""
    payload = json.loads(app.project_path.read_text(encoding="utf-8"))
    assert payload["materialized_nodes"] == ["result"]
    assert payload["materialization_policy"] == "name_indexed_column_delta_cache_v1"
    assert set(payload["materialization_keys"]) == {"source", "result"}
    manifest_path = tmp_path / payload["asset_manifest_file"]
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "dataframe\tresult\tworkflow.h5\t-\t" in manifest_text
    assert "edge\tsort\tresult\t-\t" in manifest_text
    assert "graph\tprofile\timages/profile.pdf\timages/profile.preview.png\t" in manifest_text
    assert (tmp_path / "images" / "profile.preview.png").is_file()

    reopened = DataFrameWorkbenchV2(tk_root, path=app.project_path)
    assert "profile" in reopened._loaded_graph_files
    assert "profile" not in reopened._graph_gallery_images
    reopened.graph_list.selection_set("profile")
    reopened._graph_list_selected()
    assert "profile" in reopened._graph_gallery_images


@pytest.mark.ui
def test_rendered_graph_window_exports_existing_matplotlib_figure_as_svg_and_pdf(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.figure import Figure

    app = DataFrameWorkbenchV2(tk_root)
    figure = Figure(figsize=(3, 2))
    axis = figure.add_subplot(111)
    axis.plot([0, 1], [0, 1])
    target = tmp_path / "chosen-name.svg"
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename",
        lambda **_kwargs: str(target),
    )

    window = app._new_figure_window("NiGa phase graph", figure)
    tk_root.update()
    controls = app._last_figure_controls
    assert controls is not None
    controls["export_svg_button"].invoke()
    tk_root.update()

    assert target.read_text(encoding="utf-8").lstrip().startswith("<?xml")
    assert app.status.get() == "Exported graph SVG: chosen-name.svg"
    pdf_target = tmp_path / "chosen-name.pdf"
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename",
        lambda **_kwargs: str(pdf_target),
    )
    controls["export_pdf_button"].invoke()
    tk_root.update()
    assert pdf_target.read_bytes().startswith(b"%PDF")
    assert app.status.get() == "Exported graph PDF: chosen-name.pdf"
    png_target = tmp_path / "chosen-name.png"
    expected_pixels = tuple(round(value) for value in figure.bbox.size)
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename",
        lambda **_kwargs: str(png_target),
    )
    controls["export_png_button"].invoke()
    tk_root.update()
    from PIL import Image

    with Image.open(png_target) as exported:
        assert exported.size == expected_pixels
    assert app.status.get() == "Exported graph PNG: chosen-name.png"
    window.destroy()


@pytest.mark.ui
def test_v2_canvas_has_workbench_navigation_and_draggable_nodes(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True, x=100, y=100)}
    )
    app.executor.set_root("source", pd.DataFrame({"Name": ["sample"]}))
    app.refresh()
    tk_root.update()

    assert not app._inspector_visible
    app.select_node("source")
    tk_root.update()

    assert app.canvas.bind("<MouseWheel>")
    assert app.canvas.bind("<Shift-MouseWheel>")
    assert app.canvas.bind("<Control-MouseWheel>")
    assert app.canvas.bind("<Command-MouseWheel>")
    app.zoom_in()
    assert app._canvas_zoom > 1.0
    assert app.canvas_zoom_text.get().endswith("%")
    assert app.transform_selected_button.winfo_ismapped()
    assert not app.run_until_button.winfo_ismapped()
    assert app.rename_selected_button.winfo_ismapped()
    assert app.export_selected_button.winfo_ismapped()
    assert app.export_calculation_bundle_button.winfo_ismapped()

    app.clear_canvas_selection()
    tk_root.update()
    assert app.selected_node is None
    assert app.selected_edge is None
    assert not app._inspector_visible

    class Event:
        x = 100
        y = 100

    app._node_drag_start(Event(), "source")
    Event.x = 140
    Event.y = 125
    app._node_drag_move(Event(), "source")
    app._node_drag_end(Event(), "source")
    assert app.graph.nodes["source"].x > 100
    assert app.graph.nodes["source"].y > 100


@pytest.mark.ui
def test_v2_canvas_click_selects_dataframe_and_populates_table(tmp_path: Path, tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root, path=_v1_project(tmp_path))
    tk_root.update()
    source_box = app.canvas.bbox("node:source")
    assert source_box is not None
    x = (source_box[0] + source_box[2]) // 2
    y = (source_box[1] + source_box[3]) // 2

    app.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
    app.canvas.event_generate("<ButtonRelease-1>", x=x, y=y)
    tk_root.update()

    assert app.selected_node == "source"
    assert app._table_handle is not None
    assert app._table_handle.node_id == "source"
    assert app.details_notebook.select() == str(app.table_tab)
    assert app.table_view_status.get() != "Select a DataFrame"


@pytest.mark.ui
def test_v2_unmaterialized_selection_names_node_in_table_status(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(nodes={"result": DataFrameNode("result", "Result")})
    app.refresh()

    app.select_node("result")

    assert app.selected_node == "result"
    assert app.table_view_status.get() == "Result is not materialized"


@pytest.mark.ui
def test_v2_canvas_uses_networkx_layout_without_exposing_legacy_selector(
    tk_root,
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True, x=700, y=500),
            "result": DataFrameNode("result", "Result", x=50, y=40),
        },
        edges={
            "calculate": DataFrameEdge(
                "calculate", ("source",), "result", "columns.calculate"
            )
        },
    )

    app.refresh()
    tk_root.update()
    assert app.canvas_layout_mode.get() == "Layered (NetworkX)"
    source_box = app.canvas.bbox("node:source")
    result_box = app.canvas.bbox("node:result")
    assert source_box is not None and result_box is not None
    assert source_box[0] < result_box[0]
    assert not hasattr(app, "canvas_layout_picker")


@pytest.mark.ui
def test_v2_canvas_marks_visible_target_green_without_full_redraw(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "result": DataFrameNode("result", "Result"),
        },
        edges={
            "calculate": DataFrameEdge(
                "calculate", ("source",), "result", "columns.calculate"
            )
        },
    )
    app.refresh()
    tk_root.update()

    app._mark_edge_target_materialized("calculate")

    fills = {
        app.canvas.itemcget(item, "fill")
        for item in app.canvas.find_withtag("node-fill:result")
        if app.canvas.type(item) == "rectangle"
    }
    assert fills == {"#dcfce7"}


@pytest.mark.ui
def test_v2_canvas_pan_and_selection_reuse_retained_vector_items(tk_root, monkeypatch) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "result": DataFrameNode("result", "Result"),
        },
        edges={
            "calculate": DataFrameEdge(
                "calculate", ("source",), "result", "columns.calculate"
            )
        },
    )
    app.executor.set_root("source", pd.DataFrame({"A": [1]}))
    app.refresh()
    tk_root.update()
    redraws: list[object] = []
    monkeypatch.setattr(app, "_draw_trace", lambda trace: redraws.append(trace))

    app.select_node("source")
    app.select_edge("calculate")
    app._canvas_scroll_pixels(10.0, 10.0)

    assert redraws == []


@pytest.mark.ui
def test_root_action_creates_one_coloured_atomic_frame_below_source(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True, x=100, y=100)}
    )
    structures = [
        Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)]),
        Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)]),
    ]
    structures[0].set_array("magmoms", pd.array([0.0, 0.5]).to_numpy())
    app.executor.set_root(
        "source",
        pd.DataFrame(
            {
                "Name": ["calc-a", "calc-b"],
                "struc": structures,
                "integrated_electron_populations": [[10.9, 9.8], [11.1, 10.2]],
                "atomic_charges": [[0.1, 0.2], [-0.1, -0.2]],
                "charge_source_used": ["acf", "acf"],
            }
        ),
    )
    run_targets: list[str] = []
    monkeypatch.setattr(app, "run_until_selected", lambda: run_targets.append(app.selected_node))

    app.select_node("source")
    tk_root.update()
    assert app.create_atomic_frame_button.winfo_ismapped()
    assert app.create_atomic_frame_button.cget("text") == "Create AtomicFrame"

    app.create_or_open_atomic_frame()
    tk_root.update()

    atom_edges = [
        edge
        for edge in app.graph.edges.values()
        if edge.operation_id == "structures.atom_table"
    ]
    assert len(atom_edges) == 1
    edge = atom_edges[0]
    atom_node = app.graph.nodes[edge.target_node]
    assert edge.label == "Atomic information"
    assert atom_node.x == app.graph.nodes["source"].x
    assert atom_node.y == app.graph.nodes["source"].y + 150
    assert run_targets == [edge.target_node]

    node_items = app.canvas.find_withtag(f"node:{edge.target_node}")
    assert any(app.canvas.itemcget(item, "fill") == "#ede9fe" for item in node_items)
    line_items = [
        item
        for item in app.canvas.find_withtag(f"edge:{edge.id}")
        if app.canvas.type(item) == "line"
    ]
    assert len(line_items) == 1
    x1, _y1, x2, _y2 = app.canvas.coords(line_items[0])
    assert x1 == x2

    app.select_node("source")
    assert app.create_atomic_frame_button.cget("text") == "Open AtomicFrame"
    app.create_or_open_atomic_frame()
    assert app.selected_node == edge.target_node
    assert len(
        [
            candidate
            for candidate in app.graph.edges.values()
            if candidate.operation_id == "structures.atom_table"
        ]
    ) == 1


@pytest.mark.ui
def test_v2_table_fetches_only_visible_row_window(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.executor.set_root("source", pd.DataFrame({"value": range(500)}))
    requests: list[tuple[int, int]] = []
    original_slice = app.frame_access.slice

    def record_slice(
        node_id,
        *,
        revision_id,
        row_start=0,
        row_count=1000,
        sort_keys=(),
        contains_filter=None,
    ):
        requests.append((row_start, row_count))
        return original_slice(
            node_id,
            revision_id=revision_id,
            row_start=row_start,
            row_count=row_count,
            sort_keys=sort_keys,
            contains_filter=contains_filter,
        )

    monkeypatch.setattr(app.frame_access, "slice", record_slice)
    app.select_node("source")
    tk_root.update()

    visible_rows = app._visible_table_rows()
    assert requests
    assert requests[-1][1] <= visible_rows
    assert len(app.table.get_children()) <= visible_rows

    app._table_yview("moveto", 0.5)
    assert requests[-1][0] > 0
    assert requests[-1][1] <= visible_rows
    assert "of 500" in app.table_summary.cget("text")

    graph_before = app.graph
    revision_before = app.frame_access.handle("source").revision_id
    app._toggle_table_sort("value")
    app.table_filter_column.set("value")
    app.table_filter_text.set("49")
    app.table_filter_button.invoke()
    tk_root.update()

    state = app._table_view_states["source"]
    assert state.sort_column == "value"
    assert state.filter_column == "value"
    assert state.filter_text == "49"
    assert "matching 500 source rows" in app.table_summary.cget("text")
    assert "15 matches" in app.table_view_status.get()
    assert "View filter applied: 15 matching rows" in app.status.get()
    assert app.graph == graph_before
    assert app.frame_access.handle("source").revision_id == revision_before


@pytest.mark.ui
def test_v2_table_columns_dialog_selects_multiple_columns_without_modifiers(
    tk_root,
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.executor.set_root(
        "source",
        pd.DataFrame({"Name": ["Ni"], "E": [-1.0], "alloy_percent": [0.0]}),
    )
    app.select_node("source")
    tk_root.update()

    app.table_columns_button.invoke()
    controls = app._last_visible_columns_dialog_controls
    assert controls is not None
    controls["none_button"].invoke()
    variables = controls["column_variables"]
    variables["Name"].set(True)
    variables["alloy_percent"].set(True)
    controls["apply_button"].invoke()
    tk_root.update()

    assert app._table_view_states["source"].visible_columns == (
        "Name",
        "alloy_percent",
    )
    assert tuple(app.table.cget("columns")) == ("Name", "alloy_percent")


@pytest.mark.ui
def test_v2_loads_schema_before_lazy_table_values(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)}
    )
    app.executor.set_root("source", pd.DataFrame({"value": range(100)}))
    requests: list[str] = []
    original_slice = app.frame_access.slice

    def record_slice(node_id, **kwargs):
        requests.append(node_id)
        return original_slice(node_id, **kwargs)

    monkeypatch.setattr(app.frame_access, "slice", record_slice)
    app.details_notebook.select(1)  # Schema
    tk_root.update()
    app.select_node("source")
    tk_root.update()

    assert requests == []
    assert "value\tint" in app.schema_text.get("1.0", "end")
    assert "table values load when visible" in app.table_summary.cget("text")

    app.details_notebook.select(app.table_tab)
    tk_root.update()
    assert requests == ["source"]
    assert app.table.get_children()


@pytest.mark.ui
def test_v2_multi_operation_run_progress_window(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app._run_label = "Run until here"

    app._open_run_progress("Run until here", 4)
    tk_root.update()

    assert app._run_progress_window is not None
    assert app._run_progress_window.winfo_exists()
    assert app._run_progress_window.title() == "Run until here progress"
    assert app._run_progress_close_button.instate(("disabled",))
    app.progress.set(50.0)
    app.progress_text.set("2/4 operations")
    app._run_progress_current.set("Running: Calculate alloy percent")
    tk_root.update()
    assert app._run_progress_current.get() == "Running: Calculate alloy percent"

    app._finish_run_progress(failed=False)
    tk_root.update()
    assert app._run_progress_heading.cget("text") == "Run until here complete"
    assert not app._run_progress_close_button.instate(("disabled",))
    app._run_progress_window.destroy()


@pytest.mark.ui
def test_v2_canvas_zoom_preserves_viewport_center(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "near": DataFrameNode("near", "Near", is_root=True, x=100, y=100),
            "far": DataFrameNode("far", "Far", is_root=True, x=2400, y=1800),
        }
    )
    app.refresh()
    tk_root.update()
    app.canvas.xview_moveto(0.45)
    app.canvas.yview_moveto(0.45)
    before = (
        app.canvas.canvasx(app.canvas.winfo_width() / 2) / app._canvas_zoom,
        app.canvas.canvasy(app.canvas.winfo_height() / 2) / app._canvas_zoom,
    )

    app.zoom_in()
    tk_root.update()
    after = (
        app.canvas.canvasx(app.canvas.winfo_width() / 2) / app._canvas_zoom,
        app.canvas.canvasy(app.canvas.winfo_height() / 2) / app._canvas_zoom,
    )

    assert after == pytest.approx(before, abs=3.0)


@pytest.mark.ui
def test_v2_canvas_accepts_high_resolution_trackpad_gestures(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    scrolls: list[tuple[float, float]] = []
    zooms: list[float] = []
    monkeypatch.setattr(
        "onepiece_studio.dataframe_workbench_v2.sys.platform", "darwin"
    )
    monkeypatch.setattr(
        app,
        "_canvas_scroll_pixels",
        lambda dx, dy: scrolls.append((dx, dy)),
    )
    monkeypatch.setattr(app, "_set_canvas_zoom", lambda value: zooms.append(value))

    class Event:
        delta = 0.25
        num = 0

    assert app._canvas_scroll_vertical(Event()) == "break"
    assert scrolls == [(0.0, -0.5)]
    assert app._canvas_scroll_horizontal(Event()) == "break"
    assert scrolls[-1] == (-0.5, 0.0)

    assert app._canvas_zoom_wheel(Event()) == "break"
    assert zooms[-1] > app._canvas_zoom

    Event.magnification = -0.1
    assert app._canvas_magnify(Event()) == "break"
    assert zooms[-1] < app._canvas_zoom


@pytest.mark.ui
def test_v2_routes_mac_trackpad_scrolling_through_graph_gallery_children(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    calls: list[tuple[str, int, str]] = []

    class Target:
        def xview_scroll(self, units, kind):
            calls.append(("x", units, kind))

        def yview_scroll(self, units, kind):
            calls.append(("y", units, kind))

    target = Target()
    app._scroll_routes[str(app.graph_gallery_content)] = (target, target)
    child = ttk.Label(app.graph_gallery_content, text="Graph preview")
    child.pack()
    monkeypatch.setattr(
        "onepiece_studio.dataframe_workbench_v2.sys.platform", "darwin"
    )

    class Event:
        widget = child
        delta = -1.0
        num = 0

    assert app._global_scroll_vertical(Event()) == "break"
    assert app._global_scroll_horizontal(Event()) == "break"
    assert calls == [("y", 1, "units"), ("x", 1, "units")]


@pytest.mark.ui
def test_v2_table_routes_horizontal_trackpad_without_loading_rows(
    tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    calls: list[tuple[int, str]] = []
    monkeypatch.setattr(
        "onepiece_studio.dataframe_workbench_v2.sys.platform", "darwin"
    )
    monkeypatch.setattr(
        app.table,
        "xview_scroll",
        lambda units, kind: calls.append((units, kind)),
    )

    class Event:
        delta = -1.0
        num = 0

    assert app._table_horizontal_mousewheel(Event()) == "break"
    assert calls == [(1, "units")]


@pytest.mark.ui
def test_render_view_runs_missing_upstream_and_embeds_in_same_window(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.figure import Figure

    app = DataFrameWorkbenchV2(tk_root, path=_v1_project(tmp_path))
    app.graph = DataFrameGraph(
        nodes=app.graph.nodes,
        edges=app.graph.edges,
        views={
            "graph": ViewSpec(
                "graph",
                ("result",),
                "reaction_profile",
                {"config": {"node_id": "result", "export_name": "graph.pdf"}},
                "Generated graph",
            )
        },
    )
    figure_calls: list[str] = []

    def make_figure(requested_view_id: str) -> Figure:
        figure_calls.append(requested_view_id)
        return Figure(figsize=(3, 2))

    monkeypatch.setattr(app, "_figure_for_view", make_figure)
    app.refresh()
    window = app.open_view("graph")
    assert app.open_view("graph") is window
    controls = app._last_view_controls
    assert controls["export_base_data_button"].cget("text") == "Export base data"
    controls["font_sizes"]["legend"].set(17)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)
    assert "result" not in app.executor.frames
    assert not controls["plot_host"].winfo_children()
    assert "Click Render view" in controls["note"].get()
    controls["render_button"].invoke()
    assert controls["settings_notebook"].select() == str(controls["preview_tab"])
    deadline = time.monotonic() + 10
    while app._view_run_thread is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)

    assert "result" in app.executor.frames
    assert controls["plot_host"].winfo_children()
    assert figure_calls == ["graph"]
    controls["render_button"].invoke()
    tk_root.update()
    assert figure_calls == ["graph"]
    assert app._last_embedded_export_controls["export_pdf_button"].winfo_exists()
    assert app._last_embedded_export_controls["export_svg_button"].winfo_exists()
    assert app._last_embedded_export_controls["export_png_button"].winfo_exists()
    assert window.winfo_exists()
    window.destroy()


@pytest.mark.ui
def test_v2_file_crawl_folder_dialog_can_merge_with_folder_name_prefixes(
    tmp_path: Path, tk_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    roots = (tmp_path / "calculations-a", tmp_path / "calculations-b")
    for root in roots:
        root.mkdir()

    def fake_crawl(path: Path, *, progress_callback=None) -> pd.DataFrame:
        if progress_callback is not None:
            progress_callback(1, 1, str(path / "run"))
        return pd.DataFrame(
            {
                "Name": ["run"],
                "Path": [str(path / "run")],
                "Formula": ["Ni4"],
                "E": [-20.0],
            }
        )

    monkeypatch.setattr(
        "onepiece_studio.dataframe_workbench_v2.crawl_ui_root_to_frame",
        fake_crawl,
    )
    selected_roots = iter((str(roots[0]), str(roots[1]), str(roots[0])))
    monkeypatch.setattr(
        "tkinter.filedialog.askdirectory", lambda **_kwargs: next(selected_roots)
    )

    app.choose_crawl_folder()
    controls = app._last_crawl_dialog_controls
    assert controls is not None
    controls["add_button"].invoke()
    controls["add_button"].invoke()
    controls["add_button"].invoke()
    assert controls["folder_lines"]() == [str(roots[0]), str(roots[1]), str(roots[0])]
    tk_root.update()
    line_info = controls["folders"].dlineinfo("4.0")
    assert line_info is not None

    class Click:
        x = line_info[0] + 3
        y = line_info[1] + 3

    assert controls["begin_sibling_path"](Click()) == "break"
    assert controls["folders"].get("4.0", "4.end") == f"{tmp_path}/"
    controls["folders"].delete("4.0", "end")
    assert controls["result_mode"].get() == "separate"
    controls["result_mode"].set("merge")
    crawl_workspace = tmp_path / "Alloy_crawl.json"
    controls["crawl_output"].set(str(crawl_workspace))
    controls["crawl_button"].invoke()
    deadline = time.monotonic() + 5
    while app._crawl_future is not None and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)

    assert app._crawl_future is None
    assert app.selected_node is not None
    assert app.graph.nodes[app.selected_node].is_root
    assert len(app.graph.nodes) == 1
    assert app.graph.nodes[app.selected_node].name == (
        "Merged crawl · calculations-a + calculations-b + calculations-a"
    )
    merged = app.session.memory_frame(app.selected_node)
    assert merged["E"].tolist() == [-20.0, -20.0, -20.0]
    assert merged["Name"].tolist() == [
        "calculations-a-run",
        "calculations-b-run",
        "calculations-a-run",
    ]
    assert merged["crawl_source_folder"].tolist() == [
        "calculations-a",
        "calculations-b",
        "calculations-a",
    ]
    assert "Crawled 3 folder(s): 3 calculations · merged root" in app.status.get()
    assert crawl_workspace.is_file()
    assert crawl_workspace.with_suffix(".h5").is_file()
    assert f"saved {crawl_workspace.name}" in app.status.get()
    assert app._crawl_progress_value.get() == 100.0
    assert app._crawl_progress_heading.get() == "Crawl complete"
    assert str(app._crawl_progress_close_button["state"]) == "normal"


@pytest.mark.ui
def test_v2_replaces_root_crawl_data_without_replacing_workflow(tk_root, tmp_path) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    root = DataFrameNode("root", "Calculation crawl", is_root=True, x=42.0, y=84.0)
    result = DataFrameNode("result", "Filtered", x=382.0, y=84.0)
    edge = DataFrameEdge(
        "filter",
        ("root",),
        "result",
        "rows.filter",
        {"expression": "E < 0", "engine": "python", "parser": "pandas"},
        "Keep stable rows",
    )
    app.graph = DataFrameGraph(nodes={"root": root, "result": result}, edges={"filter": edge})
    old = pd.DataFrame({"Name": ["old"], "E": [-1.0]})
    app.source_frames = {"root": old}
    app.executor.set_root("root", old)
    app.executor.set_root("result", old)
    app._valid_cached_nodes.add("result")
    replacement = pd.DataFrame(
        {"Name": ["new-a", "new-b"], "E": [-2.0, -3.0], "Path": ["/a", "/b"]}
    )

    app._replace_root_frame("root", replacement, source_path=tmp_path)

    assert app.graph.nodes["root"].id == "root"
    assert app.graph.nodes["root"].name == "Calculation crawl"
    assert (app.graph.nodes["root"].x, app.graph.nodes["root"].y) == (42.0, 84.0)
    assert app.graph.edges["filter"] == edge
    assert app.executor.frames["root"]["E"].tolist() == [-2.0, -3.0]
    assert "result" not in app.executor.frames
    assert "result" not in app._valid_cached_nodes
    assert app.selected_node == "root"
