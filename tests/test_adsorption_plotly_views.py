import json
from itertools import permutations
from pathlib import Path

import pandas as pd
import pytest

from onepiece.workbench_v2 import (
    DataFrameGraph,
    DataFrameNode,
    ViewSpec,
    WorkspaceSession,
    default_operation_registry,
)
from onepiece.workbench_v2.operations import _prepare_waterfall_levels
from onepiece.workbench_v2.rendering import _exact_bump_state_order


def _reaction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "reaction_state": ["CO2*", "HCOO*", "CH3OH*", "CO2*", "HCOO*", "CH3OH*"],
            "adsorbate": ["CO2", "HCOO", "CH3OH", "CO2", "HCOO", "CH3OH"],
            "state_order": [0, 2, 9, 0, 2, 9],
            "surface_label": ["CuZn", "CuZn", "CuZn", "NiGa", "NiGa", "NiGa"],
            "adsorbate_ref_name": ["CuZn", "CuZn", "CuZn", "NiGa", "NiGa", "NiGa"],
            "calculation_label": [
                "CuZn CO2",
                "CuZn HCOO",
                "CuZn CH3OH",
                "NiGa CO2",
                "NiGa HCOO",
                "NiGa CH3OH",
            ],
            "workspace_row_id": ["c0", "c2", "c9", "n0", "n2", "n9"],
            "rxnE": [0.4, -0.2, 0.3, 0.1, 0.5, -0.1],
            "G_reaction_500K_eV": [0.4, -0.2, 0.3, 0.1, 0.5, -0.1],
        }
    )


def _render(view_type: str):
    frame = _reaction_frame()
    session = WorkspaceSession(default_operation_registry())
    session.set_root("pathway", frame)
    view = ViewSpec(
        "plot",
        ("pathway",),
        view_type,
        {
            "config": {
                "node_id": "pathway",
                "energy_column": "rxnE",
                "state_order_column": "state_order",
                "state_label_column": "reaction_state",
                "state_tick_label_column": "adsorbate",
                "series_column": "surface_label",
                "label_column": "calculation_label",
                "subplot_columns": 2,
            }
        },
        "Reaction plot",
    )
    graph = DataFrameGraph(
        nodes={"pathway": DataFrameNode("pathway", "Pathway", True)},
        views={"plot": view},
    )
    return session.renderer.render(graph, "plot")


def test_value_per_category_uses_categories_as_x_and_values_as_bar_heights() -> None:
    frame = pd.DataFrame(
        {"Name": ["a", "b", "c"], "facet": ["111", "100", "211"], "energy_eV": [1.2, -0.4, 0.8]}
    )
    session = WorkspaceSession(default_operation_registry())
    session.set_root("values", frame)
    graph = DataFrameGraph(
        nodes={"values": DataFrameNode("values", "Values", True)},
        views={
            "plot": ViewSpec(
                "plot", ("values",), "value_per_category",
                {"config": {
                    "node_id": "values", "category_column": "facet",
                    "value_column": "energy_eV",
                }},
                "Value per facet",
            )
        },
    )

    figure = session.renderer.render(graph, "plot")

    assert figure.data[0].type == "bar"
    assert list(figure.data[0].x) == ["111", "100", "211"]
    assert list(figure.data[0].y) == [1.2, -0.4, 0.8]
    assert figure.layout.xaxis.title.text == "facet"
    assert figure.layout.yaxis.title.text == "energy_eV"


def test_reaction_bump_ranks_surfaces_independently_at_each_state() -> None:
    figure = _render("adsorption_bump")

    assert figure.__class__.__module__.startswith("plotly.")
    assert figure.layout.xaxis.title.text == "Prepared reaction state"
    assert figure.layout.yaxis.title.text == "Energy rank (1 = lowest)"
    assert figure.layout.yaxis.autorange == "reversed"
    traces = {trace.name: trace for trace in figure.data}
    assert list(traces["CuZn"].x) == ["CO2*", "CH3OH*", "HCOO*"]
    assert list(figure.layout.xaxis.ticktext) == ["CO2", "CH3OH", "HCOO"]
    assert list(traces["CuZn"].y) == [2.0, 2.0, 1.0]
    assert list(traces["NiGa"].y) == [1.0, 1.0, 2.0]
    assert [row[0] for row in traces["CuZn"].customdata] == ["c0", "c9", "c2"]
    assert figure._onepiece_bump_state_order_optimized is True


def test_reaction_bump_can_keep_declared_state_order() -> None:
    frame = _reaction_frame()
    session = WorkspaceSession(default_operation_registry())
    session.set_root("pathway", frame)
    graph = DataFrameGraph(
        nodes={"pathway": DataFrameNode("pathway", "Pathway", True)},
        views={"plot": ViewSpec("plot", ("pathway",), "adsorption_bump", {"config": {
            "node_id": "pathway", "energy_column": "rxnE",
            "state_order_column": "state_order", "state_label_column": "reaction_state",
            "series_column": "surface_label", "optimize_state_order": False,
        }}, "Bump")},
    )

    figure = session.renderer.render(graph, "plot")

    assert list(figure.data[0].x) == ["CO2*", "HCOO*", "CH3OH*"]
    assert figure._onepiece_bump_state_order_optimized is False


def test_exact_bump_order_has_the_global_minimum_rank_movement() -> None:
    ranks = pd.DataFrame(
        {
            "state": [0, 0, 1, 1, 2, 2, 3, 3],
            "surface": ["A", "B"] * 4,
            "rank": [1, 4, 3, 1, 2, 3, 4, 2],
        }
    )
    order = _exact_bump_state_order(
        ranks, state_order="state", series="surface", rank_column="rank"
    )
    vectors = ranks.pivot(index="state", columns="surface", values="rank")

    def cost(path: tuple[int, ...] | list[int]) -> float:
        return sum(
            float((vectors.loc[left] - vectors.loc[right]).abs().sum())
            for left, right in zip(path, path[1:], strict=False)
        )

    optimum = min(cost(candidate) for candidate in permutations(vectors.index))
    assert cost(order) == optimum


def test_reaction_waterfall_uses_state_to_state_differences_per_surface() -> None:
    figure = _render("adsorption_waterfall")
    traces = {trace.name: trace for trace in figure.data}

    assert figure.__class__.__module__.startswith("plotly.")
    assert len(traces) == 2
    assert list(traces["CuZn"].measure) == ["absolute", "relative", "relative", "total"]
    assert list(traces["CuZn"].x) == ["CO2*", "HCOO*", "CH3OH*", "Final"]
    assert list(traces["CuZn"].y) == pytest.approx([0.4, -0.6, 0.5, 0.0])
    customdata = list(map(list, traces["CuZn"].customdata))
    assert [row[0] for row in customdata] == ["c0", "c2", "c9", ""]
    assert [row[1] for row in customdata] == pytest.approx([0.4, -0.2, 0.3, 0.3])
    assert [row[2] for row in customdata] == pytest.approx([0.4, -0.6, 0.5, 0.0])
    assert [row[3] for row in customdata] == [
        "CuZn CO2",
        "CuZn HCOO",
        "CuZn CH3OH",
        "Final available state",
    ]


def test_dataframe_difference_waterfall_merges_sources_without_materializing_node() -> None:
    alloy = pd.DataFrame({"state": ["C", "CH"], "adsE": [-5.0, -4.0]})
    metal = pd.DataFrame({"label": ["C", "CH"], "energy": [-4.5, -4.2]})
    session = WorkspaceSession(default_operation_registry())
    session.set_root("alloy", alloy)
    session.set_root("metal", metal)
    graph = DataFrameGraph(
        nodes={
            "alloy": DataFrameNode("alloy", "Alloy", True),
            "metal": DataFrameNode("metal", "Metal", True),
        },
        views={
            "plot": ViewSpec(
                "plot", ("alloy", "metal"), "dataframe_difference_waterfall",
                {"config": {
                    "left_node_id": "alloy", "right_node_id": "metal",
                    "left_value_column": "adsE", "right_value_column": "energy",
                    "left_merge_column": "state", "right_merge_column": "label",
                    "difference_label_position": "inside",
                }}, "Difference",
            )
        },
    )

    figure = session.renderer.render(graph, "plot")

    assert list(figure.data[0].x) == ["C", "CH", "Total"]
    assert list(figure.data[0].y) == pytest.approx([-0.5, 0.2, 0.0])
    assert list(figure.data[0].measure) == ["relative", "relative", "total"]
    assert figure.data[0].textposition == "inside"
    assert set(session.executor.frames) == {"alloy", "metal"}


def test_dataframe_difference_waterfall_uses_dataframe_gas_endpoints() -> None:
    alloy = pd.DataFrame({
        "state": ["CO2_H2_start", "HCOO*", "H3COH_H2O", "CO2_H2_return"],
        "energy": [0.0, -0.5, -0.8, 0.0],
    })
    metal = pd.DataFrame({
        "state": ["CO2_H2_start", "HCOO*", "H3COH_H2O", "CO2_H2_return"],
        "energy": [0.0, -0.3, -0.8, 0.0],
    })
    session = WorkspaceSession(default_operation_registry())
    session.set_root("alloy", alloy)
    session.set_root("metal", metal)
    graph = DataFrameGraph(
        nodes={
            "alloy": DataFrameNode("alloy", "Alloy", True),
            "metal": DataFrameNode("metal", "Metal", True),
        },
        views={"plot": ViewSpec(
            "plot", ("alloy", "metal"), "dataframe_difference_waterfall",
            {"config": {
                "left_value_column": "energy", "right_value_column": "energy",
                "left_merge_column": "state", "right_merge_column": "state",
                "category_order": ["CO2_H2_start", "HCOO*", "H3COH_H2O", "CO2_H2_return"],
                "category_labels": {"CO2_H2_start": "CO2(g)+H2(g)", "H3COH_H2O": "H3COH(g) + H2O", "CO2_H2_return": "CO2(g)+H2(g)"},
                "return_to_zero": ["CO2_H2_return"],
                "show_total": False,
            }}, "Difference",
        )},
    )

    figure = session.renderer.render(graph, "plot")

    assert list(figure.data[0].x) == [
        "CO2(g)+H2(g)", "HCOO*", "H3COH(g) + H2O", "CO2(g)+H2(g)"
    ]
    assert list(figure.data[0].y) == pytest.approx([0.0, -0.2, 0.0, 0.2])
    assert list(figure.data[0].measure) == ["relative"] * 4


def test_waterfall_renderer_passes_columns_to_plotly_without_reordering() -> None:
    values = pd.DataFrame({
        "x": ["second", "first", "third"],
        "y": [0.2, -0.5, 0.3],
        "measure": ["relative", "absolute", "total"],
        "labels": ["+0.20", "-0.50", "+0.30"],
    })
    session = WorkspaceSession(default_operation_registry())
    session.set_root("values", values)
    graph = DataFrameGraph(
        nodes={"values": DataFrameNode("values", "Values", True)},
        views={"plot": ViewSpec("plot", ("values",), "waterfall", {"config": {
            "x_column": "x", "y_column": "y", "measure_column": "measure",
            "column_bindings": {"text": "labels"},
            "trace_kwargs": {"name": "Raw values", "base": 2.0},
            "layout_kwargs": {"width": 640},
        }}, "Generic waterfall")},
    )

    figure = session.renderer.render(graph, "plot")

    assert list(figure.data[0].x) == ["second", "first", "third"]
    assert list(figure.data[0].y) == pytest.approx([0.2, -0.5, 0.3])
    assert list(figure.data[0].measure) == ["relative", "absolute", "total"]
    assert list(figure.data[0].text) == ["+0.20", "-0.50", "+0.30"]
    assert figure.data[0].base == 2.0
    assert figure.layout.width == 640


def test_waterfall_labels_show_cumulative_free_energy_levels() -> None:
    frame = pd.DataFrame(
        {"state": ["HCOO", "H2COO", "H3CO"], "free_energy": [1.04, 2.10, 1.52]}
    )

    result = _prepare_waterfall_levels(
        (frame,), {"x_column": "state", "level_column": "free_energy"}
    )

    assert result["waterfall_y"].tolist() == pytest.approx([1.04, 1.06, -0.58])
    assert result["waterfall_level"].tolist() == pytest.approx([1.04, 2.10, 1.52])
    assert result["waterfall_text"].tolist() == ["+1.04 eV", "+2.10 eV", "+1.52 eV"]


def test_reaction_views_reject_duplicate_surface_state_rows() -> None:
    frame = pd.concat([_reaction_frame(), _reaction_frame().iloc[[0]]], ignore_index=True)
    session = WorkspaceSession(default_operation_registry())
    session.set_root("pathway", frame)
    graph = DataFrameGraph(
        nodes={"pathway": DataFrameNode("pathway", "Pathway", True)},
        views={
            "plot": ViewSpec(
                "plot",
                ("pathway",),
                "adsorption_bump",
                {"config": {"node_id": "pathway"}},
                "Reaction plot",
            )
        },
    )

    try:
        session.renderer.render(graph, "plot")
    except ValueError as exc:
        assert "at most one row per surface and reaction state" in str(exc)
    else:
        raise AssertionError("duplicate reaction-state rows must be rejected")


def test_adsorbate_workspace_assigns_reaction_views_to_geometry_safe_cohorts() -> None:
    workspace = Path(
        "workspaces/adsorbate_reaction_free_energies.onepiece-v2.json"
    )
    payload = json.loads(workspace.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    assert "all_data__atomic_frame" in nodes
    assert nodes["all_data__atomic_frame"]["y"] > nodes["all_data"]["y"]
    assert edges["atomic_information_all_data"]["operation_id"] == "structures.atom_table"
    assert edges["atomic_information_all_data"]["label"] == "Atomic information"
    views = payload["views"]
    bump = [view for view in views if view["view_type"] == "adsorption_bump"]
    waterfall = [
        view for view in views if view["view_type"] == "adsorption_waterfall"
    ]
    comparisons = [
        view for view in views if view["view_type"] == "adsorbate_comparison"
    ]

    assert len(bump) == 8
    assert len(comparisons) == 11
    assert waterfall == []
    assert {view["parameters"]["config"]["export_name"] for view in bump} == {
        "100_reaction_bump.pdf",
        "110_reaction_bump.pdf",
        "111_reaction_bump.pdf",
        "211_reaction_bump.pdf",
        "100_ni_reaction_bump.pdf",
        "110_ni_reaction_bump.pdf",
        "111_ni_reaction_bump.pdf",
        "211_ni_reaction_bump.pdf",
    }
    for view in bump:
        assert view["source_nodes"][0].startswith("facet_")
        config = view["parameters"]["config"]
        assert config["energy_column"] == "adsorption_free_energy_per_adsorbate_eV"
        assert config["state_order_column"] == "state_order"
        assert config["optimize_state_order"] is True
        assert config["state_label_column"] == "reaction_state"
        assert config["series_column"] == "surface_label"
    requested = [
        view
        for view in views
        if view["id"] == "save_graph_111_3x3_surface_33_requested_sequence_xy"
    ]
    assert len(requested) == 1
    assert requested[0]["view_type"] == "reaction_diagram"
    reaction_diagram = requested[0]
    assert len(reaction_diagram["parameters"]["config"]["series"]) == 6
    assert reaction_diagram["source_nodes"] == [
        "cohort_111_3x3_surface_33_adsorption_sequence_with_step_differences",
        "cohort_111_3x3_pure_requested_sequence_with_step_differences",
    ]
    assert {
        series["y"] for series in reaction_diagram["parameters"]["config"]["series"]
    } == {"adsorption_free_energy_per_adsorbate_eV"}
    assert reaction_diagram["parameters"]["config"]["level_half_width"] == 0.25
    assert reaction_diagram["parameters"]["config"]["connect_levels"] is True
    assert reaction_diagram["parameters"]["config"]["legend_ncol"] == 6
    assert reaction_diagram["parameters"]["config"]["legend_position"] == "top_center"
    assert reaction_diagram["parameters"]["config"]["show_step_differences"] is True
    assert reaction_diagram["parameters"]["config"]["difference_column"] == (
        "next_step_free_energy_difference_eV"
    )
    assert all(
        view["source_nodes"][0].startswith("adsorbate_")
        for view in comparisons
    )
    supplementary = [
        view for view in views if view["id"] == "save_graph_111_shared_supplementary_adsorbates"
    ]
    assert len(supplementary) == 1
    supplementary_config = supplementary[0]["parameters"]["config"]
    assert supplementary[0]["source_nodes"] == [
        "cohort_111_shared_supplementary_adsorbates"
    ]
    assert supplementary_config["connect_levels"] is False
    assert supplementary_config["show_step_differences"] is False
    assert len(supplementary_config["series"]) == 6
