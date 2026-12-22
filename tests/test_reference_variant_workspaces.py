from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.workbench_v2 import (
    graph_from_v2_payload,
    materialization_keys,
    onepiece_operation_registry,
)

WORKSPACES = Path(__file__).parents[1] / "workspaces"


def _load(name: str) -> tuple[dict[str, object], str]:
    path = WORKSPACES / f"{name}.onepiece-workbench.json"
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    hdf = path.parent / payload["data_file"]
    assert hashlib.sha256(hdf.read_bytes()).hexdigest() == payload["data_sha256"]
    return payload, text


def test_v2_filter_change_reuses_upstream_and_unrelated_materializations() -> None:
    path = WORKSPACES / "alloys_v2.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    changed = json.loads(path.read_text(encoding="utf-8"))
    edge = next(
        item
        for item in changed["edges"]
        if item["id"] == "filter_surfaces_niga_111_ni_reference"
    )
    edge["parameters"]["tolerance"] = 1e-6
    registry = onepiece_operation_registry()
    changed_keys = materialization_keys(
        graph_from_v2_payload(changed), registry, saved["root_fingerprints"]
    )
    saved_keys = saved["materialization_keys"]

    assert changed_keys["all_data"] == saved_keys["all_data"]
    assert changed_keys["surfaces_niga_111"] == saved_keys["surfaces_niga_111"]
    assert changed_keys["surfaces_cuzn_111_phase_functions"] == saved_keys[
        "surfaces_cuzn_111_phase_functions"
    ]
    assert changed_keys["surfaces_niga_111_ni3ga_reference"] == saved_keys[
        "surfaces_niga_111_ni3ga_reference"
    ]
    assert changed_keys["surfaces_niga_111_ni_reference"] != saved_keys[
        "surfaces_niga_111_ni_reference"
    ]
    assert changed_keys["surfaces_niga_111_layers"] != saved_keys[
        "surfaces_niga_111_layers"
    ]

    reusable = LazySnapshotFrames(
        WORKSPACES / saved["data_file"],
        ("surfaces_niga_111", "surfaces_cuzn_111_phase_functions"),
    )
    assert len(reusable["surfaces_niga_111"]) > 0
    assert len(reusable["surfaces_cuzn_111_phase_functions"]) > 0


def test_bulk_reference_workspace_has_no_gas_oxide_or_free_g_traces() -> None:
    payload, text = _load("chapter3_four_alloys_bulk_references")
    node_ids = {node["id"] for node in payload["nodes"]}

    assert payload["asset_metadata"]["reference_scheme"] == "electronic_bulk"
    assert payload["asset_metadata"]["row_counts"]["elemental_energies"] == 4
    assert not any("gas" in node_id for node_id in node_ids)
    assert not any("oxide" in node_id for node_id in node_ids)
    assert "Free_G" not in text
    assert "free_g" not in text
    assert "H2O" not in text
    assert "ZnO" not in text
    assert set(payload["asset_metadata"]["elemental_information_rules"]) == {
        "Cu",
        "Ni",
        "Zn",
        "Ga",
    }


def test_oxide_reference_workspace_uses_only_elemental_oxide_rules() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    node_ids = {node["id"] for node in payload["nodes"]}
    rules = payload["asset_metadata"]["elemental_information_rules"]

    assert payload["asset_metadata"]["reference_scheme"] == "oxide_buffered"
    assert payload["asset_metadata"]["row_counts"]["elemental_energies"] == 6
    assert not any("oxide" in node_id for node_id in node_ids)
    assert rules["O"] == {
        "operation": "subtract_named",
        "minuend": "gasphases-H2O",
        "subtrahend": "gasphases-H2",
    }
    assert rules["Zn"]["operation"] == "oxide_minus_element"
    assert rules["Zn"]["name"] == "ZnO-bulk"
    assert rules["Ga"]["operation"] == "oxide_minus_element"
    assert rules["Ga"]["name"] == "Ga2O3-bulk-mp-886"
    assert rules["Ni"] == {
        "operation": "divide_smallest_bulk",
        "element": "Ni",
    }


def test_oxide_workspace_excludes_xanes_in_the_shared_initial_filter() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    edge = next(
        edge for edge in payload["edges"] if edge["id"] == "filter_allowed_metals"
    )

    assert edge["source_nodes"] == ["all_data"]
    assert edge["target_node"] == "allowed_metals"
    assert edge["operation"] == "rows.filter"
    assert "Name.str.contains('XANES'" in edge["parameters"]["expression"]
    assert "case=False" in edge["parameters"]["expression"]
    assert "na=False" in edge["parameters"]["expression"]
    assert payload["asset_metadata"]["excluded_name_substrings"] == ["XANES"]


def test_oxide_phase_candidates_use_only_existing_generic_ui_operations() -> None:
    payload, text = _load("chapter3_four_alloys_oxide_references")
    edges = payload["edges"]
    by_target = {edge["target_node"]: edge for edge in edges}

    assert "phase.chapter3_surface_candidates" not in text

    expected_operations = {
        "rows.filter",
        "phase_workspace.selection_columns",
        "phase_workspace.h2_h2o_expressions",
        "columns.select",
        "rows.sort",
        "rows.drop_duplicates",
    }
    for alloy in ("cuzn", "nizn", "cuga", "niga"):
        for facet in ("111", "211", "100", "110"):
            node_id = f"surfaces_{alloy}_{facet}_phase_candidates"
            operations: list[str] = []
            while "phase_" in node_id:
                edge = by_target[node_id]
                operations.append(edge["operation"])
                node_id = edge["source_nodes"][0]

            assert operations[-1] == "rows.filter"
            assert set(operations) <= expected_operations
            assert "rows.filter" in operations
            assert "phase_workspace.selection_columns" in operations
            assert "rows.sort" in operations
            assert "rows.drop_duplicates" in operations
            assert "columns.select" in operations
            deduplicate_edge = next(
                edge
                for edge in edges
                if edge["id"] == f"deduplicate_phase_coverage_{alloy}_{facet}"
            )
            assert deduplicate_edge["parameters"]["subset"] == ["alloy_percent"]
            layer_edges = [
                edge
                for edge in edges
                if edge["id"] == f"filter_phase_four_layers_{alloy}_{facet}"
            ]
            if facet in {"111", "211", "100"}:
                assert len(layer_edges) == 1
                assert layer_edges[0]["operation"] == "rows.filter"
                assert layer_edges[0]["parameters"] == {
                    "expression": "layer_count == 4"
                }
            else:
                assert layer_edges == []
            function_edge = next(
                edge
                for edge in edges
                if edge["id"] == f"calculate_phase_functions_{alloy}_{facet}"
            )
            assert function_edge["source_nodes"] == [
                f"surfaces_{alloy}_{facet}_phase_candidates"
            ]
            assert function_edge["target_node"] == (
                f"surfaces_{alloy}_{facet}_phase_functions"
            )
            assert function_edge["operation"] == "phase_workspace.h2_h2o_expressions"
            assert function_edge["parameters"]["modifier"] in {"Zn", "Ga"}


def test_oxide_workspace_declares_temperature_graph_nodes_for_audited_branches() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    assets = payload["asset_metadata"]["saved_temperature_phase_graphs"]

    assert len(assets) == 20
    assert {
        (asset["alloy"], asset["facet"])
        for asset in assets
    } >= {
        (alloy, facet)
        for alloy in ("cuzn", "nizn", "cuga", "niga")
        for facet in ("111", "211", "100", "110")
    }
    for asset in assets:
        graph_node = nodes[asset["graph_node"]]
        edge = edges[asset["edge"]]
        config = edge["parameters"]["config"]
        assert edge["operation"] == "view.saved_graph"
        assert edge["source_nodes"] == asset["source_nodes"]
        assert edge["target_node"] == graph_node["id"]
        expected_source = (
            f"surfaces_{asset['alloy']}_{asset['facet']}_phase_functions"
        )
        if asset.get("reference_family") == "Ni3Ga":
            expected_source += "_ni3ga_reference"
        assert edge["parameters"]["graph_type"] == "phase_temperature"
        assert edge["source_nodes"] == [expected_source]
        assert asset["source_nodes"] == [expected_source]
        assert config["node_id"] == expected_source
        alloy_label = {
            "cuzn": "CuZn",
            "nizn": "NiZn",
            "cuga": "CuGa",
            "niga": "NiGa",
        }[asset["alloy"]]
        reference = asset.get("reference_family")
        expected_name = (
            f"NiGa_Ni3Ga_{asset['facet']}_T.pdf"
            if reference == "Ni3Ga"
            else f"{alloy_label}_{'Ni_' if asset['alloy'] == 'niga' else ''}{asset['facet']}_T.pdf"
        )
        assert config["export_name"] == expected_name
        assert config["expression"] == "Sympy_muO_phase_per_Area_eV"
        assert config["legend_label"] == "alloy_percent"
        modifier = "Zn" if asset["alloy"] in {"cuzn", "nizn"} else "Ga"
        expected_clean_reference = (
            "25 % Ga" if reference == "Ni3Ga" else f"0 % {modifier}"
        )
        assert config["clean_reference"] == expected_clean_reference
        assert "panels" not in config
        assert config["displayed_ratio"] == "h2_over_h2o"
        assert float(graph_node["x"]) > max(
            float(nodes[source]["x"]) for source in asset["source_nodes"]
        )


def test_oxide_workspace_declares_individual_bulk_temperature_graphs() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    assets = payload["asset_metadata"]["saved_bulk_temperature_phase_graphs"]

    assert len(assets) == 5
    assert {asset["alloy"] for asset in assets} == {
        "cuzn",
        "nizn",
        "cuga",
        "niga",
    }
    for asset in assets:
        expected_source = f"bulk_{asset['alloy']}_phase_candidates"
        if asset.get("reference_family") == "Ni3Ga":
            expected_source += "_ni3ga_reference"
        graph_node = nodes[asset["graph_node"]]
        edge = edges[asset["edge"]]
        config = edge["parameters"]["config"]

        assert edge["operation"] == "view.saved_graph"
        assert edge["parameters"]["graph_type"] == "phase_temperature"
        assert edge["source_nodes"] == [expected_source]
        assert edge["target_node"] == graph_node["id"]
        assert asset["source_nodes"] == [expected_source]
        assert config["node_id"] == expected_source
        alloy_label = {
            "cuzn": "CuZn",
            "nizn": "NiZn",
            "cuga": "CuGa",
            "niga": "NiGa",
        }[asset["alloy"]]
        expected_name = (
            "NiGa_Ni3Ga_bulk_T.pdf"
            if asset.get("reference_family") == "Ni3Ga"
            else f"{alloy_label}_{'Ni_' if asset['alloy'] == 'niga' else ''}bulk_T.pdf"
        )
        assert config["export_name"] == expected_name
        assert config["expression"] == "Sympy_muO_phase_per_volume_eV"
        assert config["legend_label"] == "alloy_percent"
        modifier = "Zn" if asset["alloy"] in {"cuzn", "nizn"} else "Ga"
        expected_clean_reference = (
            "25 % Ga"
            if asset.get("reference_family") == "Ni3Ga"
            else f"0 % {modifier}"
        )
        assert config["clean_reference"] == expected_clean_reference
        assert "panels" not in config
        assert config["displayed_ratio"] == "h2_over_h2o"
        assert float(graph_node["x"]) > float(nodes[expected_source]["x"])


def test_oxide_workspace_declares_ordered_fixed_temperature_graphs() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    assets = payload["asset_metadata"]["saved_fixed_temperature_phase_graphs"]

    assert len(assets) == 5
    assert {asset["alloy"] for asset in assets} == {
        "cuzn",
        "nizn",
        "cuga",
        "niga",
    }
    assert payload["asset_metadata"]["phase_axis_controls"] == {
        "fixed_temperature_invert_x_axis_default": True,
        "rule": (
            "Fixed-temperature phase views persist an invert_x_axis toggle; "
            "true swaps the x-axis limits"
        ),
    }
    for asset in assets:
        expected_panels = ["Bulk", "111", "100", "211", "110"]
        assert asset["panel_order"] == expected_panels
        edge = edges[asset["edge"]]
        config = edge["parameters"]["config"]
        assert edge["operation"] == "view.saved_graph"
        assert edge["parameters"]["graph_type"] == "phase_fixed_temperature"
        assert edge["source_nodes"] == asset["source_nodes"]
        assert [panel["node_id"] for panel in config["panels"]] == asset[
            "source_nodes"
        ]
        assert all("phase functions" not in panel["title"].lower() for panel in config["panels"])
        assert config["figure_width"] == 11.0
        assert config["figure_height"] == 7.6
        assert config["x_axis_label"] == "$p(H_2O)/p(H_2)$"
        assert config["colorbar_label"] == "alloy %"
        assert config["phase_label_rotation"] == 90.0
        assert {panel["label"] for panel in config["panels"]} == {
            "alloy_percent"
        }
        assert config["panels"][0]["expression"] == "Sympy_muO_phase_per_volume_eV"
        assert {
            panel["expression"] for panel in config["panels"][1:]
        } == {"Sympy_muO_phase_per_Area_eV"}
        assert config["temperature"] == "500"
        assert config["invert_x_axis"] is True
        alloy_label = {
            "cuzn": "CuZn",
            "nizn": "NiZn",
            "cuga": "CuGa",
            "niga": "NiGa",
        }[asset["alloy"]]
        expected_name = (
            "NiGa_Ni3Ga_all_500K.pdf"
            if asset.get("reference_family") == "Ni3Ga"
            else f"{alloy_label}_{'Ni_' if asset['alloy'] == 'niga' else ''}all_500K.pdf"
        )
        assert config["export_name"] == expected_name
        assert config["color_column"] == "alloy_percent"
        assert config["color_min"] == 0.0
        assert config["color_max"] == 100.0
        assert asset["graph_node"] in nodes


def test_oxide_workspace_phase_graph_fonts_are_at_least_18_pt() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    phase_configs = [
        edge["parameters"]["config"]
        for edge in payload["edges"]
        if edge.get("parameters", {}).get("graph_type")
        in {"phase_temperature", "phase_fixed_temperature"}
    ]

    assert len(phase_configs) == 30
    for config in phase_configs:
        assert set(config["font_sizes"]) == {
            "plot_labels",
            "legend",
            "ticks",
            "axis_labels",
        }
        assert min(config["font_sizes"].values()) >= 18


def test_all_phase_graphs_use_ase_element_color_gradients() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    expected = {
        "cuzn": ["#C88033", "#3E4058", "#7D80B0"],
        "nizn": ["#50D050", "#3E4058", "#7D80B0"],
        "cuga": ["#C88033", "#614848", "#C28F8F"],
        "niga": ["#50D050", "#614848", "#C28F8F"],
    }
    metadata = payload["asset_metadata"]["phase_color_palettes"]
    assert metadata["source"] == "ASE ase.data.colors.jmol_colors"
    assert metadata["element_colors"] == {
        "Cu": "#C88033",
        "Ni": "#50D050",
        "Zn": "#7D80B0",
        "Ga": "#C28F8F",
    }
    assert metadata["alloy_three_color_gradients"] == expected
    ni3ga_expected = ["#8C5A24", "#614848", "#886464"]
    assert metadata["ni3ga_reference_gradient"] == ni3ga_expected
    phase_edges = [
        edge
        for edge in payload["edges"]
        if edge.get("parameters", {}).get("graph_type")
        in {"phase_temperature", "phase_fixed_temperature"}
    ]
    assert len(phase_edges) == 30
    for edge in phase_edges:
        alloy = next(name for name in expected if f"_{name}_" in f"_{edge['id']}_")
        config = edge["parameters"]["config"]
        assert config["colors"] == (
            ni3ga_expected if "ni3ga_reference" in edge["id"] else expected[alloy]
        )
        assert config["color_column"] == "alloy_percent"


def test_temperature_phase_graphs_declare_five_percent_conversion_line() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    temperature_configs = [
        edge["parameters"]["config"]
        for edge in payload["edges"]
        if edge.get("parameters", {}).get("graph_type") == "phase_temperature"
    ]

    assert len(temperature_configs) == 25
    for config in temperature_configs:
        assert config["displayed_ratio"] == "h2_over_h2o"
        assert config["horizontal_lines"] == [
            {
                "y": pytest.approx(57.0),
                "label": "5 % CO2 conversion to Methanol",
                "label_font_size": 18,
                "color": "#202020",
                "dash": "dash",
                "width": 1.2,
                "label_position": "top left",
            },
            {
                "y": pytest.approx(12.0),
                "label": "20 % CO2 conversion to Methanol",
                "label_font_size": 18,
                "color": "#202020",
                "dash": "dash",
                "width": 1.2,
                "label_position": "top left",
            },
        ]

    metadata = payload["asset_metadata"]["temperature_phase_reference_lines"]
    assert metadata["displayed_ratio"] == "p_H2_over_p_H2O"
    assert [line["y"] for line in metadata["lines"]] == pytest.approx([57.0, 12.0])


def test_oxide_workspace_splits_niga_reference_families_after_facet_filters() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}

    assert "surfaces_niga_name_ni" not in nodes
    assert "surfaces_niga_name_ni3ga" not in nodes
    reference_positions: set[tuple[float, float]] = set()
    for facet in ("111", "211", "100", "110"):
        assert edges[f"filter_surfaces_niga_{facet}"]["source_nodes"] == [
            "surfaces_niga"
        ]
        assert edges[f"filter_surfaces_niga_{facet}_ni_reference"]["source_nodes"] == [
            f"surfaces_niga_{facet}"
        ]
        ni_edge = edges[f"filter_surfaces_niga_{facet}_ni_reference"]
        assert ni_edge["operation"] == "phase_workspace.filter_niga_reference_family"
        assert ni_edge["parameters"]["family"] == "Ni"
        assert edges[f"filter_surfaces_niga_{facet}_ni3ga_reference"]["source_nodes"] == [
            f"surfaces_niga_{facet}"
        ]
        ni3ga_edge = edges[f"filter_surfaces_niga_{facet}_ni3ga_reference"]
        assert ni3ga_edge["operation"] == "phase_workspace.filter_niga_reference_family"
        assert ni3ga_edge["parameters"]["family"] == "Ni3Ga"
        assert ni3ga_edge["parameters"]["ni3ga_modifier_fraction"] == 0.25
        assert edges[
            f"calculate_surfaces_niga_{facet}_ni3ga_reference_assigned"
        ]["operation"] == "phase_workspace.assign_niga_surface_references"
        assert edges[
            f"calculate_surfaces_niga_{facet}_ni3ga_reference_energy"
        ]["operation"] == "energy.reference_alloy_free_energy"
        assert edges[
            f"calculate_surfaces_niga_{facet}_ni3ga_reference"
        ]["operation"] == "energy.reference_alloy_free_energy"
        phase_filter = edges[f"filter_phase_rows_niga_{facet}_ni3ga_reference"]
        assert phase_filter["operation"] == "phase_workspace.filter_surface_phase_rows"
        assert phase_filter["parameters"]["exclude_bulk_named"] is False
        positioned_ids = (
            f"surfaces_niga_{facet}_ni_reference",
            f"surfaces_niga_{facet}_ni3ga_reference_unreferenced",
            f"surfaces_niga_{facet}_ni3ga_reference_assigned",
            f"surfaces_niga_{facet}_ni3ga_reference_energy",
            f"surfaces_niga_{facet}_ni3ga_reference",
            f"surfaces_niga_{facet}_layers_ni3ga_reference",
        )
        facet_positions = {
            (float(nodes[node_id]["x"]), float(nodes[node_id]["y"]))
            for node_id in positioned_ids
        }
        assert len(facet_positions) == len(positioned_ids)
        assert reference_positions.isdisjoint(facet_positions)
        reference_positions.update(facet_positions)
        ni_chain = (
            f"surfaces_niga_{facet}_ni_reference",
            f"surfaces_niga_{facet}_layers",
        )
        ni3ga_chain = (
            f"surfaces_niga_{facet}_ni3ga_reference_unreferenced",
            f"surfaces_niga_{facet}_ni3ga_reference_assigned",
            f"surfaces_niga_{facet}_ni3ga_reference_energy",
            f"surfaces_niga_{facet}_ni3ga_reference",
            f"surfaces_niga_{facet}_layers_ni3ga_reference",
        )
        for chain in (ni_chain, ni3ga_chain):
            x_positions = [float(nodes[node_id]["x"]) for node_id in chain]
            assert all(
                right - left == 420.0
                for left, right in zip(x_positions, x_positions[1:], strict=False)
            )
            assert len({float(nodes[node_id]["y"]) for node_id in chain}) == 1
        assert float(nodes[ni3ga_chain[0]]["y"]) - float(nodes[ni_chain[0]]["y"]) == 640.0
    metadata = payload["asset_metadata"]["niga_surface_reference_split"]
    assert metadata["facet_source_node"] == "surfaces_niga"
    assert metadata["ni_rule"] == "all constrained atoms are Ni"
    assert metadata["ni3ga_rule"].startswith("25% of constrained atoms are Ga")
    counts = payload["asset_metadata"]["row_counts"]
    assert counts["surfaces_niga_111_ni_reference"] == 73
    assert counts["surfaces_niga_111_ni3ga_reference"] == 23
    assert counts["surfaces_niga_111_phase_functions_ni3ga_reference"] == 3
    assert counts["surfaces_niga_100_phase_functions_ni3ga_reference"] == 3
    assert counts["surfaces_niga_211_ni3ga_reference"] == 4
    assert counts["surfaces_niga_211_phase_functions_ni3ga_reference"] == 0
    assert payload["asset_metadata"]["omitted_empty_phase_views"]
    assert "save_niga_211_temperature_phase_graph_ni3ga_reference" in edges
    assert "save_niga_110_temperature_phase_graph_ni3ga_reference" in edges


def test_oxide_workspace_skips_unused_global_gcn_and_bader_averages() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}

    assert "analysis_free_g_gcn" not in nodes
    assert "analysis_free_g_gcn_bader" not in nodes
    assert "calculate_analysis_average_gcn" not in edges
    assert "calculate_analysis_average_bader" not in edges
    assert edges["create_elemental_energies"]["source_nodes"] == [
        "analysis_free_g_with_gases",
        "all_data",
    ]
    for category in ("bulk", "cluster", "surfaces"):
        assert edges[f"classify_{category}"]["source_nodes"] == [
            "analysis_free_g_with_gases"
        ]
    assert (nodes["elemental_energies"]["x"], nodes["elemental_energies"]["y"]) == (
        2600.0,
        2600.0,
    )
    assert nodes["analysis_free_g_with_gases"]["y"] == 1950.0
    assert nodes["elemental_reservoirs"]["y"] == 620.0
    assert nodes["cluster_host_references"]["y"] == 1250.0


def test_oxide_workspace_uses_compact_canvas_edge_labels() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    data_edges = [
        edge for edge in payload["edges"] if edge["operation"] != "view.saved_graph"
    ]

    assert max(map(len, (str(edge["label"]) for edge in data_edges))) <= 30
    labels = {edge["id"]: edge["label"] for edge in data_edges}
    assert labels["filter_phase_rows_niga_111"] == "Eligible surface rows"
    assert labels["filter_phase_rows_niga_111_ni3ga_reference"] == (
        "Eligible surface rows · Ni3Ga"
    )
    assert labels["calculate_phase_functions_cuzn_111"] == "Phase functions"


def test_oxide_workspace_has_optional_position_based_surface_gcn_branch() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}

    node_id = "surfaces_element_average_gcn"
    edge = edges["calculate_surface_element_average_gcn"]
    assert node_id in nodes
    assert edge["source_nodes"] == ["surfaces"]
    assert edge["target_node"] == node_id
    assert edge["operation"] == "structures.element_average_gcn"
    assert edge["parameters"] == {
        "structure_column": "struc",
        "cutoff": None,
        "cutoff_scale": 1.2,
        "skin": 0.0,
        "max_coordination": 12.0,
        "column_template": "average_{element}_GCN",
    }
    assert payload["asset_metadata"]["surface_element_average_gcn"][
        "atomic_function"
    ] == "onepiece.ase_analysis.get_GCN"


def test_oxide_workspace_has_cluster_gcn_500k_xy_views() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}

    gcn_edge = edges["calculate_cluster_element_average_gcn"]
    assert gcn_edge["source_nodes"] == ["cluster_free_g"]
    assert gcn_edge["target_node"] == "cluster_element_average_gcn"
    assert gcn_edge["operation"] == "structures.element_average_gcn"
    assert len(payload["asset_metadata"]["cluster_gcn_alloying_energy_views"]) == 4

    for alloy, modifier in (("cuzn", "Zn"), ("nizn", "Zn"), ("cuga", "Ga"), ("niga", "Ga")):
        evaluated = f"cluster_{alloy}_formation_free_energy_500k"
        evaluation = edges[f"evaluate_cluster_{alloy}_alloying_free_energy_500k"]
        assert evaluated in nodes
        assert evaluation["operation"] == "expressions.evaluate_symbol"
        assert evaluation["parameters"]["value"] == 500.0
        size_nodes = [
            f"cluster_{alloy}_formation_147_atoms",
            f"cluster_{alloy}_formation_309_atoms",
        ]
        for atom_count in (147, 309):
            assert edges[f"filter_cluster_{alloy}_{atom_count}_atoms"]["source_nodes"] == [
                evaluated
            ]
        view_edge = edges[f"save_cluster_{alloy}_gcn_alloying_500k_graph"]
        config = view_edge["parameters"]["config"]
        assert view_edge["source_nodes"] == size_nodes
        assert view_edge["parameters"]["graph_type"] == "xy"
        assert config["regression_by_series"] is True
        assert (config["figure_width"], config["figure_height"]) == (4.62, 3.255)
        assert [series["color"] for series in config["series"]] == [
            "#0072B2",
            "#D55E00",
        ]
        assert {series["x"] for series in config["series"]} == {
            f"average_{modifier}_GCN"
        }


def test_oxide_workspace_has_one_ga_charge_alloying_energy_view() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    expected_sources = []
    assert "graph_surface_ga_charge_vs_alloying_energy" in nodes
    combined = edges["concat_surfaces_cuga_facets_alloy_percent"]
    assert len(combined["source_nodes"]) == 4
    selected = edges["filter_surfaces_cuga_all_for_charge"]
    assert selected["source_nodes"] == ["surfaces_cuga_facets_alloy_percent"]
    assert "alloy_percent <= 33" not in selected["parameters"]["expression"]
    assert "Cu-slabs-110-Ga-surface-4x4x4-4" in selected["parameters"]["expression"]
    materialize = edges["materialize_surfaces_cuga_all_acf"]
    assert materialize["source_nodes"] == ["surfaces_cuga_all_for_charge"]
    assert materialize["operation"] == "charges.materialize_acf"
    bader = edges["calculate_surfaces_cuga_all_bader"]
    assert bader["source_nodes"] == ["surfaces_cuga_all_acf"]
    assert bader["operation"] == "charges.element_average_bader_by_coordinates"

    for facet in ("111", "211", "100", "110"):
        node_id = f"surfaces_cuga_{facet}_charge_0_to_1"
        expected_sources.append(node_id)
        assert node_id in nodes
        edge = edges[f"filter_{node_id}"]
        assert edge["source_nodes"] == ["surfaces_cuga_all_bader"]
        assert f"/{facet}/" in edge["parameters"]["expression"] or facet == "211"
        assert "average_Ga_Bader_charge_e >= 0" in edge["parameters"]["expression"]
        assert "average_Ga_Bader_charge_e <= 1" in edge["parameters"]["expression"]
        assert "surface_alloying_energy_eV_per_modifier <= 2" in edge["parameters"]["expression"]

    view = edges["save_surface_ga_charge_vs_alloying_energy_graph"]
    config = view["parameters"]["config"]
    assert view["source_nodes"] == expected_sources
    assert view["parameters"]["graph_type"] == "xy"
    assert config["regression"] == "None"
    assert len(config["series"]) == 4
    assert {series["label"] for series in config["series"]} == {
        "111",
        "211",
        "100",
        "110",
    }
    assert {series["x"] for series in config["series"]} == {
        "average_Ga_Bader_charge_e"
    }
    assert {series["y"] for series in config["series"]} == {
        "surface_alloying_energy_eV_per_modifier"
    }


def test_oxide_workspace_has_nizn_magnetization_alloying_energy_graph_node() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}

    graph_node = "graph_surface_zn_magnetization_vs_alloying_energy"
    assert graph_node in nodes
    view = edges["save_surface_zn_magnetization_vs_alloying_energy_graph"]
    assert view["target_node"] == graph_node
    assert view["operation"] == "view.saved_graph"
    config = view["parameters"]["config"]
    assert {series["label"] for series in config["series"]} == {
        "111",
        "211",
        "100",
        "110",
    }
    assert {series["x"] for series in config["series"]} == {
        "average_Zn_magnetic_moment_muB"
    }
    for facet in ("111", "211", "100", "110"):
        expression = edges[
            f"filter_surfaces_nizn_{facet}_zn_magnetization_0_to_0_2"
        ]["parameters"]["expression"]
        assert f"/{facet}/" in expression or facet == "211"
        assert "average_Zn_magnetic_moment_muB" not in expression
        assert "surface_alloying_energy_eV_per_modifier" not in expression
        assert "alloy_percent <= 100" in expression

    percent_graph_node = "graph_surface_nizn_alloy_percent_vs_ni_magnetization"
    assert percent_graph_node in nodes
    percent_view = edges[
        "save_surface_nizn_alloy_percent_vs_ni_magnetization_graph"
    ]
    assert percent_view["target_node"] == percent_graph_node
    assert set(percent_view["source_nodes"]) == set(view["source_nodes"])
    percent_config = percent_view["parameters"]["config"]
    assert {series["x"] for series in percent_config["series"]} == {
        "alloy_percent"
    }
    assert {series["y"] for series in percent_config["series"]} == {
        "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB"
    }
    assert percent_config["standard_deviation_filter"] is True
    assert percent_config["standard_deviations"] == 3
    assert percent_config["regression"] == "Linear regression"
    assert percent_config["regression_by_series"] is True
    series_by_facet = {
        series["label"]: series for series in percent_config["series"]
    }
    assert [series["label"] for series in percent_config["series"]] == [
        "111",
        "100",
        "211",
        "110",
    ]
    assert [series["color"] for series in percent_config["series"]] == [
        "#0072B2",
        "#C88033",
        "#50D050",
        "#D62728",
    ]
    assert {series["regression"] for series in series_by_facet.values()} == {
        "Linear regression"
    }


def test_oxide_workspace_has_niga_ga_neighbor_magnetization_graph() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    nodes = {node["id"]: node for node in payload["nodes"]}
    edges = {edge["id"]: edge for edge in payload["edges"]}
    operation = edges["calculate_niga_ni_moment_with_ga_neighbor"]
    assert operation["operation"] == "atomic_information.apply_function"
    assert operation["parameters"]["function"] == (
        "average_absolute_ni_magnetic_moment_with_ga_neighbor"
    )
    assert operation["parameters"]["output_column"] == (
        "average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB"
    )
    view_id = "save_surface_niga_alloy_percent_vs_ni_ga_neighbor_moment_graph"
    view = edges[view_id]
    assert view["target_node"] in nodes
    config = view["parameters"]["config"]
    assert config["standard_deviation_filter"] is True
    assert config["standard_deviations"] == 3
    assert config["regression_by_series"] is True
    assert {series["regression"] for series in config["series"]} == {
        "Linear regression"
    }
    assert {series["y"] for series in config["series"]} == {
        "average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB"
    }
    assert [series["label"] for series in config["series"]] == [
        "111",
        "100",
        "211",
        "110",
    ]
    assert [series["color"] for series in config["series"]] == [
        "#0072B2",
        "#C88033",
        "#50D050",
        "#D62728",
    ]
    for facet in ("111", "100", "211", "110"):
        expression = edges[
            f"filter_surfaces_niga_{facet}_ni_moment_with_ga_neighbor"
        ]["parameters"]["expression"]
        assert "alloy_percent <= 100" in expression


def test_temperature_phase_graphs_share_transition_derived_bounds_per_alloy() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    edges = {edge["id"]: edge for edge in payload["edges"]}
    declared = payload["asset_metadata"]["shared_phase_ratio_bounds"]

    for alloy in ("cuzn", "nizn", "cuga"):
        configs = [
            edges[f"save_{alloy}_{facet}_temperature_phase_graph"]["parameters"][
                "config"
            ]
            for facet in ("111", "211", "100", "110")
        ]
        configs.append(
            edges[f"save_{alloy}_bulk_temperature_phase_graph"]["parameters"][
                "config"
            ]
        )
        bounds = {
            (config["ratio_log_min"], config["ratio_log_max"])
            for config in configs
        }
        assert len(bounds) == 1
        key = f"{alloy}:{'Ni' if alloy == 'niga' else 'elemental_host'}"
        lower, upper = next(iter(bounds))
        assert float(lower) == declared[key]["ratio_log_min"]
        assert float(upper) == declared[key]["ratio_log_max"]
        assert declared[key]["margin_decades"] == 1.0
        assert declared[key]["maximum_abs_log10"] == 20.0
        assert declared[key]["bulk_transitions_included"] is False
        assert all(
            source.startswith("surfaces_")
            for source in declared[key]["margin_source_nodes"]
        )
        assert -20.0 <= float(lower) < float(upper) <= 20.0

    surface_configs = [
        edges[f"save_niga_{facet}_temperature_phase_graph{suffix}"]["parameters"][
            "config"
        ]
        for suffix in ("", "_ni3ga_reference")
        for facet in ("111", "211", "100", "110")
    ]
    assert len(
        {(config["ratio_log_min"], config["ratio_log_max"]) for config in surface_configs}
    ) == 1
    surface_declared = declared["niga:surface_all_reference_families"]
    surface_bounds = next(
        iter(
            {
                (config["ratio_log_min"], config["ratio_log_max"])
                for config in surface_configs
            }
        )
    )
    assert tuple(map(float, surface_bounds)) == (
        surface_declared["ratio_log_min"],
        surface_declared["ratio_log_max"],
    )

    bulk_configs = [
        edges[f"save_niga_bulk_temperature_phase_graph{suffix}"]["parameters"][
            "config"
        ]
        for suffix in ("", "_ni3ga_reference")
    ]
    assert len(
        {(config["ratio_log_min"], config["ratio_log_max"]) for config in bulk_configs}
    ) == 1
    bulk_declared = declared["niga:bulk_all_reference_families"]
    bulk_bounds = next(
        iter(
            {
                (config["ratio_log_min"], config["ratio_log_max"])
                for config in bulk_configs
            }
        )
    )
    assert tuple(map(float, bulk_bounds)) == (
        bulk_declared["ratio_log_min"],
        bulk_declared["ratio_log_max"],
    )
    assert declared["cuzn:elemental_host"]["ratio_log_max"] == 6.0
    assert declared["nizn:elemental_host"]["ratio_log_max"] == 8.0


def test_ni3ga_bulk_reference_branch_keeps_the_pure_ni_bulk_endpoint() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    edges = {edge["id"]: edge for edge in payload["edges"]}

    expression = edges["split_bulk_niga"]["parameters"]["expression"]
    assert "Ga.fillna(0) > 0" in expression
    assert "Ga.fillna(0) == 0" in expression
    assert "Name == 'Ni-bulk'" in expression


def test_oxide_workspace_rounds_alloy_percent_when_columns_are_created() -> None:
    payload, _text = _load("chapter3_four_alloys_oxide_references")
    expressions = [
        edge["parameters"]["expressions"]["alloy_percent"]
        for edge in payload["edges"]
        if "alloy_percent" in edge.get("parameters", {}).get("expressions", {})
    ]

    assert len(expressions) == 24
    assert all(expression.endswith(".round(1)") for expression in expressions)
    assert payload["asset_metadata"]["alloy_percent_rounding"] == {
        "decimals": 1,
        "rule": (
            "alloy_percent is rounded to one decimal immediately by every "
            "creation operation"
        ),
    }
