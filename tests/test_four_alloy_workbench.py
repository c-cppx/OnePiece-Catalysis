from __future__ import annotations

import json

import pandas as pd
import pytest
from ase import Atoms
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.dataframe_graph import execute_operation
from scripts.create_four_alloy_workbench import (
    ALLOY_PAIRS,
    CATEGORIES,
    FACET_LAYER_MAX_CLUSTERS,
    SURFACE_FACETS,
    alloy_expression,
)


def _add_declared_bulk_references(frame: pd.DataFrame, generator) -> pd.DataFrame:
    rows = []
    specifications = {
        "Cu": ("Cu-bulk-Cu32", 4, -4.0),
        "Ni": ("Ni-bulk-spin-bulk-ISIF7-notcubic", 1, -2.0),
        "Zn": ("Zn-bulk", 2, -1.0),
        "Ga": ("Ga-bulk-nospin-fcc", 4, -1.0),
    }
    for source_row, (element, (name, count, energy)) in enumerate(
        specifications.items(), start=100
    ):
        row = {column: None for column in generator.ANALYSIS_COLUMNS}
        row.update({column: 0 for column in generator.ELEMENT_COLUMNS})
        row.update(
            {
                "Name": name,
                "Formula": f"{element}{count}",
                "Path": f"/calc/{element}/bulk/reference",
                "E": energy,
                "natoms": count,
                element: count,
                "source_row": source_row,
                "struc": Atoms(f"{element}{count}"),
            }
        )
        rows.append(row)
    for source_row, (name, formula, energy, counts) in enumerate(
        (
            ("ZnO-bulk", "O2Zn2", -8.0, {"Zn": 2, "O": 2}),
            (
                "Ga2O3-bulk-mp-886",
                "Ga8O12",
                -80.0,
                {"Ga": 8, "O": 12},
            ),
        ),
        start=200,
    ):
        row = {column: None for column in generator.ANALYSIS_COLUMNS}
        row.update({column: 0 for column in generator.ELEMENT_COLUMNS})
        row.update(
            {
                "Name": name,
                "Formula": formula,
                "Path": f"/calc/oxide/{name}",
                "E": energy,
                "natoms": sum(counts.values()),
                "source_row": source_row,
                "struc": Atoms(formula),
                **counts,
            }
        )
        rows.append(row)
    for source_row, (name, formula, energy, entropies) in enumerate(
        (
            ("gasphases-H2", "H2", -7.0, (0.001, 0.0002, 0.0)),
            ("gasphases-H2O", "H2O", -13.0, (0.0015, 0.0005, 0.0001)),
        ),
        start=300,
    ):
        row = {column: None for column in generator.ANALYSIS_COLUMNS}
        row.update({column: 0 for column in generator.ELEMENT_COLUMNS})
        row.update(
            {
                "Name": name,
                "Formula": formula,
                "Path": f"/calc/gasphases/{name.removeprefix('gasphases-')}",
                "E": energy,
                "natoms": sum(int(char) for char in formula if char.isdigit()) or 1,
                "source_row": source_row,
                "S_trans": entropies[0],
                "S_rot": entropies[1],
                "S_vib": entropies[2],
            }
        )
        rows.append(row)
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def test_three_calculation_families_produce_twelve_alloy_dataframes() -> None:
    rows = []
    paths = {
        "bulk": "/calc/material/bulk/fcc",
        "cluster": "/calc/material/cluster/147/nonpolarized/bulk/site",
        "surfaces": "/calc/material/symmetricslab/100/clean",
    }
    for category, path in paths.items():
        for alloy, (first, second) in ALLOY_PAIRS.items():
            counts = {element: 0 for element in ("Cu", "Ni", "Zn", "Ga")}
            counts[first] = 1
            counts[second] = 1
            rows.append({"Name": f"{category}-{alloy}", "Path": path, **counts})
    frame = pd.DataFrame(rows)

    outputs: dict[str, pd.DataFrame] = {}
    category_indexes: list[set[int]] = []
    for category, specification in CATEGORIES.items():
        family, _ = execute_operation(
            "rows.filter", [frame], {"expression": specification["expression"]}
        )
        category_indexes.append(set(family.index))
        for alloy, pair in ALLOY_PAIRS.items():
            result, _ = execute_operation(
                "rows.filter", [family], {"expression": alloy_expression(*pair)}
            )
            outputs[f"{category}_{alloy.lower()}"] = result

    assert len(outputs) == 12
    assert all(len(result) == 1 for result in outputs.values())
    assert set.union(*category_indexes) == set(frame.index)
    assert sum(len(indexes) for indexes in category_indexes) == len(frame)


def test_every_surface_alloy_is_split_into_four_facet_families() -> None:
    rows = []
    facet_paths = {
        "111": "/calc/material/slabs/111/clean",
        "211": "/calc/material/slabs/211/clean",
        "211_hk": "/calc/material/slabs/211_hk/clean",
        "100": "/calc/material/symmetricslab/100/clean",
        "110": "/calc/material/slabs/110/clean",
    }
    for alloy, (first, second) in ALLOY_PAIRS.items():
        for path_facet, path in facet_paths.items():
            counts = {element: 0 for element in ("Cu", "Ni", "Zn", "Ga")}
            counts[first] = 1
            counts[second] = 1
            rows.append(
                {"Name": f"{alloy}-{path_facet}", "Path": path, **counts}
            )
    frame = pd.DataFrame(rows)

    outputs: dict[str, pd.DataFrame] = {}
    for alloy, pair in ALLOY_PAIRS.items():
        alloy_frame, _ = execute_operation(
            "rows.filter", [frame], {"expression": alloy_expression(*pair)}
        )
        for facet, expression in SURFACE_FACETS.items():
            result, _ = execute_operation(
                "rows.filter", [alloy_frame], {"expression": expression}
            )
            outputs[f"{alloy}_{facet}"] = result

    assert len(outputs) == 16
    assert all(
        len(result) == (2 if name.endswith("_211") else 1)
        for name, result in outputs.items()
    )


@pytest.mark.parametrize("alloy", ("cuzn", "nizn", "cuga", "niga"))
def test_generated_facet_filters_are_parallel(
    tmp_path, monkeypatch: pytest.MonkeyPatch, alloy: str
) -> None:
    from scripts import create_four_alloy_workbench as generator

    data = {column: [None] for column in generator.ANALYSIS_COLUMNS}
    data.update({column: [0] for column in generator.ELEMENT_COLUMNS})
    data.update(
        {
            "Name": ["CuZn-111"],
            "Path": ["/calc/material/slabs/111/clean"],
            "Cu": [1],
            "Zn": [1],
            "natoms": [2],
            "struc": [Atoms("CuZn", positions=[[0, 0, 0], [0, 0, 2]])],
        }
    )
    source_frame = _add_declared_bulk_references(pd.DataFrame(data), generator)
    monkeypatch.setattr(
        generator,
        "read_dataset_path",
        lambda *_args, **_kwargs: source_frame,
    )
    target = tmp_path / "workspace.onepiece-workbench.json"

    generator.build_workspace(tmp_path / "source.hdf", target)

    payload = json.loads(target.read_text())
    edges = {edge["id"]: edge for edge in payload["edges"]}
    nodes = {node["id"]: node for node in payload["nodes"]}
    node_items = list(nodes.items())
    overlaps = []
    for position, (left_id, left) in enumerate(node_items):
        for right_id, right in node_items[position + 1 :]:
            intersects = (
                left["x"] < right["x"] + 210
                and left["x"] + 210 > right["x"]
                and left["y"] < right["y"] + 88
                and left["y"] + 88 > right["y"]
            )
            if intersects:
                overlaps.append((left_id, right_id))
    assert overlaps == []

    label_overlaps = []
    for edge_id, edge in edges.items():
        source = nodes[edge["source_nodes"][0]]
        target = nodes[edge["target_node"]]
        midpoint_x = (source["x"] + 210 + target["x"]) / 2
        midpoint_y = (source["y"] + target["y"] + 88) / 2
        for node_id, node in node_items:
            if node_id in {edge["source_nodes"][0], edge["target_node"]}:
                continue
            intersects = (
                midpoint_x - 80 < node["x"] + 210
                and midpoint_x + 80 > node["x"]
                and midpoint_y - 17 < node["y"] + 88
                and midpoint_y + 17 > node["y"]
            )
            if intersects:
                label_overlaps.append((edge_id, node_id))
    assert label_overlaps == []

    def segment_intersects_node(
        start: tuple[float, float],
        end: tuple[float, float],
        node: dict[str, object],
    ) -> bool:
        left, right = float(node["x"]), float(node["x"]) + 210
        top, bottom = float(node["y"]), float(node["y"]) + 88
        x1, y1 = start
        x2, y2 = end
        dx, dy = x2 - x1, y2 - y1
        lower, upper = 0.0, 1.0
        for direction, distance in (
            (-dx, x1 - left),
            (dx, right - x1),
            (-dy, y1 - top),
            (dy, bottom - y1),
        ):
            if direction == 0:
                if distance < 0:
                    return False
                continue
            fraction = distance / direction
            if direction < 0:
                if fraction > upper:
                    return False
                lower = max(lower, fraction)
            else:
                if fraction < lower:
                    return False
                upper = min(upper, fraction)
        return True

    line_overlaps = []
    for edge_id, edge in edges.items():
        target = nodes[edge["target_node"]]
        end = (float(target["x"]), float(target["y"]) + 44)
        for source_position, source_id in enumerate(edge["source_nodes"]):
            source = nodes[source_id]
            start = (float(source["x"]) + 210, float(source["y"]) + 44)
            if source_position == 0:
                segments = [(start, end)]
            else:
                route_x = (
                    float(target["x"]) - 30
                    if float(target["x"]) >= float(source["x"])
                    else float(target["x"]) + 240
                )
                segments = [
                    (start, (route_x, start[1])),
                    ((route_x, start[1]), (route_x, end[1])),
                    ((route_x, end[1]), end),
                ]
            for node_id, node in node_items:
                if node_id in {source_id, edge["target_node"]}:
                    continue
                if any(
                    segment_intersects_node(segment_start, segment_end, node)
                    for segment_start, segment_end in segments
                ):
                    line_overlaps.append((edge_id, source_id, node_id))
    assert line_overlaps == []

    cluster_bottom = max(
        node["y"] + 88
        for node_id, node in node_items
        if node_id.startswith("cluster_")
    )
    surface_top = min(
        node["y"]
        for node_id, node in node_items
        if node_id.startswith("surfaces")
    )
    assert surface_top - cluster_bottom >= 200
    source_id = f"surfaces_{alloy}"
    assert "calculate_surface_layer_count" not in edges
    assert "surfaces_with_layer_count" not in nodes
    assert edges["assign_surface_references"]["source_nodes"] == ["surfaces"]
    assert edges["assign_surface_references"]["target_node"] == (
        "surfaces_with_references"
    )
    assert edges["assign_surface_references"]["operation"] == (
        "references.surface_names"
    )
    assert edges["calculate_surface_alloying_energy"]["source_nodes"] == [
        "surfaces_with_references",
        "elemental_reservoirs",
        "oxide_reservoirs",
    ]
    assert edges["calculate_surface_alloying_energy"]["operation"] == "python.function"
    assert "def transform(calculations, elemental_reservoirs, oxide_reservoirs)" in edges[
        "calculate_surface_alloying_energy"
    ]["parameters"]["code"]
    assert edges["evaluate_surface_alloying_energy_H2O_H2"]["source_nodes"] == [
        "surfaces_with_symbolic_alloying_energy"
    ]
    assert edges[f"split_{source_id}"]["source_nodes"] == [
        "surfaces_with_alloying_energy_H2O_H2"
    ]
    assert "layer_count" not in nodes[source_id]["display_columns"]
    assert "surface_reference_name" in nodes[source_id]["display_columns"]
    assert "surface_reference_status" not in nodes[source_id]["display_columns"]
    assert "surface_reference_E_eV" not in nodes[source_id]["display_columns"]
    assert "surface_reference_path" not in nodes[source_id]["display_columns"]
    assert "surface_alloying_energy_symbolic_eV_per_modifier" in nodes[source_id][
        "display_columns"
    ]
    assert "surface_alloying_energy_H2O_H2_eV_per_modifier" in nodes[source_id][
        "display_columns"
    ]
    assert edges["filter_gas_phases"]["source_nodes"] == ["all_data"]
    assert edges["filter_gas_phases"]["operation"] == "rows.filter_gas_phases"
    assert edges["calculate_gas_free_energy"]["source_nodes"] == ["gas_phases"]
    assert edges["calculate_gas_free_energy"]["parameters"]["output_column"] == "Free_G"
    assert edges["calculate_adsorption_free_energy"]["source_nodes"] == [
        "analysis_columns"
    ]
    assert edges["calculate_analysis_average_gcn"]["source_nodes"] == [
        "analysis_free_g_with_gases"
    ]
    assert edges["calculate_analysis_average_bader"]["source_nodes"] == [
        "analysis_free_g_gcn"
    ]
    assert all(
        edges[f"classify_{category}"]["source_nodes"]
        == ["analysis_free_g_gcn_bader"]
        for category in CATEGORIES
    )
    assert edges["combine_free_energy_rows"]["source_nodes"] == [
        "analysis_free_g",
        "gas_free_energy",
    ]
    assert edges["create_elemental_energies"]["source_nodes"] == [
        "analysis_free_g_gcn_bader"
    ]
    assert nodes["elemental_energies"]["display_columns"][0] == "Name"
    facet_edges = [
        edges[f"filter_{source_id}_{facet}"] for facet in SURFACE_FACETS
    ]
    assert all(edge["source_nodes"] == [source_id] for edge in facet_edges)
    assert len({nodes[edge["target_node"]]["x"] for edge in facet_edges}) == 1
    assert edges["select_elemental_reservoirs"]["source_nodes"] == ["bulk"]
    assert edges["select_cluster_host_references"]["source_nodes"] == ["cluster"]
    assert edges[f"calculate_bulk_{alloy}_formation"]["source_nodes"] == [
        f"bulk_{alloy}",
        "elemental_reservoirs",
    ]
    assert edges[f"calculate_bulk_{alloy}_formation"]["parameters"][
        "round_decimals"
    ] == 3
    assert f"calculate_cluster_{alloy}_gcn" not in edges
    assert f"calculate_cluster_{alloy}_bader" not in edges
    expected_host = next(
        host for name, (host, _modifier) in ALLOY_PAIRS.items() if name.lower() == alloy
    )
    descriptor_node = f"cluster_{alloy}"
    magnetization_edge_id = f"calculate_cluster_{alloy}_magnetization"
    if expected_host == "Ni":
        magnetization_edge = edges[magnetization_edge_id]
        assert magnetization_edge["source_nodes"] == [descriptor_node]
        assert magnetization_edge["operation"] == "magnetism.element_average"
        descriptor_node = f"cluster_{alloy}_magnetization"
        assert magnetization_edge["target_node"] == descriptor_node
    else:
        assert magnetization_edge_id not in edges
    assert edges[f"calculate_cluster_{alloy}_formation"]["source_nodes"] == [
        descriptor_node,
        "cluster_host_references",
        "elemental_reservoirs",
    ]
    assert edges[f"calculate_cluster_{alloy}_formation"]["parameters"][
        "round_decimals"
    ] == 3
    assert edges[f"calculate_cluster_{alloy}_formation"]["parameters"][
        "host"
    ] == expected_host
    size_edges = [
        edges[f"filter_cluster_{alloy}_{atom_count}_atoms"]
        for atom_count in (147, 309)
    ]
    assert all(
        edge["source_nodes"] == [f"cluster_{alloy}_formation"]
        for edge in size_edges
    )
    assert [edge["parameters"]["expression"] for edge in size_edges] == [
        "natoms == 147",
        "natoms == 309",
    ]
    size_targets = [edge["target_node"] for edge in size_edges]
    assert size_targets == [
        f"cluster_{alloy}_formation_147_atoms",
        f"cluster_{alloy}_formation_309_atoms",
    ]
    assert len({nodes[target]["x"] for target in size_targets}) == 1
    assert len({nodes[target]["y"] for target in size_targets}) == 2
    for facet in SURFACE_FACETS:
        facet_id = f"{source_id}_{facet}"
        layer_id = f"{facet_id}_layers"
        result_id = f"{facet_id}_alloy_percent"
        layer_edge = edges[f"count_layers_{alloy}_{facet}"]
        calculation_edge = edges[f"calculate_alloy_percent_{alloy}_{facet}"]
        assert layer_edge["source_nodes"] == [facet_id]
        assert layer_edge["target_node"] == layer_id
        assert layer_edge["parameters"]["max_clusters"] == FACET_LAYER_MAX_CLUSTERS[facet]
        assert layer_edge["parameters"]["kmeans_init"] == "k-means++"
        assert layer_edge["parameters"]["kmeans_n_init"] == 3
        assert layer_edge["parameters"]["kmeans_max_iter"] == 100
        assert calculation_edge["source_nodes"] == [layer_id]
        assert calculation_edge["target_node"] == result_id
        assert list(calculation_edge["parameters"]["expressions"]) == [
            "alloy_percent",
            "alloy_fraction",
            "alloy_system",
            "alloy_facet",
            "host_element",
            "modifier_element",
            "alloy_energy_reference_scheme",
            "alloy_composition_model_eligible",
        ]
        assert "layer_count" in nodes[layer_id]["display_columns"]
        assert "alloy_percent" in nodes[result_id]["display_columns"]
        assert "alloy_fraction" in nodes[result_id]["display_columns"]
        assert "alloy_system" in nodes[result_id]["display_columns"]
        assert "alloy_facet" in nodes[result_id]["display_columns"]


def test_surface_alloying_free_g_at_zero_matches_electronic_energy() -> None:
    import sympy as sp

    from scripts import create_four_alloy_workbench as generator

    temperature = sp.Symbol("T")
    calculations = pd.DataFrame(
        [
            {
                "Name": "Cu-slabs-111-clean-2x2x4",
                "surface_reference_name": "Cu-slabs-111-clean-2x2x4",
                "E": -20.0,
                "Free_G": sp.Float(-20.0) - temperature * sp.Float(0.002),
                "Cu": 16,
                "Ni": 0,
                "Zn": 0,
                "Ga": 0,
            },
            {
                "Name": "Cu-slabs-111-Zn-2x2x4-1",
                "surface_reference_name": "Cu-slabs-111-clean-2x2x4",
                "E": -21.0,
                "Free_G": sp.Float(-21.0) - temperature * sp.Float(0.003),
                "Cu": 15,
                "Ni": 0,
                "Zn": 1,
                "Ga": 0,
            },
        ]
    )
    elemental = pd.DataFrame(
        {
            "species": ["Cu", "Zn"],
            "energy_eV_per_atom": [-1.0, -0.5],
        }
    )
    oxides = pd.DataFrame(
        {
            "modifier": ["Zn"],
            "oxide_energy_eV_per_formula": [-8.0],
            "modifier_atoms_per_formula": [1.0],
            "oxygen_atoms_per_formula": [1.0],
        }
    )
    gases = pd.DataFrame(
        {
            "Name": ["gasphases-H2", "gasphases-H2O"],
            "Free_G": [
                sp.Float(-7.0) - temperature * sp.Float(0.0012),
                sp.Float(-13.0) - temperature * sp.Float(0.0021),
            ],
        }
    )

    free_g_result, _ = execute_operation(
        "python.function",
        [calculations, elemental, oxides, gases],
        {"code": generator.SURFACE_ALLOYING_FREE_G_PYTHON_CODE},
    )
    electronic_result, _ = execute_operation(
        "python.function",
        [calculations, elemental, oxides],
        {"code": generator.SURFACE_ALLOYING_PYTHON_CODE},
    )
    electronic_t0, _ = execute_operation(
        "expressions.evaluate_symbol",
        [electronic_result],
        {
            "input_column": generator.SURFACE_ALLOYING_SYMBOLIC_COLUMN,
            "symbol": "mu_O",
            "value": -13.0 - (-7.0),
            "output_column": "electronic_alloying_energy",
            "round_decimals": 3,
        },
    )
    free_g_t0, audit = execute_operation(
        "expressions.evaluate_symbol",
        [free_g_result],
        {
            "input_column": generator.SURFACE_ALLOYING_FREE_G_COLUMN,
            "symbol": "T",
            "value": 0.0,
            "output_column": generator.SURFACE_ALLOYING_FREE_G_T0_COLUMN,
            "round_decimals": 3,
        },
    )

    assert free_g_t0.loc[
        1, generator.SURFACE_ALLOYING_FREE_G_T0_COLUMN
    ] == pytest.approx(electronic_t0.loc[1, "electronic_alloying_energy"])
    assert audit.added_columns == (generator.SURFACE_ALLOYING_FREE_G_T0_COLUMN,)


def test_rebuild_existing_workspace_preserves_custom_edges_and_recalculates_layers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import create_four_alloy_workbench as generator

    def source_frame(layer_count: int) -> pd.DataFrame:
        data = {column: [None] for column in generator.ANALYSIS_COLUMNS}
        data.update({column: [0] for column in generator.ELEMENT_COLUMNS})
        data.update(
            {
                "Name": ["CuZn-111"],
                "Path": ["/calc/material/slabs/111/clean"],
                "Cu": [1],
                "Zn": [1],
                "natoms": [2 * layer_count],
                "struc": [
                    Atoms(
                        f"Cu{2 * layer_count}",
                        positions=[
                            (float(atom), 0.0, 2.0 * layer + 0.01 * atom)
                            for layer in range(layer_count)
                            for atom in range(2)
                        ],
                    )
                ],
            }
        )
        return _add_declared_bulk_references(pd.DataFrame(data), generator)

    active_source = [source_frame(2)]
    monkeypatch.setattr(
        generator,
        "read_dataset_path",
        lambda *_args, **_kwargs: active_source[0],
    )
    target = tmp_path / "workspace.onepiece-workbench.json"
    generator.build_workspace(tmp_path / "source.hdf", target)

    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["nodes"].append(
        {
            "id": "custom_result",
            "name": "Custom result",
            "x": 2100,
            "y": 100,
            "description": "User-added branch",
            "display_columns": ["layer_count", "double_layers"],
        }
    )
    payload["edges"].append(
        {
            "id": "custom_edge",
            "source_nodes": ["surfaces_cuzn_111_layers"],
            "target_node": "custom_result",
            "operation": "columns.calculate",
            "parameters": {"expressions": {"double_layers": "layer_count * 2"}},
            "label": "User calculation",
        }
    )
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    active_source[0] = source_frame(3)

    counts = generator.rebuild_existing_workspace(tmp_path / "source.hdf", target)

    rebuilt_payload = json.loads(target.read_text(encoding="utf-8"))
    assert any(edge["id"] == "custom_edge" for edge in rebuilt_payload["edges"])
    assert counts["custom_result"] == 1
    assert rebuilt_payload["snapshot_nodes"] == ["all_data"]
    assert rebuilt_payload["materialization_policy"] == "roots_only_run_all"
    frames = LazySnapshotFrames(target.with_suffix(".h5"), ("all_data",))
    assert tuple(frames) == ("all_data",)
    assert "custom_result" not in frames
