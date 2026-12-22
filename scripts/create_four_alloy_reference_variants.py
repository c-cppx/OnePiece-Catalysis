"""Create electronic-bulk and oxide-buffered variants of the Chapter 3 workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS
from onepiece.dataframe_graph import TransformationEdge, execute_operation
from onepiece.dftdataframe_import import drop_redundant_calculation_path_columns
from onepiece.phase_diagrams import (
    h2o_h2_ratio_from_co2_conversion_percent,
    shared_phase_boundary_log10_bounds,
)
from onepiece.sources import read_dataset_path
from onepiece.workspace_columns import (
    canonicalize_alloy_workspace_columns,
    legacyize_alloy_workspace_columns,
)

try:
    from scripts.create_four_alloy_workbench import (
        CHARGE_INPUT_COLUMNS,
        GLOBAL_BADER_PARAMETERS,
        THERMOCHEMISTRY_INPUT_COLUMNS,
        WORKSPACE_SOURCE_COLUMNS,
    )
except ModuleNotFoundError:  # Direct execution from the scripts directory.
    from create_four_alloy_workbench import (  # type: ignore[no-redef]
        CHARGE_INPUT_COLUMNS,
        GLOBAL_BADER_PARAMETERS,
        THERMOCHEMISTRY_INPUT_COLUMNS,
        WORKSPACE_SOURCE_COLUMNS,
    )

ALLOYS = ("cuzn", "nizn", "cuga", "niga")
ALLOY_LABELS = {
    "cuzn": "CuZn",
    "nizn": "NiZn",
    "cuga": "CuGa",
    "niga": "NiGa",
}
ALLOY_ELEMENTS = {
    "cuzn": ("Cu", "Zn"),
    "nizn": ("Ni", "Zn"),
    "cuga": ("Cu", "Ga"),
    "niga": ("Ni", "Ga"),
}
FACETS = ("111", "211", "100", "110")
CATEGORIES = ("bulk", "cluster", "surfaces")
ASE_JMOL_COLORS = {
    "Cu": "#C88033",
    "Ni": "#50D050",
    "Zn": "#7D80B0",
    "Ga": "#C28F8F",
}
ALLOY_PHASE_COLORS = {
    "cuzn": ["#C88033", "#3E4058", "#7D80B0"],
    "nizn": ["#50D050", "#3E4058", "#7D80B0"],
    "cuga": ["#C88033", "#614848", "#C28F8F"],
    "niga": ["#50D050", "#614848", "#C28F8F"],
}
NI3GA_REFERENCE_PHASE_COLORS = ["#8C5A24", "#614848", "#886464"]
CO2_METHANOL_CONVERSION_PERCENTAGES = (5.0, 20.0)
GA_CHARGE_FACET_COLORS = {
    ("cuga", "111"): "#C88033",
    ("cuga", "211"): "#E69F00",
    ("cuga", "100"): "#A65E1E",
    ("cuga", "110"): "#F0B66A",
}
ZN_MAGNETIC_FACET_COLORS = {
    "111": "#2F6B3A",
    "211": "#50D050",
    "100": "#285943",
    "110": "#80C98A",
}
GA_MAGNETIC_FACET_COLORS = {
    "111": "#7A4545",
    "211": "#C28F8F",
    "100": "#5F3434",
    "110": "#D9AAAA",
}
NEIGHBOUR_MAGNETIC_FACET_COLORS = {
    "111": "#0072B2",
    "100": "#C88033",
    "211": "#50D050",
    "110": "#D62728",
}
NEIGHBOUR_MAGNETIC_FACET_ORDER = ("111", "100", "211", "110")


def _co2_methanol_conversion_line(
    conversion_percent: float,
) -> dict[str, object]:
    displayed_ratio = 1.0 / float(
        h2o_h2_ratio_from_co2_conversion_percent(conversion_percent)
    )
    return {
        "y": displayed_ratio,
        "label": f"{conversion_percent:g} % CO2 conversion to Methanol",
        "label_font_size": 18,
        "color": "#202020",
        "dash": "dash",
        "width": 1.2,
        "label_position": "top left",
    }


def _by_id(items: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(item["id"]): item for item in items}


def _remove(payload: dict[str, object], node_ids: set[str]) -> None:
    payload["nodes"] = [node for node in payload["nodes"] if str(node["id"]) not in node_ids]
    payload["edges"] = [
        edge
        for edge in payload["edges"]
        if str(edge["target_node"]) not in node_ids
        and not set(map(str, edge["source_nodes"])) & node_ids
    ]


def _shorten_edge_labels(payload: dict[str, object]) -> None:
    """Use compact canvas labels while retaining full IDs and parameters."""

    replacements = {
        "Keep complete <=1 ML surface rows; remove backup/bulk/new and clean-path adatoms": "Eligible surface rows",
        "Construct complete per-area pressure-dependent phase functions": "Phase functions",
        "Keep the lowest-energy row per coverage": "Lowest per coverage",
        "Remove temporary phase-selection score": "Drop phase score",
        "Sort each coverage from lowest free energy per area": "Sort by free energy",
        "Calculate the 550.15 K selection free energy per surface area": "Phase score @ 550 K",
        "Keep four-layer slabs": "Four-layer slabs",
        "Keep surface coverages at or below one monolayer": "Coverage <= 1 ML",
        "Calculate 211 top-row validity and step-edge coverage": "211 top-row audit",
        "Keep exclusive uppermost step-row modifiers at <=1 ML": "Valid 211 top row",
        "Remove temporary geometry-status column": "Drop geometry status",
        "Assign compatible Ni3Ga clean references": "Assign Ni3Ga reference",
        "Recalculate Ni3Ga-referenced surface alloying E": "Ni3Ga alloying E",
        "Recalculate Ni3Ga-referenced surface alloying free energy": "Ni3Ga alloying G",
        "Adapt elemental E rows for numeric recipes": "Elemental E adapter",
        "Assign clean surface references from Name": "Assign clean references",
        "Calculate adsorption free energy": "Adsorption free G",
        "Calculate bulk Free_G from E and S_vib": "Bulk free G",
        "Calculate clusters Free_G from E and S_vib": "Cluster free G",
        "Calculate surfaces Free_G from E and S_vib": "Surface free G",
        "Calculate gas free energy": "Gas free G",
        "Combine adsorption and gas Free_G rows": "Combine free-G rows",
        "Calculate surface alloying E from elemental rows": "Surface alloying E",
        "Calculate surface alloying free energy from elemental rows": "Surface alloying G",
        "Create numeric elemental energy table": "Elemental energies",
        "Keep Cu/Ni/Zn/Ga rows; exclude XANES": "Allowed metals",
        "Filter gas phases": "Gas phases",
        "Select analysis columns": "Analysis columns",
        "Select pure Cu/Ni cluster references": "Cluster references",
        "Rebase NiGa bulk phase expressions to Ni3Ga bulk": "Rebase to Ni3Ga bulk",
    }
    for edge in payload["edges"]:
        label = str(edge.get("label", ""))
        ni3ga = label.endswith(" · Ni3Ga reference")
        if ni3ga:
            label = label.removesuffix(" · Ni3Ga reference")
        label = replacements.get(label, label)
        patterns = (
            (r"^Calculate (CuGa|CuZn|NiGa|NiZn) (100|110|111|211) alloy percent$", r"\1 \2 alloy %"),
            (r"^Calculate bulk alloy percent$", "Bulk alloy %"),
            (r"^Count (100|110|111|211) slab layers$", r"\1 layer count"),
            (r"^Keep (100|110|111|211) facets$", r"\1 facets"),
            (r"^Keep (Ni|Ni3Ga) reference family after (100|110|111|211) split$", r"\2 \1 references"),
            (r"^Calculate (CuGa|CuZn|NiGa|NiZn) bulk formation free energy$", r"\1 bulk formation G"),
            (r"^Calculate (CuGa|CuZn|NiGa|NiZn) bulk formation per atom$", r"\1 bulk formation E"),
            (r"^Calculate (CuGa|CuZn|NiGa|NiZn) cluster alloying free energy$", r"\1 cluster alloying G"),
            (r"^Calculate (CuGa|CuZn|NiGa|NiZn) cluster formation$", r"\1 cluster formation E"),
            (r"^Calculate (NiGa|NiZn) average magnetization by element$", r"\1 mean magnetization"),
            (r"^Keep (CuGa|CuZn|NiGa|NiZn) clusters with (147|309) atoms$", r"\1 \2-atom clusters"),
            (r"^Split Bulk into (CuGa|CuZn|NiGa|NiZn)$", r"\1 bulk"),
            (r"^Split Clusters into (CuGa|CuZn|NiGa|NiZn)$", r"\1 clusters"),
            (r"^Split Surfaces into (CuGa|CuZn|NiGa|NiZn)$", r"\1 surfaces"),
        )
        for pattern, replacement in patterns:
            label = re.sub(pattern, replacement, label)
        edge["label"] = f"{label} · Ni3Ga" if ni3ga else label


def _add_surface_element_gcn_branch(payload: dict[str, object]) -> None:
    """Add an optional, position-derived element-average GCN surface table."""

    nodes = _by_id(payload["nodes"])
    source = nodes["surfaces"]
    node_id = "surfaces_element_average_gcn"
    payload["nodes"].append(
        {
            **source,
            "id": node_id,
            "name": "Surfaces + element-average GCN",
            "x": 2600.0,
            "y": 2450.0,
            "description": (
                "Optional descriptor branch: get_GCN on ASE positions in struc, "
                "then mean atomic GCN for each chemical element"
            ),
            "display_columns": [
                "Name",
                "average_Cu_GCN",
                "average_Ni_GCN",
                "average_Zn_GCN",
                "average_Ga_GCN",
                "Path",
            ],
        }
    )
    payload["edges"].append(
        {
            "id": "calculate_surface_element_average_gcn",
            "source_nodes": ["surfaces"],
            "target_node": node_id,
            "operation": "structures.element_average_gcn",
            "parameters": {
                "structure_column": "struc",
                "cutoff": None,
                "cutoff_scale": 1.2,
                "skin": 0.0,
                "max_coordination": 12.0,
                "column_template": "average_{element}_GCN",
            },
            "label": "Element-average GCN",
        }
    )


def _add_cluster_gcn_energy_views(payload: dict[str, object]) -> None:
    """Add efficient cluster GCN enrichment and one 147/309 XY view per alloy."""

    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])

    gcn_node_id = "cluster_element_average_gcn"
    cluster_source = nodes["cluster_free_g"]
    payload["nodes"].append(
        {
            **cluster_source,
            "id": gcn_node_id,
            "name": "Clusters + element-average GCN",
            "x": 3020.0,
            "y": 1850.0,
            "description": "One shared position-derived GCN calculation for all cluster alloys",
            "display_columns": [
                "Name",
                "natoms",
                "average_Cu_GCN",
                "average_Ni_GCN",
                "average_Zn_GCN",
                "average_Ga_GCN",
                "Path",
            ],
        }
    )
    payload["edges"].append(
        {
            "id": "calculate_cluster_element_average_gcn",
            "source_nodes": ["cluster_free_g"],
            "target_node": gcn_node_id,
            "operation": "structures.element_average_gcn",
            "parameters": {
                "structure_column": "struc",
                "cutoff": None,
                "cutoff_scale": 1.2,
                "skin": 0.0,
                "max_coordination": 12.0,
                "column_template": "average_{element}_GCN",
            },
            "label": "Cluster element GCN",
        }
    )

    graph_assets: list[dict[str, object]] = []
    for alloy in ALLOYS:
        modifier = ALLOY_ELEMENTS[alloy][1]
        prefix = f"cluster_{alloy}"
        for node_id, node in nodes.items():
            if node_id == prefix or node_id.startswith(f"{prefix}_"):
                node["x"] = float(node["x"]) + 420.0
        edges[f"split_cluster_{alloy}"]["source_nodes"] = [gcn_node_id]

        free_node_id = f"{prefix}_formation_free_energy"
        evaluated_node_id = f"{free_node_id}_500k"
        free_node = nodes[free_node_id]
        y_column = "cluster_alloying_free_energy_500K_eV_per_modifier"
        evaluated_node = {
            **free_node,
            "id": evaluated_node_id,
            "name": f"Clusters · {ALLOY_LABELS[alloy]} · alloying free energy at 500 K",
            "x": float(free_node["x"]) + 420.0,
            "description": "Numerical per-modifier cluster alloying free energy at 500 K",
            "display_columns": [
                *free_node.get("display_columns", []),
                y_column,
            ],
        }
        evaluated_edge = {
            "id": f"evaluate_{prefix}_alloying_free_energy_500k",
            "source_nodes": [free_node_id],
            "target_node": evaluated_node_id,
            "operation": "expressions.evaluate_symbol",
            "parameters": {
                "input_column": "cluster_alloying_free_energy_eV_per_modifier",
                "symbol": "T",
                "value": 500.0,
                "output_column": y_column,
                "round_decimals": None,
            },
            "label": "Alloying G @ 500 K",
        }
        payload["nodes"].append(evaluated_node)
        payload["edges"].append(evaluated_edge)
        nodes[evaluated_node_id] = evaluated_node
        edges[evaluated_edge["id"]] = evaluated_edge

        size_nodes = []
        for atom_count in (147, 309):
            size_node_id = f"{prefix}_formation_{atom_count}_atoms"
            size_node = nodes[size_node_id]
            size_node["x"] = float(evaluated_node["x"]) + 420.0
            edges[f"filter_{prefix}_{atom_count}_atoms"]["source_nodes"] = [
                evaluated_node_id
            ]
            size_nodes.append(size_node_id)

        view_id = f"cluster_{alloy}_gcn_alloying_500k"
        view_x = float(nodes[size_nodes[0]]["x"]) + 420.0
        view_y = 0.5 * sum(float(nodes[node_id]["y"]) for node_id in size_nodes)
        graph_node_id = f"graph_{view_id}"
        payload["nodes"].append(
            {
                "id": graph_node_id,
                "name": f"{ALLOY_LABELS[alloy]} clusters · GCN vs alloying G",
                "x": view_x,
                "y": view_y,
                "description": "147- and 309-atom cluster trends with separate regressions",
                "display_columns": [],
            }
        )
        payload["edges"].append(
            {
                "id": f"save_{view_id}_graph",
                "source_nodes": size_nodes,
                "target_node": graph_node_id,
                "operation": "view.saved_graph",
                "parameters": {
                    "graph_type": "xy",
                    "config_version": 1,
                    "config": {
                        "title": f"{ALLOY_LABELS[alloy]} clusters at 500 K",
                        "series": [
                            {
                                "node_id": size_nodes[0],
                                "x": f"average_{modifier}_GCN",
                                "y": y_column,
                                "label": "147 atoms",
                                "color": "#0072B2",
                            },
                            {
                                "node_id": size_nodes[1],
                                "x": f"average_{modifier}_GCN",
                                "y": y_column,
                                "label": "309 atoms",
                                "color": "#D55E00",
                            },
                        ],
                        "regression": "Linear regression",
                        "regression_by_series": True,
                        "x_axis_label": f"Average {modifier} GCN",
                        "y_axis_label": (
                            f"Alloying free energy per {modifier} at 500 K / eV"
                        ),
                        "figure_width": 4.62,
                        "figure_height": 3.255,
                        "export_name": (
                            f"{ALLOY_LABELS[alloy]}_clusters_GCN_vs_alloying_G_500K.pdf"
                        ),
                        "canvas_x": view_x,
                        "canvas_y": view_y,
                        "font_sizes": {
                            "title": 11,
                            "plot_labels": 10,
                            "legend": 10,
                            "ticks": 10,
                            "axis_labels": 10,
                        },
                    },
                },
                "label": "GCN vs alloying G",
            }
        )
        graph_assets.append(
            {
                "alloy": alloy,
                "modifier": modifier,
                "view": f"save_{view_id}_graph",
                "source_nodes": size_nodes,
                "temperature_K": 500.0,
            }
        )
    payload.setdefault("asset_metadata", {})["cluster_gcn_alloying_energy_views"] = graph_assets


def _add_surface_ga_charge_alloying_energy_view(
    payload: dict[str, object],
) -> None:
    """Plot coordinate-matched Ga Bader charge for all CuGa facet rows."""

    nodes = _by_id(payload["nodes"])
    facet_sources = [
        f"surfaces_cuga_{facet}_alloy_percent" for facet in FACETS
    ]
    source = nodes[facet_sources[0]]
    combined_id = "surfaces_cuga_facets_alloy_percent"
    combined_node = {
        **source,
        "id": combined_id,
        "name": "CuGa surfaces · all facets · alloy percent",
        "x": 5750.0,
        "y": 5500.0,
        "description": "Combined CuGa facet rows with facet-specific alloy percent",
    }
    payload["nodes"].append(combined_node)
    payload["edges"].append(
        {
            "id": "concat_surfaces_cuga_facets_alloy_percent",
            "source_nodes": facet_sources,
            "target_node": combined_id,
            "operation": "frames.concat",
            "parameters": {"ignore_index": True},
            "label": "Combine CuGa facets",
        }
    )
    one_ga_id = "surfaces_cuga_all_for_charge"
    one_ga_node = {
        **combined_node,
        "id": one_ga_id,
        "name": "CuGa surfaces · all calculations",
        "x": 5960.0,
        "y": 5500.0,
        "description": (
            "All CuGa surface calculations with a "
            "finite electronic alloying energy"
        ),
        "display_columns": [
            "Name",
            "Ga",
            "surface_alloying_energy_eV_per_modifier",
            "Path",
        ],
    }
    payload["nodes"].append(one_ga_node)
    payload["edges"].append(
        {
            "id": "filter_surfaces_cuga_all_for_charge",
            "source_nodes": [combined_id],
            "target_node": one_ga_id,
            "operation": "rows.filter",
            "parameters": {
                "expression": (
                    "Name != 'Cu-slabs-110-Ga-surface-4x4x4-4' and "
                    "surface_alloying_energy_eV_per_modifier.notna()"
                )
            },
            "label": "All CuGa surfaces with ACF",
        }
    )
    acf_id = "surfaces_cuga_all_acf"
    acf_node = {
        **one_ga_node,
        "id": acf_id,
        "name": "CuGa surfaces · all · materialized ACF",
        "x": 6170.0,
        "description": "Materialized ACF coordinates and electron populations",
    }
    payload["nodes"].append(acf_node)
    payload["edges"].append(
        {
            "id": "materialize_surfaces_cuga_all_acf",
            "source_nodes": [one_ga_id],
            "target_node": acf_id,
            "operation": "charges.materialize_acf",
            "parameters": {
                "path_column": "Path",
                "filename": "ACF.dat",
                "coordinates_column": "acf_coordinates_A",
                "population_column": "integrated_electron_populations",
                "source_column": "charge_source_used",
            },
            "label": "Read ACF coordinates",
        }
    )
    bader_id = "surfaces_cuga_all_bader"
    bader_node = {
        **acf_node,
        "id": bader_id,
        "name": "CuGa surfaces · all · average Bader charge",
        "x": 6380.0,
        "description": (
            "Average ACF-derived Bader charge by element, calculated only for "
            "all CuGa surface calculations"
        ),
        "display_columns": [
            "Name",
            "Ga",
            "average_Ga_Bader_charge_e",
            "surface_alloying_energy_eV_per_modifier",
            "Path",
        ],
    }
    payload["nodes"].append(bader_node)
    payload["edges"].append(
        {
            "id": "calculate_surfaces_cuga_all_bader",
            "source_nodes": [acf_id],
            "target_node": bader_id,
            "operation": "charges.element_average_bader_by_coordinates",
            "parameters": {
                **GLOBAL_BADER_PARAMETERS,
                "coordinates_column": "acf_coordinates_A",
            },
            "label": "Coordinate-matched Ga charge",
        }
    )
    facet_expressions = {
        "111": "Path.str.contains('/111/', case=False, regex=False)",
        "211": (
            "(Path.str.contains('/211/', case=False, regex=False) or "
            "Path.str.contains('/211_hk/', case=False, regex=False))"
        ),
        "100": "Path.str.contains('/100/', case=False, regex=False)",
        "110": "Path.str.contains('/110/', case=False, regex=False)",
    }
    filtered_nodes: list[str] = []
    series: list[dict[str, object]] = []
    assets: list[dict[str, object]] = []
    alloy = "cuga"
    for facet in FACETS:
        node_id = f"surfaces_cuga_{facet}_charge_0_to_1"
        node = {
            **bader_node,
            "id": node_id,
            "name": f"{ALLOY_LABELS[alloy]} {facet} · Ga charge 0–1 e",
            "x": 6800.0,
            "y": 5500.0 + 110.0 * len(filtered_nodes),
            "description": (
                "All calculations with finite materialized average Ga Bader "
                "charge and finite electronic alloying energy"
            ),
            "display_columns": [
                "Name",
                "Ga",
                "average_Ga_Bader_charge_e",
                "surface_alloying_energy_eV_per_modifier",
                "Path",
            ],
        }
        edge = {
            "id": f"filter_{node_id}",
            "source_nodes": [bader_id],
            "target_node": node_id,
            "operation": "rows.filter",
            "parameters": {
                "expression": facet_expressions[facet]
                + " and average_Ga_Bader_charge_e.notna()"
                + " and average_Ga_Bader_charge_e >= 0"
                + " and average_Ga_Bader_charge_e <= 1"
                + " and surface_alloying_energy_eV_per_modifier <= 2"
            },
            "label": f"{ALLOY_LABELS[alloy]} {facet} · charge 0–1 e",
        }
        payload["nodes"].append(node)
        payload["edges"].append(edge)
        nodes[node_id] = node
        filtered_nodes.append(node_id)
        series.append(
            {
                "node_id": node_id,
                "x": "average_Ga_Bader_charge_e",
                "y": "surface_alloying_energy_eV_per_modifier",
                "label": facet,
                "color": GA_CHARGE_FACET_COLORS[(alloy, facet)],
            }
        )
        assets.append(
            {
                "alloy": alloy,
                "facet": facet,
                "source_node": bader_id,
                "filtered_node": node_id,
            }
        )

    graph_node_id = "graph_surface_ga_charge_vs_alloying_energy"
    graph_edge_id = "save_surface_ga_charge_vs_alloying_energy_graph"
    graph_x = 7220.0
    graph_y = 5885.0
    payload["nodes"].append(
        {
            "id": graph_node_id,
            "name": "CuGa surfaces · Ga charge vs alloying energy",
            "x": graph_x,
            "y": graph_y,
            "description": (
                "All CuGa surface calculations; "
                "one legend series per facet"
            ),
            "display_columns": [],
        }
    )
    payload["edges"].append(
        {
            "id": graph_edge_id,
            "source_nodes": filtered_nodes,
            "target_node": graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "xy",
                "config_version": 1,
                "config": {
                    "title": "CuGa facets · Ga charge vs surface alloying energy",
                    "series": series,
                    "regression": "None",
                    "regression_by_series": False,
                    "x_axis_label": "Average Ga Bader charge / e",
                    "y_axis_label": "Surface alloying energy per Ga / eV",
                    "figure_width": 7.0,
                    "figure_height": 5.0,
                    "export_name": "CuGa_facets_Ga_charge_vs_surface_alloying_energy.pdf",
                    "canvas_x": graph_x,
                    "canvas_y": graph_y,
                    "font_sizes": {
                        "title": 16,
                        "plot_labels": 13,
                        "legend": 11,
                        "ticks": 12,
                        "axis_labels": 13,
                    },
                },
            },
            "label": "Ga charge vs alloying E",
        }
    )
    payload.setdefault("asset_metadata", {})[
        "surface_ga_charge_alloying_energy_view"
    ] = {
        "view": graph_edge_id,
        "selection": (
            "All facet rows with 0 <= average Ga Bader charge <= 1 e and "
            "surface alloying energy <= 2 eV per modifier; one named 110 row "
            "without ACF.dat excluded"
        ),
        "missing_acf_exclusions": ["Cu-slabs-110-Ga-surface-4x4x4-4"],
        "x_column": "average_Ga_Bader_charge_e",
        "y_column": "surface_alloying_energy_eV_per_modifier",
        "series": assets,
    }


def _add_surface_zn_magnetization_alloying_energy_view(
    payload: dict[str, object],
) -> None:
    """Plot average Zn magnetic moment against NiZn surface alloying energy."""

    nodes = _by_id(payload["nodes"])
    facet_sources = [f"surfaces_nizn_{facet}_alloy_percent" for facet in FACETS]
    source = nodes[facet_sources[0]]
    combined_id = "surfaces_nizn_facets_alloy_percent"
    combined_node = {
        **source,
        "id": combined_id,
        "name": "NiZn surfaces · all facets",
        "x": 5750.0,
        "y": 6350.0,
        "description": "Combined NiZn facet rows",
    }
    payload["nodes"].append(combined_node)
    payload["edges"].append(
        {
            "id": "concat_surfaces_nizn_facets_alloy_percent",
            "source_nodes": facet_sources,
            "target_node": combined_id,
            "operation": "frames.concat",
            "parameters": {"ignore_index": True},
            "label": "Combine NiZn facets",
        }
    )
    magnetic_id = "surfaces_nizn_all_zn_magnetization"
    magnetic_node = {
        **combined_node,
        "id": magnetic_id,
        "name": "NiZn surfaces · average Zn magnetic moment",
        "x": 6170.0,
        "display_columns": [
            "Name",
            "Zn",
            "average_Zn_magnetic_moment_muB",
            "surface_alloying_energy_eV_per_modifier",
            "Path",
        ],
    }
    payload["nodes"].append(magnetic_node)
    payload["edges"].append(
        {
            "id": "calculate_surfaces_nizn_zn_magnetization",
            "source_nodes": [combined_id],
            "target_node": magnetic_id,
            "operation": "magnetism.element_average",
            "parameters": {
                "structure_column": "struc",
                "column_template": "average_{element}_magnetic_moment_muB",
            },
            "label": "Average Zn magnetic moment",
        }
    )
    neighbor_id = "surfaces_nizn_ni_moment_with_zn_neighbor"
    neighbor_node = {
        **magnetic_node,
        "id": neighbor_id,
        "name": "NiZn surfaces · Ni moment for Zn neighbours",
        "x": 6380.0,
    }
    payload["nodes"].append(neighbor_node)
    payload["edges"].append(
        {
            "id": "calculate_nizn_ni_moment_with_zn_neighbor",
            "source_nodes": [magnetic_id],
            "target_node": neighbor_id,
            "operation": "atomic_information.apply_function",
            "parameters": {
                "function": "average_absolute_ni_magnetic_moment_with_zn_neighbor",
                "output_column": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
                "structure_column": "struc",
                "neighbor_cutoff_A": 3.0,
            },
            "label": "Ni moment with Zn neighbour",
        }
    )
    facet_expressions = {
        "111": (
            "Path.str.contains('/111/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
        "211": (
            "(Path.str.contains('/211/', case=False, regex=False) or "
            "Path.str.contains('/211_hk/', case=False, regex=False)) "
            "and alloy_percent <= 100"
        ),
        "100": (
            "Path.str.contains('/100/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
        "110": (
            "Path.str.contains('/110/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
    }
    filtered_nodes: list[str] = []
    series: list[dict[str, object]] = []
    for facet in FACETS:
        node_id = f"surfaces_nizn_{facet}_zn_magnetization_0_to_0_2"
        node = {
            **magnetic_node,
            "id": node_id,
            "name": f"NiZn {facet} · all finite magnetic data",
            "x": 6800.0,
            "y": 6350.0 + 110.0 * len(filtered_nodes),
            "description": "Plot-only facet selection without value-range filters",
        }
        expression = facet_expressions[facet]
        payload["nodes"].append(node)
        payload["edges"].append(
            {
                "id": f"filter_{node_id}",
                "source_nodes": [neighbor_id],
                "target_node": node_id,
                "operation": "rows.filter",
                "parameters": {"expression": expression},
                "label": f"NiZn {facet}",
            }
        )
        filtered_nodes.append(node_id)
        series.append(
            {
                "node_id": node_id,
                "x": "average_Zn_magnetic_moment_muB",
                "y": "surface_alloying_energy_eV_per_modifier",
                "label": facet,
                "color": ZN_MAGNETIC_FACET_COLORS[facet],
            }
        )

    graph_node_id = "graph_surface_zn_magnetization_vs_alloying_energy"
    graph_edge_id = "save_surface_zn_magnetization_vs_alloying_energy_graph"
    graph_x, graph_y = 7220.0, 6735.0
    payload["nodes"].append(
        {
            "id": graph_node_id,
            "name": "NiZn surfaces · Zn moment vs alloying energy",
            "x": graph_x,
            "y": graph_y,
            "description": "Saved NiZn X/Y graph with one series per facet",
            "display_columns": [],
        }
    )
    payload["edges"].append(
        {
            "id": graph_edge_id,
            "source_nodes": filtered_nodes,
            "target_node": graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "xy",
                "config_version": 1,
                "config": {
                    "title": "NiZn facets · Zn magnetic moment vs surface alloying energy",
                    "series": series,
                    "regression": "None",
                    "regression_by_series": False,
                    "x_axis_label": "Average Zn magnetic moment / μB",
                    "y_axis_label": "Surface alloying energy per Zn / eV",
                    "figure_width": 7.0,
                    "figure_height": 5.0,
                    "export_name": "NiZn_facets_Zn_magnetic_moment_vs_surface_alloying_energy.pdf",
                    "canvas_x": graph_x,
                    "canvas_y": graph_y,
                    "font_sizes": {
                        "title": 16,
                        "plot_labels": 13,
                        "legend": 11,
                        "ticks": 12,
                        "axis_labels": 13,
                    },
                },
            },
            "label": "Zn moment vs alloying E",
        }
    )
    payload.setdefault("asset_metadata", {})[
        "surface_zn_magnetization_alloying_energy_view"
    ] = {
        "view": graph_edge_id,
        "selection": "Facet only; no magnetic-moment or alloying-energy limits",
        "x_column": "average_Zn_magnetic_moment_muB",
        "y_column": "surface_alloying_energy_eV_per_modifier",
        "series": [
            {"facet": facet, "filtered_node": node_id}
            for facet, node_id in zip(FACETS, filtered_nodes, strict=True)
        ],
    }

    percent_graph_node_id = "graph_surface_nizn_alloy_percent_vs_ni_magnetization"
    percent_graph_edge_id = "save_surface_nizn_alloy_percent_vs_ni_magnetization_graph"
    percent_x, percent_y = 7560.0, 6735.0
    payload["nodes"].append(
        {
            "id": percent_graph_node_id,
            "name": "NiZn surfaces · alloy percent vs Ni moment",
            "x": percent_x,
            "y": percent_y,
            "description": "Saved NiZn X/Y graph using the same filtered facet rows",
            "display_columns": [],
        }
    )
    percent_nodes_by_facet = dict(zip(FACETS, filtered_nodes, strict=True))
    percent_source_nodes = [
        percent_nodes_by_facet[facet] for facet in NEIGHBOUR_MAGNETIC_FACET_ORDER
    ]
    payload["edges"].append(
        {
            "id": percent_graph_edge_id,
            "source_nodes": percent_source_nodes,
            "target_node": percent_graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "xy",
                "config_version": 1,
                "config": {
                    "title": "NiZn facets · alloy percent vs Ni magnetic moment",
                    "series": [
                        {
                            "node_id": node_id,
                            "x": "alloy_percent",
                            "y": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
                            "label": facet,
                            "color": NEIGHBOUR_MAGNETIC_FACET_COLORS[facet],
                            "regression": "Linear regression",
                            "polynomial_order": 2,
                        }
                        for facet, node_id in zip(
                            NEIGHBOUR_MAGNETIC_FACET_ORDER,
                            percent_source_nodes,
                            strict=True,
                        )
                    ],
                    "regression": "Linear regression",
                    "regression_by_series": True,
                    "standard_deviation_filter": True,
                    "standard_deviations": 3,
                    "x_axis_label": "Alloy percent / % Zn",
                    "y_axis_label": "Average absolute Ni magnetic moment with Zn neighbour / μB",
                    "figure_width": 7.0,
                    "figure_height": 5.0,
                    "export_name": "NiZn_facets_alloy_percent_vs_Ni_magnetic_moment.pdf",
                    "canvas_x": percent_x,
                    "canvas_y": percent_y,
                    "font_sizes": {
                        "title": 16,
                        "plot_labels": 13,
                        "legend": 11,
                        "ticks": 12,
                        "axis_labels": 13,
                    },
                },
            },
            "label": "Alloy % vs Ni moment",
        }
    )
    payload.setdefault("asset_metadata", {})[
        "surface_nizn_alloy_percent_ni_magnetization_view"
    ] = {
        "view": percent_graph_edge_id,
        "same_facet_nodes_as": graph_edge_id,
        "standard_deviation_filter": True,
        "standard_deviations": 3,
        "x_column": "alloy_percent",
        "y_column": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
    }


def _add_niga_ni_ga_neighbor_magnetization_view(
    payload: dict[str, object],
) -> None:
    """Add NiGa alloy-percent versus final Ni moment for Ni atoms beside Ga."""

    nodes = _by_id(payload["nodes"])
    sources = [f"surfaces_niga_{facet}_alloy_percent" for facet in FACETS]
    missing = [node_id for node_id in sources if node_id not in nodes]
    if missing:
        raise ValueError(f"NiGa neighbour-moment branch is missing nodes: {missing}")

    combined_id = "surfaces_niga_facets_alloy_percent"
    combined_node = {
        **nodes[sources[0]],
        "id": combined_id,
        "name": "NiGa surfaces · all facets",
        "x": 6170.0,
        "y": 7350.0,
    }
    payload["nodes"].append(combined_node)
    payload["edges"].append(
        {
            "id": "concat_surfaces_niga_facets_alloy_percent",
            "source_nodes": sources,
            "target_node": combined_id,
            "operation": "frames.concat",
            "parameters": {"ignore_index": True},
            "label": "Combine NiGa facets",
        }
    )
    neighbour_id = "surfaces_niga_ni_moment_with_ga_neighbor"
    payload["nodes"].append(
        {
            **combined_node,
            "id": neighbour_id,
            "name": "NiGa surfaces · Ni moment for Ga neighbours",
            "x": 6380.0,
        }
    )
    payload["edges"].append(
        {
            "id": "calculate_niga_ni_moment_with_ga_neighbor",
            "source_nodes": [combined_id],
            "target_node": neighbour_id,
            "operation": "atomic_information.apply_function",
            "parameters": {
                "function": "average_absolute_ni_magnetic_moment_with_ga_neighbor",
                "output_column": "average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB",
                "structure_column": "struc",
                "neighbor_cutoff_A": 3.0,
            },
            "label": "Ni moment with Ga neighbour",
        }
    )
    facet_expressions = {
        "111": (
            "Path.str.contains('/111/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
        "211": (
            "(Path.str.contains('/211/', case=False, regex=False) or "
            "Path.str.contains('/211_hk/', case=False, regex=False)) "
            "and alloy_percent <= 100"
        ),
        "100": (
            "Path.str.contains('/100/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
        "110": (
            "Path.str.contains('/110/', case=False, regex=False) "
            "and alloy_percent <= 100"
        ),
    }
    facet_nodes: list[str] = []
    for position, facet in enumerate(FACETS):
        node_id = f"surfaces_niga_{facet}_ni_moment_with_ga_neighbor"
        payload["nodes"].append(
            {
                **combined_node,
                "id": node_id,
                "name": f"NiGa {facet} · Ni moment with Ga neighbour",
                "x": 6800.0,
                "y": 7350.0 + 110.0 * position,
            }
        )
        payload["edges"].append(
            {
                "id": f"filter_{node_id}",
                "source_nodes": [neighbour_id],
                "target_node": node_id,
                "operation": "rows.filter",
                "parameters": {"expression": facet_expressions[facet]},
                "label": f"NiGa {facet}",
            }
        )
        facet_nodes.append(node_id)

    facet_nodes_by_facet = dict(zip(FACETS, facet_nodes, strict=True))
    ordered_facet_nodes = [
        facet_nodes_by_facet[facet] for facet in NEIGHBOUR_MAGNETIC_FACET_ORDER
    ]
    graph_node_id = "graph_surface_niga_alloy_percent_vs_ni_ga_neighbor_moment"
    graph_edge_id = "save_surface_niga_alloy_percent_vs_ni_ga_neighbor_moment_graph"
    payload["nodes"].append(
        {
            "id": graph_node_id,
            "name": "NiGa surfaces · alloy percent vs Ni moment beside Ga",
            "x": 7220.0,
            "y": 7515.0,
            "description": "Final Ni moments only for Ni atoms with Ga neighbours",
            "display_columns": [],
        }
    )
    payload["edges"].append(
        {
            "id": graph_edge_id,
            "source_nodes": ordered_facet_nodes,
            "target_node": graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "xy",
                "config_version": 1,
                "config": {
                    "title": "NiGa facets · alloy percent vs Ni magnetic moment beside Ga",
                    "series": [
                        {
                            "node_id": node_id,
                            "x": "alloy_percent",
                            "y": "average_absolute_Ni_magnetic_moment_with_Ga_neighbor_muB",
                            "label": facet,
                            "color": NEIGHBOUR_MAGNETIC_FACET_COLORS[facet],
                            "regression": "Linear regression",
                            "polynomial_order": 2,
                        }
                        for facet, node_id in zip(
                            NEIGHBOUR_MAGNETIC_FACET_ORDER,
                            ordered_facet_nodes,
                            strict=True,
                        )
                    ],
                    "regression": "Linear regression",
                    "regression_by_series": True,
                    "standard_deviation_filter": True,
                    "standard_deviations": 3,
                    "x_axis_label": "Alloy percent / % Ga",
                    "y_axis_label": "Average absolute Ni magnetic moment with Ga neighbour / μB",
                    "figure_width": 7.0,
                    "figure_height": 5.0,
                    "export_name": "NiGa_facets_alloy_percent_vs_Ni_moment_with_Ga_neighbor.pdf",
                    "font_sizes": {
                        "title": 16,
                        "plot_labels": 13,
                        "legend": 11,
                        "ticks": 12,
                        "axis_labels": 13,
                    },
                },
            },
            "label": "Alloy % vs Ni moment beside Ga",
        }
    )
    payload.setdefault("asset_metadata", {})[
        "surface_niga_alloy_percent_ni_ga_neighbor_moment_view"
    ] = {
        "view": graph_edge_id,
        "calculation": "mean absolute final moment of Ni atoms with at least one Ga neighbour",
        "facet_filters": {"all": "alloy_percent <= 100"},
        "standard_deviation_filter": True,
        "standard_deviations": 3,
    }


def _add_niga_surface_name_splits(payload: dict[str, object]) -> None:
    """Materialize Ni-host and Ni3Ga-host audit pools without hiding either facet family."""
    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])

    parent = nodes["surfaces_niga"]
    specifications = (
        (
            "surfaces_niga_name_ni",
            "Surfaces · NiGa · Ni reference family",
            "Name.str.startswith('Ni-', na=False) and "
            "(~Name.str.contains('-bulk', case=False, regex=False, na=False))",
            float(parent["y"]),
        ),
        (
            "surfaces_niga_name_ni3ga",
            "Surfaces · NiGa · Ni3Ga reference family",
            "Name.str.startswith('Ni3Ga-', na=False) or "
            "Name.str.contains('-bulk', case=False, regex=False, na=False)",
            float(parent["y"]) + 520.0,
        ),
    )
    visible_columns = [
        column
        for column in (
            "Name",
            "Formula",
            "Ni",
            "Ga",
            "Path",
            "surface_reference_name",
            "surface_alloying_free_energy_symbolic_eV_per_modifier",
        )
        if column in parent.get("display_columns", [])
    ]
    for node_id, name, expression, y in specifications:
        if node_id in nodes:
            raise ValueError(f"Duplicate NiGa name-filter node: {node_id}")
        node = {
            "id": node_id,
            "name": name,
            "x": float(parent["x"]) + 210.0,
            "y": y,
            "description": "NiGa surface rows assigned to the declared reference family",
            "display_columns": visible_columns,
        }
        edge = {
            "id": f"filter_{node_id}",
            "source_nodes": ["surfaces_niga"],
            "target_node": node_id,
            "operation": "rows.filter",
            "parameters": {"expression": expression},
            "label": f"Keep {name.split(' · ')[-1]}",
        }
        payload["nodes"].append(node)
        payload["edges"].append(edge)
        nodes[node_id] = node
        edges[edge["id"]] = edge

    for facet in FACETS:
        edges[f"filter_surfaces_niga_{facet}"]["source_nodes"] = ["surfaces_niga"]
    edges["filter_surfaces_niga_211"]["parameters"] = {
        "expression": (
            "Path.str.contains('/211/', case=False, regex=False) or "
            "Path.str.contains('/211_hk/', case=False, regex=False) or "
            "Path.str.contains('/211a/', case=False, regex=False) or "
            "Path.str.contains('/211b/', case=False, regex=False)"
        )
    }
    edges["filter_surfaces_niga_110"]["parameters"] = {
        "expression": (
            "Path.str.contains('/110/', case=False, regex=False) or "
            "Path.str.contains('/110a/', case=False, regex=False) or "
            "Path.str.contains('/110b/', case=False, regex=False)"
        )
    }


def _add_niga_post_facet_reference_branches(payload: dict[str, object]) -> None:
    """Split every NiGa facet into Ni and Ni3Ga reference pipelines."""

    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])
    edges["combine_free_energy_rows"]["parameters"]["drop_duplicate_names"] = True
    suffix = "_ni3ga_reference"
    for facet_index, facet in enumerate(FACETS):
        facet_id = f"surfaces_niga_{facet}"
        facet_node = nodes[facet_id]
        # Keep the Ni and Ni3Ga versions as two parallel horizontal pipelines.
        # Every transformation advances one normal column (420 px); the
        # Ni3Ga copy is separated vertically from, but ordered like, the Ni row.
        facet_y = 4235.0 + 110.0 * facet_index
        ni3ga_y = facet_y + 640.0
        facet_node["y"] = facet_y
        branch_nodes = {
            "ni": f"{facet_id}_ni_reference",
            "ni3ga": f"{facet_id}_ni3ga_reference",
        }
        for branch, node_id in branch_nodes.items():
            prefix = "Ni-" if branch == "ni" else "Ni3Ga-"
            filter_target = (
                f"{node_id}_unreferenced" if branch == "ni3ga" else node_id
            )
            node = {
                **facet_node,
                "id": filter_target,
                "name": f"NiGa {facet} · {prefix[:-1]} reference family",
                "x": float(facet_node["x"]) + 420.0,
                "y": facet_y if branch == "ni" else ni3ga_y,
                "description": (
                    f"Post-facet NiGa rows whose constrained atoms match the {prefix[:-1]} "
                    "reference composition"
                ),
            }
            edge = {
                "id": f"filter_{node_id}",
                "source_nodes": [facet_id],
                "target_node": filter_target,
                "operation": "phase_workspace.filter_niga_reference_family",
                "parameters": {
                    "family": "Ni" if branch == "ni" else "Ni3Ga",
                    "structure_column": "struc",
                    "host": "Ni",
                    "modifier": "Ga",
                    "ni3ga_modifier_fraction": 0.25,
                },
                "label": f"Keep {prefix[:-1]} reference family after {facet} split",
            }
            payload["nodes"].append(node)
            payload["edges"].append(edge)
            nodes[filter_target] = node
            edges[edge["id"]] = edge

            if branch == "ni3ga":
                assigned_id = f"{node_id}_assigned"
                energy_id = f"{node_id}_energy"
                stages = (
                    (
                        assigned_id,
                        "Assign compatible Ni3Ga clean references",
                        "phase_workspace.assign_niga_surface_references",
                        [filter_target],
                        {},
                    ),
                    (
                        energy_id,
                        "Recalculate Ni3Ga-referenced surface alloying E",
                        "energy.reference_alloy_free_energy",
                        [assigned_id, "elemental_energies"],
                        {
                            "quantity_column": "E",
                            "reference_name_column": "surface_reference_name",
                            "count_columns": {"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
                            "modifier_columns": ["Zn", "Ga"],
                            "output_column": "surface_alloying_energy_eV_per_modifier",
                            "per_area_output_column": "surface_alloying_energy_eV_per_A2",
                            "phase_expression_output_column": "phase_expression",
                            "structure_column": "struc",
                        },
                    ),
                    (
                        node_id,
                        "Recalculate Ni3Ga-referenced surface alloying free energy",
                        "energy.reference_alloy_free_energy",
                        [energy_id, "elemental_energies"],
                        {
                            "quantity_column": "Free_G",
                            "reference_name_column": "surface_reference_name",
                            "count_columns": {"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
                            "modifier_columns": ["Zn", "Ga"],
                            "output_column": "surface_alloying_free_energy_symbolic_eV_per_modifier",
                            "per_area_output_column": "surface_alloying_free_energy_symbolic_eV_per_A2",
                            "phase_expression_output_column": "phase_expression",
                            "structure_column": "struc",
                        },
                    ),
                )
                previous = node
                for stage_index, (
                    stage_id,
                    label,
                    operation,
                    sources,
                    parameters,
                ) in enumerate(stages, start=1):
                    stage_node = {
                        **previous,
                        "id": stage_id,
                        "name": f"NiGa {facet} · {label}",
                        "x": float(facet_node["x"]) + 420.0 * (stage_index + 1),
                        "y": ni3ga_y,
                    }
                    stage_edge = {
                        "id": f"calculate_{stage_id}",
                        "source_nodes": sources,
                        "target_node": stage_id,
                        "operation": operation,
                        "parameters": parameters,
                        "label": label,
                    }
                    payload["nodes"].append(stage_node)
                    payload["edges"].append(stage_edge)
                    nodes[stage_id] = stage_node
                    edges[stage_edge["id"]] = stage_edge
                    previous = stage_node

        first_edge_id = f"count_layers_niga_{facet}"
        edges[first_edge_id]["source_nodes"] = [branch_nodes["ni"]]
        original_edges = [
            edge
            for edge in list(payload["edges"])
            if str(edge.get("target_node", "")).startswith(f"{facet_id}_")
            and str(edge.get("target_node")) not in set(branch_nodes.values())
            and not str(edge.get("target_node", "")).endswith(
                ("_ni3ga_reference_unreferenced", "_ni3ga_reference_assigned", "_ni3ga_reference_energy")
            )
            and not str(edge.get("target_node", "")).endswith(suffix)
            and edge.get("operation") != "view.saved_graph"
        ]
        for edge in original_edges:
            target = str(edge["target_node"])
            if target not in nodes:
                continue
            cloned_target = f"{target}{suffix}"
            cloned_sources = []
            for source in map(str, edge["source_nodes"]):
                if source in {facet_id, branch_nodes["ni"]}:
                    cloned_sources.append(branch_nodes["ni3ga"])
                elif source.startswith(f"{facet_id}_"):
                    cloned_sources.append(f"{source}{suffix}")
                else:
                    cloned_sources.append(source)
            source_node = nodes[target]
            source_node["y"] = facet_y
            source_node["x"] = float(source_node["x"]) + 420.0
            cloned_node = {
                **source_node,
                "id": cloned_target,
                "name": f"{source_node['name']} · Ni3Ga reference",
                "x": float(source_node["x"]) + 1260.0,
                "y": ni3ga_y,
            }
            cloned_edge = {
                **edge,
                "id": f"{edge['id']}{suffix}",
                "source_nodes": cloned_sources,
                "target_node": cloned_target,
                "label": f"{edge.get('label', edge['operation'])} · Ni3Ga reference",
            }
            if cloned_edge["operation"] == "phase_workspace.selection_columns":
                cloned_edge["source_nodes"] = [
                    *cloned_edge["source_nodes"],
                    branch_nodes["ni3ga"],
                ]
                cloned_edge["parameters"] = {
                    **cloned_edge["parameters"],
                    "relative_to_surface_reference": True,
                    "reference_name_column": "surface_reference_name",
                }
            if str(edge["id"]).startswith("filter_phase_coverage_"):
                cloned_edge["parameters"] = {
                    "expression": (
                        "(alloy_percent >= -0.0000001 and alloy_percent <= 100.0000001) or "
                        "(alloy_percent.notna() and "
                        "Name.str.startswith('Ni-', na=False) and "
                        "Ga.fillna(0) == 0 and "
                        "Path.str.contains('/clean/', case=False, regex=False, na=False))"
                    )
                }
            if str(edge["id"]).startswith("filter_phase_rows_"):
                cloned_edge["operation"] = "phase_workspace.filter_surface_phase_rows"
                cloned_edge["parameters"] = {"exclude_bulk_named": False}
            if cloned_edge["operation"] == "phase_workspace.h2_h2o_expressions":
                cloned_edge["parameters"] = {
                    **cloned_edge["parameters"],
                    "modifier_count_column": "__phase_modifier_delta",
                }
            payload["nodes"].append(cloned_node)
            payload["edges"].append(cloned_edge)
            nodes[cloned_target] = cloned_node
            edges[cloned_edge["id"]] = cloned_edge

        for node_id, node in nodes.items():
            if node_id.startswith(f"{facet_id}_") and not node_id.endswith(suffix):
                if node_id not in set(branch_nodes.values()) and "Ni reference" not in str(
                    node["name"]
                ):
                    node["name"] = f"{node['name']} · Ni reference"


def _add_niga_bulk_reference_branch(payload: dict[str, object]) -> None:
    """Add a Ni3Ga-bulk-referenced copy of the NiGa bulk phase table."""

    nodes = _by_id(payload["nodes"])
    source_id = "bulk_niga_phase_candidates"
    source = nodes[source_id]
    target_id = "bulk_niga_phase_candidates_ni3ga_reference"
    node = {
        **source,
        "id": target_id,
        "name": "NIGA bulk · Ni3Ga bulk reference",
        "x": float(source["x"]) + 420.0,
        "y": float(source["y"]) + 320.0,
        "description": (
            "NiGa bulk phase expressions rebased to "
            "Ni-bulk-spin-bulk-ISIF7-Ni3Ga; elemental Ni and Ga reservoirs unchanged"
        ),
        "display_columns": list(source.get("display_columns", [])) + ["phase_reference_name"],
    }
    edge = {
        "id": "rebase_bulk_niga_to_ni3ga",
        "source_nodes": [source_id],
        "target_node": target_id,
        "operation": "phase_workspace.rebase_expressions",
        "parameters": {
            "reference_name": "Ni-bulk-spin-bulk-ISIF7-Ni3Ga",
            "name_column": "Name",
            "expression_column": "phase_expression",
            "output_column": "phase_expression",
        },
        "label": "Rebase NiGa bulk phase expressions to Ni3Ga bulk",
    }
    payload["nodes"].append(node)
    payload["edges"].append(edge)


def _elemental_rules(scheme: str) -> dict[str, dict[str, object]]:
    bulk = {
        element: {
            "operation": "divide_smallest_bulk",
            "element": element,
            **({} if element == "Ni" else {"divisor": 4}),
        }
        for element in ("Cu", "Ni", "Zn", "Ga")
    }
    if scheme == "electronic_bulk":
        return bulk
    return {
        "Cu": bulk["Cu"],
        "Ni": bulk["Ni"],
        "H": {
            "operation": "divide_named",
            "name": "gasphases-H2",
            "divisor": 2,
        },
        "O": {
            "operation": "subtract_named",
            "minuend": "gasphases-H2O",
            "subtrahend": "gasphases-H2",
        },
        "Zn": {
            "operation": "oxide_minus_element",
            "name": "ZnO-bulk",
            "element": "Zn",
            "subtract_element": "O",
            "fallback_columns": {"Free_G": "E"},
        },
        "Ga": {
            "operation": "oxide_minus_element",
            "name": "Ga2O3-bulk-mp-886",
            "element": "Ga",
            "subtract_element": "O",
            "fallback_columns": {"Free_G": "E"},
        },
    }


def _add_surface_phase_candidate_filters(payload: dict[str, object]) -> None:
    """Compose Chapter 3 filtering from generic UI operations."""
    nodes = _by_id(payload["nodes"])
    existing_edges = _by_id(payload["edges"])

    def add_node(node_id: str, source: dict[str, object], name: str, x: float) -> None:
        if node_id in nodes:
            return
        node = {
            "id": node_id,
            "name": name,
            "x": x,
            "y": float(source.get("y", 0)),
            "description": "Generic DataFrame operation used by the Chapter 3 recipe",
            "display_columns": list(source.get("display_columns", [])),
        }
        payload["nodes"].append(node)
        nodes[node_id] = node

    def add_edge(edge: dict[str, object]) -> None:
        edge_id = str(edge["id"])
        if edge_id in existing_edges:
            existing_edges[edge_id].update(edge)
        else:
            payload["edges"].append(edge)
            existing_edges[edge_id] = edge

    for alloy in ALLOYS:
        host, modifier = ALLOY_ELEMENTS[alloy]
        for facet in FACETS:
            source_id = f"surfaces_{alloy}_{facet}_alloy_percent"
            basic_id = f"surfaces_{alloy}_{facet}_phase_basic_filter"
            sorted_id = f"surfaces_{alloy}_{facet}_phase_sorted"
            target_id = f"surfaces_{alloy}_{facet}_phase_candidates"
            source = nodes[source_id]
            base_x = float(source.get("x", 0))
            add_node(
                basic_id,
                source,
                f"{host}{modifier} {facet} · complete surface configurations",
                base_x + 420.0,
            )
            filter_terms = [
                "surface_alloying_free_energy_symbolic_eV_per_A2.notna()",
                "struc.notna()",
                "~Name.str.contains(r'(?:^|[-_/])(?:backup|bulk|new)(?:[-_/]|$)', case=False, regex=True, na=False)",
                "~Path.str.contains('/clean/', case=False, regex=False, na=False)",
            ]
            if facet == "211" and host == "Cu":
                filter_terms.append(
                    "~Path.str.contains('/slabs/211/', case=False, regex=False, na=False)"
                )
            add_edge(
                {
                    "id": f"filter_phase_rows_{alloy}_{facet}",
                    "source_nodes": [source_id],
                    "target_node": basic_id,
                    "operation": "rows.filter",
                    "parameters": {"expression": " & ".join(f"({term})" for term in filter_terms)},
                    "label": "Keep complete <=1 ML surface rows; remove backup/bulk/new and clean-path adatoms",
                }
            )
            current_id = basic_id
            score_column = "__phase_selection_free_energy_eV_per_A2"
            if facet == "211":
                geometry_id = f"surfaces_{alloy}_{facet}_phase_geometry"
                geometry_kept_id = f"surfaces_{alloy}_{facet}_phase_geometry_kept"
                geometry_clean_id = f"surfaces_{alloy}_{facet}_phase_geometry_clean"
                add_node(
                    geometry_id,
                    source,
                    f"{host}{modifier} 211 · audit top step row",
                    base_x + 840.0,
                )
                add_edge(
                    {
                        "id": f"calculate_phase_geometry_{alloy}_{facet}",
                        "source_nodes": [current_id],
                        "target_node": geometry_id,
                        "operation": "phase_workspace.selection_columns",
                        "parameters": {
                            "modifier": modifier,
                            "facet": facet,
                            "temperature_K": 550.15,
                            "coverage_decimals": 1,
                        },
                        "label": "Calculate 211 top-row validity and step-edge coverage",
                    }
                )
                add_node(
                    geometry_kept_id,
                    source,
                    f"{host}{modifier} 211 · valid top-row <=1 ML",
                    base_x + 1260.0,
                )
                add_edge(
                    {
                        "id": f"filter_phase_geometry_{alloy}_{facet}",
                        "source_nodes": [geometry_id],
                        "target_node": geometry_kept_id,
                        "operation": "rows.filter",
                        "parameters": {
                            "expression": (
                                "(__phase_211_geometry_status == 'valid') & "
                                "(alloy_percent >= -0.0000001) & "
                                "(alloy_percent <= 100.0000001)"
                            )
                        },
                        "label": "Keep exclusive uppermost step-row modifiers at <=1 ML",
                    }
                )
                add_node(
                    geometry_clean_id,
                    source,
                    f"{host}{modifier} 211 · geometry helper removed",
                    base_x + 1680.0,
                )
                add_edge(
                    {
                        "id": f"remove_phase_geometry_column_{alloy}_{facet}",
                        "source_nodes": [geometry_kept_id],
                        "target_node": geometry_clean_id,
                        "operation": "columns.select",
                        "parameters": {"drop": ["__phase_211_geometry_status"]},
                        "label": "Remove temporary geometry-status column",
                    }
                )
                current_id = geometry_clean_id
                sorted_x = base_x + 2100.0
                deduplicated_x = base_x + 2520.0
                target_x = base_x + 2940.0
            else:
                score_id = f"surfaces_{alloy}_{facet}_phase_score"
                add_node(
                    score_id,
                    source,
                    f"{host}{modifier} {facet} · selection energy per area",
                    base_x + 840.0,
                )
                add_edge(
                    {
                        "id": f"calculate_phase_score_{alloy}_{facet}",
                        "source_nodes": [current_id],
                        "target_node": score_id,
                        "operation": "phase_workspace.selection_columns",
                        "parameters": {
                            "modifier": modifier,
                            "facet": facet,
                            "temperature_K": 550.15,
                            "coverage_decimals": 1,
                        },
                        "label": "Calculate the 550.15 K selection free energy per surface area",
                    }
                )
                coverage_id = f"surfaces_{alloy}_{facet}_phase_coverage_kept"
                add_node(
                    coverage_id,
                    source,
                    f"{host}{modifier} {facet} · coverage <=1 ML",
                    base_x + 1260.0,
                )
                add_edge(
                    {
                        "id": f"filter_phase_coverage_{alloy}_{facet}",
                        "source_nodes": [score_id],
                        "target_node": coverage_id,
                        "operation": "rows.filter",
                        "parameters": {
                            "expression": (
                                "alloy_percent >= -0.0000001 and "
                                "alloy_percent <= 100.0000001"
                            )
                        },
                        "label": "Keep surface coverages at or below one monolayer",
                    }
                )
                current_id = coverage_id
                sorted_x = base_x + 1680.0
                deduplicated_x = base_x + 2100.0
                target_x = base_x + 2520.0
            if facet in {"111", "211", "100"}:
                four_layer_id = f"surfaces_{alloy}_{facet}_phase_four_layers"
                add_node(
                    four_layer_id,
                    source,
                    f"{host}{modifier} {facet} · four-layer slabs",
                    sorted_x,
                )
                add_edge(
                    {
                        "id": f"filter_phase_four_layers_{alloy}_{facet}",
                        "source_nodes": [current_id],
                        "target_node": four_layer_id,
                        "operation": "rows.filter",
                        "parameters": {"expression": "layer_count == 4"},
                        "label": "Keep four-layer slabs",
                    }
                )
                current_id = four_layer_id
                sorted_x += 420.0
                deduplicated_x += 420.0
                target_x += 420.0
            add_node(
                sorted_id,
                source,
                f"{host}{modifier} {facet} · sorted by coverage and energy",
                sorted_x,
            )
            add_edge(
                {
                    "id": f"sort_phase_candidates_{alloy}_{facet}",
                    "source_nodes": [current_id],
                    "target_node": sorted_id,
                    "operation": "rows.sort",
                    "parameters": {
                        "by": ["alloy_percent", score_column, "Name"],
                        "ascending": [True, True, True],
                    },
                    "label": "Sort each coverage from lowest free energy per area",
                }
            )
            deduplicated_id = f"surfaces_{alloy}_{facet}_phase_deduplicated"
            add_node(
                deduplicated_id,
                source,
                f"{host}{modifier} {facet} · lowest row per coverage",
                deduplicated_x,
            )
            add_edge(
                {
                    "id": f"deduplicate_phase_coverage_{alloy}_{facet}",
                    "source_nodes": [sorted_id],
                    "target_node": deduplicated_id,
                    "operation": "rows.drop_duplicates",
                    "parameters": {
                        "subset": ["alloy_percent"],
                        "keep": "first",
                    },
                    "label": "Keep the lowest-energy row per coverage",
                }
            )
            add_node(
                target_id,
                source,
                f"{host}{modifier} {facet} · one candidate per coverage",
                target_x,
            )
            add_edge(
                {
                    "id": f"remove_phase_score_{alloy}_{facet}",
                    "source_nodes": [deduplicated_id],
                    "target_node": target_id,
                    "operation": "columns.select",
                    "parameters": {"drop": [score_column]},
                    "label": "Remove temporary phase-selection score",
                }
            )
            functions_id = f"surfaces_{alloy}_{facet}_phase_functions"
            add_node(
                functions_id,
                source,
                f"{host}{modifier} {facet} · phase functions",
                target_x + 420.0,
            )
            oxygen_per_modifier = 1.0 if modifier == "Zn" else 1.5
            add_edge(
                {
                    "id": f"calculate_phase_functions_{alloy}_{facet}",
                    "source_nodes": [target_id],
                    "target_node": functions_id,
                    "operation": "phase_workspace.h2_h2o_expressions",
                    "parameters": {
                        "modifier": modifier,
                        "oxygen_per_modifier": oxygen_per_modifier,
                    },
                    "label": "Construct complete per-area pressure-dependent phase functions",
                }
            )


def transform_payload(payload: dict[str, object], scheme: str) -> None:
    legacyize_alloy_workspace_columns(payload)
    for edge in payload["edges"]:
        if edge.get("operation") == "structures.layer_count":
            edge["parameters"] = {
                **LAYER_COUNT_DEFAULT_PARAMETERS,
                **dict(edge.get("parameters", {})),
                "use_label_fast_path": True,
            }
    if scheme not in {"electronic_bulk", "oxide_buffered"}:
        raise ValueError(f"Unknown reference scheme: {scheme}")
    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])

    edges["split_surfaces_niga"]["parameters"] = {
        "expression": (
            "Ni.fillna(0) > 0 and Cu.fillna(0) == 0 and Zn.fillna(0) == 0 and "
            "(Ga.fillna(0) > 0 or (Ga.fillna(0) == 0 and "
            "Name.str.startswith('Ni-', na=False) and "
            "Path.str.contains('/clean/', case=False, regex=False, na=False)))"
        )
    }
    edges["split_bulk_niga"]["parameters"] = {
        "expression": (
            "Ni.fillna(0) > 0 and Cu.fillna(0) == 0 and Zn.fillna(0) == 0 and "
            "(Ga.fillna(0) > 0 or (Ga.fillna(0) == 0 and Name == 'Ni-bulk'))"
        )
    }

    # Normalize shared base-workspace contracts here as well as in the base
    # generator so rebuilding a variant from an older compatible declaration
    # cannot silently drop current row-selection or presentation semantics.
    allowed_expression = str(edges["filter_allowed_metals"]["parameters"]["expression"])
    xanes_filter = "not Name.str.contains('XANES', case=False, regex=False, na=False)"
    if "Name.str.contains('XANES'" not in allowed_expression:
        edges["filter_allowed_metals"]["parameters"]["expression"] = (
            f"{allowed_expression} and {xanes_filter}"
        )
    for edge in edges.values():
        expressions = edge.get("parameters", {}).get("expressions", {})
        if "alloy_percent" not in expressions:
            continue
        expression = str(expressions["alloy_percent"])
        if not expression.endswith(".round(1)"):
            expressions["alloy_percent"] = f"({expression}).round(1)"
        edge_id = str(edge.get("id", ""))
        match = re.fullmatch(r"calculate_alloy_percent_(cuzn|cuga|nizn|niga)_(111|211|100|110)", edge_id)
        if match is None:
            continue
        alloy_key, facet = match.groups()
        system = {"cuzn": "CuZn", "cuga": "CuGa", "nizn": "NiZn", "niga": "NiGa"}[alloy_key]
        host, modifier = system[:2], system[2:]
        expressions.update(
            {
                "alloy_fraction": "alloy_percent / 100.0",
                "alloy_system": repr(system),
                "alloy_facet": repr(facet),
                "host_element": repr(host),
                "modifier_element": repr(modifier),
                "alloy_energy_reference_scheme": repr(
                    "pure host and modifier bulk metals"
                ),
                "alloy_composition_model_eligible": (
                    "(alloy_fraction > 0) & (alloy_fraction <= 1) & "
                    "Name.str.contains('-surface-', regex=False, na=False)"
                ),
            }
        )
        target = nodes[str(edge["target_node"])]
        display = list(target.get("display_columns", []))
        for column in expressions:
            if column not in display:
                display.append(column)
        target["display_columns"] = display

    # One elemental-information authority; the legacy reservoir node is only a
    # numeric adapter for existing E-based bulk/cluster operations.
    elemental_edge = edges["create_elemental_energies"]
    elemental_edge["parameters"] = {
        "metals": ["Cu", "Ni", "Zn", "Ga"],
        "energy_column": "E",
        "name_column": "Name",
        "path_column": "Path",
        "atom_count_column": "natoms",
        "element_rules": _elemental_rules(scheme),
    }
    if scheme == "oxide_buffered":
        elemental_edge["source_nodes"] = ["analysis_free_g_with_gases", "all_data"]
        elemental_edge["parameters"]["additional_reference_names"] = [
            "ZnO-bulk",
            "Ga2O3-bulk-mp-886",
        ]
    adapter = nodes["elemental_reservoirs"]
    adapter["name"] = "Elemental E adapter"
    adapter["description"] = "Numeric E view derived only from Elemental information"
    edges["select_elemental_reservoirs"].update(
        {
            "source_nodes": ["elemental_energies"],
            "operation": "references.elemental_rows_to_reservoirs",
            "parameters": {
                "quantity_column": "E",
                "energy_basis": "electronic_E",
            },
            "label": "Adapt elemental E rows for numeric recipes",
        }
    )

    # Replace the oxide-specific surface Python/evaluation chain with direct
    # delta-element arithmetic against the elemental-information node.
    surface_energy_node = nodes["surfaces_with_symbolic_alloying_energy"]
    surface_energy_node["name"] = "Surfaces + elemental-reference alloying E"
    surface_energy_node["description"] = (
        "Reference-delta E using the selected elemental-information scheme"
    )
    surface_output = "surface_alloying_energy_eV_per_modifier"
    surface_energy_node["display_columns"] = [
        column
        for column in surface_energy_node.get("display_columns", [])
        if not str(column).startswith("surface_alloying_")
    ] + [
        surface_output,
        "surface_alloying_energy_eV_per_A2",
        "phase_expression",
        "phase_expression_unit",
    ]
    edges["calculate_surface_alloying_energy"].update(
        {
            "source_nodes": ["surfaces_with_references", "elemental_energies"],
            "operation": "energy.reference_alloy_free_energy",
            "parameters": {
                "quantity_column": "E",
                "reference_name_column": "surface_reference_name",
                "count_columns": {element: element for element in ("Cu", "Ni", "Zn", "Ga")},
                "modifier_columns": ["Zn", "Ga"],
                "output_column": surface_output,
                "per_area_output_column": "surface_alloying_energy_eV_per_A2",
                "phase_expression_output_column": "phase_expression",
                "structure_column": "struc",
            },
            "label": "Calculate surface alloying E from elemental rows",
        }
    )
    if "calculate_surface_alloying_free_energy" in edges:
        edges["calculate_surface_alloying_free_energy"]["source_nodes"] = [
            "surfaces_with_symbolic_alloying_energy",
            "elemental_energies",
        ]
    if scheme == "oxide_buffered":
        descriptor_nodes = {"analysis_free_g_gcn", "analysis_free_g_gcn_bader"}
        descriptor_edges = {
            "calculate_analysis_average_gcn",
            "calculate_analysis_average_bader",
        }
        for edge in payload["edges"]:
            edge["source_nodes"] = [
                "analysis_free_g_with_gases"
                if str(source) in descriptor_nodes
                else source
                for source in edge["source_nodes"]
            ]
        payload["edges"] = [
            edge for edge in payload["edges"] if str(edge["id"]) not in descriptor_edges
        ]
        payload["nodes"] = [
            node for node in payload["nodes"] if str(node["id"]) not in descriptor_nodes
        ]
    _remove(
        payload,
        {"oxide_reservoirs", "surfaces_with_alloying_energy_H2O_H2"},
    )
    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])
    if scheme == "electronic_bulk":
        edges["calculate_analysis_average_gcn"]["source_nodes"] = ["analysis_columns"]
        edges["assign_surface_references"]["source_nodes"] = ["surfaces"]
        edges["select_cluster_host_references"]["source_nodes"] = ["cluster"]
        for alloy in ALLOYS:
            edges[f"split_bulk_{alloy}"]["source_nodes"] = ["bulk"]
            edges[f"split_cluster_{alloy}"]["source_nodes"] = ["cluster"]
            edges[f"split_surfaces_{alloy}"]["source_nodes"] = [
                "surfaces_with_symbolic_alloying_energy"
            ]
            for atom_count in (147, 309):
                edges[f"filter_cluster_{alloy}_{atom_count}_atoms"]["source_nodes"] = [
                    f"cluster_{alloy}_formation"
                ]
        remove_nodes = {
            "gas_phases",
            "gas_free_energy",
            "analysis_free_g",
            "analysis_free_g_with_gases",
            "bulk_free_g",
            "cluster_free_g",
            "surfaces_free_g",
            "surfaces_with_alloying_free_energy",
        }
        remove_nodes.update(
            f"{family}_{alloy}_formation_free_energy"
            for family in ("bulk", "cluster")
            for alloy in ALLOYS
        )
        _remove(payload, remove_nodes)
        renamed = {
            "analysis_free_g_gcn": "analysis_gcn",
            "analysis_free_g_gcn_bader": "analysis_gcn_bader",
        }
        for node in payload["nodes"]:
            node_id = str(node["id"])
            if node_id in renamed:
                node["id"] = renamed[node_id]
            cleaned_columns = []
            for column in node.get("display_columns", []):
                if column == "Free_G":
                    continue
                if str(column).startswith("surface_alloying_energy_H2O_H2") or str(
                    column
                ).startswith("surface_alloying_energy_symbolic"):
                    column = surface_output
                if column not in cleaned_columns:
                    cleaned_columns.append(column)
            node["display_columns"] = cleaned_columns
        for edge in payload["edges"]:
            edge["source_nodes"] = [
                renamed.get(str(node_id), str(node_id)) for node_id in edge["source_nodes"]
            ]
            edge["target_node"] = renamed.get(str(edge["target_node"]), str(edge["target_node"]))
        nodes = _by_id(payload["nodes"])
        edges = _by_id(payload["edges"])
        nodes["analysis_gcn"]["name"] = "Alloy analysis + average GCN"
        nodes["analysis_gcn_bader"]["name"] = "Alloy analysis + GCN + Bader"
        nodes["elemental_energies"]["description"] = (
            "Cu, Ni, Zn, and Ga from the smallest pure bulk rows; Ni is "
            "normalized by the selected row's actual Ni count"
        )
        elemental_edge["source_nodes"] = ["analysis_gcn_bader"]
        for category in CATEGORIES:
            nodes[category]["x"] = 2180
        surface_source = "surfaces_with_symbolic_alloying_energy"
    else:
        surface_source = "surfaces_with_alloying_free_energy"
        _add_surface_phase_candidate_filters(payload)
        _add_niga_post_facet_reference_branches(payload)
        _add_bulk_phase_candidates(payload)
        _add_niga_bulk_reference_branch(payload)
        _add_saved_temperature_phase_graphs(payload)
        _add_saved_fixed_temperature_phase_graphs(payload)
        _add_surface_element_gcn_branch(payload)
        _add_cluster_gcn_energy_views(payload)
        _add_surface_ga_charge_alloying_energy_view(payload)
        _add_surface_zn_magnetization_alloying_energy_view(payload)
        _add_niga_ni_ga_neighbor_magnetization_view(payload)
        nodes = _by_id(payload["nodes"])
        # Place shared, high-fan-out authorities near the vertical median of
        # their consumers so their connector paths do not cross the full canvas.
        nodes["analysis_free_g_with_gases"].update(x=1130.0, y=1950.0)
        nodes["elemental_energies"].update(x=2600.0, y=2600.0)
        nodes["elemental_reservoirs"].update(x=3020.0, y=620.0)
        nodes["cluster_host_references"].update(x=3020.0, y=1250.0)
        _shorten_edge_labels(payload)

    for alloy in ALLOYS:
        edges[f"split_surfaces_{alloy}"]["source_nodes"] = [surface_source]
    metadata = payload.setdefault("asset_metadata", {})
    metadata["excluded_name_substrings"] = ["XANES"]
    metadata["reference_scheme"] = scheme
    metadata["alloy_percent_rounding"] = {
        "decimals": 1,
        "rule": ("alloy_percent is rounded to one decimal immediately by every creation operation"),
    }
    metadata["alloy_composition_model_inputs"] = {
        "composition_column": "alloy_fraction",
        "target_column": "surface_alloying_energy_eV_per_modifier",
        "group_columns": ["alloy_system", "alloy_facet"],
        "reference_scheme_column": "alloy_energy_reference_scheme",
        "eligibility_column": "alloy_composition_model_eligible",
        "reference_scheme": "pure host and modifier bulk metals",
    }
    metadata["phase_axis_controls"] = {
        "fixed_temperature_invert_x_axis_default": True,
        "rule": (
            "Fixed-temperature phase views persist an invert_x_axis toggle; "
            "true swaps the x-axis limits"
        ),
    }
    metadata["niga_surface_reference_split"] = {
        "source_node": "surfaces_niga",
        "operation": "phase_workspace.filter_niga_reference_family",
        "ni_rule": "all constrained atoms are Ni",
        "ni3ga_rule": "25% of constrained atoms are Ga and the remainder are Ni",
        "missing_or_other_constraints": "excluded from both reference families",
        "facet_source_node": "surfaces_niga",
        "post_facet_branches": {
            facet: {
                "ni_reference": f"surfaces_niga_{facet}_ni_reference",
                "ni3ga_reference": f"surfaces_niga_{facet}_ni3ga_reference",
            }
            for facet in FACETS
        },
        "ni3ga_bulk_reference_name": "Ni-bulk-spin-bulk-ISIF7-Ni3Ga",
        "rule": (
            "Each NiGa facet splits after hkl routing by constrained-atom composition "
            "into Ni and Ni3Ga reference families and continues independently to saved phase views; "
            "the Ni3Ga bulk branch is rebased to the exact declared Ni3Ga row while "
            "the elemental Ni and Ga reservoirs remain unchanged"
        ),
    }
    metadata["elemental_information_rules"] = _elemental_rules(scheme)
    metadata.pop("oxide_references", None)
    if scheme == "electronic_bulk":
        metadata["elemental_information_rule"] = (
            "retain Name plus arithmetic-compatible numeric/SymPy columns; "
            "Ni uses the smallest pure bulk row divided by its actual Ni count; "
            "Cu, Zn, and Ga use their declared divisors"
        )
        metadata["definition"] = (
            "Cu/Ni/Zn/Ga bulk, cluster, and surface alloy branches using only "
            "pure-metal bulk elemental references. Surface calculations use "
            "matched clean slabs; cluster calculations use matched pure-host clusters."
        )
        metadata.pop("solid_free_energy_rule", None)
        metadata.pop("alloying_free_energy_rule", None)
        metadata.pop("free_energy_non_null_rows", None)
        metadata.pop("alloying_free_energy_non_null_rows", None)
        metadata.pop("surface_alloying_energy_rule", None)
    else:
        metadata["definition"] = (
            "Oxide-buffered Cu/Ni/Zn/Ga bulk, cluster, and surface alloy branches. "
            "O is derived from water minus hydrogen; Zn and Ga are derived from "
            "their oxide rows minus the stoichiometric oxygen contribution."
        )
        metadata["surface_phase_candidate_filters"] = {
            "applied_to": [
                f"surfaces_{alloy}_{facet}_phase_functions" for alloy in ALLOYS for facet in FACETS
            ],
            "rules": [
                "finite alloying free energy and materialized structure",
                "binary host/modifier composition",
                "exclude backup and bulk-like name classes",
                "exclude new-variant and modifier-on-clean adsorbate rows",
                "coverage <= 1 monolayer",
                "211 modifier atoms exclusively in the uppermost step-edge row",
                "111, 211, and 100 slabs have exactly four layers",
                "one lowest standard-pressure free-energy row per alloy percentage",
            ],
            "calculation_specific_exclusions": [],
            "ui_operation_chain": [
                "rows.filter",
                "python.function (211 geometry only)",
                "rows.filter (211 geometry only)",
                "columns.select (remove temporary 211 status)",
                "rows.filter (four layers for 111, 211, and 100)",
                "rows.sort",
                "rows.drop_duplicates",
                "python.function (construct complete phase expression)",
            ],
        }
        metadata["surface_element_average_gcn"] = {
            "source_node": "surfaces",
            "target_node": "surfaces_element_average_gcn",
            "operation": "structures.element_average_gcn",
            "structure_column": "struc",
            "atomic_function": "onepiece.ase_analysis.get_GCN",
            "aggregation": "mean atomic GCN grouped by chemical element",
            "execution": "optional side branch; not required by phase-diagram views",
        }
    metadata["phase_color_palettes"] = {
        "source": "ASE ase.data.colors.jmol_colors",
        "element_colors": ASE_JMOL_COLORS,
        "alloy_three_color_gradients": ALLOY_PHASE_COLORS,
        "ni3ga_reference_gradient": NI3GA_REFERENCE_PHASE_COLORS,
        "rule": (
            "host ASE color -> 50% modifier ASE color plus 50% black -> "
            "modifier ASE color"
        ),
        "ni3ga_reference_rule": (
            "70%-brightness Cu-orange ASE color -> 50% Ga ASE color plus "
            "50% black -> "
            "70%-brightness Ga ASE color"
        ),
    }
    metadata["temperature_phase_reference_lines"] = {
        "reaction": "CO2 + 3 H2 -> CH3OH + H2O",
        "displayed_ratio": "p_H2_over_p_H2O",
        "lines": [
            _co2_methanol_conversion_line(conversion_percent)
            for conversion_percent in CO2_METHANOL_CONVERSION_PERCENTAGES
        ],
    }
    canonicalize_alloy_workspace_columns(payload, scheme=scheme)


def _add_saved_temperature_phase_graphs(payload: dict[str, object]) -> None:
    """Add separate reproducible temperature graphs for every facet and bulk."""
    nodes = _by_id(payload["nodes"])
    edges = _by_id(payload["edges"])
    graph_assets: list[dict[str, object]] = []
    for alloy in ALLOYS:
        for facet in FACETS:
            surface_source_id = f"surfaces_{alloy}_{facet}_phase_functions"
            if surface_source_id not in nodes:
                raise ValueError(f"Missing phase-function source node: {surface_source_id}")
            graph_node_id = f"graph_{alloy}_{facet}_temperature_phase"
            graph_edge_id = f"save_{alloy}_{facet}_temperature_phase_graph"
            source = nodes[surface_source_id]
            graph_node = {
                "id": graph_node_id,
                "name": f"{alloy.upper()} {facet} · T vs H2/H2O",
                "x": float(source["x"]) + 420.0,
                "y": float(source["y"]),
                "description": (
                    "Saved temperature-dependent H2/H2O phase diagram from the "
                    f"{alloy.upper()} {facet} phase-function table"
                ),
                "display_columns": [],
            }
            graph_edge = {
                "id": graph_edge_id,
                "source_nodes": [surface_source_id],
                "target_node": graph_node_id,
                "operation": "view.saved_graph",
                "parameters": {
                    "graph_type": "phase_temperature",
                    "config_version": 1,
                    "config": {
                        "node_id": surface_source_id,
                        "export_name": (
                            f"{ALLOY_LABELS[alloy]}_"
                            + ("Ni_" if alloy == "niga" else "")
                            + f"{facet}_T.pdf"
                        ),
                        "expression": "phase_expression",
                        "legend_label": "alloy_percent",
                        "clean_reference": f"0 % {ALLOY_ELEMENTS[alloy][1]}",
                        "temperature_min": "400",
                        "temperature_max": "800",
                        "ratio_log_min": "-8",
                        "ratio_log_max": "8",
                        "displayed_ratio": "h2_over_h2o",
                        "horizontal_lines": [
                            _co2_methanol_conversion_line(conversion_percent)
                            for conversion_percent in CO2_METHANOL_CONVERSION_PERCENTAGES
                        ],
                        "color_column": "alloy_percent",
                        "color_min": 0.0,
                        "color_max": 100.0,
                        "colors": ALLOY_PHASE_COLORS[alloy],
                        "legend_ncol": 3,
                        "font_sizes": {
                            "plot_labels": 18,
                            "legend": 18,
                            "ticks": 18,
                            "axis_labels": 18,
                        },
                    },
                },
                "label": "Saved T vs H2/H2O graph",
            }
            payload["nodes"].append(graph_node)
            payload["edges"].append(graph_edge)
            nodes[graph_node_id] = graph_node
            edges[graph_edge_id] = graph_edge
            graph_assets.append(
                {
                    "alloy": alloy,
                    "reference_family": "Ni" if alloy == "niga" else "elemental_host",
                    "facet": facet,
                    "source_nodes": [surface_source_id],
                    "graph_node": graph_node_id,
                    "edge": graph_edge_id,
                }
            )
            if alloy == "niga":
                ni3ga_source_id = f"{surface_source_id}_ni3ga_reference"
                if ni3ga_source_id not in nodes:
                    raise ValueError(f"Missing Ni3Ga-reference phase source: {ni3ga_source_id}")
                ni3ga_graph_node_id = f"graph_niga_{facet}_temperature_phase_ni3ga_reference"
                ni3ga_graph_edge_id = f"save_niga_{facet}_temperature_phase_graph_ni3ga_reference"
                ni3ga_source = nodes[ni3ga_source_id]
                ni3ga_node = {
                    **graph_node,
                    "id": ni3ga_graph_node_id,
                    "name": f"NIGA {facet} · Ni3Ga reference · T vs H2/H2O",
                    "x": float(ni3ga_source["x"]) + 420.0,
                    "y": float(ni3ga_source["y"]),
                    "description": (
                        "Saved temperature-dependent H2/H2O phase diagram using "
                        f"Ni3Ga-derived {facet} clean-surface references"
                    ),
                }
                ni3ga_edge = {
                    **graph_edge,
                    "id": ni3ga_graph_edge_id,
                    "source_nodes": [ni3ga_source_id],
                    "target_node": ni3ga_graph_node_id,
                    "parameters": {
                        **graph_edge["parameters"],
                        "config": {
                            **graph_edge["parameters"]["config"],
                            "node_id": ni3ga_source_id,
                            "export_name": f"NiGa_Ni3Ga_{facet}_T.pdf",
                            "clean_reference": "25 % Ga",
                            "colors": NI3GA_REFERENCE_PHASE_COLORS,
                        },
                    },
                    "label": "Saved Ni3Ga-reference T vs H2/H2O graph",
                }
                payload["nodes"].append(ni3ga_node)
                payload["edges"].append(ni3ga_edge)
                nodes[ni3ga_graph_node_id] = ni3ga_node
                edges[ni3ga_graph_edge_id] = ni3ga_edge
                graph_assets.append(
                    {
                        "alloy": alloy,
                        "reference_family": "Ni3Ga",
                        "facet": facet,
                        "source_nodes": [ni3ga_source_id],
                        "graph_node": ni3ga_graph_node_id,
                        "edge": ni3ga_graph_edge_id,
                    }
                )
    payload.setdefault("asset_metadata", {})["saved_temperature_phase_graphs"] = graph_assets

    bulk_graph_assets: list[dict[str, object]] = []
    for alloy in ALLOYS:
        source_id = f"bulk_{alloy}_phase_candidates"
        if source_id not in nodes:
            raise ValueError(f"Missing bulk phase-function source node: {source_id}")
        graph_node_id = f"graph_{alloy}_bulk_temperature_phase"
        graph_edge_id = f"save_{alloy}_bulk_temperature_phase_graph"
        source = nodes[source_id]
        graph_node = {
            "id": graph_node_id,
            "name": f"{alloy.upper()} bulk · T vs H2/H2O",
            "x": float(source["x"]) + 420.0,
            "y": float(source["y"]),
            "description": (
                "Saved temperature-dependent H2/H2O phase diagram from the "
                f"{alloy.upper()} bulk phase-expression table"
            ),
            "display_columns": [],
        }
        graph_edge = {
            "id": graph_edge_id,
            "source_nodes": [source_id],
            "target_node": graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "phase_temperature",
                "config_version": 1,
                "config": {
                    "node_id": source_id,
                    "export_name": (
                        f"{ALLOY_LABELS[alloy]}_"
                        + ("Ni_" if alloy == "niga" else "")
                        + "bulk_T.pdf"
                    ),
                    "expression": "phase_expression",
                    "legend_label": "alloy_percent",
                    "clean_reference": f"0 % {ALLOY_ELEMENTS[alloy][1]}",
                    "temperature_min": "400",
                    "temperature_max": "800",
                    "ratio_log_min": "-8",
                    "ratio_log_max": "8",
                    "displayed_ratio": "h2_over_h2o",
                    "horizontal_lines": [
                        _co2_methanol_conversion_line(conversion_percent)
                        for conversion_percent in CO2_METHANOL_CONVERSION_PERCENTAGES
                    ],
                    "color_column": "alloy_percent",
                    "color_min": 0.0,
                    "color_max": 100.0,
                    "colors": ALLOY_PHASE_COLORS[alloy],
                    "legend_ncol": 3,
                    "font_sizes": {
                        "plot_labels": 18,
                        "legend": 18,
                        "ticks": 18,
                        "axis_labels": 18,
                    },
                },
            },
            "label": "Saved bulk T vs H2/H2O graph",
        }
        payload["nodes"].append(graph_node)
        payload["edges"].append(graph_edge)
        nodes[graph_node_id] = graph_node
        edges[graph_edge_id] = graph_edge
        bulk_graph_assets.append(
            {
                "alloy": alloy,
                "reference_family": "Ni" if alloy == "niga" else "elemental_host",
                "source_nodes": [source_id],
                "graph_node": graph_node_id,
                "edge": graph_edge_id,
            }
        )
        if alloy == "niga":
            ni3ga_source_id = "bulk_niga_phase_candidates_ni3ga_reference"
            ni3ga_graph_node_id = "graph_niga_bulk_temperature_phase_ni3ga_reference"
            ni3ga_graph_edge_id = "save_niga_bulk_temperature_phase_graph_ni3ga_reference"
            ni3ga_source = nodes[ni3ga_source_id]
            ni3ga_node = {
                **graph_node,
                "id": ni3ga_graph_node_id,
                "name": "NIGA bulk · Ni3Ga reference · T vs H2/H2O",
                "x": float(ni3ga_source["x"]) + 420.0,
                "y": float(ni3ga_source["y"]),
            }
            ni3ga_edge = {
                **graph_edge,
                "id": ni3ga_graph_edge_id,
                "source_nodes": [ni3ga_source_id],
                "target_node": ni3ga_graph_node_id,
                "parameters": {
                    **graph_edge["parameters"],
                    "config": {
                        **graph_edge["parameters"]["config"],
                        "node_id": ni3ga_source_id,
                        "export_name": "NiGa_Ni3Ga_bulk_T.pdf",
                        "clean_reference": "25 % Ga",
                        "colors": NI3GA_REFERENCE_PHASE_COLORS,
                    },
                },
                "label": "Saved Ni3Ga-bulk-reference T vs H2/H2O graph",
            }
            payload["nodes"].append(ni3ga_node)
            payload["edges"].append(ni3ga_edge)
            nodes[ni3ga_graph_node_id] = ni3ga_node
            bulk_graph_assets.append(
                {
                    "alloy": "niga",
                    "reference_family": "Ni3Ga",
                    "source_nodes": [ni3ga_source_id],
                    "graph_node": ni3ga_graph_node_id,
                    "edge": ni3ga_graph_edge_id,
                }
            )
    payload.setdefault("asset_metadata", {})["saved_bulk_temperature_phase_graphs"] = (
        bulk_graph_assets
    )


def _add_bulk_phase_candidates(payload: dict[str, object]) -> None:
    """Add bulk composition percentages without changing phase expressions."""
    nodes = _by_id(payload["nodes"])
    for alloy, (host, modifier) in ALLOY_ELEMENTS.items():
        source_id = f"bulk_{alloy}_formation_free_energy"
        if source_id not in nodes:
            raise ValueError(f"Missing bulk phase source node: {source_id}")
        target_id = f"bulk_{alloy}_phase_candidates"
        source = nodes[source_id]
        node = {
            "id": target_id,
            "name": f"{alloy.upper()} bulk · phase candidates",
            "x": float(source["x"]) + 420.0,
            "y": float(source["y"]),
            "description": (
                "Bulk phase expressions with modifier atomic percentage for "
                "shared phase-diagram coloring"
            ),
            "display_columns": list(source.get("display_columns", []))
            + ["alloy_percent", "phase_expression", "phase_expression_unit"],
        }
        edge = {
            "id": f"calculate_bulk_{alloy}_phase_percent",
            "source_nodes": [source_id],
            "target_node": target_id,
            "operation": "columns.calculate",
            "parameters": {
                "expressions": {
                    "alloy_percent": (f"(100 * {modifier} / ({host} + {modifier})).round(1)")
                }
            },
            "label": "Calculate bulk alloy percent",
        }
        payload["nodes"].append(node)
        payload["edges"].append(edge)
        nodes[target_id] = node


def _add_saved_fixed_temperature_phase_graphs(
    payload: dict[str, object],
) -> None:
    """Add one five-panel 500 K bulk/facet graph for every alloy."""
    nodes = _by_id(payload["nodes"])
    graph_assets: list[dict[str, object]] = []
    panel_order = ("111", "100", "211", "110")
    for alloy in ALLOYS:
        bulk_source = f"bulk_{alloy}_phase_candidates"
        surface_sources = [f"surfaces_{alloy}_{facet}_phase_functions" for facet in panel_order]
        sources = [bulk_source, *surface_sources]
        missing = [source for source in sources if source not in nodes]
        if missing:
            raise ValueError(f"Missing fixed-temperature panel nodes: {missing}")
        graph_node_id = f"graph_{alloy}_fixed_temperature_phase"
        graph_edge_id = f"save_{alloy}_fixed_temperature_phase_graph"
        graph_x = max(float(nodes[source]["x"]) for source in sources) + 840.0
        graph_y = sum(float(nodes[source]["y"]) for source in surface_sources) / 4.0
        graph_node = {
            "id": graph_node_id,
            "name": f"{alloy.upper()} · 500 K bulk + facets",
            "x": graph_x,
            "y": graph_y,
            "description": (
                "Saved 500 K phase diagram with panels ordered Bulk, 111, 100, 211, 110"
            ),
            "display_columns": [],
        }
        panels = [
            {
                "node_id": bulk_source,
                "title": (
                    f"{ALLOY_LABELS[alloy]} · Bulk"
                    + (" · Ni ref" if alloy == "niga" else "")
                ),
                "expression": "phase_expression",
                "label": "alloy_percent",
            }
        ] + [
            {
                "node_id": source,
                "title": (
                    f"{ALLOY_LABELS[alloy]} · {facet}"
                    + (" · Ni ref" if alloy == "niga" else "")
                ),
                "expression": "phase_expression",
                "label": "alloy_percent",
            }
            for facet, source in zip(panel_order, surface_sources, strict=True)
        ]
        graph_edge = {
            "id": graph_edge_id,
            "source_nodes": sources,
            "target_node": graph_node_id,
            "operation": "view.saved_graph",
            "parameters": {
                "graph_type": "phase_fixed_temperature",
                "config_version": 1,
                "config": {
                    "panels": panels,
                    "export_name": (
                        f"{ALLOY_LABELS[alloy]}_"
                        + ("Ni_" if alloy == "niga" else "")
                        + "all_500K.pdf"
                    ),
                    "temperature": "500",
                    "ratio_log_min": "-8",
                    "ratio_log_max": "0",
                    "invert_x_axis": True,
                    "conversion_one": "1",
                    "conversion_two": "10",
                    "color_column": "alloy_percent",
                    "color_min": 0.0,
                    "color_max": 100.0,
                    "x_axis_label": "$p(H_2O)/p(H_2)$",
                    "colorbar_label": "alloy %",
                    "phase_label_rotation": 90.0,
                    "colors": ALLOY_PHASE_COLORS[alloy],
                    "figure_width": 11.0,
                    "figure_height": 7.6,
                    "font_sizes": {
                        "plot_labels": 18,
                        "legend": 18,
                        "ticks": 18,
                        "axis_labels": 18,
                    },
                },
            },
            "label": "Saved 500 K bulk + facets graph",
        }
        payload["nodes"].append(graph_node)
        payload["edges"].append(graph_edge)
        nodes[graph_node_id] = graph_node
        graph_assets.append(
            {
                "alloy": alloy,
                "reference_family": "Ni" if alloy == "niga" else "elemental_host",
                "panel_order": ["Bulk", *panel_order],
                "source_nodes": sources,
                "graph_node": graph_node_id,
                "edge": graph_edge_id,
            }
        )
        if alloy == "niga":
            ni3ga_bulk = "bulk_niga_phase_candidates_ni3ga_reference"
            ni3ga_surfaces = [
                f"surfaces_niga_{facet}_phase_functions_ni3ga_reference" for facet in panel_order
            ]
            ni3ga_sources = [ni3ga_bulk, *ni3ga_surfaces]
            missing = [source for source in ni3ga_sources if source not in nodes]
            if missing:
                raise ValueError(f"Missing Ni3Ga-reference fixed-temperature panels: {missing}")
            ni3ga_graph_node_id = "graph_niga_fixed_temperature_phase_ni3ga_reference"
            ni3ga_graph_edge_id = "save_niga_fixed_temperature_phase_graph_ni3ga_reference"
            ni3ga_panels = [
                {
                    "node_id": ni3ga_bulk,
                    "title": "NiGa · Bulk · Ni3Ga ref",
                    "expression": "phase_expression",
                    "label": "alloy_percent",
                }
            ] + [
                {
                    "node_id": source,
                    "title": f"NiGa · {facet} · Ni3Ga ref",
                    "expression": "phase_expression",
                    "label": "alloy_percent",
                }
                for facet, source in zip(panel_order, ni3ga_surfaces, strict=True)
            ]
            ni3ga_node = {
                **graph_node,
                "id": ni3ga_graph_node_id,
                "name": "NIGA · Ni3Ga reference · 500 K bulk + facets",
                "x": max(float(nodes[source]["x"]) for source in ni3ga_sources) + 840.0,
                "y": sum(float(nodes[source]["y"]) for source in ni3ga_surfaces) / 4.0,
            }
            ni3ga_edge = {
                **graph_edge,
                "id": ni3ga_graph_edge_id,
                "source_nodes": ni3ga_sources,
                "target_node": ni3ga_graph_node_id,
                "parameters": {
                    **graph_edge["parameters"],
                    "config": {
                        **graph_edge["parameters"]["config"],
                        "panels": ni3ga_panels,
                        "export_name": "NiGa_Ni3Ga_all_500K.pdf",
                        "colors": NI3GA_REFERENCE_PHASE_COLORS,
                    },
                },
                "label": "Saved Ni3Ga-reference 500 K bulk + facets graph",
            }
            payload["nodes"].append(ni3ga_node)
            payload["edges"].append(ni3ga_edge)
            nodes[ni3ga_graph_node_id] = ni3ga_node
            graph_assets.append(
                {
                    "alloy": "niga",
                    "reference_family": "Ni3Ga",
                    "panel_order": ["Bulk", *panel_order],
                    "source_nodes": ni3ga_sources,
                    "graph_node": ni3ga_graph_node_id,
                    "edge": ni3ga_graph_edge_id,
                }
            )
    payload.setdefault("asset_metadata", {})["saved_fixed_temperature_phase_graphs"] = graph_assets


def evaluate_graph(payload: dict[str, object]) -> dict[str, int]:
    source = Path(payload["asset_metadata"]["source"])
    frame = drop_redundant_calculation_path_columns(read_dataset_path(source, key="df"))
    for column in (*CHARGE_INPUT_COLUMNS, *THERMOCHEMISTRY_INPUT_COLUMNS):
        if column not in frame.columns:
            frame[column] = None
    frame = frame.loc[
        :, [column for column in WORKSPACE_SOURCE_COLUMNS if column in frame.columns]
    ].copy()
    frames = {"all_data": frame}
    pending = {
        str(item["id"]): TransformationEdge(**{**item, "source_nodes": tuple(item["source_nodes"])})
        for item in payload["edges"]
    }
    while pending:
        progressed = False
        for edge_id, edge in tuple(pending.items()):
            if not all(node_id in frames for node_id in edge.source_nodes):
                continue
            frames[edge.target_node], _ = execute_operation(
                edge.operation,
                [frames[node_id] for node_id in edge.source_nodes],
                edge.parameters,
            )
            del pending[edge_id]
            progressed = True
        if not progressed:
            missing = {
                edge_id: sorted(set(edge.source_nodes) - set(frames))
                for edge_id, edge in pending.items()
            }
            raise ValueError(f"Variant graph has missing inputs or a cycle: {missing}")
    expected = {str(node["id"]) for node in payload["nodes"]}
    if expected != set(frames):
        raise ValueError(f"Unevaluated variant nodes: {sorted(expected - set(frames))}")
    _set_shared_phase_ratio_bounds(payload, frames)
    payload["asset_metadata"]["row_counts"] = {name: len(value) for name, value in frames.items()}
    return {name: len(value) for name, value in frames.items()}


def _set_shared_phase_ratio_bounds(
    payload: dict[str, object], frames: dict[str, object]
) -> None:
    """Apply one transition-derived pressure range per alloy/reference family."""

    metadata = payload.setdefault("asset_metadata", {})
    temperature_assets = metadata.get("saved_temperature_phase_graphs", [])
    bulk_assets = metadata.get("saved_bulk_temperature_phase_graphs", [])
    if not temperature_assets and not bulk_assets:
        metadata["shared_phase_ratio_bounds"] = {}
        return
    edges = _by_id(payload["edges"])

    def shared_bounds(
        source_frames: list[object],
        *,
        expression_column: str,
        assets: list[dict[str, object]],
    ) -> tuple[float, float]:
        try:
            return shared_phase_boundary_log10_bounds(
                source_frames,
                expression_column=expression_column,
                temperature_bounds_k=(400.0, 800.0),
                margin_decades=1.0,
                maximum_abs_log10=20.0,
            )
        except ValueError as exc:
            if "No finite phase changes" not in str(exc):
                raise
            configs = [
                edges[str(asset["edge"])]["parameters"]["config"]
                for asset in assets
            ]
            return (
                min(float(config.get("ratio_log_min", -8)) for config in configs),
                max(float(config.get("ratio_log_max", 8)) for config in configs),
            )
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for asset in [*temperature_assets, *bulk_assets]:
        key = (str(asset["alloy"]), str(asset.get("reference_family", "elemental_host")))
        groups.setdefault(key, []).append(asset)

    declared: dict[str, dict[str, object]] = {}
    for (alloy, reference_family), assets in groups.items():
        applied_sources = [
            str(source) for asset in assets for source in asset["source_nodes"]
        ]
        margin_sources = [
            str(source)
            for asset in assets
            if asset.get("facet") is not None
            for source in asset["source_nodes"]
        ]
        expression_column = str(
            edges[str(assets[0]["edge"])]["parameters"]["config"]["expression"]
        )
        lower, upper = shared_bounds(
            [frames[source] for source in margin_sources if len(frames[source])],
            expression_column=expression_column,
            assets=assets,
        )
        for asset in assets:
            config = edges[str(asset["edge"])]["parameters"]["config"]
            config["ratio_log_min"] = f"{lower:g}"
            config["ratio_log_max"] = f"{upper:g}"

        for fixed in metadata.get("saved_fixed_temperature_phase_graphs", []):
            if str(fixed["alloy"]) != alloy or str(
                fixed.get("reference_family", "elemental_host")
            ) != reference_family:
                continue
            config = edges[str(fixed["edge"])]["parameters"]["config"]
            # Fixed-temperature plots display the reciprocal H2O/H2 ratio.
            config["ratio_log_min"] = f"{-upper:g}"
            config["ratio_log_max"] = f"{-lower:g}"
        declared[f"{alloy}:{reference_family}"] = {
            "ratio": "p_H2_over_p_H2O",
            "ratio_log_min": lower,
            "ratio_log_max": upper,
            "margin_decades": 1.0,
            "maximum_abs_log10": 20.0,
            "temperature_bounds_K": [400.0, 800.0],
            "margin_source_nodes": margin_sources,
            "applied_to_nodes": applied_sources,
            "bulk_transitions_included": False,
        }

    niga_axis_groups = {
        "surface_all_reference_families": [
            asset for asset in temperature_assets if str(asset["alloy"]) == "niga"
        ],
        "bulk_all_reference_families": [
            asset for asset in bulk_assets if str(asset["alloy"]) == "niga"
        ],
    }
    for scope, assets in niga_axis_groups.items():
        if not assets:
            continue
        sources = [str(source) for asset in assets for source in asset["source_nodes"]]
        expression_column = str(
            edges[str(assets[0]["edge"])]["parameters"]["config"]["expression"]
        )
        lower, upper = shared_bounds(
            [frames[source] for source in sources if len(frames[source])],
            expression_column=expression_column,
            assets=assets,
        )
        for asset in assets:
            config = edges[str(asset["edge"])]["parameters"]["config"]
            config["ratio_log_min"] = f"{lower:g}"
            config["ratio_log_max"] = f"{upper:g}"
        declared[f"niga:{scope}"] = {
            "ratio": "p_H2_over_p_H2O",
            "ratio_log_min": lower,
            "ratio_log_max": upper,
            "margin_decades": 1.0,
            "maximum_abs_log10": 20.0,
            "temperature_bounds_K": [400.0, 800.0],
            "margin_source_nodes": sources,
            "applied_to_nodes": sources,
            "reference_families": ["Ni", "Ni3Ga"],
            "plot_scope": "surface_facets" if scope.startswith("surface") else "bulk",
        }
    metadata["shared_phase_ratio_bounds"] = declared


def _audit_empty_saved_phase_views(
    payload: dict[str, object], counts: dict[str, int]
) -> None:
    """Audit empty saved plots while retaining every declared graph node."""

    metadata = payload.setdefault("asset_metadata", {})
    omitted: list[dict[str, object]] = []
    for asset in metadata.get("saved_temperature_phase_graphs", []):
        empty_sources = [
            source for source in asset["source_nodes"] if counts.get(str(source), 0) == 0
        ]
        if empty_sources:
            omitted.append(
                {
                    "view": "phase_temperature",
                    "alloy": asset["alloy"],
                    "reference_family": asset.get("reference_family"),
                    "facet": asset.get("facet"),
                    "empty_sources": empty_sources,
                    "reason": "no eligible rows; graph retained as an explicit empty view",
                }
            )

    for asset in metadata.get("saved_fixed_temperature_phase_graphs", []):
        dropped = [
            str(source)
            for source in asset["source_nodes"]
            if counts.get(str(source), 0) == 0
        ]
        if dropped:
            omitted.append(
                {
                    "view": "phase_fixed_temperature_panel",
                    "alloy": asset["alloy"],
                    "reference_family": asset.get("reference_family"),
                    "empty_sources": dropped,
                    "reason": "no eligible rows; panel retained in the graph declaration",
                }
            )

    metadata["row_counts"] = counts
    metadata["omitted_empty_phase_views"] = omitted


def create_variant(base: Path, target: Path, scheme: str) -> dict[str, int]:
    payload = json.loads(base.read_text(encoding="utf-8"))
    transform_payload(payload, scheme)
    counts = evaluate_graph(payload)
    _audit_empty_saved_phase_views(payload, counts)
    target.parent.mkdir(parents=True, exist_ok=True)
    source_hdf = base.parent / str(payload["data_file"])
    target_hdf = target.with_suffix(".h5")
    shutil.copy2(source_hdf, target_hdf)
    payload["data_file"] = target_hdf.name
    payload["data_sha256"] = hashlib.sha256(target_hdf.read_bytes()).hexdigest()
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--scheme", choices=("electronic_bulk", "oxide_buffered"), required=True)
    args = parser.parse_args()
    counts = create_variant(args.base.resolve(), args.target.resolve(), args.scheme)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
