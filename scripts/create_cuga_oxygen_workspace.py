"""Build the Cu-Ga-O formation-free-energy Studio V2 workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from onepiece.workbench_v2 import (
    DataFrameEdge,
    DataFrameExecutor,
    DataFrameGraph,
    DataFrameNode,
    ViewSpec,
    materialization_fingerprint,
    materialization_keys,
    onepiece_operation_registry,
    write_asset_manifest,
)
from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
)


ROOT = "initial_crawl"
ALLOY_PHASE_ROOTS = {
    "bulk": "imported_cuga_bulk_alloy_phases",
    **{
        facet: f"imported_cuga_{facet}_alloy_phases"
        for facet in ("100", "110", "111", "211")
    },
}


def _node(node_id: str, name: str, x: float, y: float, *, root: bool = False) -> DataFrameNode:
    return DataFrameNode(node_id, name, root, x=x, y=y)


def workspace_graph() -> DataFrameGraph:
    """Declare the complete, rebuildable Cu-Ga-O workflow."""
    node_specs = (
        (ROOT, "Initial alloy crawl", 60, 280, True),
        (ALLOY_PHASE_ROOTS["bulk"], "Imported CuGa bulk final phases", 4560, 250, True),
        ("colored_phase_bulk", "Cu-centered colors · Bulk", 5100, 250, False),
        (ALLOY_PHASE_ROOTS["111"], "Imported CuGa 111 final phases", 4560, 400, True),
        (ALLOY_PHASE_ROOTS["100"], "Imported CuGa 100 final phases", 4560, 600, True),
        (ALLOY_PHASE_ROOTS["211"], "Imported CuGa 211_hk final phases", 4560, 800, True),
        (ALLOY_PHASE_ROOTS["110"], "Imported CuGa 110 final phases", 4560, 1000, True),
        ("converged_fmax", "Converged: finite fmax ≤ 0.05 eV/Å", 200, 80, False),
        ("clean_paths", "Path contains clean", 330, 80, False),
        ("all_free_g", "Clean-path free-energy inputs", 600, 80, False),
        ("gas", "Gas references", 330, 300, False),
        ("gas_free_g", "Gas free energy", 600, 300, False),
        ("reference_rows", "Reference input rows", 860, 300, False),
        ("elemental_free_g", "Ga2O3-derived Ga and H2O/H2-derived O", 1120, 300, False),
        ("clean_references", "Clean-path surface references", 860, 80, False),
        ("clean_500k", "Clean-path G at 500 K", 1120, 80, False),
        ("elemental_500k", "Ga and O references at 500 K", 1390, 300, False),
        ("adsorption_inputs_500k", "Valid calculations plus surface references", 1390, 80, False),
        ("adsorption_inputs_reset", "Reset adsorption-input index", 1650, 80, False),
        ("alloy_free_energy_symbolic", "Symbolic Ga-O alloy free energy", 1780, 300, False),
        ("adsorption_all_rows", "Adsorption free energy at 500 K", 1900, 300, False),
        ("cuga_o_adsorption", "Cu-Ga-O adsorption rows", 1900, 80, False),
        ("cuga_o_facet", "Facet", 2150, 80, False),
        ("cuga_o_per_ga", "Adsorption free energy per Ga", 2400, 80, False),
        ("cuga_o_area", "In-plane surface area", 2670, 80, False),
        ("cuga_o_density", "Ga per surface area", 2940, 80, False),
        ("cuga_o_o_ga_ratio", "O/Ga ratio", 3210, 80, False),
        ("cuga_o_below_0_7", "Adsorption G per Ga below 0.7 eV", 3480, -500, False),
        ("cuga_o_below_0_7_100", "Adsorption G/Ga < 0.7 eV · 100", 3750, -800, False),
        ("cuga_o_below_0_7_110", "Adsorption G/Ga < 0.7 eV · 110", 3750, -650, False),
        ("cuga_o_below_0_7_111", "Adsorption G/Ga < 0.7 eV · 111", 3750, -500, False),
        ("cuga_o_below_0_7_211", "Adsorption G/Ga < 0.7 eV · 211", 3750, -350, False),
        ("cuga_o_phase_111", "All Ga-O phase candidates · 111", 3480, 450, False),
        ("cuga_o_phase_100", "All Ga-O phase candidates · 100", 3480, 650, False),
        ("cuga_o_phase_211", "All Ga-O phase candidates · 211", 3480, 850, False),
        ("cuga_o_phase_110", "All Ga-O phase candidates · 110", 3480, 1050, False),
        ("ga_o_phase_111", "Ga-O phase functions · 111", 3750, 450, False),
        ("ga_o_phase_100", "Ga-O phase functions · 100", 3750, 650, False),
        ("ga_o_phase_211", "Ga-O phase functions · 211", 3750, 850, False),
        ("ga_o_phase_110", "Ga-O phase functions · 110", 3750, 1050, False),
        ("ga_o_phase_labeled_111", "Labeled Ga-O phases · 111", 4020, 450, False),
        ("ga_o_phase_labeled_100", "Labeled Ga-O phases · 100", 4020, 650, False),
        ("ga_o_phase_labeled_211", "Labeled Ga-O phases · 211", 4020, 850, False),
        ("ga_o_phase_labeled_110", "Labeled Ga-O phases · 110", 4020, 1050, False),
        ("ga_o_phase_ranked_111", "Rank by G/Ga within O/Ga · 111", 4290, 450, False),
        ("ga_o_phase_ranked_100", "Rank by G/Ga within O/Ga · 100", 4290, 650, False),
        ("ga_o_phase_ranked_211", "Rank by G/Ga within O/Ga · 211", 4290, 850, False),
        ("ga_o_phase_ranked_110", "Rank by G/Ga within O/Ga · 110", 4290, 1050, False),
        ("ga_o_phase_lowest_111", "Lowest G/Ga per O/Ga · 111", 4560, 500, False),
        ("ga_o_phase_lowest_100", "Lowest G/Ga per O/Ga · 100", 4560, 700, False),
        ("ga_o_phase_lowest_211", "Lowest G/Ga per O/Ga · 211", 4560, 900, False),
        ("ga_o_phase_lowest_110", "Lowest G/Ga per O/Ga · 110", 4560, 1100, False),
        ("combined_phase_111", "CuGa + Ga-O phases · 111", 4830, 450, False),
        ("combined_phase_100", "CuGa + Ga-O phases · 100", 4830, 650, False),
        ("combined_phase_211", "CuGa 211_hk + Ga-O 211 phases", 4830, 850, False),
        ("combined_phase_110", "CuGa + Ga-O phases · 110", 4830, 1050, False),
        ("colored_phase_111", "Cu-centered colors · 111", 5100, 450, False),
        ("colored_phase_100", "Cu-centered colors · 100", 5100, 650, False),
        ("colored_phase_211", "Cu-centered colors · 211", 5100, 850, False),
        ("colored_phase_110", "Cu-centered colors · 110", 5100, 1050, False),
    )
    nodes = {item[0]: _node(item[0], item[1], item[2], item[3], root=item[4]) for item in node_specs}
    exact_elements = (
        "Cu.fillna(0) > 0 and Ga.fillna(0) > 0 and O.fillna(0) > 0 "
        "and Al.fillna(0) == 0 and C.fillna(0) == 0 and H.fillna(0) == 0 "
        "and K.fillna(0) == 0 and Mg.fillna(0) == 0 and N.fillna(0) == 0 "
        "and Na.fillna(0) == 0 and Ni.fillna(0) == 0 and Zn.fillna(0) == 0 and E.notna()"
    )
    free_g = {"energy_column": "E", "entropy_column": "S_vib", "output_column": "Sympy_T_free_energy_eV", "overwrite": True, "missing_entropy_policy": "zero"}
    evaluate = {"input_column": "Sympy_T_free_energy_eV", "symbol": "T", "value": 500.0, "output_column": "free_energy_500K_eV", "round_decimals": None}
    edges = (
        DataFrameEdge("filter_converged_fmax", (ROOT,), "converged_fmax", "rows.filter", {"expression": "fmax.notna() and fmax <= 0.05"}, "Finite fmax ≤ 0.05 eV/Å"),
        DataFrameEdge("filter_clean_paths", ("converged_fmax",), "clean_paths", "rows.filter", {"expression": "Path.str.contains('clean', case=False, regex=False, na=False)"}, "Path contains clean"),
        DataFrameEdge("filter_gas", ("converged_fmax",), "gas", "rows.filter_gas_phases", {}, "Gas phases"),
        DataFrameEdge("calculate_gas_free_g", ("gas",), "gas_free_g", "thermochemistry.gas_free_energy", {"energy_column": "E", "entropy_columns": ["S_trans", "S_rot", "S_vib"], "output_column": "Sympy_T_free_energy_eV", "overwrite": False}, "Gas G(T)"),
        DataFrameEdge("calculate_solid_free_g", ("clean_paths",), "all_free_g", "thermochemistry.adsorption_free_energy", free_g, "Clean-path G(T)"),
        DataFrameEdge("combine_reference_rows", ("gas_free_g", "converged_fmax"), "reference_rows", "frames.concat", {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True}, "Materialized converged references"),
        DataFrameEdge("create_elemental_free_g", ("reference_rows",), "elemental_free_g", "references.elemental_energies", {"metals": ["Cu", "Ga"], "energy_column": "E", "name_column": "Name", "path_column": "Path", "atom_count_column": "natoms", "element_rules": {"Cu": {"operation": "divide_smallest_bulk", "element": "Cu", "divisor": 4, "fallback_columns": {"Sympy_T_free_energy_eV": "E"}}, "H": {"operation": "divide_named", "name": "gasphases-H2", "divisor": 2}, "O": {"operation": "subtract_named", "minuend": "gasphases-H2O", "subtrahend": "gasphases-H2"}, "Ga": {"operation": "oxide_minus_element", "name": "Ga2O3-bulk-mp-886", "element": "Ga", "subtract_element": "O", "fallback_columns": {"Sympy_T_free_energy_eV": "E"}}}, "additional_reference_names": ["Ga2O3-bulk-mp-886"]}, "Cu, Ga, and O references"),
        DataFrameEdge("assign_clean_references", ("all_free_g",), "clean_references", "references.surface_names", {"name_column": "Name", "output_column": "surface_reference_name"}, "Clean Cu reference"),
        DataFrameEdge("evaluate_clean_500k", ("clean_references",), "clean_500k", "expressions.evaluate_symbol", evaluate, "Clean-path G at 500 K"),
        DataFrameEdge("evaluate_elements_500k", ("elemental_free_g",), "elemental_500k", "expressions.evaluate_symbol", evaluate, "Ga/O G at 500 K"),
        DataFrameEdge("filter_adsorption_inputs", ("clean_500k",), "adsorption_inputs_500k", "rows.filter", {"expression": "Path.str.contains('/slabs/', case=False, regex=False, na=False) and surface_reference_name != '' and free_energy_500K_eV.notna() and Cu.fillna(0) > 0 and Ni.fillna(0) == 0 and Zn.fillna(0) == 0 and Al.fillna(0) == 0 and C.fillna(0) == 0 and H.fillna(0) == 0 and K.fillna(0) == 0 and Mg.fillna(0) == 0 and N.fillna(0) == 0 and Na.fillna(0) == 0 and ((Ga.fillna(0) > 0 and O.fillna(0) > 0) or (Ga.fillna(0) == 0 and O.fillna(0) == 0))"}, "Cu-Ga-O calculations plus pure Cu references"),
        DataFrameEdge("reset_adsorption_index", ("adsorption_inputs_500k",), "adsorption_inputs_reset", "index.reset", {"drop": True}, "Stable row index"),
        DataFrameEdge("calculate_adsorption_symbolic", ("adsorption_inputs_reset", "clean_500k", "elemental_500k"), "alloy_free_energy_symbolic", "energy.reference_alloy_free_energy", {"quantity_column": "Sympy_T_free_energy_eV", "reference_name_column": "surface_reference_name", "count_columns": {"Cu": "Cu", "Ga": "Ga", "O": "O"}, "modifier_columns": ["Ga"], "output_column": "Sympy_T_alloy_free_energy_eV_per_Ga", "total_output_column": "Sympy_T_alloy_free_energy_eV"}, "Symbolic Ga-O alloy free energy with Cu correction for reference-count changes"),
        DataFrameEdge("evaluate_adsorption_500k", ("alloy_free_energy_symbolic",), "adsorption_all_rows", "expressions.evaluate_symbol", {"input_column": "Sympy_T_alloy_free_energy_eV", "symbol": "T", "value": 500.0, "output_column": "adsorption_free_energy_500K_eV", "round_decimals": None}, "Evaluate Ga-O alloy free energy at 500 K"),
        DataFrameEdge("filter_adsorption_candidates", ("adsorption_all_rows",), "cuga_o_adsorption", "rows.filter", {"expression": exact_elements + " and adsorption_free_energy_500K_eV.notna()"}, "Valid Cu-Ga-O adsorption"),
        DataFrameEdge("extract_facet", ("cuga_o_adsorption",), "cuga_o_facet", "strings.extract", {"source": "Path", "target": "facet", "pattern": r"/slabs/([^/]+)/"}, "Facet from path"),
        DataFrameEdge("normalize_adsorption_per_ga", ("cuga_o_facet",), "cuga_o_per_ga", "adsorption.normalize_per_adsorbate", {"adsorption_energy_column": "adsorption_free_energy_500K_eV", "adsorbate_count_column": "Ga", "output_column": "adsorption_free_energy_500K_eV_per_Ga"}, "Adsorption G per Ga at 500 K"),
        DataFrameEdge("calculate_surface_area", ("cuga_o_per_ga",), "cuga_o_area", "structures.surface_area", {"structure_column": "struc", "output_column": "surface_area_A2"}, "Surface area from ASE cell"),
        DataFrameEdge("calculate_ga_per_area", ("cuga_o_area",), "cuga_o_density", "columns.calculate", {"expressions": {"Ga_per_A2": "Ga / surface_area_A2"}}, "Ga surface density"),
        DataFrameEdge("calculate_o_ga_ratio", ("cuga_o_density",), "cuga_o_o_ga_ratio", "columns.calculate", {"expressions": {"O_to_Ga_ratio": "O / Ga"}}, "O/Ga ratio"),
        DataFrameEdge("filter_adsorption_below_0_7", ("cuga_o_o_ga_ratio",), "cuga_o_below_0_7", "rows.filter", {"expression": "adsorption_free_energy_500K_eV_per_Ga < 0.7"}, "Adsorption G per Ga < 0.7 eV"),
        DataFrameEdge("filter_threshold_100", ("cuga_o_below_0_7",), "cuga_o_below_0_7_100", "rows.filter", {"expression": "facet == '100'"}, "Facet 100"),
        DataFrameEdge("filter_threshold_110", ("cuga_o_below_0_7",), "cuga_o_below_0_7_110", "rows.filter", {"expression": "facet == '110'"}, "Facet 110"),
        DataFrameEdge("filter_threshold_111", ("cuga_o_below_0_7",), "cuga_o_below_0_7_111", "rows.filter", {"expression": "facet == '111'"}, "Facet 111"),
        DataFrameEdge("filter_threshold_211", ("cuga_o_below_0_7",), "cuga_o_below_0_7_211", "rows.filter", {"expression": "facet == '211'"}, "Facet 211"),
        DataFrameEdge("filter_phase_100", ("cuga_o_o_ga_ratio",), "cuga_o_phase_100", "rows.filter", {"expression": "facet == '100'"}, "All phase candidates · 100"),
        DataFrameEdge("filter_phase_110", ("cuga_o_o_ga_ratio",), "cuga_o_phase_110", "rows.filter", {"expression": "facet == '110'"}, "All phase candidates · 110"),
        DataFrameEdge("filter_phase_111", ("cuga_o_o_ga_ratio",), "cuga_o_phase_111", "rows.filter", {"expression": "facet == '111'"}, "All phase candidates · 111"),
        DataFrameEdge("filter_phase_211", ("cuga_o_o_ga_ratio",), "cuga_o_phase_211", "rows.filter", {"expression": "facet == '211'"}, "All phase candidates · 211"),
        DataFrameEdge("calculate_ga_o_phase_100", ("cuga_o_phase_100",), "ga_o_phase_100", "phase_workspace.ga_o_adsorption_expressions", {"adsorption_energy_column": "Sympy_T_alloy_free_energy_eV", "temperature_k": None, "temperature_symbol": "T"}, "Ga-O phase functions · 100"),
        DataFrameEdge("calculate_ga_o_phase_110", ("cuga_o_phase_110",), "ga_o_phase_110", "phase_workspace.ga_o_adsorption_expressions", {"adsorption_energy_column": "Sympy_T_alloy_free_energy_eV", "temperature_k": None, "temperature_symbol": "T"}, "Ga-O phase functions · 110"),
        DataFrameEdge("calculate_ga_o_phase_111", ("cuga_o_phase_111",), "ga_o_phase_111", "phase_workspace.ga_o_adsorption_expressions", {"adsorption_energy_column": "Sympy_T_alloy_free_energy_eV", "temperature_k": None, "temperature_symbol": "T"}, "Ga-O phase functions · 111"),
        DataFrameEdge("calculate_ga_o_phase_211", ("cuga_o_phase_211",), "ga_o_phase_211", "phase_workspace.ga_o_adsorption_expressions", {"adsorption_energy_column": "Sympy_T_alloy_free_energy_eV", "temperature_k": None, "temperature_symbol": "T"}, "Ga-O phase functions · 211"),
        DataFrameEdge("label_ga_o_phase_100", ("ga_o_phase_100",), "ga_o_phase_labeled_100", "phase_workspace.ga_surface_ratio_labels", {}, "Label Ga per surface Cu"),
        DataFrameEdge("label_ga_o_phase_110", ("ga_o_phase_110",), "ga_o_phase_labeled_110", "phase_workspace.ga_surface_ratio_labels", {}, "Label Ga per surface Cu"),
        DataFrameEdge("label_ga_o_phase_111", ("ga_o_phase_111",), "ga_o_phase_labeled_111", "phase_workspace.ga_surface_ratio_labels", {}, "Label Ga per surface Cu"),
        DataFrameEdge("label_ga_o_phase_211", ("ga_o_phase_211",), "ga_o_phase_labeled_211", "phase_workspace.ga_surface_ratio_labels", {}, "Label Ga per surface Cu"),
        DataFrameEdge("rank_phase_100", ("ga_o_phase_labeled_100",), "ga_o_phase_ranked_100", "columns.rank", {"column": "adsorption_free_energy_500K_eV_per_Ga", "output_column": "phase_energy_rank", "by": ["facet", "O_to_Ga_ratio"], "method": "first", "ascending": True}, "Rank G/Ga within facet and O/Ga · 100"),
        DataFrameEdge("rank_phase_110", ("ga_o_phase_labeled_110",), "ga_o_phase_ranked_110", "columns.rank", {"column": "adsorption_free_energy_500K_eV_per_Ga", "output_column": "phase_energy_rank", "by": ["facet", "O_to_Ga_ratio"], "method": "first", "ascending": True}, "Rank G/Ga within facet and O/Ga · 110"),
        DataFrameEdge("rank_phase_111", ("ga_o_phase_labeled_111",), "ga_o_phase_ranked_111", "columns.rank", {"column": "adsorption_free_energy_500K_eV_per_Ga", "output_column": "phase_energy_rank", "by": ["facet", "O_to_Ga_ratio"], "method": "first", "ascending": True}, "Rank G/Ga within facet and O/Ga · 111"),
        DataFrameEdge("rank_phase_211", ("ga_o_phase_labeled_211",), "ga_o_phase_ranked_211", "columns.rank", {"column": "adsorption_free_energy_500K_eV_per_Ga", "output_column": "phase_energy_rank", "by": ["facet", "O_to_Ga_ratio"], "method": "first", "ascending": True}, "Rank G/Ga within facet and O/Ga · 211"),
        DataFrameEdge("filter_lowest_phase_100", ("ga_o_phase_ranked_100",), "ga_o_phase_lowest_100", "rows.filter", {"expression": "phase_energy_rank == 1"}, "Keep lowest G/Ga per O/Ga · 100"),
        DataFrameEdge("filter_lowest_phase_110", ("ga_o_phase_ranked_110",), "ga_o_phase_lowest_110", "rows.filter", {"expression": "phase_energy_rank == 1"}, "Keep lowest G/Ga per O/Ga · 110"),
        DataFrameEdge("filter_lowest_phase_111", ("ga_o_phase_ranked_111",), "ga_o_phase_lowest_111", "rows.filter", {"expression": "phase_energy_rank == 1"}, "Keep lowest G/Ga per O/Ga · 111"),
        DataFrameEdge("filter_lowest_phase_211", ("ga_o_phase_ranked_211",), "ga_o_phase_lowest_211", "rows.filter", {"expression": "phase_energy_rank == 1"}, "Keep lowest G/Ga per O/Ga · 211"),
        DataFrameEdge("combine_phase_100", (ALLOY_PHASE_ROOTS["100"], "ga_o_phase_lowest_100"), "combined_phase_100", "frames.concat", {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True}, "Combine CuGa and selected Ga-O phases · 100"),
        DataFrameEdge("combine_phase_110", (ALLOY_PHASE_ROOTS["110"], "ga_o_phase_lowest_110"), "combined_phase_110", "frames.concat", {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True}, "Combine CuGa and selected Ga-O phases · 110"),
        DataFrameEdge("combine_phase_111", (ALLOY_PHASE_ROOTS["111"], "ga_o_phase_lowest_111"), "combined_phase_111", "frames.concat", {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True}, "Combine CuGa and selected Ga-O phases · 111"),
        DataFrameEdge("combine_phase_211", (ALLOY_PHASE_ROOTS["211"], "ga_o_phase_lowest_211"), "combined_phase_211", "frames.concat", {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True}, "Pool CuGa 211_hk and selected Ga-O 211 phases"),
        DataFrameEdge("color_phase_bulk", (ALLOY_PHASE_ROOTS["bulk"],), "colored_phase_bulk", "phase_workspace.ga_o_color_values", {"limit": 6.0}, "Cu-centered Ga/O color values · Bulk"),
        DataFrameEdge("color_phase_100", ("combined_phase_100",), "colored_phase_100", "phase_workspace.ga_o_color_values", {"limit": 6.0}, "Cu-centered Ga/O color values · 100"),
        DataFrameEdge("color_phase_110", ("combined_phase_110",), "colored_phase_110", "phase_workspace.ga_o_color_values", {"limit": 6.0}, "Cu-centered Ga/O color values · 110"),
        DataFrameEdge("color_phase_111", ("combined_phase_111",), "colored_phase_111", "phase_workspace.ga_o_color_values", {"limit": 6.0}, "Cu-centered Ga/O color values · 111"),
        DataFrameEdge("color_phase_211", ("combined_phase_211",), "colored_phase_211", "phase_workspace.ga_o_color_values", {"limit": 6.0}, "Cu-centered Ga/O color values · 211"),
    )
    facet_nodes = tuple(
        f"cuga_o_below_0_7_{facet}" for facet in ("100", "110", "111", "211")
    )
    view = ViewSpec(
        "ga_density_vs_adsorption_per_ga",
        facet_nodes,
        "xy",
        {
            "config": {
                "title": "Cu-Ga-O adsorption at 500 K",
                "series": [
                    {
                        "node_id": f"cuga_o_below_0_7_{facet}",
                        "x": "Ga_per_A2",
                        "y": "adsorption_free_energy_500K_eV_per_Ga",
                        "label": facet,
                        "color": color,
                    }
                    for facet, color in zip(
                        ("100", "110", "111", "211"),
                        ("#0072B2", "#D55E00", "#009E73", "#CC79A7"),
                        strict=True,
                    )
                ],
                "x_axis_label": "Ga surface density / Å⁻²",
                "y_axis_label": "Adsorption free energy per Ga at 500 K / eV",
                "regression": "None",
                "export_name": "CuGaO_Ga_density_vs_adsorption_free_energy_per_Ga_500K.pdf",
            }
        },
        "Ga density vs adsorption free energy per Ga",
    )
    ratio_view = ViewSpec(
        "o_ga_ratio_vs_adsorption_per_ga",
        facet_nodes,
        "xy",
        {
            "config": {
                "title": "O/Ga ratio and Cu-Ga-O adsorption at 500 K",
                "series": [
                    {
                        "node_id": f"cuga_o_below_0_7_{facet}",
                        "x": "O_to_Ga_ratio",
                        "y": "adsorption_free_energy_500K_eV_per_Ga",
                        "label": facet,
                        "color": color,
                    }
                    for facet, color in zip(
                        ("100", "110", "111", "211"),
                        ("#0072B2", "#D55E00", "#009E73", "#CC79A7"),
                        strict=True,
                    )
                ],
                "x_axis_label": "O/Ga ratio",
                "y_axis_label": "Adsorption free energy per Ga at 500 K / eV",
                "regression": "None",
                "export_name": "CuGaO_O_to_Ga_vs_adsorption_free_energy_per_Ga_500K.pdf",
            }
        },
        "O/Ga ratio vs adsorption free energy per Ga",
    )
    phase_nodes = (
        "colored_phase_bulk",
        "colored_phase_111",
        "colored_phase_100",
        "colored_phase_211",
        "colored_phase_110",
    )
    phase_view = ViewSpec(
        "combined_cuga_ga_o_phase_diagrams_500k",
        phase_nodes,
        "phase_fixed_temperature",
        {
            "config": {
                "panels": [
                    {
                        "node_id": "colored_phase_bulk",
                        "title": "Bulk",
                        "expression": "Sympy_muO_phase_per_volume_eV",
                        "label": "alloy_percent",
                        "include_clean_reference": True,
                        "clean_reference_label": "Cu",
                    },
                    *[
                        {
                            "node_id": f"colored_phase_{facet}",
                            "title": f"Cu {facet} + GaO overlayer",
                            "expression": "Sympy_muO_phase_per_Area_eV",
                            "label": "alloy_percent",
                            "include_clean_reference": False,
                        }
                        for facet in ("111", "100", "211", "110")
                    ],
                ],
                "temperature": "500",
                "include_clean_reference": False,
                "ratio_log_min": "-8",
                "ratio_log_max": "4",
                "invert_x_axis": True,
                "conversion_one": "1",
                "conversion_two": "10",
                "color_column": "ga_o_color_value",
                "color_min": -6.0,
                "color_max": 6.0,
                "x_axis_label": "$p(H_2O)/p(H_2)$",
                "colorbar_label": "Ga-O phase color value",
                "phase_label_rotation": 90.0,
                "colors": ["#C28F8F", "#C88033", "#614848"],
                "figure_width": 11.0,
                "figure_height": 7.6,
                "export_name": "CuGa_GaO_combined_facets_500K.pdf",
            }
        },
        "Combined CuGa and Ga-O phase diagrams at 500 K",
    )
    return DataFrameGraph(
        nodes=nodes,
        edges={edge.id: edge for edge in edges},
        views={item.id: item for item in (view, ratio_view, phase_view)},
    )


def build_workspace(
    source_json: Path,
    target_json: Path,
    alloy_workspace_json: Path = Path("workspaces/alloys_v2.json"),
) -> dict[str, int]:
    source = json.loads(source_json.read_text(encoding="utf-8"))
    source_root = str(source["snapshot_nodes"][0])
    source_hdf = source_json.parent / str(source["data_file"])
    expected = str(source.get("data_sha256", ""))
    if expected and hashlib.sha256(source_hdf.read_bytes()).hexdigest() != expected:
        raise ValueError("Initial crawl HDF checksum mismatch")
    initial = pd.DataFrame(LazySnapshotFrames(source_hdf, (source_root,))[source_root])
    alloy_payload = json.loads(alloy_workspace_json.read_text(encoding="utf-8"))
    alloy_hdf = alloy_workspace_json.parent / str(alloy_payload["data_file"])
    alloy_expected = str(alloy_payload.get("data_sha256", ""))
    if alloy_expected and hashlib.sha256(alloy_hdf.read_bytes()).hexdigest() != alloy_expected:
        raise ValueError("Alloys workspace HDF checksum mismatch")
    alloy_source_nodes = {
        "bulk": "bulk_cuga_phase_candidates",
        **{
            facet: f"surfaces_cuga_{facet}_phase_functions"
            for facet in ("100", "110", "111", "211")
        },
    }
    alloy_snapshots = LazySnapshotFrames(alloy_hdf, tuple(alloy_source_nodes.values()))

    graph = workspace_graph()
    registry = onepiece_operation_registry()
    graph.validate(registry)
    executor = DataFrameExecutor(registry)
    executor.set_root(ROOT, initial)
    for facet, root_id in ALLOY_PHASE_ROOTS.items():
        executor.set_root(root_id, alloy_snapshots[alloy_source_nodes[facet]])
    executor.execute_all(graph)
    frames = {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()}

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_hdf = target_json.with_suffix(".h5")
    _write_snapshot_hdf(target_hdf, frames)
    root_nodes = [node_id for node_id, node in graph.nodes.items() if node.is_root]
    roots = {node_id: dataframe_snapshot_fingerprint(frames[node_id]) for node_id in root_nodes}
    node_keys = materialization_keys(graph, registry, roots)
    payload = {
        "format": "onepiece-dataframe-workbench-v2",
        "nodes": [asdict(node) for node in graph.nodes.values()],
        "edges": [asdict(edge) for edge in graph.edges.values()],
        "views": [asdict(view) for view in graph.views.values()],
        "snapshot_nodes": root_nodes,
        "materialized_nodes": [node for node in graph.nodes if node not in root_nodes],
        "materialization_fingerprint": materialization_fingerprint(graph, registry),
        "root_fingerprints": roots,
        "materialization_keys": node_keys,
        "materialization_policy": "run_all_graphs_per_node_cache_v1",
        "data_file": target_hdf.name,
        "data_sha256": hashlib.sha256(target_hdf.read_bytes()).hexdigest(),
        "generator": "scripts/create_cuga_oxygen_workspace.py",
        "source_workspace": str(source_json.resolve()),
        "source_data_sha256": expected,
        "imported_alloy_workspace": str(alloy_workspace_json.resolve()),
        "imported_alloy_data_sha256": alloy_expected,
        "imported_alloy_nodes": alloy_source_nodes,
        "scientific_assumptions": {
            "first_filter": "finite fmax <= 0.05 eV/Å, followed by Path.str.contains('clean', case=False, regex=False, na=False) on the calculation branch",
            "elements": "Cu, Ga, and O present after the clean-path filter; all other materialized elements absent",
            "ga_reference": "Ga2O3-bulk-mp-886",
            "oxygen_reference": "gasphases-H2O - gasphases-H2",
            "temperature_K": 500.0,
            "quantity": "total adsorption free energy relative to the matched clean Cu slab",
            "normalization": "total 500 K adsorption free energy divided by the Ga count",
            "selection": "phase diagrams use all valid Cu-Ga-O rows until a terminal per-facet rank keeps exactly one lowest adsorption_free_energy_500K_eV_per_Ga row per O_to_Ga_ratio; the <0.7 eV/Ga cap applies only to the two x-y plot branches",
        },
        "row_counts": {node_id: len(frame) for node_id, frame in frames.items()},
    }
    target_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # The HDF snapshot is the authoritative regeneration product. Remove only
    # generated projections for this exact workspace so stale zero-row deltas
    # cannot override freshly rebuilt materialized nodes in Studio.
    for cache_directory, suffixes in (
        (target_json.with_suffix(".node-cache"), {".json"}),
        (target_json.with_suffix(".display-cache"), {".json", ".parquet"}),
    ):
        if cache_directory.is_dir():
            for cache_file in cache_directory.iterdir():
                if cache_file.is_file() and cache_file.suffix in suffixes:
                    cache_file.unlink()
    write_asset_manifest(
        target_json.with_suffix(".materializations.txt"),
        data_file=target_hdf.name,
        graph=graph,
        node_keys=node_keys,
        graph_files={},
        saved_nodes=set(graph.nodes),
    )
    return payload["row_counts"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?", default=Path("workspaces/alloys_v2.json"))
    parser.add_argument("target", type=Path, nargs="?", default=Path("workspaces/cuga_oxygen_adsorption_500K.onepiece-v2.json"))
    parser.add_argument("--alloy-workspace", type=Path, default=Path("workspaces/alloys_v2.json"))
    args = parser.parse_args()
    counts = build_workspace(args.source, args.target, args.alloy_workspace)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
