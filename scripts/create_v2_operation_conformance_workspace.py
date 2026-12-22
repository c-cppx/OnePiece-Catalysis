"""Build and verify a tiny workspace covering every registered Studio V2 operation.

The generated asset is deliberately executable: every operation has one edge,
every root and derived node is exported, and each V2 result is compared with a
direct call to the registered pandas/OnePiece implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import sympy as sp
from ase import Atoms

# The generator is a headless asset build.  Some phase plotting helpers use
# pyplot internally, so force a non-GUI backend before any renderer is loaded.
matplotlib.use("Agg")

from onepiece_studio.desktop_project import (
    LazySnapshotFrames,
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
)
from update_operation_ui_conformance_cases import build_ui_parameter_cases

from onepiece.adsorbate_workspace import (
    add_alloy_comparison_metadata,
    add_strict_free_energies,
    annotate_reaction_eligibility,
    apply_name_adsorbates,
    assign_clean_surface_ancestors,
    classify_adsorbate_rows,
)
from onepiece.workbench_v2 import (
    DataFrameEdge,
    DataFrameExecutor,
    DataFrameGraph,
    DataFrameNode,
    ViewSpec,
    WorkspaceSession,
    align_input_columns,
    as_onepiece_frame,
    materialization_fingerprint,
    materialization_keys,
    onepiece_operation_registry,
)

DEFAULT_SOURCE = Path("workspaces/alloys_v2.json")
DEFAULT_TARGET = Path("workspaces/ui_v2_operation_conformance.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(value: str) -> str:
    return value.replace(".", "_").replace("-", "_")


def _thermal(name: str, path: str, formula: str, energy: float, source_row: int) -> dict[str, Any]:
    return {
        "Name": name, "Path": path, "Formula": formula, "E": energy,
        "E_ZPE": 0.1, "Cv_trans": 0.01, "Cv_rot": 0.01, "Cv_vib": 0.02,
        "S_trans": 0.001, "S_rot": 0.001, "S_vib": 0.001,
        "entropy_data_available": True, "source_row": source_row,
    }


def _base_fixture(seed: pd.DataFrame) -> pd.DataFrame:
    base = seed.head(3).copy().reset_index(drop=True)
    if len(base) < 3:
        base = pd.concat([base] * 3, ignore_index=True).head(3)
    base["Name"] = ["row/x", "row/y", "row/y"]
    base["A"] = [1, 2, 2]
    base["B"] = [10.0, np.nan, 30.0]
    base["group"] = ["x", "y", "y"]
    base["variable"] = ["left", "left", "right"]
    base["list_values"] = [[1, 2], [3], [4, 5]]
    return base


def _missing_cases(seed: pd.DataFrame) -> dict[str, tuple[list[pd.DataFrame], dict[str, Any], str]]:
    base = _base_fixture(seed)
    atoms = Atoms("Cu2Zn", positions=[(0, 0, 0), (2.4, 0, 0), (1.2, 2, 0)])
    magnetic = Atoms("Ni2Ga", positions=[(0, 0, 0), (2.4, 0, 0), (1.2, 2, 0)])
    magnetic.set_initial_magnetic_moments([1.2, 0.8, 0.3])
    ads = pd.DataFrame({
        "workspace_row_id": ["ref", "one", "two"],
        "surface_ref_row_id": ["ref"] * 3,
        "ads": [np.nan, "CO", "CO"], "C": [0, 1, 2], "H": [0, 0, 0], "O": [0, 1, 2],
    })
    elemental = pd.DataFrame({
        "Name": ["Cu-ref", "Zn-ref"], "E": [-4.0, -1.0], "natoms": [4, 2],
        "Cu": [4, 0], "Zn": [0, 2], "Path": ["/bulk/Cu", "/bulk/Zn"], "source_row": [10, 11],
    })
    oxides = pd.DataFrame({
        "Name": ["ZnO-bulk", "Ga2O3-bulk-mp-886"], "E": [-8.0, -80.0],
        "Zn": [2, 0], "Ga": [0, 8], "O": [2, 12], "Path": ["/ZnO", "/Ga2O3"], "source_row": [1, 2],
    })
    reservoirs = pd.DataFrame({
        "element": ["Cu", "Ni", "Zn", "Ga"], "energy_eV_per_atom": [-1.0, -2.0, -0.5, -1.5],
        "energy_basis": ["electronic_E"] * 4,
    })
    oxide_reservoirs = pd.DataFrame({
        "modifier": ["Zn", "Ga"], "oxide_reference_name": ["ZnO-bulk", "Ga2O3-bulk-mp-886"],
        "oxide_energy_eV_per_formula": [-4.0, -20.0], "modifier_atoms_per_formula": [1.0, 2.0],
        "oxygen_atoms_per_formula": [1.0, 3.0], "energy_basis": ["electronic_E"] * 2,
    })
    surfaces = pd.DataFrame({
        "Name": ["CuZn-alloy", "NiGa-alloy", "Cu-clean"],
        "surface_reference_name": ["Cu-clean", "Ni-clean", "Cu-clean"], "E": [-9.0, -18.0, -10.0],
        "Cu": [3, 0, 4], "Ni": [0, 6, 0], "Zn": [1, 0, 0], "Ga": [0, 2, 0],
    })
    phase = pd.DataFrame({
        "Name": ["clean host", "Zn alloy"], "Free_G": [sp.Integer(0), sp.Float(-0.1)],
        "pressure_coefficient": [0.0, -1.0],
    })
    ads_rows = pd.DataFrame([
        _thermal("Cu-slabs-111-clean-2x2x4", "/calc/Cu/slabs/111/clean/2x2x4", "Cu16", -20, 0),
        _thermal("Cu-slabs-111-clean-2x2x4-HCOO-1", "/calc/Cu/slabs/111/clean/2x2x4/HCOO/1", "CHCu16O2", -39, 1),
        _thermal("Cu-slabs-111-clean-2x2x4-CO-1", "/calc/Cu/slabs/111/clean/2x2x4/CO/1", "CCu16O", -30, 2),
    ])
    classified = apply_name_adsorbates(classify_adsorbate_rows(ads_rows))
    ancestors = assign_clean_surface_ancestors(classified)
    strict = add_strict_free_energies(ancestors)
    eligible = annotate_reaction_eligibility(strict)
    reaction_input = eligible.loc[eligible["record_kind"].eq("adsorbed_surface")].copy()
    reaction_input["adsE"] = [-1.0, -0.5]
    gases = pd.DataFrame({
        "gas_species": ["CO2", "H2", "H2O", "CH3OH", "CO", "CH4"],
        "gas_reference_status": ["ok"] * 6,
        "gas_reference_E_eV": [-18.0, -7.0, -12.0, -27.0, -12.0, -23.0],
        "gas_reference_G_eV": [-18.0, -7.0, -12.0, -27.0, -12.0, -23.0],
    })
    representative = pd.DataFrame({
        "surface_ref_row_id": ["ref", "ref", "ref"], "surface_ref_name": ["surface"] * 3,
        "reaction_state": ["HCOO*", "HCOO*", "CO* + H2O(g)"], "state_order": [2, 2, 4],
        "rxnE": [0.2, 0.1, 0.3], "fmax": [0.1, 0.2, 0.1], "Name": ["b", "a", "c"],
    })
    comparison = add_alloy_comparison_metadata(pd.DataFrame({
        "Name": ["a-HCOO-1", "b-HCOO-1"],
        "surface_ref_name": ["Cu-slabs-111-Ga-surface-3x3x4-3-a", "Ni-slabs-111-Zn-surface-3x3x4-3-a"],
        "reaction_state": ["HCOO*", "HCOO*"], "state_order": [2, 2], "rxnE": [0.1, 0.2],
    }))
    pathway_rows = pd.DataFrame({
        "Name": ["surface-HCOO-a", "surface-H2COO-a", "other-HCOO-a"],
        "surface_ref_name": ["surface", "surface", "other"],
        "reaction_state": ["HCOO*", "H2COO*", "HCOO*"],
        "adsorption_energy_per_adsorbate_eV": [-0.2, 0.1, -0.3],
        "fmax": [0.1, 0.2, 0.1],
    })
    referenced_rows = pd.DataFrame({
        "Name": ["surface-HCOO-a"], "surface_ref_name": ["surface"],
        "surface_ref_row_id": ["surface-id"], "reaction_state": ["HCOO*"],
        "state_order": [1], "E": [-39.0], "surface_ref_E_eV": [-20.0],
        "nAds": [1.0], "fmax": [0.1],
    })
    minimum_rows = pathway_rows.assign(
        surface_ref_row_id=["surface-id", "surface-id", "other-id"],
        nAds=[1.0, 1.0, 1.0], state_order=[1, 2, 1],
    )
    atom_frame = pd.DataFrame({
        "Name": ["calc-a", "calc-a", "calc-b", "calc-b"],
        "atom_index": [0, 1, 0, 1],
        "element": ["Cu", "Ni", "Cu", "Ni"],
        "atomic_charge_e": [0.1, 0.2, -0.1, -0.2],
        "atomic_magnetic_moment_muB": [0.0, 0.4, 0.0, 0.7],
    }).set_index(["Name", "atom_index"], drop=False)
    return {
        "columns.rename": ([base], {"mapping": {"A": "energy"}}, "pandas"),
        "columns.astype": ([base], {"dtypes": {"A": "float64"}}, "pandas"),
        "missing.fill": ([base], {"values": {"B": 0.0}}, "pandas"),
        "index.set": ([base], {"columns": ["Name"], "drop": False}, "pandas"),
        "index.reset": ([base.set_index("Name")], {"drop": False}, "pandas"),
        "frames.merge": ([base, pd.DataFrame({"group": ["x", "y"], "reference": [-1.0, -2.0]})], {"on": ["group"], "validate": "many_to_one"}, "pandas"),
        "rows.append_selected_row": ([pd.DataFrame({"Adsorbate": ["HCOO"], "Reaction energy": [-0.2], "state_order": [1]}), pd.DataFrame({"gas_state": ["CO2_H2", "H3COH_H2O"], "Reaction energy": [0.0, -0.6]})], {"selector_column": "gas_state", "selector_value": "CO2_H2", "column_mapping": {"Reaction energy": "Reaction energy"}, "literal_values": {"Adsorbate": "CO2(g)+H2(g)", "state_order": 0}, "position": "start"}, "pandas"),
        "rows.matched_difference": ([pd.DataFrame({"state": ["start", "end"], "energy": [0.2, -0.1]}), pd.DataFrame({"state": ["start", "end"], "energy": [0.0, -0.3]})], {"on": ["state"], "left_value": "energy", "right_value": "energy", "output": "difference"}, "pandas"),
        "plot.prepare_waterfall_levels": ([pd.DataFrame({"state": ["start", "middle", "end"], "level": [0.0, -0.2, 0.0]})], {"x_column": "state", "level_column": "level"}, "pandas"),
        "group.aggregate": ([base], {"by": "group", "aggregations": {"A": "sum"}}, "pandas"),
        "columns.explode": ([base], {"columns": "list_values", "ignore_index": True}, "pandas"),
        "reshape.pivot": ([base], {"index": "group", "columns": "variable", "values": "A", "aggfunc": "mean"}, "pandas"),
        "reshape.melt": ([base], {"id_vars": ["Name"], "value_vars": ["A", "B"]}, "pandas"),
        "frame.validate": ([base], {"required_columns": ["Name", "A"]}, "pandas"),
        "strings.extract": ([base], {"source": "Name", "target": "suffix", "separator": "/", "part": 1}, "pandas"),
        "values.map": ([base], {"source": "group", "target": "group_label", "mapping": {"x": "X", "y": "Y"}}, "pandas"),
        "charges.element_average_bader": ([pd.DataFrame({"struc": [atoms, atoms], "integrated_electron_populations": [[10.8, 11.2, 11.5], [10.0, 10.0, 10.0]], "charge_source_used": ["acf", "chgcar"]})], {}, "onepiece"),
        "charges.element_average_bader_by_coordinates": ([pd.DataFrame({"struc": [atoms], "acf_coordinates_A": [[position.tolist() for position in atoms.positions]], "integrated_electron_populations": [[10.8, 11.2, 11.5]], "charge_source_used": ["acf"]})], {}, "onepiece"),
        "charges.adsorption_site_average_bader": ([pd.DataFrame({"adsorption_site_metal_indices": [[0, 2], [0], []], "atomic_charges": [[0.2, -0.4, 0.6], [0.9], [0.1]], "charge_source_used": ["acf", "chgcar", "acf"]})], {}, "onepiece"),
        "structures.adsorbate_site": ([pd.DataFrame({"struc": [Atoms("CuC", positions=[(0, 0, 0), (0, 0, 2.0)]), None]})], {"cutoff_A": 2.2, "metal_elements": ["Cu", "Ni", "Ga", "Zn"]}, "onepiece"),
        "structures.atom_table": ([pd.DataFrame({"Name": ["calc-a", "calc-b"], "struc": [Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)]), Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)])], "atomic_charges": [[0.1, 0.2], [-0.1, -0.2]], "atomic_magnetic_moments": [[0.0, 0.4], [0.0, 0.7]]})], {"structure_column": "struc"}, "onepiece"),
        "atoms.select_value": ([atom_frame], {"atom_index": 1, "column": "atomic_charge_e", "output_column": "selected_atom_charge_e"}, "onepiece"),
        "magnetism.element_average": ([pd.DataFrame({"struc": [magnetic, None]})], {}, "onepiece"),
        "phase.h2_h2o_temperature_regions": ([phase], {"expression_column": "Free_G", "pressure_coefficient_column": "pressure_coefficient", "ratio_points": 3, "temperature_points": 2}, "onepiece"),
        "adsorption.natoms": ([ads], {}, "onepiece"),
        "references.elemental_reservoirs": ([elemental], {"reference_names": {"Cu": "Cu-ref", "Zn": "Zn-ref"}}, "onepiece"),
        "references.elemental_energies": ([pd.DataFrame({"Name": ["Cu-bulk-fcc", "gasphases-H2", "gasphases-H2O"], "Path": ["/Cu/bulk", "/gas/H2", "/gas/H2O"], "E": [-4.0, -6.0, -14.0], "natoms": [1, 2, 3], "Cu": [1, 0, 0], "H": [0, 2, 2], "O": [0, 0, 1]})], {"metals": ["Cu"]}, "onepiece"),
        "references.oxide_reservoirs": ([oxides], {"reference_definitions": {"Zn": {"name": "ZnO-bulk", "modifier_atoms": 1, "oxygen_atoms": 1}, "Ga": {"name": "Ga2O3-bulk-mp-886", "modifier_atoms": 2, "oxygen_atoms": 3}}}, "onepiece"),
        "energy.surface_alloying_symbolic": ([surfaces, reservoirs, oxide_reservoirs], {}, "onepiece"),
        "phase_workspace.rebase_expressions": ([pd.DataFrame({"Name": ["ref", "phase-a", "phase-b"], "phase_expression": [sp.Integer(1), sp.Integer(2), sp.Integer(4)]})], {"reference_name": "ref"}, "onepiece"),
        "adsorbate_workspace.classify": ([ads_rows], {}, "onepiece"),
        "adsorbate_workspace.name_adsorbates": ([classified], {}, "onepiece"),
        "adsorbate_workspace.assign_clean_ancestors": ([classified], {}, "onepiece"),
        "adsorbate_workspace.strict_free_energies": ([ancestors], {"temperature_K": 500.0}, "onepiece"),
        "adsorbate_workspace.reaction_eligibility": ([strict], {}, "onepiece"),
        "adsorbate_workspace.eligible_rows": ([eligible], {}, "onepiece"),
        "adsorbate_workspace.excluded_rows": ([eligible], {}, "onepiece"),
        "adsorbate_workspace.gas_references": ([pd.DataFrame([_thermal("gasphases-CO2", "/gas/CO2", "CO2", -18, 1), _thermal("gasphases-H2", "/gas/H2", "H2", -7, 2), _thermal("gasphases-H2O", "/gas/H2O", "H2O", -12, 3)]).assign(strict_G_eV=[-18., -7., -12.], strict_thermochemistry_status="ok", workspace_row_id=["g1", "g2", "g3"], temperature_K=500.0)], {}, "onepiece"),
        "adsorbate_workspace.gas_pathway_reaction_energies": ([gases], {}, "onepiece"),
        "adsorbate_workspace.surface_reaction_energy_path": ([pathway_rows], {"surface_ref_name": "surface"}, "onepiece"),
        "adsorbate_workspace.reaction_states": ([reaction_input, gases.head(4)], {}, "onepiece"),
        "adsorbate_workspace.comparison_metadata": ([comparison[["Name", "surface_ref_name", "reaction_state", "state_order", "rxnE"]]], {}, "onepiece"),
        "adsorbate_workspace.representative_states": ([representative], {}, "onepiece"),
        "adsorbate_workspace.referenced_adsorption_energy": ([referenced_rows, gases], {}, "onepiece"),
        "adsorbate_workspace.minimum_adsorption_per_adsorbate": ([minimum_rows], {}, "onepiece"),
        "adsorbate_workspace.pathway_gas_endpoints": ([minimum_rows, gases], {}, "onepiece"),
        "adsorbate_workspace.ordered_sequence": ([representative.assign(surface_ref_name="surface")], {"surfaces": ["surface"], "sequence": [{"label": "HCOO", "source_state": "HCOO*"}, {"label": "CO", "source_state": "CO* + H2O(g)"}]}, "onepiece"),
        "adsorbate_workspace.product_relative_to_methanol": ([gases], {}, "onepiece"),
        "adsorbate_workspace.prepare_alloy_comparison": ([comparison], {"surfaces": comparison["surface_ref_name"].tolist()}, "onepiece"),
        "adsorbate_workspace.prepare_adsorbate_bars": ([comparison], {"reaction_state": "HCOO*"}, "onepiece"),
    }


def _plot_cases() -> tuple[dict[str, pd.DataFrame], dict[str, ViewSpec]]:
    """Return deterministic, visually obvious fixtures and two views per renderer."""
    simple = pd.DataFrame(
        {"Name": ["zero", "positive", "negative"], "x": [-0.1, 0.0, 0.1],
         "y": [-0.1, 0.0, 0.1], "alloy_percent": [-0.1, 0.0, 0.1],
         "G_alloy_500K_per_modi_eV": [-0.1, 0.0, 0.1], "category": ["A", "B", "A"]}
    )
    rows = []
    for surface, offset in (("Blue surface", -0.05), ("Orange surface", 0.05)):
        for order, (state, value) in enumerate((("Start", 0.0), ("Middle", 0.1), ("End", -0.1))):
            rows.append({
                "Name": f"{surface}-{state}", "workspace_row_id": f"{surface}-{order}",
                "surface_ref_name": surface, "adsorbate_ref_name": surface, "surface_label": surface,
                "calculation_label": f"{surface} · {state}", "comparison_panel": "All simple values",
                "state_order": order, "reaction_state": state, "rxnE": value + offset,
                "G_reaction_500K_eV": value + offset,
            })
    reaction = pd.DataFrame(rows)
    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    temperature = sp.Symbol("T", real=True)
    phase = pd.DataFrame(
        {"Name": ["clean reference", "0.0 % Ga", "25.0 % Ga"],
         "alloy_percent": ["clean reference", "0.0 % Ga", "25.0 % Ga"],
         "Sympy_muO_phase_per_Area_eV": [
             sp.Integer(0),
             sp.Float(0.02) + sp.Float(1e-5) * temperature * sp.log(ratio),
             sp.Float(-0.02) - sp.Float(1e-5) * temperature * sp.log(ratio),
         ]}
    )
    paired_alloy = pd.DataFrame({"waterfall_x": ["Start", "Middle", "End"], "waterfall_y": [0.0, -0.2, 0.2], "waterfall_measure": ["relative"] * 3})
    paired_metal = pd.DataFrame({"waterfall_x": ["Start", "Middle", "End"], "waterfall_y": [0.0, 0.1, -0.1], "waterfall_measure": ["relative"] * 3})
    frames = {"plot_simple": simple, "plot_reaction": reaction, "plot_phase": phase, "plot_path_alloy": paired_alloy, "plot_path_metal": paired_metal}
    fonts = {"title": 12, "plot_labels": 10, "legend": 10, "ticks": 10, "axis_labels": 10}
    loud_fonts = {"title": 20, "plot_labels": 14, "legend": 13, "ticks": 12, "axis_labels": 16}
    definitions: dict[str, tuple[str, str, dict[str, Any], dict[str, Any]]] = {
        "pie": ("plot_simple", "Pie", {}, {"column": "category", "top_n": 2, "include_missing": False, "title": "Custom pie · categories", "font_sizes": loud_fonts}),
        "xy": ("plot_simple", "X/Y", {}, {"series": [{"node_id": "plot_simple", "x": "y", "y": "x", "label": "reversed", "color": "#A020F0"}], "regression_by_series": True, "x_axis_label": "custom y", "y_axis_label": "custom x", "title": "Custom X/Y", "figure_width": 6.2, "figure_height": 4.2, "font_sizes": loud_fonts}),
        "reaction_diagram": ("plot_simple", "Reaction diagram", {"series": [{"node_id": "plot_simple", "x": "x", "y": "y"}]}, {"series": [{"node_id": "plot_simple", "x": "y", "y": "x", "label": "custom levels", "color": "#A020F0"}], "level_half_width": 0.4, "x_axis_label": "custom coordinate", "y_axis_label": "custom energy", "title": "Custom reaction diagram", "figure_width": 6.2, "figure_height": 4.2, "font_sizes": loud_fonts}),
        "reaction_profile": ("plot_reaction", "Rainbow reaction profile", {}, {"title": "Custom rainbow reaction profile", "font_sizes": loud_fonts}),
        "adsorbate_comparison": ("plot_reaction", "Adsorbate bars", {}, {"title": "Custom adsorbate bars", "font_sizes": loud_fonts}),
        "adsorption_bump": ("plot_reaction", "Rainbow rank graph", {}, {"energy_column": "rxnE", "state_order_column": "state_order", "state_label_column": "reaction_state", "series_column": "surface_label", "label_column": "calculation_label", "rank_method": "dense", "lower_energy_is_better": False, "show_endpoint_labels": False, "x_axis_label": "custom states", "y_axis_label": "custom rank", "legend_title": "custom surfaces", "figure_width": 900, "figure_height": 520, "title": "Custom rainbow rank graph", "font_sizes": loud_fonts}),
        "adsorption_waterfall": ("plot_reaction", "Waterfall", {}, {"energy_column": "rxnE", "state_order_column": "state_order", "state_label_column": "reaction_state", "series_column": "surface_label", "label_column": "calculation_label", "subplot_columns": 2, "shared_y_axis": False, "show_energy_labels": False, "y_axis_label": "custom Δ energy / eV", "figure_width": 950, "figure_height": 520, "title": "Custom waterfall", "font_sizes": loud_fonts}),
        "phase_temperature": ("plot_phase", "Temperature phase", {}, {"expression": "Sympy_muO_phase_per_Area_eV", "legend_label": "Name", "clean_reference": "clean reference", "temperature_min": 450, "temperature_max": 650, "ratio_log_min": -3, "ratio_log_max": 2, "displayed_ratio": "h2o_over_h2", "legend_ncol": 1, "title": "Custom temperature phase", "font_sizes": loud_fonts}),
        "phase_fixed_temperature": ("plot_phase", "Fixed-temperature phase", {"panels": [{"node_id": "plot_phase", "title": "Simple panel"}]}, {"panels": [{"node_id": "plot_phase", "expression": "Sympy_muO_phase_per_Area_eV", "label": "Name", "title": "Custom panel"}], "temperature": 550, "ratio_log_min": -4, "ratio_log_max": 1, "conversion_one": 2, "conversion_two": 20, "color_column": "alloy_percent", "colors": ["#30123B", "#1FA187", "#FDE725"], "figure_width": 8.0, "figure_height": 5.2, "invert_x_axis": False, "x_axis_label": "custom pressure ratio", "colorbar_label": "custom % Ga", "phase_label_rotation": 35, "title": "Custom fixed-temperature phase", "font_sizes": loud_fonts}),
    }
    views: dict[str, ViewSpec] = {}
    for view_type, (node_id, title, default, custom) in definitions.items():
        default_config = {"node_id": node_id, "title": f"Default {title}", "font_sizes": fonts, **default}
        for variant, config in (("default", default_config), ("custom", {"node_id": node_id, **custom})):
            view_id = f"plot__{view_type}__{variant}"
            views[view_id] = ViewSpec(view_id, (node_id,), view_type, {"config": config}, str(config.get("title", title)))
    for variant, config in (
        ("default", {"layout_kwargs": {"title": "Default generic waterfall"}}),
        ("custom", {"traces": [{"node_id": "plot_path_alloy", "x_column": "waterfall_x", "y_column": "waterfall_y", "measure_column": "waterfall_measure", "trace_kwargs": {"name": "Alloy"}}, {"node_id": "plot_path_metal", "x_column": "waterfall_x", "y_column": "waterfall_y", "measure_column": "waterfall_measure", "trace_kwargs": {"name": "Pure metal"}}], "layout_kwargs": {"title": "Custom generic waterfall", "width": 760, "height": 460}}),
    ):
        view_id = f"plot__waterfall__{variant}"
        full_config = {"node_id": "plot_path_alloy", "font_sizes": fonts if variant == "default" else loud_fonts, **config}
        views[view_id] = ViewSpec(view_id, ("plot_path_alloy", "plot_path_metal"), "waterfall", {"config": full_config}, str(full_config.get("layout_kwargs", {}).get("title", "Waterfall")))
    return frames, views


def _render_plots(graph: DataFrameGraph, frames: dict[str, pd.DataFrame], output: Path) -> list[dict[str, Any]]:
    """Render every saved view to inspectable PNG/PDF (and HTML for Plotly)."""
    output.mkdir(parents=True, exist_ok=True)
    session = WorkspaceSession(onepiece_operation_registry())
    for node_id in {node for view in graph.views.values() for node in view.source_nodes}:
        session.restore(node_id, frames[node_id])
    rendered: list[tuple[ViewSpec, Any]] = []
    for view in graph.views.values():
        rendered.append((view, session.renderer.render(graph, view.id)))
    manifest: list[dict[str, Any]] = []
    for view, figure in rendered:
        png = output / f"{view.id}.png"; pdf = output / f"{view.id}.pdf"
        is_plotly = figure.__class__.__module__.startswith("plotly.")
        if is_plotly:
            html = output / f"{view.id}.html"; figure.write_html(html, include_plotlyjs="cdn")
            _save_plotly_preview(figure, png, pdf, view.title)
        else:
            figure.savefig(png, dpi=100, bbox_inches="tight"); figure.savefig(pdf, format="pdf", bbox_inches="tight")
        manifest.append({"view_id": view.id, "view_type": view.view_type, "variant": view.id.rsplit("__", 1)[-1], "source_nodes": list(view.source_nodes), "png": png.name, "pdf": pdf.name, "html": f"{view.id}.html" if is_plotly else None})
    session.close()
    return manifest


def _save_plotly_preview(figure: Any, png: Path, pdf: Path, title: str) -> None:
    """Make a dependency-free static preview; HTML remains the exact Plotly render."""
    from matplotlib.figure import Figure

    preview = Figure(figsize=(9.5, 5.4), dpi=100)
    axis = preview.add_subplot(111)
    for position, trace in enumerate(figure.data):
        name = str(trace.name or f"series {position + 1}")
        if trace.type == "pie":
            values = () if trace.values is None else trace.values
            labels = () if trace.labels is None else trace.labels
            axis.pie(np.asarray(values, dtype=float), labels=[str(value) for value in labels])
            continue
        if trace.type == "heatmap":
            axis.imshow(np.asarray(trace.z, dtype=float), aspect="auto", origin="lower")
            continue
        raw_x = getattr(trace, "x", None)
        raw_y = getattr(trace, "y", None)
        x = [str(value) for value in (() if raw_x is None else raw_x)]
        y = np.asarray(() if raw_y is None else raw_y, dtype=float)
        if trace.type == "waterfall":
            measures = list(trace.measure or ())
            absolute = 0.0; displayed = []
            for measure, value in zip(measures, y, strict=False):
                if measure == "absolute": absolute = float(value)
                elif measure == "relative": absolute += float(value)
                displayed.append(absolute)
            axis.plot(x[:len(displayed)], displayed, marker="s", linewidth=2, label=name)
            for left, right in zip(range(len(displayed) - 1), range(1, len(displayed)), strict=False):
                axis.bar(right, displayed[right] - displayed[left], bottom=displayed[left], alpha=0.28)
        else:
            axis.plot(x, y, marker="o", linewidth=2, label=name)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.grid(True, alpha=0.25)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=30)
    if figure.data:
        axis.legend(loc="best")
    preview.tight_layout()
    preview.savefig(png, dpi=100, bbox_inches="tight")
    preview.savefig(pdf, format="pdf", bbox_inches="tight")


def _csv_scalar(value: Any) -> Any:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, Atoms):
        return json.dumps({"symbols": value.get_chemical_symbols(), "positions": np.round(value.positions, 10).tolist(), "cell": np.round(value.cell.array, 10).tolist(), "pbc": value.pbc.tolist()}, sort_keys=True, separators=(",", ":"))
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return json.dumps(value.tolist() if isinstance(value, np.ndarray) else value, sort_keys=True, default=str, separators=(",", ":"))
    if isinstance(value, sp.Basic):
        return str(value)
    return value


def _export_csv(frame: pd.DataFrame, path: Path, *, include_internal: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exported = pd.DataFrame(frame).copy()
    if not include_internal:
        exported = exported.loc[:, [
            column for column in exported.columns
            if not str(column).startswith("__onepiece_")
        ]]
        if "Name" in exported and exported["Name"].astype(str).str.startswith("generated-").all():
            exported = exported.drop(columns=["Name"]).reset_index(drop=True)
    exported.columns = [str(column) for column in exported.columns]
    for column in exported.columns:
        if exported[column].dtype == object:
            exported[column] = exported[column].map(_csv_scalar)
    exported.to_csv(path, index=True, lineterminator="\n")


def build_workspace(source: Path, target: Path) -> dict[str, Any]:
    source = source.resolve(); target = target.resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    source_hdf = source.parent / payload["data_file"]
    if payload.get("data_sha256") and payload["data_sha256"] != _sha256(source_hdf):
        raise ValueError("alloys_v2 HDF checksum mismatch")
    source_edges = {edge["operation_id"]: edge for edge in payload["edges"]}
    needed_nodes = sorted({node for edge in source_edges.values() for node in edge["source_nodes"]})
    snapshots = LazySnapshotFrames(source_hdf, tuple(needed_nodes))
    seed = pd.DataFrame(snapshots[needed_nodes[0]]).head(3)
    explicit = _missing_cases(seed)
    registry = onepiece_operation_registry()
    cases: dict[str, tuple[list[pd.DataFrame], dict[str, Any], str, str]] = {}
    for spec in registry.specs():
        if spec.id in explicit:
            frames, parameters, backend = explicit[spec.id]
            cases[spec.id] = (frames, parameters, backend, "minimal derived fixture")
        elif spec.id in source_edges:
            edge = source_edges[spec.id]
            frames = [pd.DataFrame(snapshots[node]).head(3).copy() for node in edge["source_nodes"]]
            cases[spec.id] = (frames, dict(edge.get("parameters", {})), "pandas" if spec.id in {item.id for item in onepiece_operation_registry().specs() if item.id.split('.')[0] in {'columns','rows','missing','index','frames','group','reshape','frame'}} else "onepiece", "alloys_v2 edge and rows")
        else:
            raise ValueError(f"No conformance case for registered operation {spec.id}")

    nodes: dict[str, DataFrameNode] = {}; edges: dict[str, DataFrameEdge] = {}; roots: dict[str, pd.DataFrame] = {}
    case_rows: list[dict[str, Any]] = []
    for position, (operation_id, (inputs, parameters, backend, origin)) in enumerate(cases.items()):
        slug = _slug(operation_id); source_ids = []
        for input_position, frame in enumerate(inputs):
            node_id = f"{slug}__input_{input_position + 1}"; source_ids.append(node_id)
            nodes[node_id] = DataFrameNode(node_id, f"{operation_id} input {input_position + 1}", True, x=float((position % 4) * 560), y=float((position // 4) * 240))
            roots[node_id] = frame
        target_id = f"{slug}__result"
        nodes[target_id] = DataFrameNode(target_id, f"{operation_id} result", False, x=float((position % 4) * 560 + 280), y=float((position // 4) * 240))
        edge_id = f"test__{slug}"
        edges[edge_id] = DataFrameEdge(edge_id, tuple(source_ids), target_id, operation_id, parameters, operation_id)
        case_rows.append({"operation_id": operation_id, "edge_id": edge_id, "target_node": target_id, "reference_backend": backend, "fixture_origin": origin, "input_rows": [len(frame) for frame in inputs]})
    plot_frames, views = _plot_cases()
    for plot_position, (node_id, frame) in enumerate(plot_frames.items()):
        nodes[node_id] = DataFrameNode(
            node_id, f"Plot fixture · {node_id.removeprefix('plot_')}", True,
            "Deterministic near-zero values for fast visual conformance checks",
            x=float(plot_position * 560), y=-320.0,
        )
        roots[node_id] = frame
    graph = DataFrameGraph(nodes=nodes, edges=edges, views=views); graph.validate(registry)
    executor = DataFrameExecutor(registry)
    for node_id, frame in roots.items(): executor.set_root(node_id, frame)
    executor.execute_all(graph)

    export_root = target.parent / "Tables" / target.stem
    comparison = []
    for node_id, frame in executor.frames.items():
        _export_csv(frame, export_root / "v2" / f"{node_id}.csv")
    for row in case_rows:
        edge = edges[row["edge_id"]]; spec = registry.get(row["operation_id"])
        direct_inputs = align_input_columns(tuple(as_onepiece_frame(roots[node], copy=True) for node in edge.source_nodes))
        # Compare at the V2 DataFrame boundary.  The executor deliberately
        # normalizes operation results (notably all-missing columns and index
        # metadata) after the pandas/OnePiece function returns.
        direct = as_onepiece_frame(spec.function(direct_inputs, edge.parameters))
        direct_path = export_root / "direct" / f"{edge.target_node}.csv"; _export_csv(direct, direct_path, include_internal=False)
        v2_path = export_root / "v2" / f"{edge.target_node}.csv"
        comparison_v2_path = export_root / "comparison_v2" / f"{edge.target_node}.csv"
        _export_csv(executor.frames[edge.target_node], comparison_v2_path, include_internal=False)
        equal = _sha256(direct_path) == _sha256(comparison_v2_path)
        comparison.append({**row, "v2_csv": str(v2_path.relative_to(target.parent)), "comparison_v2_csv": str(comparison_v2_path.relative_to(target.parent)), "direct_csv": str(direct_path.relative_to(target.parent)), "v2_sha256": _sha256(comparison_v2_path), "direct_sha256": _sha256(direct_path), "csv_identical": equal, "output_rows": len(direct)})
    if not all(row["csv_identical"] for row in comparison):
        failed = [row["operation_id"] for row in comparison if not row["csv_identical"]]
        raise AssertionError(f"Direct/V2 CSV mismatch: {failed}")
    comparison_frame = pd.DataFrame(comparison)
    comparison_frame.to_csv(export_root / "comparison.csv", index=False)

    plot_output = target.parent / "images" / target.stem
    plot_manifest = _render_plots(
        graph, {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()}, plot_output
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    data = target.with_suffix(".h5"); _write_snapshot_hdf(data, {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()})
    root_fingerprints = {node_id: dataframe_snapshot_fingerprint(frame) for node_id, frame in roots.items()}
    result = {
        "format": "onepiece-dataframe-workbench-v2", "nodes": [asdict(node) for node in nodes.values()], "edges": [asdict(edge) for edge in edges.values()], "views": [asdict(view) for view in views.values()],
        "snapshot_nodes": list(roots), "materialized_nodes": [node for node in nodes if node not in roots],
        "materialization_fingerprint": materialization_fingerprint(graph, registry), "root_fingerprints": root_fingerprints,
        "materialization_keys": materialization_keys(graph, registry, root_fingerprints), "materialization_policy": "operation_conformance_v1",
        "data_file": data.name, "data_sha256": _sha256(data), "generator": "scripts/create_v2_operation_conformance_workspace.py",
        "source_workspace": str(source), "source_workspace_sha256": _sha256(source), "source_hdf": str(source_hdf), "source_hdf_sha256": _sha256(source_hdf),
        "asset_metadata": {"purpose": "exercise every registered Studio V2 DataFrame operation and every supported plot renderer; compare every result CSV with a direct pandas/OnePiece invocation", "case_manifest": str((export_root / "manifest.json").relative_to(target.parent)), "comparison_report": str((export_root / "comparison.csv").relative_to(target.parent)), "plot_directory": str(plot_output.relative_to(target.parent)), "plot_manifest": plot_manifest, "plot_policy": "each supported renderer is run once with defaults and once with deliberately non-default controls", "row_limit": 3, "row_limit_exceptions": {"adsorbate_workspace.product_relative_to_methanol": "six gas species are required by the public contract", "adsorbate_workspace.reaction_states": "four unique gas references are required by the public contract", "plot_reaction": "six rows are the minimum useful 2-surface by 3-state waterfall/rainbow fixture"}},
        "asset_summary": {"registered_operations": len(registry.specs()), "operation_edges": len(edges), "dataframe_nodes": len(nodes), "exported_v2_nodes": len(executor.frames), "direct_result_exports": len(comparison), "identical_csv_results": int(comparison_frame["csv_identical"].sum()), "supported_plot_types": len({view.view_type for view in views.values()}), "saved_views": len(views), "rendered_pngs": len(plot_manifest), "rendered_pdfs": len(plot_manifest)},
    }
    result["ui_parameter_cases"] = build_ui_parameter_cases(result)
    result["asset_summary"].update(
        {
            "ui_parameter_case_operations": len(registry.specs()),
            "ui_parameter_cases": 2 * len(registry.specs()),
            "ui_parameter_fields_changed": sum(
                len(case["editable_parameters"])
                for case in result["ui_parameter_cases"]
                if case["variant"] == "all_editable_parameters_changed"
            ),
        }
    )
    result["asset_metadata"]["ui_parameter_case_policy"] = (
        "Every registered operation has an initial/default form case and a second case in which "
        "every user-editable field is changed and every optional field is filled. Internal "
        "compatibility parameters are excluded."
    )
    result["asset_metadata"]["ui_parameter_case_generator"] = (
        "scripts/update_operation_ui_conformance_cases.py"
    )
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest = {"workspace": str(target), "workspace_sha256": _sha256(target), "data_file": str(data), "data_sha256": _sha256(data), "source_workspace": str(source), "source_workspace_sha256": _sha256(source), "cases": comparison, "plots": plot_manifest, "all_registered_operations_covered": set(cases) == {spec.id for spec in registry.specs()}, "all_csv_identical": all(row["csv_identical"] for row in comparison), "all_plots_rendered": len(plot_manifest) == len(views)}
    (export_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return result["asset_summary"]


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE); parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args(); print(json.dumps(build_workspace(args.source, args.target), indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
