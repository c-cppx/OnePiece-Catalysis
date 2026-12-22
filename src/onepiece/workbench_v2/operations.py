"""Registered pandas DataFrame operations for the V2 workflow engine."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .frame import _ALIGNED_MISSING_COLUMNS_ATTR, OnePieceDataFrame

JsonObject = Mapping[str, Any]
DataFrameOperation = Callable[[tuple[OnePieceDataFrame, ...], JsonObject], pd.DataFrame]


@dataclass(frozen=True, slots=True)
class OperationGuidance:
    """UI-independent defaults and input requirements for an operation."""

    required_columns: tuple[tuple[str, ...], ...] = ()
    prerequisite_operations: tuple[str, ...] = ()
    default_parameters: Mapping[str, Any] = field(default_factory=dict)


_OPERATION_GUIDANCE: dict[str, OperationGuidance] = {
    "columns.calculate": OperationGuidance(
        (("E",),), default_parameters={"expressions": {"result": "E"}}
    ),
    "columns.select": OperationGuidance(default_parameters={"keep": None, "drop": []}),
    "columns.rename": OperationGuidance(default_parameters={"mapping": {}, "errors": "ignore"}),
    "columns.astype": OperationGuidance(default_parameters={"dtypes": {}, "errors": "raise"}),
    "columns.rank": OperationGuidance(
        (("E",),),
        default_parameters={
            "column": "E",
            "output_column": "rank",
            "by": [],
            "method": "min",
            "ascending": True,
            "na_option": "keep",
            "pct": False,
            "dropna": False,
        },
    ),
    "rows.filter": OperationGuidance(
        (("Name",),),
        default_parameters={"expression": "Name.notna()", "engine": "python", "parser": "pandas"},
    ),
    "rows.sort": OperationGuidance(
        (("Name",),),
        default_parameters={
            "by": ["Name"], "ascending": True, "axis": 0, "kind": "quicksort",
            "na_position": "last", "ignore_index": False,
        },
    ),
    "rows.drop_duplicates": OperationGuidance(
        default_parameters={"subset": None, "keep": "first", "ignore_index": False}
    ),
    "rows.grouped_forward_difference": OperationGuidance(
        default_parameters={
            "group_by": [],
            "order_column": "state_order",
            "value_column": "Reaction energy",
            "output_column": "next_step_difference_eV",
        }
    ),
    "missing.fill": OperationGuidance(
        default_parameters={"values": {}, "axis": None, "limit": None}
    ),
    "index.set": OperationGuidance(
        (("Name",),),
        default_parameters={
            "columns": ["Name"], "drop": False, "append": False, "verify_integrity": False
        },
    ),
    "index.reset": OperationGuidance(
        default_parameters={"level": None, "drop": False, "col_level": 0, "col_fill": ""}
    ),
    "frames.merge": OperationGuidance(
        (("Name",), ("Name",)),
        default_parameters={
            "how": "inner", "on": ["Name"], "left_on": None, "right_on": None,
            "left_index": False, "right_index": False, "sort": False,
            "suffixes": ["_left", "_right"], "copy": None, "indicator": False,
            "validate": None,
        },
    ),
    "frames.concat": OperationGuidance(
        default_parameters={
            "axis": 0, "join": "outer", "ignore_index": True, "keys": None,
            "levels": None, "names": None, "verify_integrity": False, "sort": False,
            "copy": None, "drop_duplicate_names": False,
        }
    ),
    "rows.matched_difference": OperationGuidance(
        (("Name", "E"), ("Name", "E")),
        default_parameters={
            "on": ["Name"],
            "left_value": "E",
            "right_value": "E",
            "output": "difference_eV",
        },
    ),
    "plot.prepare_waterfall_levels": OperationGuidance(
        (("reaction_state", "rxnE"),),
        default_parameters={"x_column": "reaction_state", "level_column": "rxnE"},
    ),
    "rows.append_selected_row": OperationGuidance(
        ((), ("Name",)),
        default_parameters={
            "selector_column": "Name",
            "selector_value": "",
            "column_mapping": {},
            "literal_values": {},
            "position": "end",
        },
    ),
    "group.aggregate": OperationGuidance(
        (("Name", "E"),),
        default_parameters={
            "by": ["Name"], "aggregations": {"E": "min"}, "as_index": False,
            "dropna": False, "sort": True,
        },
    ),
    "columns.explode": OperationGuidance(
        (("Name",),), default_parameters={"columns": ["Name"], "ignore_index": True}
    ),
    "reshape.pivot": OperationGuidance(
        (("Name", "E"),),
        default_parameters={
            "values": "E", "index": "Name", "columns": None, "aggfunc": "first",
            "fill_value": None, "margins": False, "dropna": True,
            "margins_name": "All", "observed": False, "sort": True,
        },
    ),
    "reshape.melt": OperationGuidance(
        (("Name",),),
        default_parameters={
            "id_vars": ["Name"], "value_vars": None, "var_name": "variable",
            "value_name": "value", "col_level": None, "ignore_index": True,
        },
    ),
    "frame.validate": OperationGuidance(
        (("Name",),), default_parameters={"required_columns": ["Name"], "unique": []}
    ),
    "rows.filter_gas_phases": OperationGuidance(
        (("Name",),), default_parameters={"classification": "onepiece_gas_phase"}
    ),
    "structures.surface_area": OperationGuidance(
        (("struc",),),
        default_parameters={"structure_column": "struc", "output_column": "surface_area_A2"},
    ),
    "strings.extract": OperationGuidance(
        (("Name",),),
        default_parameters={
            "source": "Name", "target": "extracted_name_part", "separator": "-", "part": 0
        },
    ),
    "values.map": OperationGuidance(
        (("Name",),),
        default_parameters={"source": "Name", "target": "Name", "mapping": {}},
    ),
    "thermochemistry.adsorption_free_energy": OperationGuidance(
        (("E", "S_vib"),),
        default_parameters={
            "energy_column": "E",
            "entropy_column": "S_vib",
            "output_column": "Sympy_T_free_energy_eV",
            "overwrite": False,
            "missing_entropy_policy": "nan",
        },
    ),
    "thermochemistry.gas_free_energy": OperationGuidance(
        (("E", "S_trans", "S_rot", "S_vib"),),
        default_parameters={
            "energy_column": "E",
            "entropy_columns": ["S_trans", "S_rot", "S_vib"],
            "output_column": "Sympy_T_free_energy_eV",
            "overwrite": False,
            "missing_entropy_policy": "nan",
        },
    ),
    "structures.layer_count": OperationGuidance(
        (("struc",),),
        default_parameters={
            "structure_column": "struc", "output_column": "layers", "name_column": "Name",
            "path_column": "Path", "atom_count_column": "natoms", "use_label_fast_path": True,
            "axis": 2, "tolerance": 0.35, "min_clusters": 1, "max_clusters": 20,
            "knee_sensitivity": 1.0, "kmeans_init": "k-means++", "kmeans_n_init": 10,
            "kmeans_max_iter": 300, "random_state": 0, "kmeans_algorithm": "lloyd",
        },
    ),
    "structures.element_average_gcn": OperationGuidance(
        (("struc",),),
        default_parameters={
            "structure_column": "struc",
            "cutoff": 3.0,
            "cutoff_scale": 1.2,
            "skin": 0.0,
            "max_coordination": 12.0,
            "column_template": "average_{element}_GCN",
        },
    ),
    "structures.atom_table": OperationGuidance(
        (("Name", "struc"),), default_parameters={"structure_column": "struc"}
    ),
    "structures.in_plane_alloy_symmetry": OperationGuidance(
        (("struc",),),
        default_parameters={
            "structure_column": "struc",
            "host": "Ni",
            "modifier": "Ga",
            "facet": "100",
            "layers": None,
            "name_column": "Name",
            "path_column": "Path",
            "atom_count_column": "natoms",
            "use_label_fast_path": True,
            "layer_axis": 2,
            "layer_tolerance": 0.75,
        },
    ),
    "structures.adsorbate_site": OperationGuidance(
        (("struc",),),
        default_parameters={
            "structure_column": "struc", "cutoff_A": 2.2,
            "adsorbate_elements": ["C", "H", "O"], "metal_elements": None,
        },
    ),
    "atoms.select_value": OperationGuidance(
        (("atomic_charge_e",),),
        ("structures.atom_table",),
        {
            "atom_index": 0,
            "column": "atomic_charge_e",
            "output_column": "selected_atomic_charge_e",
            "require_all": False,
        },
    ),
    "magnetism.element_average": OperationGuidance(
        (("struc",),),
        default_parameters={
            "structure_column": "struc",
            "column_template": "average_{element}_magnetic_moment_muB",
        },
    ),
    "charges.adsorption_site_average_bader": OperationGuidance(
        (("adsorption_site_metal_indices", "atomic_charges", "charge_source_used"),),
        default_parameters={
            "site_indices_column": "adsorption_site_metal_indices",
            "charge_column": "atomic_charges", "source_column": "charge_source_used",
            "required_source": "acf",
            "output_column": "average_adsorption_site_metal_Bader_charge_e",
        },
    ),
    "charges.element_average_bader": OperationGuidance(
        (("struc", "integrated_electron_populations", "charge_source_used"),),
        default_parameters={
            "structure_column": "struc",
            "population_column": "integrated_electron_populations",
            "source_column": "charge_source_used", "required_source": "acf",
            "valence_electrons": None,
            "column_template": "average_{element}_Bader_charge_e",
        },
    ),
    "charges.materialize_acf": OperationGuidance(
        (("Path",),),
        default_parameters={
            "path_column": "Path",
            "filename": "ACF.dat",
            "coordinates_column": "acf_coordinates_A",
            "population_column": "integrated_electron_populations",
            "source_column": "charge_source_used",
        },
    ),
    "charges.element_average_bader_by_coordinates": OperationGuidance(
        (("struc", "acf_coordinates_A", "integrated_electron_populations", "charge_source_used"),),
        ("charges.materialize_acf",),
        {
            "structure_column": "struc",
            "coordinates_column": "acf_coordinates_A",
            "population_column": "integrated_electron_populations",
            "source_column": "charge_source_used",
            "column_template": "average_{element}_bader_electrons",
        },
    ),
    "atomic_information.apply_function": OperationGuidance(
        (("struc",),),
        default_parameters={
            "function": "average_absolute_ni_magnetic_moment_with_zn_neighbor",
            "output_column": "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB",
            "structure_column": "struc", "neighbor_cutoff_A": 3.0,
        },
    ),
    "references.elemental_energies": OperationGuidance(
        (("Name", "Path", "E", "natoms"),),
        default_parameters={
            "metals": ["Cu", "Ni", "Ga", "Zn"],
            "energy_column": "E",
            "name_column": "Name",
            "path_column": "Path",
            "atom_count_column": "natoms",
            "h2_name": "gasphases-H2",
            "h2o_name": "gasphases-H2O",
        },
    ),
    "references.elemental_reservoirs": OperationGuidance(
        (("Name", "E", "natoms"),),
        default_parameters={
            "reference_names": {},
            "name_column": "Name",
            "energy_column": "E",
            "atom_count_column": "natoms",
            "energy_basis": "electronic_E",
        },
    ),
    "references.elemental_rows_to_reservoirs": OperationGuidance(
        (("Name", "E"),),
        ("references.elemental_energies",),
        {"quantity_column": "E", "energy_basis": "electronic_E"},
    ),
    "references.surface_names": OperationGuidance(
        (("Name",),), default_parameters={"name_column": "Name", "output_column": "alloy_ref_name"}
    ),
    "references.pure_cluster_candidates": OperationGuidance(
        (("Name", "E", "struc"),), default_parameters={"hosts": ["Cu", "Ni"]}
    ),
    "references.oxide_reservoirs": OperationGuidance(
        (("Name", "E", "O"),),
        default_parameters={
            "reference_definitions": [
                {"modifier": "Zn", "name": "ZnO-bulk", "modifier_atoms": 1, "oxygen_atoms": 1},
                {"modifier": "Ga", "name": "Ga2O3-bulk", "modifier_atoms": 2, "oxygen_atoms": 3},
            ],
            "name_column": "Name",
            "energy_column": "E",
            "oxygen_column": "O",
            "energy_basis": "electronic_E",
        },
    ),
    "energy.bulk_alloy_formation": OperationGuidance(
        (("E", "struc"), ("species", "energy_eV_per_atom", "energy_basis")),
        ("references.elemental_rows_to_reservoirs",),
        {
            "energy_column": "E",
            "output_column": "bulk_alloy_formation_energy_eV_per_atom",
            "structure_column": "struc",
            "energy_basis": "electronic_E",
            "round_decimals": 3,
        },
    ),
    "energy.bulk_alloy_free_energy": OperationGuidance(
        (("Sympy_T_free_energy_eV", "struc"), ("Name", "Sympy_T_free_energy_eV")),
        ("thermochemistry.adsorption_free_energy", "references.elemental_energies"),
        {
            "quantity_column": "Sympy_T_free_energy_eV",
            "output_column": "Sympy_T_bulk_alloy_formation_free_energy_eV_per_atom",
            "structure_column": "struc",
        },
    ),
    "energy.cluster_alloy_formation": OperationGuidance(
        (("E", "struc"), ("Name", "E"), ("species", "energy_eV_per_atom", "energy_basis")),
        ("references.pure_cluster_candidates", "references.elemental_rows_to_reservoirs"),
        {
            "host": "Cu",
            "modifier": "Zn",
            "energy_column": "E",
            "output_column": "cluster_alloy_formation_energy_eV",
            "energy_basis": "electronic_E",
            "round_decimals": 3,
            "reference_name_output_column": "alloy_ref_name",
        },
    ),
    "energy.reference_alloy_free_energy": OperationGuidance(
        (
            ("Sympy_T_free_energy_eV", "alloy_ref_name", "struc"),
            ("Name", "Sympy_T_free_energy_eV"),
            ("Name", "Sympy_T_free_energy_eV"),
        ),
        (
            "thermochemistry.adsorption_free_energy",
            "references.surface_names",
            "references.elemental_energies",
        ),
        {
            "quantity_column": "Sympy_T_free_energy_eV",
            "reference_name_column": "alloy_ref_name",
            "modifier_columns": ["Zn", "Ga"],
            "output_column": "Sympy_muO_alloy_free_energy_per_modi_eV",
            "per_area_output_column": "Sympy_muO_alloy_free_energy_per_Area_eV",
            "phase_expression_output_column": "Sympy_muO_phase_per_Area_eV",
            "structure_column": "struc",
        },
    ),
    "phase_workspace.selection_columns": OperationGuidance(
        (("Name", "Path", "struc", "Sympy_muO_phase_per_Area_eV"),),
        ("energy.reference_alloy_free_energy",),
        {
            "modifier": "Zn",
            "facet": "111",
            "temperature_K": 500.0,
            "coverage_decimals": 1,
            "relative_to_surface_reference": False,
            "reference_name_column": "alloy_ref_name",
        },
    ),
    "phase_workspace.h2_h2o_expressions": OperationGuidance(
        (("struc", "Sympy_muO_alloy_free_energy_per_Area_eV"),),
        ("energy.reference_alloy_free_energy",),
        {"modifier": "Zn", "oxygen_per_modifier": 1.0, "modifier_count_column": None},
    ),
    "phase_workspace.ga_o_adsorption_expressions": OperationGuidance(
        (("adsorption_free_energy_500K_eV", "Ga", "O", "surface_area_A2"),),
        default_parameters={
            "adsorption_energy_column": "adsorption_free_energy_500K_eV",
            "ga_column": "Ga",
            "oxygen_column": "O",
            "area_column": "surface_area_A2",
            "temperature_k": 500.0,
            "temperature_symbol": "T",
            "output_column": "Sympy_muO_phase_per_Area_eV",
            "pressure_ratio_symbol": "p_H2_over_p_H2O",
        },
    ),
    "phase_workspace.ga_o_color_values": OperationGuidance(
        (("Ga", "O", "alloy_percent"),),
        default_parameters={
            "ga_column": "Ga",
            "oxygen_column": "O",
            "alloy_percent_column": "alloy_percent",
            "output_column": "ga_o_color_value",
            "limit": 6.0,
        },
    ),
    "phase_workspace.ga_surface_ratio_labels": OperationGuidance(
        (("Name", "Ga"),),
        default_parameters={
            "name_column": "Name",
            "ga_column": "Ga",
            "output_column": "alloy_percent",
        },
    ),
    "expressions.evaluate_symbol": OperationGuidance(
        (("Sympy_muO_phase_per_Area_eV",),),
        ("phase_workspace.h2_h2o_expressions",),
        {
            "input_column": "Sympy_muO_phase_per_Area_eV",
            "symbol": "T",
            "value": 500.0,
            "output_column": "G_phase_500K_per_Area_eV",
            "round_decimals": 3,
        },
    ),
    "phase_workspace.assign_niga_surface_references": OperationGuidance(
        (("Name", "Path", "Ga"),),
        ("references.surface_names",),
        {
            "name_column": "Name",
            "reference_name_column": "alloy_ref_name",
            "modifier_column": "Ga",
            "path_column": "Path",
        },
    ),
    "phase_workspace.filter_niga_reference_family": OperationGuidance(
        (("struc",),),
        default_parameters={
            "family": "Ni",
            "structure_column": "struc",
            "host": "Ni",
            "modifier": "Ga",
            "ni3ga_modifier_fraction": 0.25,
            "tolerance": 1e-8,
        },
    ),
    "phase_workspace.filter_surface_phase_rows": OperationGuidance(
        (("Sympy_muO_phase_per_Area_eV", "struc", "Name", "Path"),),
        ("energy.reference_alloy_free_energy",),
        {
            "expression_column": "Sympy_muO_phase_per_Area_eV",
            "structure_column": "struc",
            "name_column": "Name",
            "path_column": "Path",
            "exclude_bulk_named": True,
        },
    ),
    "phase_workspace.rebase_expressions": OperationGuidance(
        (("Name", "phase_expression"),),
        default_parameters={
            "reference_name": "clean reference",
            "name_column": "Name",
            "expression_column": "phase_expression",
            "output_column": "phase_expression",
        },
    ),
    "phase.h2_h2o_temperature_regions": OperationGuidance(
        (("Name", "phase_expression"),),
        ("phase_workspace.h2_h2o_expressions",),
        {
            "expression_column": "phase_expression",
            "source_ratio_symbol": "p_H2_over_p_H2O",
            "ratio_log10_bounds": [-8.0, 8.0],
            "ratio_points": 241,
            "temperature_bounds_k": [400.0, 800.0],
            "temperature_points": 161,
            "name_column": "Name",
        },
    ),
    "adsorption.calculate_total": OperationGuidance(
        (("Name", "E", "alloy_ref_name"), ("species", "energy_eV_per_atom")),
        ("references.elemental_rows_to_reservoirs", "references.surface_names"),
        {
            "total_energy_column": "E",
            "output_column": "adsorption_energy_eV",
            "element_columns": {"H": "H", "C": "C", "O": "O"},
            "elemental_energy_element_column": "species",
            "elemental_energy_value_column": "energy_eV_per_atom",
            "reference_name_column": "alloy_ref_name",
            "reference_energy_column": "E",
            "name_column": "Name",
            "reference_element_columns": {"H": "H", "C": "C", "O": "O"},
        },
    ),
    "adsorption.normalize_per_adsorbate": OperationGuidance(
        (("adsorption_energy_eV", "adsN"),),
        ("adsorption.calculate_total", "adsorption.natoms"),
        {
            "adsorption_energy_column": "adsorption_energy_eV",
            "adsorbate_count_column": "adsN",
            "output_column": "adsorption_energy_per_adsorbate_eV",
        },
    ),
    "adsorption.natoms": OperationGuidance(
        (("ads",),),
        default_parameters={
            "adsorbate_column": "ads", "adsorbate_elements": ["C", "H", "O"],
            "adsorbate_natoms": None, "reference_id_column": "surface_ref_row_id",
            "row_id_column": "workspace_row_id", "output_column": "adsN",
            "multiplicity_column": "nAds",
        },
    ),
    "energy.surface_alloying_symbolic": OperationGuidance(
        (("Name", "E", "alloy_ref_name"), ("species", "energy_eV_per_atom"), ("modifier",)),
        default_parameters={
            "name_column": "Name", "energy_column": "E",
            "reference_name_column": "alloy_ref_name", "oxygen_symbol": "mu_O",
            "output_column": "Sympy_muO_alloy_energy_eV",
        },
    ),
    "adsorbate_workspace.classify": OperationGuidance(
        (("Name", "Path", "source_row"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.name_adsorbates": OperationGuidance(
        (("Name",),), default_parameters={"column_schema": "onepiece"}
    ),
    "adsorbate_workspace.assign_clean_ancestors": OperationGuidance(
        (("Name", "Path", "E", "record_kind", "workspace_row_id"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.strict_free_energies": OperationGuidance(
        (("E",),), default_parameters={"temperature_K": 500.0}
    ),
    "adsorbate_workspace.gas_references": OperationGuidance(
        (("Name", "strict_G_eV", "strict_thermochemistry_status"),),
        ("adsorbate_workspace.strict_free_energies",),
        {
            "name_column": "Name",
            "free_energy_column": "strict_G_eV",
            "thermochemistry_status_column": "strict_thermochemistry_status",
            "energy_column": "E",
            "path_column": "Path",
            "row_id_column": "workspace_row_id",
            "temperature_column": "temperature_K",
        },
    ),
    "adsorbate_workspace.reaction_eligibility": OperationGuidance(
        (("strict_G_eV", "surface_ref_G_eV"),),
        ("adsorbate_workspace.strict_free_energies", "adsorbate_workspace.assign_clean_ancestors"),
        {"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.eligible_rows": OperationGuidance(
        (("reaction_eligibility",),),
        ("adsorbate_workspace.reaction_eligibility",),
        {"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.excluded_rows": OperationGuidance(
        (("record_kind", "reaction_eligibility"),),
        ("adsorbate_workspace.reaction_eligibility",),
        {"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.reaction_states": OperationGuidance(
        (("reaction_state", "adsE"), ("gas_species", "gas_reference_status", "gas_reference_G_eV")),
        ("adsorbate_workspace.gas_references",),
        {"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.comparison_metadata": OperationGuidance(
        (("surface_ref_name",),), default_parameters={"column_schema": "onepiece"}
    ),
    "adsorbate_workspace.representative_states": OperationGuidance(
        (("surface_ref_row_id", "reaction_state", "rxnE"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.referenced_adsorption_energy": OperationGuidance(
        (("E", "surface_ref_E_eV", "nAds", "reaction_state"), ("gas_species",)),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.minimum_adsorption_per_adsorbate": OperationGuidance(
        (("adsorption_energy_per_adsorbate_eV", "nAds", "surface_ref_row_id", "reaction_state"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.referenced_adsorption_free_energy": OperationGuidance(
        (("strict_G_eV", "surface_ref_G_eV", "nAds", "reaction_state"), ("gas_species",)),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.minimum_adsorption_free_energy_per_adsorbate": OperationGuidance(
        (("adsorption_free_energy_per_adsorbate_eV", "nAds", "surface_ref_row_id", "reaction_state"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.pathway_gas_endpoints": OperationGuidance(
        (("surface_ref_name",), ("gas_species",)),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.gas_pathway_reaction_energies": OperationGuidance(
        (("gas_species", "gas_reference_E_eV"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.gas_pathway_free_energies": OperationGuidance(
        (("gas_species", "gas_reference_G_eV"),),
        default_parameters={"column_schema": "onepiece"},
    ),
    "adsorbate_workspace.product_relative_to_methanol": OperationGuidance(
        (("gas_species",),), default_parameters={"column_schema": "onepiece"}
    ),
    "adsorbate_workspace.complete_facet_bump_data": OperationGuidance(
        (
            (
                "surface_ref_name",
                "reaction_state",
                "adsorbate",
                "fmax",
                "adsorption_free_energy_per_adsorbate_eV",
                "adsorption_free_energy_reference_scheme",
            ),
        ),
        default_parameters={"facet": "111"},
    ),
    "adsorbate_workspace.surface_reaction_energy_path": OperationGuidance(
        (("surface_ref_name", "adsorption_energy_per_adsorbate_eV"),),
        default_parameters={
            "surface_ref_name": "clean surface",
            "energy_column": "adsorption_energy_per_adsorbate_eV",
        },
    ),
    "adsorbate_workspace.ordered_sequence": OperationGuidance(
        (("surface_ref_name", "reaction_state", "rxnE"),),
        default_parameters={
            "surfaces": ["clean surface"],
            "sequence": [{"reaction_state": "CO2*", "label": "CO2*"}],
            "energy_column": "rxnE",
        },
    ),
    "adsorbate_workspace.prepare_alloy_comparison": OperationGuidance(
        (("surface_ref_name",),),
        default_parameters={
            "surfaces": ["clean surface"],
            "maximum_surfaces": 4,
            "allow_clean_surfaces": False,
        },
    ),
    "adsorbate_workspace.prepare_adsorbate_bars": OperationGuidance(
        (("reaction_state",),),
        default_parameters={"reaction_state": "CO2*", "maximum_surfaces_per_panel": 4},
    ),
    "phase_view.prepare_temperature_regions": OperationGuidance(
        (("phase_expression", "Name"),),
        default_parameters={
            "expression_column": "phase_expression",
            "label_column": "Name",
            "color_column": "alloy_percent",
            "clean_reference_label": "clean reference",
            "source_ratio_symbol": "p_H2_over_p_H2O",
            "ratio_log10_bounds": [-8.0, 8.0],
            "ratio_points": 241,
            "temperature_bounds_k": [400.0, 800.0],
            "temperature_points": 161,
        },
    ),
    "phase_view.select_valid_candidates": OperationGuidance(
        (("phase_expression",),),
        default_parameters={"expression_column": "phase_expression"},
    ),
    "phase_view.prepare_fixed_temperature_intervals": OperationGuidance(
        (("phase_expression", "alloy_percent"),),
        default_parameters={
            "expression_column": "phase_expression",
            "label_column": "alloy_percent",
            "color_column": "alloy_percent",
            "temperature_k": 500.0,
            "displayed_ratio_bounds": [1e-8, 1.0],
            "clean_reference_label": "clean reference",
            "include_clean_reference": True,
            "panel": "Phase stability",
        },
    ),
}


def operation_guidance(operation_id: str) -> OperationGuidance:
    return _OPERATION_GUIDANCE.get(operation_id, OperationGuidance())


OPERATION_CATEGORY_ORDER = (
    "Table operations",
    "Structures and atomic properties",
    "References",
    "Energies and thermochemistry",
    "Adsorption workflows",
    "Phase diagrams",
    "Plot-data preparation",
    "Validation",
)


def operation_category(operation_id: str) -> str:
    """Return the user-facing task group for a stable operation ID."""
    prefix = operation_id.split(".", 1)[0]
    if prefix in {
        "columns",
        "frames",
        "group",
        "index",
        "missing",
        "reshape",
        "rows",
        "strings",
        "values",
    }:
        return "Table operations"
    if prefix in {"atomic_information", "atoms", "charges", "magnetism", "structures"}:
        return "Structures and atomic properties"
    if prefix == "references":
        return "References"
    if prefix in {"energy", "expressions", "thermochemistry"}:
        return "Energies and thermochemistry"
    if prefix in {"adsorption", "adsorbate_workspace"}:
        return "Adsorption workflows"
    if prefix in {"phase", "phase_view", "phase_workspace"}:
        return "Phase diagrams"
    if prefix == "plot":
        return "Plot-data preparation"
    if prefix == "frame":
        return "Validation"
    return "Table operations"


@dataclass(frozen=True, slots=True)
class OperationSpec:
    id: str
    title: str
    function: DataFrameOperation
    minimum_inputs: int = 1
    maximum_inputs: int | None = 1
    parameter_validator: Callable[[JsonObject], None] | None = None
    implementation_version: str = "1"
    trusted: bool = False

    @property
    def category(self) -> str:
        return operation_category(self.id)

    @property
    def guidance(self) -> OperationGuidance:
        return operation_guidance(self.id)

    def validate(self, input_count: int, parameters: JsonObject) -> None:
        if input_count < self.minimum_inputs:
            raise ValueError(f"{self.id} needs at least {self.minimum_inputs} input DataFrame(s)")
        if self.maximum_inputs is not None and input_count > self.maximum_inputs:
            raise ValueError(f"{self.id} accepts at most {self.maximum_inputs} input DataFrame(s)")
        try:
            json.dumps(parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameters for {self.id} must be JSON-serializable") from exc
        if self.parameter_validator is not None:
            self.parameter_validator(parameters)


class DataFrameOperationRegistry:
    """Registry containing only DataFrame-to-DataFrame operations."""

    def __init__(self) -> None:
        self._operations: dict[str, OperationSpec] = {}

    def register(self, spec: OperationSpec) -> None:
        if spec.id in self._operations:
            raise ValueError(f"Operation {spec.id!r} is already registered")
        self._operations[spec.id] = spec

    def get(self, operation_id: str) -> OperationSpec:
        try:
            return self._operations[operation_id]
        except KeyError as exc:
            raise KeyError(f"Unknown DataFrame operation {operation_id!r}") from exc

    def __contains__(self, operation_id: object) -> bool:
        return operation_id in self._operations

    def specs(self) -> tuple[OperationSpec, ...]:
        return tuple(self._operations.values())


def _required(*names: str) -> Callable[[JsonObject], None]:
    def validate(parameters: JsonObject) -> None:
        missing = [name for name in names if name not in parameters]
        if missing:
            raise ValueError(f"Missing operation parameters: {missing}")

    return validate


def _calculate(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    result = inputs[0].copy()
    expressions = parameters.get("expressions")
    if not isinstance(expressions, Mapping) or not expressions:
        raise ValueError("columns.calculate requires a non-empty expressions mapping")
    for column, expression in expressions.items():
        result[str(column)] = result.eval(str(expression), engine="python")
    return result


def _select(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    frame = inputs[0]
    if parameters.get("keep") is not None:
        return frame.loc[:, list(parameters["keep"])].copy()
    return frame.drop(columns=list(parameters.get("drop", ())), errors="ignore").copy()


def _merge(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    left, right = inputs
    # Schema alignment is useful to general multi-frame operations, but its
    # NaN placeholders are not real overlapping fields in a relational merge.
    # Remove only columns injected by the executor before applying pandas merge.
    left = left.drop(
        columns=list(left.attrs.get(_ALIGNED_MISSING_COLUMNS_ATTR, ())),
        errors="ignore",
    )
    right = right.drop(
        columns=list(right.attrs.get(_ALIGNED_MISSING_COLUMNS_ATTR, ())),
        errors="ignore",
    )
    kwargs = dict(parameters)
    merge_keys = kwargs.get("on", ())
    merge_keys = (merge_keys,) if isinstance(merge_keys, str) else tuple(merge_keys)
    if "Name" not in merge_keys and "Name" in right.columns:
        right = right.drop(columns=["Name"])
    if "suffixes" in kwargs:
        kwargs["suffixes"] = tuple(kwargs["suffixes"])
    return left.merge(right, **kwargs)


def _concat(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    kwargs = {"axis": 0, "ignore_index": True, "join": "outer", **dict(parameters)}
    drop_duplicate_names = bool(kwargs.pop("drop_duplicate_names", False))
    result = pd.concat(list(inputs), **kwargs)
    if drop_duplicate_names and "Name" in result.columns:
        result = result.drop_duplicates("Name", keep="first")
    return result


def _matched_difference(
    inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject
) -> pd.DataFrame:
    """Return left-minus-right values matched by declared key columns."""

    left, right = inputs
    keys = parameters.get("on")
    keys = [keys] if isinstance(keys, str) else list(keys or ())
    if not keys:
        raise ValueError("rows.matched_difference requires at least one match column")
    left_value = str(parameters.get("left_value", "Reaction energy"))
    right_value = str(parameters.get("right_value", left_value))
    output = str(parameters.get("output", left_value))
    for side, frame, value in (("left", left, left_value), ("right", right, right_value)):
        missing = [column for column in [*keys, value] if column not in frame]
        if missing:
            raise ValueError(f"{side.title()} difference DataFrame is missing columns: {missing}")
        if frame.duplicated(keys, keep=False).any():
            raise ValueError(f"{side.title()} difference match columns are not unique: {keys}")
    left_part = left.loc[:, [*keys, left_value]].rename(columns={left_value: "_left_value"})
    right_part = right.loc[:, [*keys, right_value]].rename(columns={right_value: "_right_value"})
    result = left_part.merge(right_part, on=keys, how="inner", validate="one_to_one")
    result[output] = pd.to_numeric(result.pop("_left_value"), errors="coerce") - pd.to_numeric(
        result.pop("_right_value"), errors="coerce"
    )
    return result.loc[:, [*keys, output]]


def _grouped_forward_difference(
    inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject
) -> pd.DataFrame:
    """Materialize next-minus-current values within explicitly ordered groups."""

    frame = inputs[0]
    value_column = str(parameters["value_column"])
    order_column = str(parameters["order_column"])
    output_column = str(parameters["output_column"])
    group_by = parameters.get("group_by", ())
    group_columns = [group_by] if isinstance(group_by, str) else list(group_by or ())
    required = [*group_columns, order_column, value_column]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Grouped forward difference is missing columns: {missing}")
    if not output_column or output_column in frame.columns:
        raise ValueError(
            "Grouped forward difference needs a new, non-empty output column"
        )
    result = frame.sort_values([*group_columns, order_column], kind="stable").copy()
    values = pd.to_numeric(result[value_column], errors="coerce")
    if group_columns:
        groups = [result[column] for column in group_columns]
        grouped_values = values.groupby(groups, dropna=False, sort=False)
        following = grouped_values.shift(-1)
        previous = grouped_values.shift(1)
    else:
        following = values.shift(-1)
        previous = values.shift(1)
    align_to = str(parameters.get("align_to", "preceding"))
    if align_to == "preceding":
        result[output_column] = following - values
    elif align_to == "next":
        result[output_column] = values - previous
    else:
        raise ValueError(
            "Grouped forward difference align_to must be 'preceding' or 'next'"
        )
    return result


def _prepare_waterfall_levels(
    inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject
) -> pd.DataFrame:
    """Materialize Plotly Waterfall instructions from ordered level values."""

    frame = inputs[0]
    x_column = str(parameters["x_column"])
    level_column = str(parameters["level_column"])
    missing = [column for column in (x_column, level_column) if column not in frame]
    if missing:
        raise ValueError(f"Waterfall preparation is missing columns: {missing}")
    levels = pd.to_numeric(frame[level_column], errors="raise")
    deltas = levels.diff().fillna(levels.iloc[0]) if len(levels) else levels
    result = pd.DataFrame(
        {
            "waterfall_x": frame[x_column].tolist(),
            "waterfall_y": deltas.tolist(),
            "waterfall_measure": ["relative"] * len(frame),
            "waterfall_level": levels.tolist(),
        }
    )
    result["waterfall_delta"] = deltas.tolist()
    result["waterfall_text"] = result["waterfall_level"].map(lambda value: f"{value:+.2f} eV")
    return result


def _append_selected_row(
    inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject
) -> pd.DataFrame:
    """Append exactly one selected source row to a destination DataFrame."""

    destination, source = inputs
    selector_column = str(parameters["selector_column"])
    if selector_column not in source:
        raise ValueError(f"Source DataFrame is missing selector column {selector_column!r}")
    selected = source.loc[source[selector_column] == parameters.get("selector_value")]
    if len(selected) != 1:
        raise ValueError(
            f"Selected-row append requires exactly one source row; found {len(selected)}"
        )
    source_row = selected.iloc[0]
    mapping = dict(parameters.get("column_mapping", {}))
    literals = dict(parameters.get("literal_values", {}))
    target_columns = list(destination.columns)
    for column in (*mapping.keys(), *literals.keys()):
        if str(column) not in target_columns:
            target_columns.append(str(column))
    result = destination.reindex(columns=target_columns).copy()
    record: dict[str, object] = {}
    for target_column in target_columns:
        if target_column in literals:
            record[target_column] = literals[target_column]
            continue
        source_column = str(mapping.get(target_column, target_column))
        record[target_column] = source_row.get(source_column, pd.NA)
    appended = pd.DataFrame([record], columns=target_columns)
    position = parameters.get("position", "end")
    if position == "start":
        result = pd.concat([appended, result], ignore_index=True)
    elif position == "end":
        result = pd.concat([result, appended], ignore_index=True)
    else:
        offset = int(position)
        if offset < 0 or offset > len(result):
            raise ValueError("Append position must be start, end, or a valid row offset")
        result = pd.concat(
            [result.iloc[:offset], appended, result.iloc[offset:]], ignore_index=True
        )
    result.attrs["onepiece_append_selected_row"] = {
        "selector_column": selector_column,
        "selector_value": parameters.get("selector_value"),
        "column_mapping": mapping,
        "literal_values": literals,
        "position": position,
    }
    return result


def _group_aggregate(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    by = parameters["by"]
    aggregations = parameters["aggregations"]
    grouped = inputs[0].groupby(
        by=by,
        as_index=bool(parameters.get("as_index", False)),
        dropna=bool(parameters.get("dropna", False)),
        sort=bool(parameters.get("sort", True)),
    )
    result = grouped.agg(aggregations)
    return result if parameters.get("as_index", False) else result.reset_index(drop=True)


def _rank_values(frame: pd.DataFrame, parameters: JsonObject) -> pd.DataFrame:
    """Add pandas ranks globally or independently inside each group."""
    result = frame.copy()
    column = str(parameters["column"])
    output = str(parameters["output_column"])
    options = {
        "method": str(parameters.get("method", "min")),
        "ascending": bool(parameters.get("ascending", True)),
        "na_option": str(parameters.get("na_option", "keep")),
        "pct": bool(parameters.get("pct", False)),
    }
    by = list(parameters.get("by") or ())
    result[output] = (
        result.groupby(by, dropna=bool(parameters.get("dropna", False)))[column].rank(**options)
        if by
        else result[column].rank(**options)
    )
    return result


def _validate_frame(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
    frame = inputs[0]
    missing = sorted(set(parameters.get("required_columns", ())) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    unique = parameters.get("unique")
    if unique and frame.duplicated(list(unique)).any():
        raise ValueError(f"Duplicate values for {list(unique)}")
    return frame.copy()


def default_operation_registry() -> DataFrameOperationRegistry:
    registry = DataFrameOperationRegistry()
    specs = (
        OperationSpec("columns.calculate", "Calculate columns", _calculate),
        OperationSpec("columns.select", "Select or drop columns", _select),
        OperationSpec(
            "columns.rename",
            "Rename columns",
            lambda xs, p: xs[0]
            .rename(columns=dict(p.get("mapping", {})), errors=str(p.get("errors", "ignore")))
            .copy(),
        ),
        OperationSpec(
            "columns.astype",
            "Cast column dtypes",
            lambda xs, p: xs[0]
            .astype(dict(p.get("dtypes", {})), errors=str(p.get("errors", "raise")))
            .copy(),
        ),
        OperationSpec(
            "columns.rank",
            "Rank values",
            lambda xs, p: _rank_values(xs[0], p),
            parameter_validator=_required("column", "output_column"),
        ),
        OperationSpec(
            "rows.filter",
            "Filter rows",
            lambda xs, p: xs[0]
            .query(
                str(p["expression"]),
                engine=str(p.get("engine", "python")),
                parser=str(p.get("parser", "pandas")),
            )
            .copy(),
            parameter_validator=_required("expression"),
        ),
        OperationSpec(
            "rows.sort",
            "Sort rows",
            lambda xs, p: (
                xs[0]
                .sort_values(
                    by=p["by"],
                    ascending=p.get("ascending", True),
                    axis=int(p.get("axis", 0)),
                    kind=str(p.get("kind", "quicksort")),
                    na_position=p.get("na_position", "last"),
                    ignore_index=bool(p.get("ignore_index", False)),
                )
                .copy()
            ),
            parameter_validator=_required("by"),
        ),
        OperationSpec(
            "rows.drop_duplicates",
            "Remove duplicates",
            lambda xs, p: (
                xs[0]
                .drop_duplicates(
                    subset=p.get("subset"),
                    keep=p.get("keep", "first"),
                    ignore_index=bool(p.get("ignore_index", False)),
                )
                .copy()
            ),
        ),
        OperationSpec(
            "missing.fill",
            "Fill missing values",
            lambda xs, p: xs[0]
            .fillna(
                p.get("values", p.get("value")),
                axis=p.get("axis"),
                limit=p.get("limit"),
            )
            .copy(),
        ),
        OperationSpec(
            "index.set",
            "Set index",
            lambda xs, p: xs[0]
            .set_index(
                p["columns"], drop=p.get("drop", True), append=p.get("append", False),
                verify_integrity=p.get("verify_integrity", False),
            )
            .copy(),
            parameter_validator=_required("columns"),
        ),
        OperationSpec(
            "index.reset",
            "Reset index",
            lambda xs, p: xs[0].reset_index(
                level=p.get("level"), drop=p.get("drop", False),
                col_level=p.get("col_level", 0), col_fill=p.get("col_fill", ""),
            ),
        ),
        OperationSpec("frames.merge", "Merge DataFrames", _merge, 2, 2),
        OperationSpec("frames.concat", "Concatenate DataFrames", _concat, 1, None),
        OperationSpec(
            "rows.matched_difference",
            "Subtract matched rows",
            _matched_difference,
            2,
            2,
            parameter_validator=_required("on"),
        ),
        OperationSpec(
            "rows.grouped_forward_difference",
            "Calculate next-minus-current values",
            _grouped_forward_difference,
            parameter_validator=_required(
                "value_column", "order_column", "output_column"
            ),
        ),
        OperationSpec(
            "plot.prepare_waterfall_levels",
            "Prepare waterfall-chart data",
            _prepare_waterfall_levels,
            parameter_validator=_required("x_column", "level_column"),
        ),
        OperationSpec(
            "rows.append_selected_row",
            "Append one selected row",
            _append_selected_row,
            2,
            2,
            parameter_validator=_required("selector_column", "selector_value"),
        ),
        OperationSpec(
            "group.aggregate",
            "Group and aggregate",
            _group_aggregate,
            parameter_validator=_required("by", "aggregations"),
        ),
        OperationSpec(
            "columns.explode",
            "Explode columns",
            lambda xs, p: xs[0].explode(p["columns"], ignore_index=p.get("ignore_index", True)),
            parameter_validator=_required("columns"),
        ),
        OperationSpec(
            "reshape.pivot",
            "Pivot table",
            lambda xs, p: xs[0].pivot_table(**dict(p)).reset_index(),
        ),
        OperationSpec(
            "reshape.melt",
            "Melt to long form",
            lambda xs, p: xs[0].melt(**dict(p)),
        ),
        OperationSpec("frame.validate", "Validate DataFrame", _validate_frame),
    )
    for spec in specs:
        registry.register(spec)
    return registry


def onepiece_operation_registry() -> DataFrameOperationRegistry:
    """Return generic pandas operations plus registered OnePiece backend operations.

    The legacy handler table is used only as a compatibility adapter. V2 still
    enforces the DataFrame-to-DataFrame contract, input immutability, result
    normalization, and atomic publication in its own executor.
    """

    from onepiece.dataframe_graph import _handlers, operation_catalog

    registry = default_operation_registry()
    labels = operation_catalog()
    arities: dict[str, tuple[int, int | None]] = {
        "frames.merge": (2, 2),
        "frames.concat": (1, None),
        "energy.bulk_alloy_formation": (2, 2),
        "energy.bulk_alloy_free_energy": (2, 2),
        "energy.cluster_alloy_formation": (3, 3),
        "energy.surface_alloying_symbolic": (3, 3),
        "energy.reference_alloy_free_energy": (2, 3),
        "references.elemental_energies": (1, None),
    }
    validators: dict[str, Callable[[JsonObject], None]] = {
        "atoms.select_value": _required("atom_index", "column"),
        "structures.in_plane_alloy_symmetry": _required("host", "modifier", "facet"),
    }

    def adapt(operation_id: str, handler: Callable[..., pd.DataFrame]) -> DataFrameOperation:
        def execute(inputs: tuple[OnePieceDataFrame, ...], parameters: JsonObject) -> pd.DataFrame:
            return handler(list(inputs), dict(parameters))

        execute.__name__ = f"onepiece_{operation_id.replace('.', '_')}"
        return execute

    for operation_id, handler in _handlers().items():
        if operation_id in registry or operation_id in {
            "python.function",
            "view.saved_graph",
            "phase_workspace.rebase_expressions",
            "phase_workspace.selection_columns",
            "phase_workspace.h2_h2o_expressions",
        }:
            continue
        minimum, maximum = arities.get(operation_id, (1, 1))
        registry.register(
            OperationSpec(
                id=operation_id,
                title=labels.get(operation_id, operation_id.replace(".", " ").title()),
                function=adapt(operation_id, handler),
                minimum_inputs=minimum,
                maximum_inputs=maximum,
                parameter_validator=validators.get(operation_id),
                implementation_version=(
                    "2"
                    if operation_id
                    in {
                        "charges.adsorption_site_average_bader",
                        "charges.element_average_bader",
                        "charges.element_average_bader_by_coordinates",
                        "charges.materialize_acf",
                        "expressions.evaluate_symbol",
                        "magnetism.element_average",
                        "references.surface_names",
                        "structures.layer_count",
                    }
                    else "1"
                ),
            )
        )

    from onepiece import adsorbate_workspace as workspace
    from onepiece.adsorption.energies import (
        calculate_adsorption_energy,
        normalize_adsorption_energy_per_adsorbate,
    )
    from onepiece.alloy_models import fit_alloy_composition_model
    from onepiece.phase_view_data import (
        prepare_fixed_temperature_phase_intervals,
        prepare_temperature_phase_regions,
        select_valid_phase_candidates,
    )
    from onepiece.phase_workspace import (
        add_h2_h2o_phase_expressions,
        add_phase_selection_columns,
        rebase_phase_expressions,
    )

    workspace_specs = (
        OperationSpec(
            "models.alloy_composition",
            "Fit alloy composition model",
            lambda xs, p: fit_alloy_composition_model(
                xs[0],
                composition_column=str(p["composition_column"]),
                target_column=str(p["target_column"]),
                group_columns=tuple(p.get("group_columns", ())),
                eligibility_column=str(p.get("eligibility_column", "")),
                prediction_column=str(p["prediction_column"]),
                residual_column=str(p["residual_column"]),
                intercept_column=str(p["intercept_column"]),
                slope_column=str(p["slope_column"]),
                r2_column=str(p["r2_column"]),
                fit_row_count_column=str(p["fit_row_count_column"]),
            ),
            parameter_validator=_required(
                "composition_column",
                "target_column",
                "group_columns",
                "eligibility_column",
                "prediction_column",
                "residual_column",
                "intercept_column",
                "slope_column",
                "r2_column",
                "fit_row_count_column",
            ),
            implementation_version="1",
        ),
        OperationSpec(
            "adsorption.calculate_total",
            "Calculate total adsorption energy",
            lambda xs, p: calculate_adsorption_energy(
                xs[0],
                xs[1],
                total_energy_column=str(p["total_energy_column"]),
                output_column=str(p["output_column"]),
                element_columns=dict(p["element_columns"]),
                elemental_energy_element_column=str(p["elemental_energy_element_column"]),
                elemental_energy_value_column=str(p["elemental_energy_value_column"]),
                reference_name_column=p["reference_name_column"],
                reference_energy_column=p["reference_energy_column"],
                name_column=p["name_column"],
                reference_element_columns=p["reference_element_columns"],
            ),
            minimum_inputs=2,
            maximum_inputs=2,
            parameter_validator=_required(
                "total_energy_column",
                "output_column",
                "element_columns",
                "elemental_energy_element_column",
                "elemental_energy_value_column",
                "reference_name_column",
                "reference_energy_column",
                "name_column",
                "reference_element_columns",
            ),
            implementation_version="1",
        ),
        OperationSpec(
            "adsorption.normalize_per_adsorbate",
            "Normalize adsorption energy per adsorbate",
            lambda xs, p: normalize_adsorption_energy_per_adsorbate(
                xs[0],
                adsorption_energy_column=str(p["adsorption_energy_column"]),
                adsorbate_count_column=str(p["adsorbate_count_column"]),
                output_column=str(p["output_column"]),
            ),
            parameter_validator=_required(
                "adsorption_energy_column",
                "adsorbate_count_column",
                "output_column",
            ),
            implementation_version="1",
        ),
        OperationSpec(
            "adsorbate_workspace.classify",
            "Classify adsorbate calculations",
            lambda xs, _p: workspace.classify_adsorbate_rows(xs[0]),
            implementation_version="2",
        ),
        OperationSpec(
            "adsorbate_workspace.name_adsorbates",
            "Extract adsorbates from names",
            lambda xs, _p: workspace.apply_name_adsorbates(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.assign_clean_ancestors",
            "Match adsorbates to clean surfaces",
            lambda xs, _p: workspace.assign_clean_surface_ancestors(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.strict_free_energies",
            "Calculate Gibbs energies from complete thermochemistry",
            lambda xs, p: workspace.add_strict_free_energies(
                xs[0], temperature_K=float(p.get("temperature_K", 500.0))
            ),
        ),
        OperationSpec(
            "adsorbate_workspace.impute_thermochemistry",
            "Impute adsorbate thermochemistry from an audited table",
            lambda xs, p: workspace.impute_adsorbate_thermochemistry(
                xs[0],
                surfaces=tuple(str(value) for value in p["surfaces"]),
                values=dict(p["values"]),
                source_label=str(p["source_label"]),
            ),
            parameter_validator=_required("surfaces", "values", "source_label"),
        ),
        OperationSpec(
            "adsorbate_workspace.reaction_eligibility",
            "Check rows for reaction-energy calculations",
            lambda xs, _p: workspace.annotate_reaction_eligibility(xs[0]),
            implementation_version="2",
        ),
        OperationSpec(
            "adsorbate_workspace.eligible_rows",
            "Keep reaction-ready rows",
            lambda xs, _p: workspace.eligible_reaction_rows(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.excluded_rows",
            "Keep excluded reaction rows",
            lambda xs, _p: workspace.excluded_reaction_rows(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.gas_references",
            "Create gas-phase reference table",
            lambda xs, p: workspace.strict_gas_reference_table(
                xs[0],
                name_column=str(p.get("name_column", "Name")),
                free_energy_column=str(p.get("free_energy_column", "strict_G_eV")),
                thermochemistry_status_column=str(
                    p.get(
                        "thermochemistry_status_column",
                        "strict_thermochemistry_status",
                    )
                ),
                energy_column=str(p.get("energy_column", "E")),
                path_column=str(p.get("path_column", "Path")),
                row_id_column=str(p.get("row_id_column", "workspace_row_id")),
                temperature_column=str(p.get("temperature_column", "temperature_K")),
            ),
        ),
        OperationSpec(
            "adsorbate_workspace.reaction_states",
            "Create reaction-state candidates",
            lambda xs, _p: workspace.reaction_state_candidates(xs[0], xs[1]),
            minimum_inputs=2,
            maximum_inputs=2,
            implementation_version="2",
        ),
        OperationSpec(
            "adsorbate_workspace.comparison_metadata",
            "Add alloy comparison metadata",
            lambda xs, _p: workspace.add_alloy_comparison_metadata(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.complete_facet_bump_data",
            "Prepare complete facet bump data",
            lambda xs, p: workspace.prepare_complete_facet_bump_data(
                xs[0],
                facet=str(p["facet"]),
                systems=tuple(p.get("systems", ("Cu", "Ni", "CuGa", "CuZn", "NiGa", "NiZn"))),
            ),
            parameter_validator=_required("facet"),
            implementation_version="1",
        ),
        OperationSpec(
            "adsorbate_workspace.representative_states",
            "Select representative reaction states",
            lambda xs, _p: workspace.select_representative_states(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.referenced_adsorption_energy",
            "Calculate referenced adsorption energy",
            lambda xs, _p: workspace.add_referenced_adsorption_energy(xs[0], xs[1]),
            minimum_inputs=2,
            maximum_inputs=2,
        ),
        OperationSpec(
            "adsorbate_workspace.minimum_adsorption_per_adsorbate",
            "Select minimum adsorption energy per adsorbate",
            lambda xs, _p: workspace.select_lowest_adsorption_energy_per_adsorbate(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.referenced_adsorption_free_energy",
            "Calculate referenced adsorption free energy",
            lambda xs, _p: workspace.add_referenced_adsorption_free_energy(xs[0], xs[1]),
            minimum_inputs=2,
            maximum_inputs=2,
        ),
        OperationSpec(
            "adsorbate_workspace.supplementary_adsorbates",
            "Prepare shared H/O/OH/COOH adsorption free energies",
            lambda xs, p: workspace.prepare_supplementary_adsorbate_free_energies(
                xs[0], xs[1], surfaces=tuple(str(value) for value in p["surfaces"])
            ),
            minimum_inputs=2,
            maximum_inputs=2,
            parameter_validator=_required("surfaces"),
        ),
        OperationSpec(
            "adsorbate_workspace.minimum_adsorption_free_energy_per_adsorbate",
            "Select minimum adsorption free energy per adsorbate",
            lambda xs, _p: workspace.select_lowest_adsorption_free_energy_per_adsorbate(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.pathway_gas_endpoints",
            "Add pathway gas endpoints",
            lambda xs, _p: workspace.add_pathway_gas_endpoints(xs[0], xs[1]),
            minimum_inputs=2,
            maximum_inputs=2,
        ),
        OperationSpec(
            "adsorbate_workspace.gas_pathway_reaction_energies",
            "Calculate gas pathway reaction energies",
            lambda xs, _p: workspace.gas_pathway_reaction_energies(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.gas_pathway_free_energies",
            "Calculate gas pathway free energies",
            lambda xs, _p: workspace.gas_pathway_free_energies(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.surface_reaction_energy_path",
            "Prepare surface reaction-energy path",
            lambda xs, p: workspace.prepare_surface_reaction_energy_path(
                xs[0],
                surface_ref_name=str(p["surface_ref_name"]),
                energy_column=str(p.get("energy_column", "adsorption_energy_per_adsorbate_eV")),
            ),
            parameter_validator=_required("surface_ref_name"),
        ),
        OperationSpec(
            "adsorbate_workspace.ordered_sequence",
            "Prepare ordered reaction sequence",
            lambda xs, p: workspace.prepare_ordered_reaction_sequence(
                xs[0],
                surfaces=tuple(p["surfaces"]),
                sequence=tuple(dict(item) for item in p["sequence"]),
                gas_references=xs[1] if len(xs) > 1 else None,
                energy_column=str(p.get("energy_column", "rxnE")),
            ),
            minimum_inputs=1,
            maximum_inputs=2,
            parameter_validator=_required("surfaces", "sequence"),
        ),
        OperationSpec(
            "adsorbate_workspace.add_matched_oxygen_free_energy",
            "Add matched O* free energy to declared adsorbates",
            lambda xs, p: workspace.add_matched_oxygen_adsorbate_free_energy(
                xs[0],
                xs[1],
                states={str(key): dict(value) for key, value in p["states"].items()},
                energy_column=str(
                    p.get("energy_column", "adsorption_free_energy_per_adsorbate_eV")
                ),
            ),
            minimum_inputs=2,
            maximum_inputs=2,
            parameter_validator=_required("states"),
        ),
        OperationSpec(
            "adsorbate_workspace.product_relative_to_methanol",
            "Compare products with methanol",
            lambda xs, _p: workspace.product_relative_to_methanol(xs[0]),
        ),
        OperationSpec(
            "adsorbate_workspace.prepare_alloy_comparison",
            "Prepare alloy comparison",
            lambda xs, p: workspace.prepare_alloy_comparison(
                xs[0],
                surfaces=tuple(p.get("surfaces", ())),
                maximum_surfaces=int(p.get("maximum_surfaces", 4)),
                allow_clean_surfaces=bool(p.get("allow_clean_surfaces", False)),
            ),
            parameter_validator=_required("surfaces"),
        ),
        OperationSpec(
            "adsorbate_workspace.prepare_adsorbate_bars",
            "Prepare adsorbate calculation bars",
            lambda xs, p: workspace.prepare_adsorbate_calculation_bars(
                xs[0],
                reaction_state=str(p["reaction_state"]),
                maximum_surfaces_per_panel=int(p.get("maximum_surfaces_per_panel", 4)),
            ),
            parameter_validator=_required("reaction_state"),
        ),
        OperationSpec(
            "phase_workspace.selection_columns",
            "Prepare phase-diagram quantities",
            lambda xs, p: add_phase_selection_columns(
                xs[0],
                reference_frame=xs[1] if len(xs) > 1 else None,
                modifier=str(p["modifier"]),
                facet=str(p["facet"]),
                temperature_K=float(p.get("temperature_K", 550.15)),
                coverage_decimals=int(p.get("coverage_decimals", 1)),
                relative_to_surface_reference=bool(p.get("relative_to_surface_reference", False)),
                reference_name_column=str(p.get("reference_name_column", "surface_reference_name")),
            ),
            minimum_inputs=1,
            maximum_inputs=2,
            parameter_validator=_required("modifier", "facet"),
        ),
        OperationSpec(
            "phase_workspace.h2_h2o_expressions",
            "Build H2/H2O SymPy phase expressions",
            lambda xs, p: add_h2_h2o_phase_expressions(
                xs[0],
                modifier=str(p["modifier"]),
                oxygen_per_modifier=float(p.get("oxygen_per_modifier", 1.0)),
                modifier_count_column=(
                    str(p["modifier_count_column"]) if p.get("modifier_count_column") else None
                ),
            ),
            parameter_validator=_required("modifier"),
        ),
        OperationSpec(
            "phase_workspace.rebase_expressions",
            "Set zero-energy reference phase",
            lambda xs, p: rebase_phase_expressions(
                xs[0],
                reference_name=str(p["reference_name"]),
                name_column=str(p.get("name_column", "Name")),
                expression_column=str(p.get("expression_column", "phase_expression")),
                output_column=str(p.get("output_column", "phase_expression")),
            ),
            parameter_validator=_required("reference_name"),
            implementation_version="2",
        ),
        OperationSpec(
            "phase_view.select_valid_candidates",
            "Select valid phase candidates",
            lambda xs, p: select_valid_phase_candidates(
                xs[0],
                expression_column=str(p.get("expression_column", "phase_expression")),
            ),
            implementation_version="1",
        ),
        OperationSpec(
            "phase_view.prepare_temperature_regions",
            "Prepare temperature phase regions",
            lambda xs, p: prepare_temperature_phase_regions(
                xs[0],
                expression_column=str(p.get("expression_column", "phase_expression")),
                label_column=str(p.get("label_column", "Name")),
                color_column=str(p.get("color_column", "alloy_percent")),
                clean_reference_label=str(p.get("clean_reference_label", "clean reference")),
                source_ratio_symbol=str(p.get("source_ratio_symbol", "p_H2_over_p_H2O")),
                ratio_log10_bounds=tuple(p.get("ratio_log10_bounds", (-8.0, 8.0))),
                ratio_points=int(p.get("ratio_points", 241)),
                temperature_bounds_k=tuple(p.get("temperature_bounds_k", (400.0, 800.0))),
                temperature_points=int(p.get("temperature_points", 161)),
            ),
            implementation_version="1",
        ),
        OperationSpec(
            "phase_view.prepare_fixed_temperature_intervals",
            "Prepare fixed-temperature phase intervals",
            lambda xs, p: prepare_fixed_temperature_phase_intervals(
                xs[0],
                expression_column=str(p.get("expression_column", "phase_expression")),
                label_column=str(p.get("label_column", "alloy_percent")),
                color_column=str(p.get("color_column", "alloy_percent")),
                temperature_k=float(p.get("temperature_k", 500.0)),
                displayed_ratio_bounds=tuple(p.get("displayed_ratio_bounds", (1e-8, 1.0))),
                clean_reference_label=str(p.get("clean_reference_label", "clean reference")),
                include_clean_reference=bool(p.get("include_clean_reference", True)),
                panel=str(p.get("panel", "Phase stability")),
            ),
            implementation_version="1",
        ),
    )
    for spec in workspace_specs:
        registry.register(spec)
    return registry
