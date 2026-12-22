"""Generic DataFrame-state graph used by the vNext local workbench.

Nodes are DataFrame states.  Edges are the only objects that transform data.
The module intentionally has no chemistry-specific concepts; domain recipes
are templates that configure these generic operations.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from onepiece.adsorption.sites import (
    add_adsorption_site_average_bader_charge,
    add_adsorption_site_columns,
)
from onepiece.adsorption.stoichiometry import add_adsorbate_natoms
from onepiece.alloy_energies import (
    add_bulk_alloy_formation_energy,
    add_bulk_alloy_formation_quantity,
    add_cluster_alloy_formation_energy,
    add_reference_alloy_formation_quantity,
    add_surface_alloying_energy_symbolic,
    add_surface_reference_columns,
    elemental_energy_row_from_smallest_bulk_and_gases,
    elemental_reservoir_table_from_rows,
    elemental_rows_to_reservoir_table,
    evaluate_symbolic_column,
    oxide_reservoir_table_from_rows,
    pure_cluster_reference_table,
)
from onepiece.ase_analysis import (
    LAYER_COUNT_DEFAULT_PARAMETERS,
    add_atomic_layer_count,
    add_element_average_gcn,
    add_in_plane_alloy_symmetry,
)
from onepiece.atom_tables import atomic_properties_multiindex_table, select_atom_value
from onepiece.dataframe_normalization import drop_all_missing_columns
from onepiece.phase_diagrams import (
    build_h2_h2o_temperature_phase_diagram,
)
from onepiece.phase_workspace import (
    add_ga_o_adsorption_phase_expressions,
    add_ga_o_phase_color_values,
    add_ga_surface_ratio_labels,
    add_h2_h2o_phase_expressions,
    add_phase_selection_columns,
    assign_niga_surface_references,
    filter_niga_reference_family,
    filter_surface_phase_rows,
    rebase_phase_expressions,
)
from onepiece.thermo import (
    add_adsorption_free_energy,
    add_gas_free_energy,
    filter_gas_phases,
)
from onepiece.vasp import (
    add_coordinate_matched_element_average_bader_charge,
    add_element_average_bader_charge,
    add_element_average_magnetization,
    apply_atomic_information_function,
    materialize_acf_columns,
)


@dataclass(frozen=True, slots=True)
class DataFrameNode:
    id: str
    name: str
    x: float = 0.0
    y: float = 0.0
    description: str = ""
    display_columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TransformationEdge:
    id: str
    source_nodes: tuple[str, ...]
    target_node: str
    operation: str
    parameters: dict[str, Any] = field(default_factory=dict)
    label: str = ""


@dataclass(frozen=True, slots=True)
class OperationSummary:
    input_rows: tuple[int, ...]
    output_rows: int
    added_columns: tuple[str, ...]
    removed_columns: tuple[str, ...]
    modified_columns: tuple[str, ...]


Operation = Callable[[list[pd.DataFrame], dict[str, Any]], pd.DataFrame]
ProgressCallback = Callable[[int, int], None]


def operation_catalog() -> dict[str, str]:
    """Return the stable, user-facing generic operation catalogue."""
    return {
        "columns.calculate": "Calculate columns",
        "rows.filter": "Filter rows",
        "rows.filter_gas_phases": "Filter gas phases",
        "columns.select": "Select or drop columns",
        "columns.rename": "Rename columns",
        "columns.astype": "Cast column dtypes",
        "columns.rank": "Rank values",
        "rows.sort": "Sort rows",
        "index.set": "Set index",
        "index.reset": "Reset index",
        "strings.extract": "Split or extract text",
        "values.map": "Replace or map values",
        "missing.fill": "Fill missing values",
        "rows.drop_duplicates": "Remove duplicates",
        "group.aggregate": "Group and aggregate",
        "frames.merge": "Merge or join DataFrames",
        "frames.concat": "Concatenate DataFrames",
        "columns.explode": "Explode list-like columns",
        "reshape.pivot": "Pivot table",
        "reshape.melt": "Melt to long form",
        "python.function": "Apply Python function",
        "frame.validate": "Validate DataFrame",
        "structures.layer_count": "Calculate slab layer count",
        "structures.in_plane_alloy_symmetry": "Classify in-plane alloy symmetry",
        "structures.surface_area": "Calculate in-plane surface area",
        "structures.element_average_gcn": "Calculate average GCN by element",
        "structures.adsorbate_site": "Identify adsorbate metal site",
        "structures.atom_table": "Create atom-resolved DataFrame",
        "atoms.select_value": "Extract an atomic property",
        "charges.adsorption_site_average_bader": "Calculate average site-metal Bader charge",
        "charges.element_average_bader": "Calculate average Bader charge by element",
        "charges.element_average_bader_by_coordinates": (
            "Calculate coordinate-matched average Bader charge by element"
        ),
        "charges.materialize_acf": "Read ACF coordinates and populations",
        "magnetism.element_average": "Calculate average magnetization by element",
        "atomic_information.apply_function": "Apply function to atomic information",
        "references.elemental_energies": "Select elemental reference energies",
        "references.elemental_rows_to_reservoirs": "Create elemental reference-energy table",
        "references.elemental_reservoirs": "Create elemental reference-energy table from named rows",
        "references.pure_cluster_candidates": "Select pure-metal cluster references",
        "references.surface_names": "Match clean-surface references from names",
        "references.oxide_reservoirs": "Create oxide reference-energy table",
        "thermochemistry.adsorption_free_energy": "Calculate adsorption free energy",
        "thermochemistry.gas_free_energy": "Calculate gas free energy",
        "adsorption.natoms": "Count adsorbate atoms",
        "energy.bulk_alloy_formation": "Calculate bulk-alloy formation energy",
        "energy.bulk_alloy_free_energy": "Calculate bulk-alloy formation free energy",
        "energy.cluster_alloy_formation": "Calculate cluster-alloy formation energy",
        "energy.surface_alloying_symbolic": "Calculate oxide-buffered surface-alloy SymPy energy",
        "energy.reference_alloy_free_energy": "Calculate reference-phase alloy formation free energy",
        "expressions.evaluate_symbol": "Evaluate a SymPy expression",
        "phase_workspace.assign_niga_surface_references": "Match NiGa clean-surface references",
        "phase_workspace.filter_niga_reference_family": "Select a NiGa reference family",
        "phase_workspace.filter_surface_phase_rows": "Select valid surface phase rows",
        "phase.h2_h2o_temperature_regions": "Create p(H2)/p(H2O) vs T phase regions",
    }


def execute_operation(
    operation: str,
    inputs: list[pd.DataFrame],
    parameters: dict[str, Any],
    *,
    progress_callback: ProgressCallback | None = None,
) -> tuple[pd.DataFrame, OperationSummary]:
    if not inputs:
        raise ValueError("A transformation needs at least one input DataFrame")
    before = inputs[0]
    total = len(before)
    if progress_callback is not None:
        progress_callback(0, total)
    runtime_parameters = dict(parameters)
    runtime_parameters["_progress_callback"] = progress_callback
    result = _handlers()[operation](inputs, runtime_parameters)
    if progress_callback is not None and operation != "structures.layer_count":
        progress_callback(total, total)
    if not isinstance(result, pd.DataFrame):
        raise TypeError("A transformation must return a pandas DataFrame")
    result = drop_all_missing_columns(result)
    before_columns = set(map(str, before.columns))
    after_columns = set(map(str, result.columns))
    shared = before_columns & after_columns
    modified = tuple(
        column for column in sorted(shared) if not before[column].equals(result[column])
    )
    return result, OperationSummary(
        input_rows=tuple(len(frame) for frame in inputs),
        output_rows=len(result),
        added_columns=tuple(sorted(after_columns - before_columns)),
        removed_columns=tuple(sorted(before_columns - after_columns)),
        modified_columns=modified,
    )


def graph_to_dict(
    nodes: dict[str, DataFrameNode], edges: dict[str, TransformationEdge]
) -> dict[str, Any]:
    return {
        "format": "onepiece-dataframe-workbench-v1",
        "nodes": [asdict(node) for node in nodes.values()],
        "edges": [asdict(edge) for edge in edges.values()],
    }


def column_value_counts(
    frame: pd.DataFrame,
    column_position: int,
    *,
    top_n: int = 10,
    include_missing: bool = True,
) -> pd.DataFrame:
    """Return display-safe counts and percentages for one positional column."""
    if not 0 <= int(column_position) < len(frame.columns):
        raise IndexError("Column position is outside the DataFrame")
    if int(top_n) < 2:
        raise ValueError("top_n must be at least 2")

    def is_missing(value: object) -> bool:
        if value is None:
            return True
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            return False
        return bool(missing) if np.isscalar(missing) else False

    def display_value(value: object) -> str:
        if is_missing(value):
            return "Missing"
        if isinstance(value, (dict, list, tuple, set)):
            normalized = sorted(value, key=str) if isinstance(value, set) else value
            return json.dumps(normalized, sort_keys=True, default=str)
        return str(value)

    values = frame.iloc[:, int(column_position)]
    if not include_missing:
        values = values.loc[~values.map(is_missing)]
    labels = values.map(display_value)
    counts = labels.value_counts(sort=True, dropna=False)
    if len(counts) > int(top_n):
        keep = max(int(top_n) - 1, 1)
        counts = pd.concat(
            [
                counts.iloc[:keep],
                pd.Series(
                    [int(counts.iloc[keep:].sum())],
                    index=["Other"],
                    dtype="int64",
                ),
            ]
        )
    total = int(counts.sum())
    return pd.DataFrame(
        {
            "value": counts.index.astype(str),
            "count": counts.to_numpy(dtype=int),
            "percentage": (
                counts.to_numpy(dtype=float) * 100.0 / total if total else np.array([], dtype=float)
            ),
        }
    )


def _handlers() -> dict[str, Operation]:
    return {
        "columns.calculate": _calculate,
        "rows.filter": lambda xs, p: xs[0].query(str(p["expression"]), engine="python").copy(),
        "rows.filter_gas_phases": lambda xs, p: filter_gas_phases(xs[0]),
        "columns.select": _select,
        "columns.rename": lambda xs, p: xs[0].rename(columns=p.get("mapping", {})).copy(),
        "columns.astype": lambda xs, p: xs[0].astype(p.get("dtypes", {})).copy(),
        "columns.rank": _rank,
        "rows.sort": lambda xs, p: (
            xs[0].sort_values(p["by"], ascending=p.get("ascending", True)).copy()
        ),
        "index.set": lambda xs, p: xs[0].set_index(p["columns"], drop=p.get("drop", True)).copy(),
        "index.reset": lambda xs, p: xs[0].reset_index(drop=p.get("drop", False)),
        "strings.extract": _extract,
        "values.map": _map,
        "missing.fill": lambda xs, p: xs[0].fillna(p.get("values", p.get("value"))).copy(),
        "rows.drop_duplicates": lambda xs, p: (
            xs[0].drop_duplicates(subset=p.get("subset"), keep=p.get("keep", "first")).copy()
        ),
        "group.aggregate": lambda xs, p: (
            xs[0]
            .groupby(p["by"], dropna=p.get("dropna", False), as_index=p.get("as_index", False))
            .agg(p["aggregations"])
            .reset_index(drop=p.get("as_index", False))
        ),
        "frames.merge": _merge,
        "frames.concat": lambda xs, p: _concat_frames(xs, p),
        "columns.explode": lambda xs, p: xs[0].explode(
            p["columns"], ignore_index=p.get("ignore_index", True)
        ),
        "reshape.pivot": lambda xs, p: (
            xs[0]
            .pivot_table(
                index=p.get("index"),
                columns=p.get("columns"),
                values=p.get("values"),
                aggfunc=p.get("aggfunc", "mean"),
            )
            .reset_index()
        ),
        "reshape.melt": lambda xs, p: xs[0].melt(
            id_vars=p.get("id_vars"),
            value_vars=p.get("value_vars"),
            var_name=p.get("var_name"),
            value_name=p.get("value_name", "value"),
        ),
        "python.function": _python_function,
        "view.saved_graph": lambda xs, _p: xs[0].copy(),
        "phase_workspace.rebase_expressions": lambda xs, p: rebase_phase_expressions(
            xs[0],
            reference_name=str(p["reference_name"]),
            name_column=str(p.get("name_column", "Name")),
            expression_column=str(p.get("expression_column", "phase_expression")),
            output_column=str(p.get("output_column", "phase_expression")),
        ),
        "phase_workspace.selection_columns": lambda xs, p: add_phase_selection_columns(
            xs[0],
            reference_frame=xs[1] if len(xs) > 1 else None,
            modifier=str(p["modifier"]),
            facet=str(p["facet"]),
            temperature_K=float(p.get("temperature_K", 500.0)),
            path_column=str(p.get("path_column", "Path")),
            structure_column=str(p.get("structure_column", "struc")),
            expression_column=str(
                p.get(
                    "expression_column",
                    "surface_alloying_free_energy_symbolic_eV_per_A2",
                )
            ),
            coverage_column=str(p.get("coverage_column", "alloy_percent")),
            coverage_decimals=int(p.get("coverage_decimals", 1)),
            score_column=str(p.get("score_column", "G_phase_500K_per_Area_eV")),
            geometry_status_column=str(
                p.get("geometry_status_column", "phase_211_geometry_status")
            ),
            relative_to_surface_reference=bool(p.get("relative_to_surface_reference", False)),
            reference_name_column=str(p.get("reference_name_column", "surface_reference_name")),
            modifier_delta_column=str(p.get("modifier_delta_column", "phase_modifier_delta")),
        ),
        "phase_workspace.assign_niga_surface_references": lambda xs, p: (
            assign_niga_surface_references(
                xs[0],
                name_column=str(p.get("name_column", "Name")),
                reference_name_column=str(p.get("reference_name_column", "surface_reference_name")),
                modifier_column=str(p.get("modifier_column", "Ga")),
                path_column=str(p.get("path_column", "Path")),
            )
        ),
        "phase_workspace.filter_niga_reference_family": lambda xs, p: filter_niga_reference_family(
            xs[0],
            family=str(p["family"]),
            structure_column=str(p.get("structure_column", "struc")),
            host=str(p.get("host", "Ni")),
            modifier=str(p.get("modifier", "Ga")),
            ni3ga_modifier_fraction=float(p.get("ni3ga_modifier_fraction", 0.25)),
            tolerance=float(p.get("tolerance", 1e-8)),
        ),
        "phase_workspace.filter_surface_phase_rows": lambda xs, p: filter_surface_phase_rows(
            xs[0],
            expression_column=str(
                p.get("expression_column", "surface_alloying_free_energy_symbolic_eV_per_A2")
            ),
            structure_column=str(p.get("structure_column", "struc")),
            name_column=str(p.get("name_column", "Name")),
            path_column=str(p.get("path_column", "Path")),
            exclude_bulk_named=bool(p.get("exclude_bulk_named", True)),
        ),
        "phase_workspace.h2_h2o_expressions": lambda xs, p: add_h2_h2o_phase_expressions(
            xs[0],
            modifier=str(p["modifier"]),
            oxygen_per_modifier=float(p.get("oxygen_per_modifier", 1.0)),
            structure_column=str(p.get("structure_column", "struc")),
            alloying_column=str(
                p.get(
                    "alloying_column",
                    "surface_alloying_free_energy_symbolic_eV_per_A2",
                )
            ),
            output_column=str(p.get("output_column", "phase_expression")),
            temperature_symbol=str(p.get("temperature_symbol", "T")),
            pressure_ratio_symbol=str(p.get("pressure_ratio_symbol", "p_H2_over_p_H2O")),
            modifier_count_column=(
                str(p["modifier_count_column"]) if p.get("modifier_count_column") else None
            ),
        ),
        "phase_workspace.ga_o_adsorption_expressions": lambda xs, p: add_ga_o_adsorption_phase_expressions(
            xs[0],
            adsorption_energy_column=str(p.get("adsorption_energy_column", "adsorption_free_energy_500K_eV")),
            ga_column=str(p.get("ga_column", "Ga")),
            oxygen_column=str(p.get("oxygen_column", "O")),
            area_column=str(p.get("area_column", "surface_area_A2")),
            temperature_k=(
                float(p["temperature_k"]) if p.get("temperature_k") is not None else None
            ),
            temperature_symbol=str(p.get("temperature_symbol", "T")),
            output_column=str(p.get("output_column", "Sympy_muO_phase_per_Area_eV")),
            pressure_ratio_symbol=str(p.get("pressure_ratio_symbol", "p_H2_over_p_H2O")),
        ),
        "phase_workspace.ga_o_color_values": lambda xs, p: add_ga_o_phase_color_values(
            xs[0],
            ga_column=str(p.get("ga_column", "Ga")),
            oxygen_column=str(p.get("oxygen_column", "O")),
            alloy_percent_column=str(p.get("alloy_percent_column", "alloy_percent")),
            output_column=str(p.get("output_column", "ga_o_color_value")),
            limit=float(p.get("limit", 6.0)),
        ),
        "phase_workspace.ga_surface_ratio_labels": lambda xs, p: add_ga_surface_ratio_labels(
            xs[0],
            name_column=str(p.get("name_column", "Name")),
            ga_column=str(p.get("ga_column", "Ga")),
            output_column=str(p.get("output_column", "alloy_percent")),
        ),
        "frame.validate": _validate,
        "structures.layer_count": lambda xs, p: add_atomic_layer_count(
            xs[0],
            structure_column=str(
                p.get("structure_column", LAYER_COUNT_DEFAULT_PARAMETERS["structure_column"])
            ),
            output_column=str(
                p.get("output_column", LAYER_COUNT_DEFAULT_PARAMETERS["output_column"])
            ),
            name_column=str(p.get("name_column", LAYER_COUNT_DEFAULT_PARAMETERS["name_column"])),
            path_column=str(p.get("path_column", LAYER_COUNT_DEFAULT_PARAMETERS["path_column"])),
            atom_count_column=str(
                p.get("atom_count_column", LAYER_COUNT_DEFAULT_PARAMETERS["atom_count_column"])
            ),
            use_label_fast_path=bool(
                p.get("use_label_fast_path", LAYER_COUNT_DEFAULT_PARAMETERS["use_label_fast_path"])
            ),
            axis=int(p.get("axis", LAYER_COUNT_DEFAULT_PARAMETERS["axis"])),
            tolerance=float(p.get("tolerance", LAYER_COUNT_DEFAULT_PARAMETERS["tolerance"])),
            min_clusters=int(p.get("min_clusters", LAYER_COUNT_DEFAULT_PARAMETERS["min_clusters"])),
            max_clusters=int(p.get("max_clusters", LAYER_COUNT_DEFAULT_PARAMETERS["max_clusters"])),
            knee_sensitivity=float(
                p.get("knee_sensitivity", LAYER_COUNT_DEFAULT_PARAMETERS["knee_sensitivity"])
            ),
            kmeans_init=str(p.get("kmeans_init", LAYER_COUNT_DEFAULT_PARAMETERS["kmeans_init"])),
            kmeans_n_init=int(
                p.get("kmeans_n_init", LAYER_COUNT_DEFAULT_PARAMETERS["kmeans_n_init"])
            ),
            kmeans_max_iter=int(
                p.get("kmeans_max_iter", LAYER_COUNT_DEFAULT_PARAMETERS["kmeans_max_iter"])
            ),
            random_state=int(p.get("random_state", LAYER_COUNT_DEFAULT_PARAMETERS["random_state"])),
            kmeans_algorithm=str(
                p.get("kmeans_algorithm", LAYER_COUNT_DEFAULT_PARAMETERS["kmeans_algorithm"])
            ),
            progress_callback=p.get("_progress_callback"),
        ),
        "structures.in_plane_alloy_symmetry": lambda xs, p: add_in_plane_alloy_symmetry(
            xs[0],
            host=str(p["host"]),
            modifier=str(p["modifier"]),
            facet=str(p["facet"]),
            structure_column=str(p.get("structure_column", "struc")),
            layers=(None if p.get("layers") is None else int(p["layers"])),
            name_column=str(p.get("name_column", "Name")),
            path_column=str(p.get("path_column", "Path")),
            atom_count_column=str(p.get("atom_count_column", "natoms")),
            use_label_fast_path=bool(p.get("use_label_fast_path", True)),
            layer_axis=int(p.get("layer_axis", 2)),
            layer_tolerance=float(p.get("layer_tolerance", 0.75)),
        ),
        "structures.surface_area": _surface_area,
        "structures.element_average_gcn": lambda xs, p: add_element_average_gcn(
            xs[0],
            structure_column=str(p.get("structure_column", "struc")),
            cutoff=(None if p.get("cutoff") is None else float(p.get("cutoff", 3.0))),
            cutoff_scale=float(p.get("cutoff_scale", 1.2)),
            skin=float(p.get("skin", 0.0)),
            max_coordination=float(p.get("max_coordination", 12.0)),
            column_template=str(p.get("column_template", "average_{element}_GCN")),
            progress_callback=p.get("_progress_callback"),
        ),
        "structures.adsorbate_site": lambda xs, p: add_adsorption_site_columns(
            xs[0],
            structure_column=str(p.get("structure_column", "struc")),
            cutoff_A=float(p.get("cutoff_A", 2.2)),
            adsorbate_elements=tuple(p.get("adsorbate_elements", ("C", "H", "O"))),
            metal_elements=(
                tuple(p["metal_elements"]) if p.get("metal_elements") is not None else None
            ),
        ),
        "structures.atom_table": lambda xs, p: atomic_properties_multiindex_table(
            xs[0],
            structure_column=str(p.get("structure_column", "struc")),
        ),
        "atoms.select_value": lambda xs, p: select_atom_value(
            xs[0],
            atom_index=int(p["atom_index"]),
            column=str(p["column"]),
            output_column=(str(p["output_column"]) if p.get("output_column") else None),
            name=(str(p["name"]) if p.get("name") else None),
            require_all=bool(p.get("require_all", False)),
        ),
        "charges.adsorption_site_average_bader": lambda xs, p: (
            add_adsorption_site_average_bader_charge(
                xs[0],
                site_indices_column=str(
                    p.get("site_indices_column", "adsorption_site_metal_indices")
                ),
                charge_column=str(p.get("charge_column", "atomic_charges")),
                source_column=str(p.get("source_column", "charge_source_used")),
                required_source=str(p.get("required_source", "acf")),
                output_column=str(
                    p.get("output_column", "average_adsorption_site_metal_Bader_charge_e")
                ),
            )
        ),
        "charges.element_average_bader": lambda xs, p: add_element_average_bader_charge(
            xs[0],
            structure_column=str(p.get("structure_column", "struc")),
            population_column=str(p.get("population_column", "integrated_electron_populations")),
            source_column=str(p.get("source_column", "charge_source_used")),
            required_source=str(p.get("required_source", "acf")),
            valence_electrons=p.get("valence_electrons"),
            column_template=str(p.get("column_template", "average_{element}_Bader_charge_e")),
            progress_callback=p.get("_progress_callback"),
        ),
        "charges.element_average_bader_by_coordinates": lambda xs, p: (
            add_coordinate_matched_element_average_bader_charge(
                xs[0],
                structure_column=str(p.get("structure_column", "struc")),
                coordinates_column=str(p.get("coordinates_column", "acf_coordinates_A")),
                population_column=str(
                    p.get("population_column", "integrated_electron_populations")
                ),
                source_column=str(p.get("source_column", "charge_source_used")),
                required_source=str(p.get("required_source", "acf")),
                valence_electrons=p.get("valence_electrons"),
                column_template=str(p.get("column_template", "average_{element}_Bader_charge_e")),
                progress_callback=p.get("_progress_callback"),
            )
        ),
        "charges.materialize_acf": lambda xs, p: materialize_acf_columns(
            xs[0],
            path_column=str(p.get("path_column", "Path")),
            filename=str(p.get("filename", "ACF.dat")),
            coordinates_column=str(p.get("coordinates_column", "acf_coordinates_A")),
            population_column=str(p.get("population_column", "integrated_electron_populations")),
            source_column=str(p.get("source_column", "charge_source_used")),
        ),
        "magnetism.element_average": lambda xs, p: add_element_average_magnetization(
            xs[0],
            structure_column=str(p.get("structure_column", "struc")),
            column_template=str(
                p.get(
                    "column_template",
                    "average_{element}_magnetic_moment_muB",
                )
            ),
            progress_callback=p.get("_progress_callback"),
        ),
        "atomic_information.apply_function": lambda xs, p: apply_atomic_information_function(
            xs[0],
            function=str(p.get("function", "average_absolute_ni_magnetic_moment_with_zn_neighbor")),
            output_column=str(
                p.get("output_column", "average_absolute_Ni_magnetic_moment_with_Zn_neighbor_muB")
            ),
            structure_column=str(p.get("structure_column", "struc")),
            neighbor_cutoff_A=float(p.get("neighbor_cutoff_A", 3.0)),
        ),
        "phase.h2_h2o_temperature_regions": lambda xs, p: (
            build_h2_h2o_temperature_phase_diagram(
                xs[0],
                expression_column=str(p["expression_column"]),
                pressure_coefficient_column=p.get("pressure_coefficient_column"),
                source_ratio_symbol=str(p.get("source_ratio_symbol", "x")),
                ratio_log10_bounds=tuple(p.get("ratio_log10_bounds", (-8.0, 8.0))),
                ratio_points=int(p.get("ratio_points", 241)),
                temperature_bounds_k=tuple(p.get("temperature_bounds_k", (400.0, 800.0))),
                temperature_points=int(p.get("temperature_points", 161)),
                name_column=str(p.get("name_column", "Name")),
            ).region_table
        ),
        "thermochemistry.adsorption_free_energy": lambda xs, p: add_adsorption_free_energy(
            xs[0],
            energy_column=str(p.get("energy_column", "E")),
            entropy_column=str(p.get("entropy_column", "S_vib")),
            output_column=str(p.get("output_column", "Free_G")),
            overwrite=bool(p.get("overwrite", False)),
            missing_entropy_policy=str(p.get("missing_entropy_policy", "nan")),
        ),
        "thermochemistry.gas_free_energy": lambda xs, p: add_gas_free_energy(
            xs[0],
            energy_column=str(p.get("energy_column", "E")),
            entropy_columns=tuple(p.get("entropy_columns", ("S_trans", "S_rot", "S_vib"))),
            output_column=str(p.get("output_column", "Free_G")),
            overwrite=bool(p.get("overwrite", False)),
            missing_entropy_policy=str(p.get("missing_entropy_policy", "nan")),
        ),
        "adsorption.natoms": lambda xs, p: add_adsorbate_natoms(
            xs[0],
            adsorbate_column=str(p.get("adsorbate_column", "ads")),
            adsorbate_elements=tuple(p.get("adsorbate_elements", ("C", "H", "O"))),
            adsorbate_natoms=p.get("adsorbate_natoms"),
            reference_id_column=str(p.get("reference_id_column", "surface_ref_row_id")),
            row_id_column=str(p.get("row_id_column", "workspace_row_id")),
            output_column=str(p.get("output_column", "adsN")),
            multiplicity_column=str(p.get("multiplicity_column", "nAds")),
        ),
        "energy.bulk_alloy_formation": lambda xs, p: add_bulk_alloy_formation_energy(
            xs[0],
            xs[1],
            energy_column=str(p.get("energy_column", "E")),
            count_columns=p.get("count_columns"),
            output_column=str(p.get("output_column", "formation_energy_per_atom_eV")),
            per_volume_output_column=(
                str(p["per_volume_output_column"]) if p.get("per_volume_output_column") else None
            ),
            volume_column=str(p.get("volume_column", "volume")),
            structure_column=str(p.get("structure_column", "struc")),
            expected_energy_basis=str(p.get("energy_basis", "electronic_E")),
            round_decimals=p.get("round_decimals", 3),
        ),
        "energy.bulk_alloy_free_energy": lambda xs, p: add_bulk_alloy_formation_quantity(
            xs[0],
            xs[1],
            quantity_column=str(p.get("quantity_column", "Free_G")),
            count_columns=p.get("count_columns"),
            output_column=str(p.get("output_column", "formation_free_energy_per_atom_eV")),
            per_volume_output_column=(
                str(p["per_volume_output_column"]) if p.get("per_volume_output_column") else None
            ),
            volume_column=str(p.get("volume_column", "volume")),
            structure_column=str(p.get("structure_column", "struc")),
            pressure_modifier_column=(
                str(p["pressure_modifier_column"]) if p.get("pressure_modifier_column") else None
            ),
            pressure_oxygen_per_modifier=(
                float(p["pressure_oxygen_per_modifier"])
                if p.get("pressure_oxygen_per_modifier") is not None
                else None
            ),
            temperature_symbol=str(p.get("temperature_symbol", "T")),
            pressure_ratio_symbol=str(p.get("pressure_ratio_symbol", "p_H2_over_p_H2O")),
        ),
        "energy.cluster_alloy_formation": lambda xs, p: add_cluster_alloy_formation_energy(
            xs[0],
            xs[1],
            xs[2],
            host=str(p["host"]),
            modifier=str(p["modifier"]),
            energy_column=str(p.get("energy_column", "E")),
            output_column=str(p.get("output_column", "cluster_alloy_formation_energy_eV")),
            expected_energy_basis=str(p.get("energy_basis", "electronic_E")),
            round_decimals=p.get("round_decimals", 3),
            reference_name_output_column=str(
                p.get("reference_name_output_column", "cluster_reference_name")
            ),
        ),
        "references.elemental_reservoirs": lambda xs, p: elemental_reservoir_table_from_rows(
            xs[0],
            p["reference_names"],
            energy_column=str(p.get("energy_column", "E")),
            atom_count_column=str(p.get("atom_count_column", "natoms")),
            name_column=str(p.get("name_column", "Name")),
            energy_basis=str(p.get("energy_basis", "electronic_E")),
        ),
        "references.elemental_energies": lambda xs, p: (
            elemental_energy_row_from_smallest_bulk_and_gases(
                _elemental_information_inputs(xs, p),
                metals=tuple(p.get("metals", ("Cu", "Ni", "Ga", "Zn"))),
                energy_column=str(p.get("energy_column", "E")),
                name_column=str(p.get("name_column", "Name")),
                path_column=str(p.get("path_column", "Path")),
                atom_count_column=str(p.get("atom_count_column", "natoms")),
                h2_name=str(p.get("h2_name", "gasphases-H2")),
                h2o_name=str(p.get("h2o_name", "gasphases-H2O")),
                element_rules=p.get("element_rules"),
            )
        ),
        "references.elemental_rows_to_reservoirs": lambda xs, p: elemental_rows_to_reservoir_table(
            xs[0],
            quantity_column=str(p.get("quantity_column", "E")),
            energy_basis=str(p.get("energy_basis", "electronic_E")),
        ),
        "references.pure_cluster_candidates": lambda xs, p: pure_cluster_reference_table(
            xs[0], hosts=tuple(p.get("hosts", ("Cu", "Ni")))
        ),
        "references.surface_names": lambda xs, p: add_surface_reference_columns(
            xs[0],
            name_column=str(p.get("name_column", "Name")),
            output_column=str(p.get("output_column", "surface_reference_name")),
        ),
        "references.oxide_reservoirs": lambda xs, p: oxide_reservoir_table_from_rows(
            xs[0],
            p["reference_definitions"],
            name_column=str(p.get("name_column", "Name")),
            energy_column=str(p.get("energy_column", "E")),
            oxygen_column=str(p.get("oxygen_column", "O")),
            energy_basis=str(p.get("energy_basis", "electronic_E")),
        ),
        "energy.surface_alloying_symbolic": lambda xs, p: add_surface_alloying_energy_symbolic(
            xs[0],
            xs[1],
            xs[2],
            name_column=str(p.get("name_column", "Name")),
            energy_column=str(p.get("energy_column", "E")),
            reference_name_column=str(p.get("reference_name_column", "surface_reference_name")),
            oxygen_symbol=str(p.get("oxygen_symbol", "mu_O")),
            output_column=str(p.get("output_column", "surface_alloying_energy_symbolic_eV")),
        ),
        "energy.reference_alloy_free_energy": lambda xs, p: add_reference_alloy_formation_quantity(
            xs[0],
            xs[1] if len(xs) > 2 else xs[0],
            xs[2] if len(xs) > 2 else xs[1],
            quantity_column=str(p.get("quantity_column", "Free_G")),
            reference_name_column=str(p.get("reference_name_column", "surface_reference_name")),
            count_columns=p.get("count_columns"),
            modifier_columns=tuple(p.get("modifier_columns", ("Zn", "Ga"))),
            output_column=str(p.get("output_column", "alloying_free_energy_eV_per_modifier")),
            total_output_column=(
                str(p["total_output_column"]) if p.get("total_output_column") else None
            ),
            per_area_output_column=(
                str(p["per_area_output_column"]) if p.get("per_area_output_column") else None
            ),
            phase_expression_output_column=(
                str(p["phase_expression_output_column"])
                if p.get("phase_expression_output_column")
                else None
            ),
            structure_column=str(p.get("structure_column", "struc")),
        ),
        "expressions.evaluate_symbol": lambda xs, p: evaluate_symbolic_column(
            xs[0],
            input_column=str(p["input_column"]),
            symbol=str(p["symbol"]),
            value=float(p["value"]),
            output_column=str(p["output_column"]),
            round_decimals=p.get("round_decimals", 3),
        ),
    }


def _concat_frames(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    result = pd.concat(
        inputs,
        axis=int(parameters.get("axis", 0)),
        ignore_index=parameters.get("ignore_index", True),
        join=parameters.get("join", "outer"),
    )
    if parameters.get("drop_duplicate_names") and "Name" in result.columns:
        result = result.drop_duplicates("Name", keep="first")
    return result


def _elemental_information_inputs(
    inputs: list[pd.DataFrame], parameters: dict[str, Any]
) -> pd.DataFrame:
    """Combine a primary analyzed frame with explicitly named extra rows."""
    if len(inputs) == 1:
        return inputs[0]
    names = {str(name) for name in parameters.get("additional_reference_names", ())}
    selected = [inputs[0]]
    for frame in inputs[1:]:
        if names and "Name" in frame:
            selected.append(frame.loc[frame["Name"].astype(str).isin(names)])
        elif not names:
            selected.append(frame)
    return pd.concat(selected, ignore_index=True, sort=False)


def _calculate(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    result = inputs[0].copy()
    expressions = parameters.get("expressions", {})
    if not isinstance(expressions, dict) or not expressions:
        raise ValueError("Define at least one output column and expression")
    local_dict = dict(parameters.get("variables", {}))
    for column, expression in expressions.items():
        result[str(column)] = result.eval(str(expression), local_dict=local_dict, engine="python")
    return result


def _select(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    frame = inputs[0]
    if parameters.get("keep") is not None:
        return frame.loc[:, parameters["keep"]].copy()
    return frame.drop(columns=parameters.get("drop", []), errors="ignore").copy()


def _extract(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    result = inputs[0].copy()
    source = result[str(parameters["source"])].astype("string")
    target = str(parameters["target"])
    if "pattern" in parameters:
        extracted = source.str.extract(str(parameters["pattern"]), expand=False)
        result[target] = extracted.iloc[:, 0] if isinstance(extracted, pd.DataFrame) else extracted
    else:
        result[target] = source.str.split(str(parameters.get("separator", "/"))).str[
            int(parameters.get("part", 0))
        ]
    return result


def _rank(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    """Add a pandas rank column, optionally within declared groups."""
    result = inputs[0].copy()
    column = str(parameters["column"])
    output = str(parameters.get("output_column", f"{column}_rank"))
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


def _surface_area(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    """Materialize the in-plane ASE cell area without reopening source paths."""
    result = inputs[0].copy()
    structure_column = str(parameters.get("structure_column", "struc"))
    output_column = str(parameters.get("output_column", "surface_area_A2"))

    def area(structure: object) -> float:
        try:
            cell = np.asarray(structure.cell.array, dtype=float)
            pbc = np.asarray(structure.pbc, dtype=bool)
        except (AttributeError, TypeError, ValueError):
            return np.nan
        if cell.shape != (3, 3) or pbc.size < 2 or not bool(pbc[0] and pbc[1]):
            return np.nan
        value = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        return value if np.isfinite(value) and value > 0.0 else np.nan

    result[output_column] = result[structure_column].map(area)
    result[f"{output_column}_unit"] = "A^2"
    return result


def _map(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    result = inputs[0].copy()
    source = str(parameters["source"])
    target = str(parameters.get("target", source))
    result[target] = result[source].replace(parameters.get("mapping", {}))
    return result


def _merge(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    if len(inputs) != 2:
        raise ValueError("Merge needs exactly two input DataFrames")
    return inputs[0].merge(
        inputs[1],
        how=parameters.get("how", "left"),
        on=parameters.get("on"),
        left_on=parameters.get("left_on"),
        right_on=parameters.get("right_on"),
        suffixes=tuple(parameters.get("suffixes", ("_x", "_y"))),
        validate=parameters.get("validate"),
    )


def _python_function(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    code = str(parameters.get("code", ""))
    namespace: dict[str, Any] = {"pd": pd}
    exec(
        compile(code, "<onepiece-transformation>", "exec"),
        {"__builtins__": __builtins__},
        namespace,
    )
    function = namespace.get("transform")
    if not callable(function):
        raise ValueError("Python code must define transform(df) or transform(df1, df2, ...)")
    return function(*[frame.copy() for frame in inputs])


def _validate(inputs: list[pd.DataFrame], parameters: dict[str, Any]) -> pd.DataFrame:
    frame = inputs[0].copy()
    missing = sorted(set(parameters.get("required_columns", [])) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if parameters.get("unique") and frame.duplicated(parameters["unique"]).any():
        raise ValueError(f"Duplicate values for {parameters['unique']}")
    return frame
